//! `attn`: the prefill attention of qwen35 and Gemma 4 on Apple GPUs.

use super::{PRELUDE, header};

/// Whether [`Attn`] has a kernel for head size `hd` and `g` query heads per KV head.
pub(crate) fn attn_takes(hd: usize, g: usize) -> bool {
    (hd == 256 || hd == 512) && (1..=8).contains(&g)
}

/// An [`attn`] kernel: a threadgroup takes `gt` query heads (of one KV head: `gt` divides the
/// model's `g`) and `r` rows (8, 16 or 32) of a tile, a simdgroup per head, 8 rows and 128
/// dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Attn {
    pub(crate) hd: usize,
    pub(crate) g: usize,
    pub(crate) gt: usize,
    pub(crate) r: usize,
}

impl Attn {
    /// The kernel for `g` query heads per KV head with up to `gt` heads and `r` rows a
    /// threadgroup: `gt` lowered to a divisor of `g`.
    pub(crate) fn new(hd: usize, g: usize, gt: usize, r: usize) -> Attn {
        let gt = (1..=gt.min(g)).rev().find(|d| g.is_multiple_of(*d)).unwrap_or(1);
        Attn { hd, g, gt, r }
    }

    /// Simdgroups that share a head's 8 rows, 128 dimensions each.
    fn slices(self) -> usize {
        self.hd / 128
    }

    fn simdgroups(self) -> usize {
        self.slices() * self.gt * self.r / 8
    }

    /// Threadgroups along a tile's 32 rows.
    pub(crate) fn parts(self) -> usize {
        32 / self.r
    }

    /// Threadgroups along the query heads.
    pub(crate) fn head_groups(self, nh: usize) -> usize {
        nh / self.gt
    }

    pub(crate) fn source(self) -> String {
        attn(self)
    }
}

/// The prefill attention of `qwen::shaders::attn_coop` (tiles of up to 32 rows of one
/// sequence, f16 KV) on Metal's 8x8 simdgroup matrices, after MLX's `steel_attention` (MIT,
/// the MLX authors) for head sizes 256 and 512: the dimensions split over simdgroups, 128
/// each (`SL` of them: 2 or 4). A threadgroup takes query heads `gt x .. gt x + gt` (`x = wg.x`, of one KV head) and rows
/// `r p .. r p + r` of tile `wg.y / parts` (`p = wg.y % parts`).
///
/// - A set of `SL` simdgroups takes a head and 8 rows, each simdgroup 128 of the dimensions:
///   its Q (16 half matrices, loaded once from the device) and its sums of O (16 f32 matrices)
///   in registers. Half the registers of a simdgroup that holds all 256 dimensions, and more
///   of them run at once: 1.4x (M2, 0.8B, 16,384 tokens; HISTORY 8.93). The keys go in blocks
///   of 16 (8 for head size 512: threadgroup memory is 32 KB) through threadgroup memory, K
///   and V of a block loaded together.
/// - Per block each simdgroup takes its part of `S = Q Kᵀ` (2 f32 matrices of 8 keys), and the
///   set add their parts through threadgroup memory, in the same order on all, so that all
///   hold S. The softmax runs on the lanes' elements (a lane of an 8x8 matrix holds row `fm`,
///   columns `fn` and `fn + 1`; the row's other elements are on the lanes `^ 1` and `^ 8`),
///   the running maximum moving with every block and O and the sum scaled by row on the
///   lanes; then `O += P V` over the simdgroup's dimensions.
/// - Keys that do not count (before `first` or the window, past the row's position) take
///   probability 0 by a select, not by their score: the slots past a sequence's end are read
///   and may hold anything, and its V there is zeroed by `QwVTail`.
///
/// Same bindings and immediates as `attn_coop`, without its binding 8. Grid: (`nh / gt`,
/// tiles x parts).
fn attn(k: Attn) -> String {
    assert!(attn_takes(k.hd, k.g) && k.g.is_multiple_of(k.gt) && [8, 16, 32].contains(&k.r), "msl::attn: {k:?}");
    // (a threadgroup of 512 gave wrong sums on an M2)
    assert!(k.simdgroups() <= 8, "msl::attn: {k:?} takes more than 256 threads");
    let mut s = header(32 * k.simdgroups() as u32);
    s.push_str(PRELUDE);
    s.push_str(
        &ATTN
            .replace("{HD}", &k.hd.to_string())
            .replace("{G}", &k.g.to_string())
            .replace("{GT}", &k.gt.to_string())
            .replace("{R}", &k.r.to_string())
            .replace("{NT}", &(32 * k.simdgroups()).to_string())
            // (K and V of a block in threadgroup memory, 32 KB at most)
            .replace("{BK}", if k.hd == 512 { "8" } else { "16" }),
    );
    s
}

const ATTN: &str = r#"
#define FOR_UNROLL _Pragma("clang loop unroll(full)") for
// A lane's 2 elements of an 8x8 simdgroup matrix (as MLX's `MMAFrag` reads them).
#define E2(T, mat) (reinterpret_cast<thread vec<T, 2>&>((mat).thread_elements()))
constant constexpr uint HD = {HD}u;
constant constexpr uint G = {G}u;      // query heads per KV head
constant constexpr uint GT = {GT}u;    // query heads of a threadgroup
constant constexpr uint R = {R}u;      // rows of a threadgroup
constant constexpr uint SL = HD / 128u;  // simdgroups of a head's 8 rows, 128 dimensions each
constant constexpr uint RP = R / 8u;   // sets of them per head
constant constexpr uint NS = SL * GT * RP;  // simdgroups
constant constexpr uint NT = {NT}u;    // threads: 32 NS (a literal: the step of loops)
constant constexpr uint BK = {BK}u;    // keys of a block
constant constexpr uint KB = BK / 8u;  // 8-key matrices of a block
constant constexpr uint LD = HD + 8u;  // a key's row in `ks` and `vs` (padded against bank conflicts)
constant constexpr uint TH = 16u;       // 8-wide chunks of a simdgroup's dimensions
struct PA { uint nh; uint nkv; uint first; float scale; uint window; uint kvd; uint gate; uint pad; };
kernel void k0(constant PA& p [[buffer(0)]],
               device float* o [[buffer(1)]],
               device const float* q [[buffer(2)]],
               device const half* kc [[buffer(3)]],
               device const half* vc [[buffer(4)]],
               device const float* qa [[buffer(5)]],
               device const uint4* rmeta [[buffer(6)]],
               device const uint* pages [[buffer(7)]],
               device const uint4* tiles [[buffer(8)]],
               uint3 wg [[threadgroup_position_in_grid]],
               ushort li [[thread_index_in_threadgroup]],
               ushort sg [[simdgroup_index_in_threadgroup]],
               ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half ks[BK * LD];
    threadgroup half vs[BK * LD];
    threadgroup float sx[NS * 32u * 4u];  // each simdgroup's part of S, by lane
    const uint4 tile = tiles[wg.y / (32u / R)];
    const uint r0 = R * (wg.y % (32u / R));  // the part's first row in the tile
    const uint n = tile.y;
    if (r0 >= n) { return; }
    const uint nr = min(n - r0, R);          // the part's rows
    const uint set = sg / SL;
    const uint h = GT * wg.x + set / RP;     // this simdgroup's query head
    const uint koff = (GT * wg.x / G) * HD;
    const uint d0 = (sg % SL) * 128u;        // its dimensions
    const uint pt = rmeta[tile.x].z;
    const uint len = rmeta[tile.x + r0 + nr - 1u].x + 1u;
    // (with a window, from the first key the part's first row sees)
    const uint pos0 = rmeta[tile.x + r0].x;
    const uint wstart = p.window > 0u ? pos0 + 1u - min(p.window, pos0 + 1u) : 0u;
    const uint start = (max(p.first, wstart) / BK) * BK;
    // This lane's row and columns in an 8x8 matrix, and its row in the part.
    const ushort qid = lane / 4u;
    const ushort fm = (qid & 4u) + ((lane / 2u) % 4u);
    const ushort fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint rr = 8u * (set % RP) + fm;
    const bool live = rr < nr;
    const uint at = (tile.x + r0 + rr) * p.nh + h;
    const uint rpos = live ? rmeta[tile.x + r0 + rr].x : 0u;
    // The simdgroup's queries in registers (half), rows past the part's zero.
    simdgroup_half8x8 qm[TH];
    FOR_UNROLL (uint d = 0; d < TH; d++) {
        float2 v = float2(0.0f);
        if (live) { v = *(device const float2*)(q + at * HD + d0 + 8u * d + fn); }
        E2(half, qm[d]) = half2(v);
    }
    float m = -3.0e38f;
    float l = 0.0f;
    simdgroup_float8x8 oc[TH];
    FOR_UNROLL (uint d = 0; d < TH; d++) { oc[d] = make_filled_simdgroup_matrix<float, 8>(0.0f); }
    threadgroup float* mine = sx + (32u * sg + lane) * 4u;
    threadgroup const float* parts = sx + (32u * SL * set + lane) * 4u;
    for (uint c0 = start; c0 < len; c0 += BK) {
        // (a block of 16 keys is 16 consecutive slots of one page of 128)
        const uint slot = pages[pt + c0 / 128u] * 128u + c0 % 128u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = li; c < BK * HD / 8u; c += NT) {
            const uint key = c / (HD / 8u);
            const uint d = 8u * (c % (HD / 8u));
            const uint at_kv = (slot + key) * p.kvd + koff + d;
            *(threadgroup uint4*)(ks + key * LD + d) = *(device const uint4*)(kc + at_kv);
            *(threadgroup uint4*)(vs + key * LD + d) = *(device const uint4*)(vc + at_kv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // This simdgroup's half of S, 8 keys a matrix.
        simdgroup_float8x8 s[KB];
        FOR_UNROLL (uint j = 0; j < KB; j++) { s[j] = make_filled_simdgroup_matrix<float, 8>(0.0f); }
        FOR_UNROLL (uint d = 0; d < TH; d++) {
            FOR_UNROLL (uint j = 0; j < KB; j++) {
                simdgroup_half8x8 b;
                simdgroup_load(b, ks + 8u * j * LD + d0 + 8u * d, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s[j], qm[d], b, s[j]);
            }
        }
        // The set's parts added: this lane's scores of its row (keys c0 + fn, + 1 and, with 16
        // keys a block, + 8, + 9).
        FOR_UNROLL (uint j = 0; j < KB; j++) {
            const float2 e = E2(float, s[j]);
            mine[2u * j] = e[0];
            mine[2u * j + 1u] = e[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sv[2 * KB];
        bool ok[2 * KB];
        float bm = m;
        FOR_UNROLL (uint e = 0; e < 2 * KB; e++) {
            const uint key = c0 + 8u * (e / 2u) + fn + e % 2u;
            ok[e] = live && key >= p.first && key <= rpos && (p.window == 0u || key + p.window > rpos);
            float sum = parts[e];
            FOR_UNROLL (uint j = 1; j < SL; j++) { sum += parts[128u * j + e]; }
            sv[e] = sum * p.scale;
            if (ok[e]) { bm = max(bm, sv[e]); }
        }
        bm = max(bm, simd_shuffle_xor(bm, ushort(1)));
        bm = max(bm, simd_shuffle_xor(bm, ushort(8)));
        const float corr = exp(m - bm);
        m = bm;
        float pv[2 * KB];
        float ps = 0.0f;
        FOR_UNROLL (uint e = 0; e < 2 * KB; e++) {
            pv[e] = ok[e] ? exp(sv[e] - m) : 0.0f;
            ps += pv[e];
        }
        ps += simd_shuffle_xor(ps, ushort(1));
        ps += simd_shuffle_xor(ps, ushort(8));
        l = l * corr + ps;
        FOR_UNROLL (uint d = 0; d < TH; d++) { E2(float, oc[d]) *= corr; }
        simdgroup_half8x8 pm[KB];
        FOR_UNROLL (uint j = 0; j < KB; j++) { E2(half, pm[j]) = half2(half(pv[2u * j]), half(pv[2u * j + 1u])); }
        FOR_UNROLL (uint d = 0; d < TH; d++) {
            FOR_UNROLL (uint j = 0; j < KB; j++) {
                simdgroup_half8x8 v;
                simdgroup_load(v, vs + 8u * j * LD + d0 + 8u * d, LD);
                simdgroup_multiply_accumulate(oc[d], pm[j], v, oc[d]);
            }
        }
    }
    // The output: normalised and gated, straight from the lanes' elements.
    if (live) {
        FOR_UNROLL (uint d = 0; d < TH; d++) {
            const float2 e = E2(float, oc[d]);
            FOR_UNROLL (uint j = 0; j < 2; j++) {
                const uint dim = d0 + 8u * d + fn + j;
                float gate = 1.0f;
                if (p.gate == 1u) { gate = 1.0f / (1.0f + exp(-qa[at * 2u * HD + HD + dim])); }
                o[at * HD + dim] = e[j] / l * gate;
            }
        }
    }
}
"#;

/// A [`decode`] kernel: head size `hd`, `gt` query heads a threadgroup, `sgs` simdgroups, f16 or
/// f32 KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct AttnDec {
    pub(crate) hd: usize,
    pub(crate) gt: usize,
    pub(crate) sgs: usize,
    pub(crate) f16: bool,
}

impl AttnDec {
    /// Whether there is a kernel for head size `hd` and `g` query heads per KV head.
    pub(crate) fn takes(hd: usize, g: usize, gt: usize) -> bool {
        (hd == 256 || hd == 512) && g.is_multiple_of(gt)
    }

    pub(crate) fn source(self) -> String {
        decode(self)
    }
}

/// Gemma 4's attention for rows that see at most `limit` keys (their window, or all before
/// them): a threadgroup per `gt` query heads (of one KV head) and row, its `sgs` simdgroups
/// taking the keys in blocks of 4 in turn (block `i` from the window's start to simdgroup
/// `i % sgs`, its K and V loaded before any is used), a lane `hd / 32` consecutive dimensions.
/// A simdgroup keeps, per head, a running maximum, sum and O over its keys, one key at a time
/// (the score a `simd_sum`); then the simdgroups' are merged in order through threadgroup
/// memory. A row's result depends on its keys alone, not on the pass. Rows that see
/// more keys are left to `GmAttention`'s split kernel (dispatched before this one).
///
/// Bindings: 0 `o`, 1 `q`, 2 and 3 K and V, 4 the rows' metadata, 5 the page table.
/// Immediates: nh, nkv, limit, scale, -, -, window, kvd. Grid: (`nh / gt`, rows).
fn decode(k: AttnDec) -> String {
    let AttnDec { hd, gt, sgs, f16 } = k;
    // (keys a simdgroup loads before it uses them: M2, E4B, 64 keys, µs a dispatch 1 / 2 / 4 /
    // 8: 31.3 / 23.0 / 22.4 / 29.5)
    let b = 4;
    assert!(AttnDec::takes(hd, gt, gt) && sgs >= 1, "msl::decode: {k:?}");
    let kt = if f16 { "half" } else { "float" };
    let mut s = header(32 * sgs as u32);
    s.push_str(PRELUDE);
    s.push_str(&format!(
        "
struct PD {{ uint nh; uint nkv; uint limit; float scale; uint a; uint b; uint window; uint kvd; }};
constant constexpr uint GT = {gt}u;
constant constexpr uint HD = {hd}u;
constant constexpr uint NSG = {sgs}u;
constant constexpr uint DL = HD / 32u;  // dimensions a lane
constant constexpr uint B = {b}u;  // keys a simdgroup loads at once
#define FOR_UNROLL _Pragma(\"clang loop unroll(full)\") for
typedef {kt} KT;
typedef {kt}4 KT4;
kernel void k0(constant PD& p [[buffer(0)]],
               device float* o [[buffer(1)]],
               device const float* q [[buffer(2)]],
               device const KT* kc [[buffer(3)]],
               device const KT* vc [[buffer(4)]],
               device const uint4* rmeta [[buffer(5)]],
               device const uint* pages [[buffer(6)]],
               uint3 wg [[threadgroup_position_in_grid]],
               uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {{
    threadgroup float acc[GT * HD];
    threadgroup float ms[NSG * GT];
    threadgroup float ls[NSG * GT];
    const uint h0 = wg.x * GT;  // the threadgroup's first query head
    const uint kvh = h0 / (p.nh / p.nkv);
    const uint r = wg.y;
    const uint4 m = rmeta[r];
    const uint len = m.x + 1u;
    const uint base = (p.window > 0u && len > p.window) ? len - p.window : 0u;
    if (len - base > p.limit) {{ return; }}
    const uint d0 = lane * DL;
    float qv[GT][DL];
    float ov[GT][DL];
    float mx[GT];
    float l[GT];
    FOR_UNROLL (uint h = 0; h < GT; h++) {{
        device const float* qh = q + (r * p.nh + h0 + h) * HD + d0;
        FOR_UNROLL (uint i = 0; i < DL; i++) {{ qv[h][i] = qh[i]; ov[h][i] = 0.0f; }}
        mx[h] = -3.0e38f;
        l[h] = 0.0f;
    }}
    // (B keys at a time a simdgroup, their loads issued before any is used)
    for (uint j0 = base + B * sg; j0 < len; j0 += B * NSG) {{
        KT4 kr[B][DL / 4u];
        KT4 vr[B][DL / 4u];
        FOR_UNROLL (uint b = 0; b < B; b++) {{
            const uint j = min(j0 + b, len - 1u);
            const uint at = (pages[m.z + j / 128u] * 128u + j % 128u) * p.kvd + kvh * HD + d0;
            FOR_UNROLL (uint i = 0; i < DL / 4u; i++) {{
                kr[b][i] = *(device const KT4*)(kc + at + 4u * i);
                vr[b][i] = *(device const KT4*)(vc + at + 4u * i);
            }}
        }}
        FOR_UNROLL (uint b = 0; b < B; b++) {{
            if (j0 + b >= len) {{ break; }}
            FOR_UNROLL (uint h = 0; h < GT; h++) {{
                float d = 0.0f;
                FOR_UNROLL (uint i = 0; i < DL / 4u; i++) {{
                    const float4 kv = float4(kr[b][i]);
                    d = fma(qv[h][4u * i], kv.x, d);
                    d = fma(qv[h][4u * i + 1u], kv.y, d);
                    d = fma(qv[h][4u * i + 2u], kv.z, d);
                    d = fma(qv[h][4u * i + 3u], kv.w, d);
                }}
                const float sc = simd_sum(d) * p.scale;
                const float nm = max(mx[h], sc);
                const float c = exp(mx[h] - nm);
                const float e = exp(sc - nm);
                l[h] = l[h] * c + e;
                FOR_UNROLL (uint i = 0; i < DL / 4u; i++) {{
                    const float4 vv = float4(vr[b][i]);
                    ov[h][4u * i] = fma(e, vv.x, ov[h][4u * i] * c);
                    ov[h][4u * i + 1u] = fma(e, vv.y, ov[h][4u * i + 1u] * c);
                    ov[h][4u * i + 2u] = fma(e, vv.z, ov[h][4u * i + 2u] * c);
                    ov[h][4u * i + 3u] = fma(e, vv.w, ov[h][4u * i + 3u] * c);
                }}
                mx[h] = nm;
            }}
        }}
    }}
    if (lane == 0u) {{
        FOR_UNROLL (uint h = 0; h < GT; h++) {{ ms[sg * GT + h] = mx[h]; ls[sg * GT + h] = l[h]; }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float f[GT];
    float tot[GT];
    FOR_UNROLL (uint h = 0; h < GT; h++) {{
        float mm = ms[h];
        for (uint s = 1; s < NSG; s++) {{ mm = max(mm, ms[s * GT + h]); }}
        float t = 0.0f;
        for (uint s = 0; s < NSG; s++) {{ t += ls[s * GT + h] * exp(ms[s * GT + h] - mm); }}
        f[h] = exp(mx[h] - mm);
        tot[h] = t;
    }}
    // (the simdgroups' O added in order, the last one writing the result)
    for (uint s = 0; s + 1u < NSG; s++) {{
        if (sg == s) {{
            FOR_UNROLL (uint h = 0; h < GT; h++) {{
                FOR_UNROLL (uint i = 0; i < DL; i++) {{
                    const float v = ov[h][i] * f[h];
                    acc[h * HD + d0 + i] = s == 0u ? v : acc[h * HD + d0 + i] + v;
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (sg == NSG - 1u) {{
        FOR_UNROLL (uint h = 0; h < GT; h++) {{
            device float* oh = o + (r * p.nh + h0 + h) * HD + d0;
            FOR_UNROLL (uint i = 0; i < DL; i++) {{
                const float v = ov[h][i] * f[h];
                oh[i] = (NSG == 1u ? v : acc[h * HD + d0 + i] + v) / tot[h];
            }}
        }}
    }}
}}
"
    ));
    s
}
