//! `attn`: the prefill attention of qwen35 on Apple GPUs.

use super::{PRELUDE, header};

/// Whether [`attn`] has a kernel for head size `hd`.
pub(crate) fn attn_takes(hd: usize) -> bool {
    hd == 256
}

/// The prefill attention of `qwen::shaders::attn_coop` (a tile of up to 32 rows of one
/// sequence, one query head, f16 KV) on Metal's 8x8 simdgroup matrices, as MLX's
/// `steel_attention` (MIT, the MLX authors) lays it out: a threadgroup of 128 (4 simdgroups),
/// the tile's queries in threadgroup memory (half), and the keys in blocks of 16 that every
/// simdgroup reads from threadgroup memory, first K, then V in the same place.
///
/// - Simdgroup `sg` takes rows `8 sg .. 8 sg + 8`: `S = Q Kᵀ` of the block (2 matrices, f32
///   sums), the softmax on its lanes' elements (a lane of an 8x8 matrix holds row `fm`,
///   columns `fn` and `fn + 1`; the row's other elements are on the lanes `^ 1` and `^ 8`),
///   and `O += P V` into 32 f32 matrices (8 rows x 256 dimensions) kept in its registers.
///   The running maximum moves with every block and `O` and the sums are scaled by row on the
///   lanes (no threshold as in `attn_coop`, whose accumulators cannot be scaled by row).
/// - Keys that do not count (before `first` or the window, past the row's position or the
///   tile's last row) take probability 0 by a select, not by their score: the slots past a
///   sequence's end are read and may hold anything, and its V there is zeroed by `QwVTail`.
///
/// Same bindings and immediates as `attn_coop`, without its binding 8 (the queries are not
/// staged in device memory). Grid: (query heads, tiles).
pub(crate) fn attn(hd: usize) -> String {
    assert!(attn_takes(hd), "msl::attn has head size 256 only");
    let mut s = header(128);
    s.push_str(PRELUDE);
    s.push_str(&ATTN.replace("{HD}", &hd.to_string()));
    s
}

const ATTN: &str = r#"
#define FOR_UNROLL _Pragma("clang loop unroll(full)") for
// A lane's 2 elements of an 8x8 simdgroup matrix (as MLX's `MMAFrag` reads them).
#define E2(T, mat) (reinterpret_cast<thread vec<T, 2>&>((mat).thread_elements()))
constant constexpr uint HD = {HD}u;
constant constexpr uint BQ = 32u;      // rows of a tile
constant constexpr uint BK = 16u;      // keys of a block
constant constexpr uint LD = HD + 8u;  // a row of `qs` and `kv` (padded against bank conflicts)
constant constexpr uint TD = HD / 8u;  // 8-wide chunks of the dimensions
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
    threadgroup half qs[BQ * LD];
    threadgroup half kv[BK * LD];
    const uint4 tile = tiles[wg.y];
    const uint h = wg.x;
    const uint n = tile.y;
    const uint koff = (h / (p.nh / p.nkv)) * HD;
    const uint pt = rmeta[tile.x].z;
    const uint len = rmeta[tile.x + n - 1u].x + 1u;
    // (with a window, from the first key the tile's first row sees)
    const uint pos0 = rmeta[tile.x].x;
    const uint wstart = p.window > 0u ? pos0 + 1u - min(p.window, pos0 + 1u) : 0u;
    const uint start = (max(p.first, wstart) / BK) * BK;
    // The tile's queries in half, rows past the tile's zero.
    for (uint c = li; c < BQ * HD / 4u; c += 128u) {
        const uint r = c / (HD / 4u);
        const uint d = 4u * (c % (HD / 4u));
        float4 v = float4(0.0f);
        if (r < n) { v = *(device const float4*)(q + ((tile.x + r) * p.nh + h) * HD + d); }
        *(threadgroup half4*)(qs + r * LD + d) = half4(v);
    }
    // This lane's row and columns in an 8x8 matrix.
    const ushort qid = lane / 4u;
    const ushort fm = (qid & 4u) + ((lane / 2u) % 4u);
    const ushort fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint row = 8u * sg + fm;
    const bool live = row < n;
    const uint rpos = live ? rmeta[tile.x + row].x : 0u;
    float m = -3.0e38f;
    float l = 0.0f;
    simdgroup_float8x8 oc[TD];
    FOR_UNROLL (uint i = 0; i < TD; i++) { oc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f); }
    threadgroup const half* qrow = qs + 8u * sg * LD;
    for (uint c0 = start; c0 < len; c0 += BK) {
        // (a block of 16 keys is 16 consecutive slots of one page of 128)
        const uint slot = pages[pt + c0 / 128u] * 128u + c0 % 128u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = li; c < BK * HD / 8u; c += 128u) {
            const uint key = c / (HD / 8u);
            const uint d = 8u * (c % (HD / 8u));
            *(threadgroup uint4*)(kv + key * LD + d) = *(device const uint4*)(kc + (slot + key) * p.kvd + koff + d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (uint dd = 0; dd < TD; dd++) {
            simdgroup_half8x8 a;
            simdgroup_half8x8 b0;
            simdgroup_half8x8 b1;
            simdgroup_load(a, qrow + 8u * dd, LD);
            simdgroup_load(b0, kv + 8u * dd, LD, ulong2(0, 0), true);
            simdgroup_load(b1, kv + 8u * LD + 8u * dd, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, a, b0, s0);
            simdgroup_multiply_accumulate(s1, a, b1, s1);
        }
        // The softmax on this lane's 4 scores of its row (keys c0 + fn, + 1, + 8, + 9).
        const float2 se0 = E2(float, s0);
        const float2 se1 = E2(float, s1);
        float sv[4] = { se0[0], se0[1], se1[0], se1[1] };
        bool ok[4];
        float bm = m;
        FOR_UNROLL (uint e = 0; e < 4; e++) {
            const uint key = c0 + 8u * (e / 2u) + fn + e % 2u;
            ok[e] = live && key >= p.first && key < len && key <= rpos && (p.window == 0u || key + p.window > rpos);
            sv[e] *= p.scale;
            if (ok[e]) { bm = max(bm, sv[e]); }
        }
        bm = max(bm, simd_shuffle_xor(bm, ushort(1)));
        bm = max(bm, simd_shuffle_xor(bm, ushort(8)));
        const float corr = exp(m - bm);
        m = bm;
        float pv[4];
        float ps = 0.0f;
        FOR_UNROLL (uint e = 0; e < 4; e++) {
            pv[e] = ok[e] ? exp(sv[e] - m) : 0.0f;
            ps += pv[e];
        }
        ps += simd_shuffle_xor(ps, ushort(1));
        ps += simd_shuffle_xor(ps, ushort(8));
        l = l * corr + ps;
        FOR_UNROLL (uint i = 0; i < TD; i++) { E2(float, oc[i]) *= corr; }
        simdgroup_half8x8 p0;
        simdgroup_half8x8 p1;
        E2(half, p0) = half2(half(pv[0]), half(pv[1]));
        E2(half, p1) = half2(half(pv[2]), half(pv[3]));
        // V of the block in place of K.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = li; c < BK * HD / 8u; c += 128u) {
            const uint key = c / (HD / 8u);
            const uint d = 8u * (c % (HD / 8u));
            *(threadgroup uint4*)(kv + key * LD + d) = *(device const uint4*)(vc + (slot + key) * p.kvd + koff + d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (uint d = 0; d < TD; d++) {
            simdgroup_half8x8 v0;
            simdgroup_half8x8 v1;
            simdgroup_load(v0, kv + 8u * d, LD);
            simdgroup_load(v1, kv + 8u * LD + 8u * d, LD);
            simdgroup_multiply_accumulate(oc[d], p0, v0, oc[d]);
            simdgroup_multiply_accumulate(oc[d], p1, v1, oc[d]);
        }
    }
    // The output: normalised and gated, straight from the lanes' elements.
    if (live) {
        const uint at = (tile.x + row) * p.nh + h;
        FOR_UNROLL (uint d = 0; d < TD; d++) {
            const float2 e = E2(float, oc[d]);
            FOR_UNROLL (uint j = 0; j < 2; j++) {
                const uint dim = 8u * d + fn + j;
                float gate = 1.0f;
                if (p.gate == 1u) { gate = 1.0f / (1.0f + exp(-qa[at * 2u * HD + HD + dim])); }
                o[at * HD + dim] = e[j] / l * gate;
            }
        }
    }
}
"#;
