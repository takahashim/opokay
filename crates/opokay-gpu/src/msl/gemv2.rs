//! `gemv2`: passes of 1-16 rows.

use std::fmt::Write;

use super::access::access;
use super::{GluAct, PRELUDE, header};
use crate::Format;
use crate::device::AppleTuning;

/// Whether [`gemv2`] has a kernel for `f`.
pub(crate) fn gemv2_reads(f: Format) -> bool {
    access(f).is_some()
}

/// Simdgroups per threadgroup of the scalar [`gemv2`] kernel (4 outputs a simdgroup, or 2
/// intermediate outputs with `glu`).
const GEMV2_SGS: usize = 2;

/// The most rows Q4_0's scalar kernel takes (M2, a 20480x2560 matrix, µs a pass of 1 / 2 / 3
/// / 4 rows: 380 / 350 / 530 / 1260, the sums of 4 rows no longer in registers; the matrix
/// kernel takes 8 rows in the time of 4).
const Q4_SCALAR_MAX: usize = 3;

/// A [`gemv2`] kernel: `t` rows, with `glu`, in the scalar kernel or on simdgroup matrices
/// of `tiles` weight tiles a simdgroup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Gemv2 {
    pub(crate) t: usize,
    /// Of a matrix of rows `[gate | up]`, storing `act(gate) * up`.
    pub(crate) glu: Option<GluAct>,
    /// `None`: the scalar kernel.
    pub(crate) tiles: Option<usize>,
}

impl Gemv2 {
    /// The kernel for `t` rows of a matrix of `f` with `apple`'s sizes: the scalar kernel for
    /// up to `gemv2_scalar_max` rows (Q4_0: [`Q4_SCALAR_MAX`]), then simdgroup matrices.
    pub(crate) fn for_rows(t: usize, glu: Option<GluAct>, apple: &AppleTuning, f: Format) -> Self {
        let scalar_max = if f == Format::Q4 { Q4_SCALAR_MAX } else { apple.gemv2_scalar_max };
        let tiles = (t > scalar_max).then(|| apple.gemv2_tiles[usize::from(t > 8)]);
        debug_assert!(tiles.is_none_or(|nt| nt >= 2 && nt % 2 == 0), "gemv2 weight tiles must be even");
        Gemv2 { t, glu, tiles }
    }

    /// Outputs a threadgroup computes (intermediate outputs with `glu`).
    pub(crate) fn outputs(self) -> usize {
        let per = match self.tiles {
            None => 4 * GEMV2_SGS,
            Some(nt) => 8 * nt,
        };
        if self.glu.is_some() { per / 2 } else { per }
    }

    pub(crate) fn source(self, f: Format) -> Option<String> {
        gemv2(f, self)
    }
}

/// `y = x W^T` for `t` <= 16 rows (or `act(gate) * up` with `glu`), in one of two kernels
/// that compute every output with the same arithmetic, so a row's bits do not depend on
/// the pass:
///
/// - K is cut into chunks of 32; chunk `c` belongs to slice `c % 8`. A slice has four
///   accumulators `a0 .. a3`, starting from 0: `a_s` sums, by `fma`, the values `4 k + s`
///   (`k` in 0..8) of each of the slice's chunks in order (the weights decoded to f32 by
///   `load8`). The slice's sum is `(a0 + a1) + (a2 + a3)`. (Four chains, so that a lane of
///   the scalar kernel does not wait on one.)
/// - The 8 slices are added as `((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7))`.
///
/// The scalar kernel gives each slice to a lane (8 lanes a weight row). The matrix kernel
/// gives each slice to a simdgroup and works on 8x8 simdgroup matrices: weights in A (row
/// `fm`, columns `fn` and `fn + 1` of lane `l`), the pass's rows in B, padded to 8 or 16.
/// Column `k` of step `s` is value `4 k + s`, so a lane's A elements over a chunk are 8
/// consecutive weights and its B elements one float4 a row. On the M2 a multiply-
/// accumulate of 8x8 matrices is an `fma` chain over k = 0..7 from the accumulator, bit
/// for bit (HISTORY.md 12.8), which makes the two kernels agree.
///
/// Q4_0 has kernels of its own in both shapes (`gemv2_q4`, and `gemv2_matrix` with `q4`), with
/// another arithmetic, cheaper per weight, that the two again share.
///
/// Bindings: 0 `y [T][N]`, 1 `x [T][K]`, 2 and 3 the weights (decode layout). Immediates:
/// N (the intermediate size with `glu`), K, T, first row. Needs K % 32 == 0.
/// [`gemv2`]'s scalar kernel for one row of the pass, over the weight rows `ids[T N ..][N]`
/// (binding 4, u32): output `j` of row `T` (the first row immediate) is that row times weight
/// row `ids[T N + j]`, with the arithmetic of the plain kernel (the exact logits of a two-stage
/// head's candidates, HISTORY 8.99). Not for Q4_0, whose scalar kernel is its own.
pub(crate) fn gather_source(f: Format) -> Option<String> {
    if f == Format::Q4 {
        return None;
    }
    let acc = access(f)?;
    let mut s = header(32 * GEMV2_SGS as u32);
    s.push_str(PRELUDE);
    s.push_str(&super::fill_pads(acc));
    gemv2_scalar(&mut s, 1, None, true);
    Some(s)
}

fn gemv2(f: Format, k: Gemv2) -> Option<String> {
    let acc = access(f)?;
    let mut s = header(if k.tiles.is_some() { 256 } else { 32 * GEMV2_SGS as u32 });
    s.push_str(PRELUDE);
    s.push_str(&super::fill_pads(acc));
    if let Some(act) = k.glu {
        writeln!(s, "#define GLU_ACT(g, u) ({})", act.expr("(g)", "(u)")).unwrap();
    }
    match k.tiles {
        None if f == Format::Q4 => gemv2_q4(&mut s, k.t, k.glu),
        None => gemv2_scalar(&mut s, k.t, k.glu, false),
        Some(nt) => gemv2_matrix(&mut s, k.t.div_ceil(8), nt, k.glu, f == Format::Q4),
    }
    Some(s)
}

fn gemv2_scalar(s: &mut String, t: usize, glu: Option<GluAct>, gather: bool) {
    write!(
        s,
        "
constant constexpr uint T = {t}u;
kernel void k0(constant P& p [[buffer(0)]],
               device float* y [[buffer(1)]],
               device const float* x [[buffer(2)]],
               device const uint* wq [[buffer(3)]],
               device const uint* wsc [[buffer(4)]],{ids}
               uint3 wg [[threadgroup_position_in_grid]],
               uint3 nw [[threadgroups_per_grid]],
               uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {{
    const uint group = wg.y * nw.x + wg.x;
    const uint rg = lane / 8u;  // the lane's row of the simdgroup's 4
    const uint l8 = lane % 8u;  // its slice of K
",
        ids = if gather { "\n               device const uint* ids [[buffer(5)]]," } else { "" },
    )
    .unwrap();
    if gather {
        write!(
            s,
            "    const uint out = (group * {GEMV2_SGS}u + sg) * 4u + rg;
    const uint row = ids[p.r0 * p.n + min(out, p.n - 1u)];
"
        )
        .unwrap();
    } else if glu.is_some() {
        write!(
            s,
            "    const uint out = (group * {GEMV2_SGS}u + sg) * 2u + rg % 2u;  // the intermediate output
    const uint row = (rg >= 2u ? p.n : 0u) + min(out, p.n - 1u);
"
        )
        .unwrap();
    } else {
        write!(
            s,
            "    const uint out = (group * {GEMV2_SGS}u + sg) * 4u + rg;
    const uint row = min(out, p.n - 1u);
"
        )
        .unwrap();
    }
    s.push_str(
        "    float4 acc[T];
    for (uint j = 0; j < T; j++) { acc[j] = float4(0.0f); }
    for (uint c = l8; c < p.k / 32u; c += 8u) {
        float w[32];
        load32(wq, wsc, p.k, row, c, w);
        for (uint j = 0; j < T; j++) {
            device const float4* xv = (device const float4*)(x + (p.r0 + j) * p.k + 32u * c);
            float4 v[8];
            for (uint i = 0; i < 8; i++) { v[i] = xv[i]; }
            float4 a = acc[j];
            for (uint kk = 0; kk < 8; kk++) { a = fma(float4(w[4u * kk], w[4u * kk + 1u], w[4u * kk + 2u], w[4u * kk + 3u]), v[kk], a); }
            acc[j] = a;
        }
    }
    float sum[T];
    for (uint j = 0; j < T; j++) {
        float v = (acc[j].x + acc[j].y) + (acc[j].z + acc[j].w);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        sum[j] = v;
    }
",
    );
    if glu.is_some() {
        s.push_str(
            "    // (lanes of rows 0 and 1 get the up row's sums from 16 lanes on)
    for (uint j = 0; j < T; j++) {
        const float up = simd_shuffle_down(sum[j], 16u);
        if (rg < 2u && l8 == 0u && out < p.n) {
            const float g = sum[j];
            y[(p.r0 + j) * p.n + out] = GLU_ACT(g, up);
        }
    }
}
",
        );
    } else {
        s.push_str(
            "    if (l8 == 0u && out < p.n) {
        for (uint j = 0; j < T; j++) { y[(p.r0 + j) * p.n + out] = sum[j]; }
    }
}
",
        );
    }
}

/// The scalar kernel of Q4_0. Its arithmetic, which the matrix kernel repeats: K is cut into
/// blocks of 16 values (2 words of nibbles); block `b` belongs to slice `b % 32`, whose sum
/// starts from 0 and takes each of its blocks in order as `fma(s, fma(-8, u, c), sum)`, with
/// `s` the block's scale, `c` the `fma` chain from 0 over the 16 nibbles `q` as they are
/// (`fma(q, x, c)`) and `u` the 16 values of the pass's row added in order. That is `s (sum q
/// x - 8 sum x)`: a weight costs a shift, a mask, a conversion and an `fma`, where decoding it
/// first takes a subtraction and a multiplication more, and `u` is shared by the weight rows
/// (the idea of llama.cpp's `kernel_mul_mv_q4_0_f32`). The slices are added in pairs `2 m`,
/// `2 m + 1`, then as `((p0 + p8) + (p4 + p12)) + ..` (lanes `^ 16`, `^ 8`, `^ 4`, `^ 2`).
///
/// A simdgroup takes 4 weight rows (with `glu` 2 gate rows and their up rows), and each lane
/// a slice of all 4.
/// (M2, 1 row, 20480x2560 / 2560x10240 / 2048x2560: 359 / 175 / 30 µs, `gemv_f32` 393 / 197 /
/// 37, about the 85 to 90 GB/s that Q8_0 and Q6_K read at. Masks in place of the shifts, on
/// values scaled by their nibble's place once for the 4 weight rows, gave 342 to 384 / 167 /
/// 29 and 3 rows 681 against 524; the nibbles read as bytes, and 8 or 16 weight rows a
/// simdgroup, the same. HISTORY 8.97)
fn gemv2_q4(s: &mut String, t: usize, glu: Option<GluAct>) {
    write!(
        s,
        "
#define FOR_UNROLL _Pragma(\"clang loop unroll(full)\") for
constant constexpr uint T = {t}u;
kernel void k0(constant P& p [[buffer(0)]],
               device float* y [[buffer(1)]],
               device const float* x [[buffer(2)]],
               device const uint* wq [[buffer(3)]],
               device const uint* wsc [[buffer(4)]],
               uint3 wg [[threadgroup_position_in_grid]],
               uint3 nw [[threadgroups_per_grid]],
               uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {{
    const uint group = (wg.y * nw.x + wg.x) * {GEMV2_SGS}u + sg;
    uint out[4];
    uint row[4];
",
    )
    .unwrap();
    if glu.is_some() {
        s.push_str(
            "    FOR_UNROLL (uint r = 0; r < 4; r++) {
        out[r] = group * 2u + r % 2u;  // the intermediate output
        row[r] = (r >= 2u ? p.n : 0u) + min(out[r], p.n - 1u);
    }
",
        );
    } else {
        s.push_str(
            "    FOR_UNROLL (uint r = 0; r < 4; r++) {
        out[r] = group * 4u + r;
        row[r] = min(out[r], p.n - 1u);
    }
",
        );
    }
    s.push_str(
        "    device const half* sc[4];
    device const uint2* qv[4];
    FOR_UNROLL (uint r = 0; r < 4; r++) {
        sc[r] = (device const half*)wsc + row[r] * sstride(p.k / 32u);
        qv[r] = (device const uint2*)(wq + row[r] * qstride(p.k / 8u));
    }
    float tot[4][T];
    FOR_UNROLL (uint r = 0; r < 4; r++) {
        FOR_UNROLL (uint j = 0; j < T; j++) { tot[r][j] = 0.0f; }
    }
    for (uint b = lane; b < p.k / 16u; b += 32u) {
        float u[T];
        FOR_UNROLL (uint j = 0; j < T; j++) {
            device const float* xv = x + (p.r0 + j) * p.k + 16u * b;
            float a = 0.0f;
            FOR_UNROLL (uint i = 0; i < 16; i++) { a += xv[i]; }
            u[j] = a;
        }
        FOR_UNROLL (uint r = 0; r < 4; r++) {
            const float sv = float(sc[r][b / 2u]);
            const uint2 w = qv[r][b];
            float q[16];
            FOR_UNROLL (uint i = 0; i < 8; i++) {
                q[i] = float((w.x >> (4u * i)) & 15u);
                q[8u + i] = float((w.y >> (4u * i)) & 15u);
            }
            FOR_UNROLL (uint j = 0; j < T; j++) {
                device const float* xv = x + (p.r0 + j) * p.k + 16u * b;
                float c = 0.0f;
                FOR_UNROLL (uint i = 0; i < 16; i++) { c = fma(q[i], xv[i], c); }
                tot[r][j] = fma(sv, fma(-8.0f, u[j], c), tot[r][j]);
            }
        }
    }
    FOR_UNROLL (uint r = 0; r < 4; r++) {
        FOR_UNROLL (uint j = 0; j < T; j++) {
            float v = tot[r][j];
            v += simd_shuffle_xor(v, ushort(1));
            v += simd_shuffle_xor(v, ushort(16));
            v += simd_shuffle_xor(v, ushort(8));
            v += simd_shuffle_xor(v, ushort(4));
            v += simd_shuffle_xor(v, ushort(2));
            tot[r][j] = v;
        }
    }
    if (lane != 0u) { return; }
",
    );
    if glu.is_some() {
        s.push_str(
            "    FOR_UNROLL (uint r = 0; r < 2; r++) {
        if (out[r] < p.n) {
            FOR_UNROLL (uint j = 0; j < T; j++) {
                const float g = tot[r][j];
                y[(p.r0 + j) * p.n + out[r]] = GLU_ACT(g, tot[r + 2u][j]);
            }
        }
    }
}
",
        );
    } else {
        s.push_str(
            "    FOR_UNROLL (uint r = 0; r < 4; r++) {
        if (out[r] < p.n) {
            FOR_UNROLL (uint j = 0; j < T; j++) { y[(p.r0 + j) * p.n + out[r]] = tot[r][j]; }
        }
    }
}
",
        );
    }
}

/// The matrix kernel: `rt` tiles of 8 rows of the pass, `nt` tiles of 8 weight rows a
/// simdgroup, a slice of K a simdgroup.
///
/// With `q4` (Q4_0) it repeats `gemv2_q4`'s arithmetic: simdgroup `g` takes the chunks of 32
/// values `g, g + 8, ..`, which are the blocks of slices `2 g`, `2 g + 1` and, every other
/// turn, `2 g + 16`, `2 g + 17`. A block is two multiply-accumulates from 0 (one per word of
/// 8 nibbles: the `fma` chain over its 16 values), with the nibbles as they are in A, and two
/// more with ones in A for the sums of the pass rows' values; the lanes then take `fma(s,
/// fma(-8, u, c), sum)` on their elements. That is `nt + 1` multiplies where the other
/// formats take `nt`, and still less than decoding the weights (M2, 20480x2560, 8 / 16 rows:
/// 860 / 1660 µs, `gemv_f32` 1144 / 1933).
fn gemv2_matrix(s: &mut String, rt: usize, nt: usize, glu: Option<GluAct>, q4: bool) {
    write!(
        s,
        "
#define FOR_UNROLL _Pragma(\"clang loop unroll(full)\") for
constant constexpr uint NT = {nt}u;  // weight tiles of 8 rows
constant constexpr uint RT = {rt}u;  // row tiles of 8
kernel void k0(constant P& p [[buffer(0)]],
               device float* y [[buffer(1)]],
               device const float* x [[buffer(2)]],
               device const uint* wq [[buffer(3)]],
               device const uint* wsc [[buffer(4)]],
               uint3 wg [[threadgroup_position_in_grid]],
               uint3 nw [[threadgroups_per_grid]],
               uint li [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {{
    threadgroup float red[8 * NT * RT * 64];  // [slice][weight tile][row tile][8][8]
    const uint group = wg.y * nw.x + wg.x;
    // The lane's elements of an 8x8 matrix: row fm, columns fn and fn + 1.
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) % 4u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane % 2u) * 2u;
    uint wr[NT];  // the weight row of the lane's A row in each tile (clamped to the last)
"
    )
    .unwrap();
    if glu.is_some() {
        s.push_str(
            "    const uint u0 = group * 4u * NT;
    FOR_UNROLL (uint t = 0; t < NT / 2u; t++) {
        wr[t] = min(u0 + 8u * t + fm, p.n - 1u);
        wr[t + NT / 2u] = p.n + wr[t];
    }
",
        );
    } else {
        s.push_str(
            "    const uint n0 = group * 8u * NT;
    FOR_UNROLL (uint t = 0; t < NT; t++) { wr[t] = min(n0 + 8u * t + fm, p.n - 1u); }
",
        );
    }
    if q4 {
        s.push_str(
            r#"    // B: value fm of each word of 8 for the lane's two pass rows.
    device const float* xp[RT][2];
    bool xok[RT][2];
    FOR_UNROLL (uint r = 0; r < RT; r++) {
        FOR_UNROLL (uint e = 0; e < 2u; e++) {
            const uint row = 8u * r + fn + e;
            xok[r][e] = row < p.t;
            xp[r][e] = x + (p.r0 + min(row, p.t - 1u)) * p.k + fm;
        }
    }
    device const half* sc[NT];
    device const uint* qw[NT];
    FOR_UNROLL (uint t = 0; t < NT; t++) {
        sc[t] = (device const half*)wsc + wr[t] * sstride(p.k / 32u);
        qw[t] = wq + wr[t] * qstride(p.k / 8u);
    }
    // The sums of the 4 slices of blocks this simdgroup takes: [turn][block of the chunk].
    float tot[2][2][NT][RT][2];
    FOR_UNROLL (uint a = 0; a < 2u; a++) {
        FOR_UNROLL (uint h = 0; h < 2u; h++) {
            FOR_UNROLL (uint t = 0; t < NT; t++) {
                FOR_UNROLL (uint r = 0; r < RT; r++) { tot[a][h][t][r][0] = 0.0f; tot[a][h][t][r][1] = 0.0f; }
            }
        }
    }
    const simdgroup_float8x8 ones = make_filled_simdgroup_matrix<float, 8>(1.0f);
    for (uint c0 = sg; c0 < p.k / 32u; c0 += 16u) {
        FOR_UNROLL (uint a = 0; a < 2u; a++) {
            const uint ch = c0 + 8u * a;
            if (ch < p.k / 32u) {
                float sv[NT];
                FOR_UNROLL (uint t = 0; t < NT; t++) { sv[t] = float(sc[t][ch]); }
                FOR_UNROLL (uint h = 0; h < 2u; h++) {
                    // The block's chains over its 16 values: the nibbles as they are in A, and
                    // ones for the sum of the pass rows' values.
                    simdgroup_float8x8 cm[NT][RT];
                    simdgroup_float8x8 um[RT];
                    FOR_UNROLL (uint r = 0; r < RT; r++) {
                        um[r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                        FOR_UNROLL (uint t = 0; t < NT; t++) { cm[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f); }
                    }
                    FOR_UNROLL (uint w = 0; w < 2u; w++) {
                        const uint word = 4u * ch + 2u * h + w;
                        simdgroup_float8x8 mb[RT];
                        FOR_UNROLL (uint r = 0; r < RT; r++) {
                            mb[r].thread_elements()[0] = xok[r][0] ? xp[r][0][8u * word] : 0.0f;
                            mb[r].thread_elements()[1] = xok[r][1] ? xp[r][1][8u * word] : 0.0f;
                            simdgroup_multiply_accumulate(um[r], ones, mb[r], um[r]);
                        }
                        FOR_UNROLL (uint t = 0; t < NT; t++) {
                            const uint q = qw[t][word] >> (4u * fn);
                            simdgroup_float8x8 ma;
                            ma.thread_elements()[0] = float(q & 15u);
                            ma.thread_elements()[1] = float((q >> 4u) & 15u);
                            FOR_UNROLL (uint r = 0; r < RT; r++) { simdgroup_multiply_accumulate(cm[t][r], ma, mb[r], cm[t][r]); }
                        }
                    }
                    FOR_UNROLL (uint t = 0; t < NT; t++) {
                        FOR_UNROLL (uint r = 0; r < RT; r++) {
                            FOR_UNROLL (uint e = 0; e < 2u; e++) {
                                const float d = fma(-8.0f, um[r].thread_elements()[e], cm[t][r].thread_elements()[e]);
                                tot[a][h][t][r][e] = fma(sv[t], d, tot[a][h][t][r][e]);
                            }
                        }
                    }
                }
            }
        }
    }
    FOR_UNROLL (uint t = 0; t < NT; t++) {
        FOR_UNROLL (uint r = 0; r < RT; r++) {
            threadgroup float* o = red + ((sg * NT + t) * RT + r) * 64u + 8u * fm + fn;
            FOR_UNROLL (uint e = 0; e < 2u; e++) {
                o[e] = (tot[0][0][t][r][e] + tot[0][1][t][r][e]) + (tot[1][0][t][r][e] + tot[1][1][t][r][e]);
            }
        }
    }
"#,
        );
    } else {
        s.push_str(
            "    // B: the values 4 fm .. 4 fm + 3 of each chunk for the lane's two pass rows.
    device const float4* xb[RT][2];
    bool xok[RT][2];
    FOR_UNROLL (uint r = 0; r < RT; r++) {
        FOR_UNROLL (uint e = 0; e < 2u; e++) {
            const uint row = 8u * r + fn + e;
            xok[r][e] = row < p.t;
            xb[r][e] = (device const float4*)(x + (p.r0 + min(row, p.t - 1u)) * p.k) + fm;
        }
    }
    simdgroup_float8x8 c[4][NT][RT];  // [step]
    FOR_UNROLL (uint st = 0; st < 4u; st++) {
        FOR_UNROLL (uint t = 0; t < NT; t++) {
            FOR_UNROLL (uint r = 0; r < RT; r++) { c[st][t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f); }
        }
    }
    for (uint ch = sg; ch < p.k / 32u; ch += 8u) {
        float4 b[RT][2];
        FOR_UNROLL (uint r = 0; r < RT; r++) {
            FOR_UNROLL (uint e = 0; e < 2u; e++) { b[r][e] = xok[r][e] ? xb[r][e][8u * ch] : float4(0.0f); }
        }
        float w[NT][8];
        FOR_UNROLL (uint t = 0; t < NT; t++) { load8(wq, wsc, p.k, wr[t], 32u * ch + 4u * fn, w[t]); }
        FOR_UNROLL (uint st = 0; st < 4u; st++) {
            simdgroup_float8x8 mb[RT];
            FOR_UNROLL (uint r = 0; r < RT; r++) {
                mb[r].thread_elements()[0] = b[r][0][st];
                mb[r].thread_elements()[1] = b[r][1][st];
            }
            FOR_UNROLL (uint t = 0; t < NT; t++) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[t][st];
                ma.thread_elements()[1] = w[t][4u + st];
                FOR_UNROLL (uint r = 0; r < RT; r++) { simdgroup_multiply_accumulate(c[st][t][r], ma, mb[r], c[st][t][r]); }
            }
        }
    }
    FOR_UNROLL (uint t = 0; t < NT; t++) {
        FOR_UNROLL (uint r = 0; r < RT; r++) {
            threadgroup float* o = red + ((sg * NT + t) * RT + r) * 64u + 8u * fm + fn;
            FOR_UNROLL (uint e = 0; e < 2u; e++) {
                o[e] = (c[0][t][r].thread_elements()[e] + c[1][t][r].thread_elements()[e])
                     + (c[2][t][r].thread_elements()[e] + c[3][t][r].thread_elements()[e]);
            }
        }
    }
",
        );
    }
    s.push_str(
        "    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Element (i, j) of tile (t, r) is weight row 8 t + i, pass row 8 r + j.
#define SL(q, i) red[(q) * NT * RT * 64u + (i)]
#define SUM(i) (((SL(0, i) + SL(4, i)) + (SL(2, i) + SL(6, i))) + ((SL(1, i) + SL(5, i)) + (SL(3, i) + SL(7, i))))
",
    );
    if glu.is_some() {
        s.push_str(
            "    for (uint i = li; i < (NT / 2u) * RT * 64u; i += 256u) {
        const uint t = i / (RT * 64u);
        const uint e = i % 64u;
        const uint row = 8u * ((i / 64u) % RT) + e % 8u;
        const uint u = u0 + 8u * t + e / 8u;
        const float g = SUM(i);
        const float up = SUM(i + (NT / 2u) * RT * 64u);
        if (row < p.t && u < p.n) { y[(p.r0 + row) * p.n + u] = GLU_ACT(g, up); }
    }
}
",
        );
    } else {
        s.push_str(
            "    for (uint i = li; i < NT * RT * 64u; i += 256u) {
        const uint t = i / (RT * 64u);
        const uint e = i % 64u;
        const uint row = 8u * ((i / 64u) % RT) + e % 8u;
        const uint n = n0 + 8u * t + e / 8u;
        if (row < p.t && n < p.n) { y[(p.r0 + row) * p.n + n] = SUM(i); }
    }
}
",
        );
    }
}
