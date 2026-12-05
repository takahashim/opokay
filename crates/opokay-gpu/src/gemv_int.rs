//! Matrix products for a few activation rows (decode, speculative verification, short
//! prompts) with packed integer dot products: generated WGSL.
//!
//! As in `gemm_int`, the weights enter as their integer values and the activations as
//! int8 planes per row and block of 32 (`xquant_source` here), and the integer sums are
//! exact. Unlike the GEMM, the weights are read once, straight into registers: 8 weight
//! rows per workgroup, 32 lanes per row, a lane taking one block of 32 weights per step
//! and every activation row against it. A row's result does not depend on the other rows
//! of the pass (the same operations in the same order for every `T`).

use std::fmt::Write;

use crate::Format;

/// A weight format the integer GEMV reads.
pub struct IntFmt {
    pub format: Format,
    /// WGSL declaring `wq` and `wsc` (bindings 2 and 3) and the format's helpers.
    decl: &'static str,
    /// WGSL giving `ea` and `eb`, `vec4<u32>` of int8 x 4: the 8 u32 of weights of block
    /// `kb` in row `r` are `ea.x, eb.x, ea.y, eb.y, ..` (`interleave`) or `ea` then `eb`.
    load: &'static str,
    interleave: bool,
    /// WGSL expression of (scale, min) as `vec2<f32>` for sub-block `h` of block `kb`.
    scale: &'static str,
    /// Scale sub-blocks per block of 32.
    ks: usize,
    /// Whether weights are `q * scale - min` with a nonzero `min`.
    has_min: bool,
    /// Order of the 8 activations of a u32 pair: 0 as stored, 1 even elements then odd.
    pub xmode: u32,
    /// WGSL every lane runs first (then a barrier): a table into workgroup memory.
    init: &'static str,
}

const SSTRIDE: &str = "fn sstride(blocks: u32) -> u32 { return blocks + select(0u, {SPAD}u, blocks % 256u == 0u); }
fn f16scale(b: u32) -> f32 {
    let s2 = unpack2x16float(wsc[b / 2u]);
    return select(s2.x, s2.y, (b & 1u) == 1u);
}
";

/// Scales of Q6_K and Q3_K as in the file: per row `K / 256` f16 `d`, then `K / 16` int8
/// (`layout::meta_stride` on the host).
const META_SCALE: &str = "fn mscale(row: u32, blk: u32) -> f32 {
    let hb = p.k / 256u;
    var rs = (18u * hb + 3u) / 4u;
    rs += select(0u, 4u, (rs * 4u) % 512u == 0u);
    let base = row * rs;
    let d = unpack2x16float(wsc[base + blk / 32u])[(blk / 16u) & 1u];
    let off = 2u * hb + blk;
    let sc = extractBits(bitcast<i32>(wsc[base + off / 4u]), 8u * (off % 4u), 8u);
    return d * f32(sc);
}
";

pub const FORMATS: [IntFmt; 11] = [
    IntFmt {
        format: Format::Q4K,
        decl: "@group(0) @binding(2) var<storage, read> wq: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Scale and min of 32-block `sub` of a row from its Q4_K header (see `W_Q4K`).
fn hbyte(m: u32, i: u32) -> u32 { return (wsc[m + 1u + i / 4u] >> (8u * (i % 4u))) & 255u; }
fn q4k_sm(row: u32, sub: u32) -> vec2<f32> {
    let m = (row * (p.k / 256u) + sub / 8u) * 36u;
    let dd = unpack2x16float(wsc[m]);
    let j = sub % 8u;
    let lo = j < 4u;
    let a = hbyte(m, select(j - 4u, j, lo));
    let b = hbyte(m, j + 4u);
    let c = hbyte(m, j);
    let sc = select((b & 15u) | ((a >> 6u) << 4u), a & 63u, lo);
    let mn = select((b >> 4u) | ((c >> 6u) << 4u), b & 63u, lo);
    return vec2<f32>(dd.x * f32(sc), dd.y * f32(mn));
}
",
        load: "let v = wq[(r * (p.k / 256u) + kb / 8u) * 9u + 1u + kb % 8u];
        let ea = cen4(v & vec4<u32>(0x0f0f0f0fu), 0x08080808u);
        let eb = cen4((v >> vec4<u32>(4u)) & vec4<u32>(0x0f0f0f0fu), 0x08080808u);",
        interleave: true,
        scale: "center(q4k_sm(r, kb), 8.0)",
        ks: 1,
        has_min: true,
        xmode: 1,
        init: "",
    },
    // 11 vec4 per block: the Q4_K header, 8 of nibbles, 2 of fifth bits (see `W_Q5K`).
    IntFmt {
        format: Format::Q5K,
        decl: "@group(0) @binding(2) var<storage, read> wq: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
fn hbyte(m: u32, i: u32) -> u32 { return (wsc[m + 1u + i / 4u] >> (8u * (i % 4u))) & 255u; }
fn q5k_sm(row: u32, sub: u32) -> vec2<f32> {
    let m = (row * (p.k / 256u) + sub / 8u) * 44u;
    let dd = unpack2x16float(wsc[m]);
    let j = sub % 8u;
    let lo = j < 4u;
    let a = hbyte(m, select(j - 4u, j, lo));
    let b = hbyte(m, j + 4u);
    let c = hbyte(m, j);
    let sc = select((b & 15u) | ((a >> 6u) << 4u), a & 63u, lo);
    let mn = select((b >> 4u) | ((c >> 6u) << 4u), b & 63u, lo);
    return vec2<f32>(dd.x * f32(sc), dd.y * f32(mn));
}
// Bits 0, 2, 4 and 6 of `v` to bit 0 of its four bytes.
fn spreadb(v: vec4<u32>) -> vec4<u32> {
    return (v & vec4<u32>(1u)) | ((v & vec4<u32>(4u)) << vec4<u32>(6u))
        | ((v & vec4<u32>(16u)) << vec4<u32>(12u)) | ((v & vec4<u32>(64u)) << vec4<u32>(18u));
}
",
        load: "let blk = r * (p.k / 256u) + kb / 8u;
        let v = wq[blk * 11u + 1u + kb % 8u];
        let hb = wsc[blk * 44u + 36u + kb % 8u];
        let hv = vec4<u32>(hb, hb >> 8u, hb >> 16u, hb >> 24u);
        let ea = cen4((v & vec4<u32>(0x0f0f0f0fu)) | (spreadb(hv) << vec4<u32>(4u)), 0x10101010u);
        let eb = cen4(((v >> vec4<u32>(4u)) & vec4<u32>(0x0f0f0f0fu)) | (spreadb(hv >> vec4<u32>(1u)) << vec4<u32>(4u)), 0x10101010u);",
        interleave: true,
        scale: "center(q5k_sm(r, kb), 16.0)",
        ks: 1,
        has_min: true,
        xmode: 1,
        init: "",
    },
    // 27 u32 per block (see `W_IQ3S`).
    IntFmt {
        format: Format::Iq3s,
        decl: concat!(
            "@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
",
            crate::shaders::iq3s_helpers!(),
            crate::shaders::iq3s_table!()
        ),
        load: "let blk = r * (p.k / 256u) + kb / 8u;
        let ib = kb % 8u;
        let base = blk * 27u;
        let q0 = wq[base + 2u * ib];
        let q1 = wq[base + 2u * ib + 1u];
        let qh = (wq[base + 16u + ib / 4u] >> (8u * (ib % 4u))) & 255u;
        let sg = wq[base + 18u + ib];
        let i0 = iq3sidx(q0, qh, 0u);
        let i1 = iq3sidx(q0 >> 16u, qh, 1u);
        let i2 = iq3sidx(q1, qh, 2u);
        let i3 = iq3sidx(q1 >> 16u, qh, 3u);
        let ea = vec4<u32>(sgn4(g3s(i0.x), sg), sgn4(g3s(i0.y), sg >> 4u), sgn4(g3s(i1.x), sg >> 8u), sgn4(g3s(i1.y), sg >> 12u));
        let eb = vec4<u32>(sgn4(g3s(i2.x), sg >> 16u), sgn4(g3s(i2.y), sg >> 20u), sgn4(g3s(i3.x), sg >> 24u), sgn4(g3s(i3.y), sg >> 28u));",
        interleave: false,
        scale: "vec2<f32>(iq3sscale(r, kb), 0.0)",
        ks: 1,
        has_min: false,
        xmode: 0,
        init: crate::shaders::IQ3S_TABLE_INIT,
    },
    // 20 u32 per block, a scale per 16 values (see `W_IQ2S`).
    IntFmt {
        format: Format::Iq2s,
        decl: concat!(
            "@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
",
            crate::shaders::iq2s_helpers!(),
            crate::shaders::iq2s_table!()
        ),
        load: "let blk = r * (p.k / 256u) + kb / 8u;
        let ib = kb % 8u;
        let base = blk * 20u;
        let qs = wq[base + ib];
        let sg = wq[base + 8u + ib];
        let qh = (wq[base + 16u + ib / 4u] >> (8u * (ib % 4u))) & 255u;
        let e0 = g2s((qs & 255u) | ((qh & 3u) << 8u));
        let e1 = g2s(((qs >> 8u) & 255u) | (((qh >> 2u) & 3u) << 8u));
        let e2 = g2s(((qs >> 16u) & 255u) | (((qh >> 4u) & 3u) << 8u));
        let e3 = g2s((qs >> 24u) | (((qh >> 6u) & 3u) << 8u));
        let ea = vec4<u32>(sgn4(e0.x, sg), sgn4(e0.y, sg >> 4u), sgn4(e1.x, sg >> 8u), sgn4(e1.y, sg >> 12u));
        let eb = vec4<u32>(sgn4(e2.x, sg >> 16u), sgn4(e2.y, sg >> 20u), sgn4(e3.x, sg >> 24u), sgn4(e3.y, sg >> 28u));",
        interleave: false,
        scale: "vec2<f32>(iq2sscale(r, kb, h), 0.0)",
        ks: 2,
        has_min: false,
        xmode: 0,
        init: crate::shaders::IQ2S_TABLE_INIT,
    },
    // 24 u32 per block: 16 of grid indices, 8 of signs and scales; `d` apart (see `W_IQ3X`).
    IntFmt {
        format: Format::Iq3x,
        decl: concat!(
            "@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
",
            crate::shaders::iq3_helpers!(),
            crate::shaders::iq3_table!()
        ),
        load: "let blk = r * (p.k / 256u) + kb / 8u;
        let ib = blk * 24u + (kb % 8u) * 2u;
        let i0 = wq[ib];
        let i1 = wq[ib + 1u];
        let aux = wq[blk * 24u + 16u + kb % 8u];
        let s0 = iq3signs(aux & 127u);
        let s1 = iq3signs((aux >> 7u) & 127u);
        let s2 = iq3signs((aux >> 14u) & 127u);
        let s3 = iq3signs((aux >> 21u) & 127u);
        let ea = vec4<u32>(sgn4(g3(i0 & 255u), s0), sgn4(g3((i0 >> 8u) & 255u), s0 >> 4u),
            sgn4(g3((i0 >> 16u) & 255u), s1), sgn4(g3(i0 >> 24u), s1 >> 4u));
        let eb = vec4<u32>(sgn4(g3(i1 & 255u), s2), sgn4(g3((i1 >> 8u) & 255u), s2 >> 4u),
            sgn4(g3((i1 >> 16u) & 255u), s3), sgn4(g3(i1 >> 24u), s3 >> 4u));",
        interleave: false,
        scale: "vec2<f32>(iq3scale(r, kb), 0.0)",
        ks: 1,
        has_min: false,
        xmode: 0,
        init: crate::shaders::IQ3_TABLE_INIT,
    },
    // 8 vec4 of indices per block, the scales apart (see `W_IQ4`).
    IntFmt {
        format: Format::Iq4,
        decl: concat!(
            "@group(0) @binding(2) var<storage, read> wq: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
",
            crate::shaders::iq4_helpers!(),
            crate::shaders::iq4_table!()
        ),
        load: "let v = wq[r * (qstride(p.k / 8u) / 4u) + kb];
        let l0 = lut8(v.x);
        let l1 = lut8(v.y);
        let l2 = lut8(v.z);
        let l3 = lut8(v.w);
        let ea = vec4<u32>(l0.x, l1.x, l2.x, l3.x);
        let eb = vec4<u32>(l0.y, l1.y, l2.y, l3.y);",
        interleave: true,
        scale: "vec2<f32>(iq4s(r, kb), 0.0)",
        ks: 1,
        has_min: false,
        xmode: 1,
        init: crate::shaders::IQ4_TABLE_INIT,
    },
    IntFmt {
        format: Format::Q4,
        decl: "@group(0) @binding(2) var<storage, read> wq: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// u32 of a row of values: `w`, padded when a multiple of {QMOD} (see `pad_rows` on the host).
fn qstride(w: u32) -> u32 { return w + select(0u, {QPAD}u, w % {QMOD}u == 0u); }
",
        load: "let v = wq[r * (qstride(p.k / 8u) / 4u) + kb];
        let ea = cen4(v & vec4<u32>(0x0f0f0f0fu), 0x08080808u);
        let eb = cen4((v >> vec4<u32>(4u)) & vec4<u32>(0x0f0f0f0fu), 0x08080808u);",
        interleave: true,
        scale: "vec2<f32>(f16scale(r * sstride(p.k / 32u) + kb), 0.0)",
        ks: 1,
        has_min: false,
        xmode: 1,
        init: "",
    },
    IntFmt {
        format: Format::Q8,
        decl: "@group(0) @binding(2) var<storage, read> wq: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// u32 of a row of values: `w`, padded when a multiple of {QMOD} (see `pad_rows` on the host).
fn qstride(w: u32) -> u32 { return w + select(0u, {QPAD}u, w % {QMOD}u == 0u); }
",
        load: "let ea = wq[r * (qstride(p.k / 4u) / 4u) + 2u * kb];
        let eb = wq[r * (qstride(p.k / 4u) / 4u) + 2u * kb + 1u];",
        interleave: false,
        scale: "vec2<f32>(f16scale(r * sstride(p.k / 32u) + kb), 0.0)",
        ks: 1,
        has_min: false,
        xmode: 0,
        init: "",
    },
    // 6 u32 per block: 4 of low nibbles, 2 of high 2-bit fields (see `W_Q6`).
    IntFmt {
        format: Format::Q6,
        decl: "@group(0) @binding(2) var<storage, read> wq: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
",
        load: "let g = r * (3u * p.k / 32u) + kb * 3u;
        let l0 = wq[g];
        let l1 = wq[g + 1u];
        let hh = wq[g + 2u];
        let lo = vec4<u32>(l0, l1);
        let hi = vec4<u32>(hh.x, hh.x >> 16u, hh.y, hh.y >> 16u);
        let ea = cen4((lo & vec4<u32>(0x0f0f0f0fu)) | (spread2e(hi) << vec4<u32>(4u)), 0x20202020u);
        let eb = cen4(((lo >> vec4<u32>(4u)) & vec4<u32>(0x0f0f0f0fu)) | (spread2e(hi >> vec4<u32>(2u)) << vec4<u32>(4u)), 0x20202020u);",
        interleave: true,
        scale: "vec2<f32>(mscale(r, 2u * kb + h), 0.0)",
        ks: 2,
        has_min: false,
        xmode: 1,
        init: "",
    },
    // 3 u32 per block: 2 of low 2-bit fields, 1 of high bits (see `W_Q3`).
    IntFmt {
        format: Format::Q3,
        decl: "@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
",
        load: "let g = r * (3u * p.k / 32u) + kb * 3u;
        let w0 = wq[g];
        let w1 = wq[g + 1u];
        let w2 = wq[g + 2u];
        let lo = vec4<u32>(w0, w0 >> 16u, w1, w1 >> 16u);
        let hi = vec4<u32>(w2, w2 >> 8u, w2 >> 16u, w2 >> 24u);
        let ea = cen4(spread2(lo) | (spread1(hi) << vec4<u32>(2u)), 0x04040404u);
        let eb = cen4(spread2(lo >> vec4<u32>(8u)) | (spread1(hi >> vec4<u32>(4u)) << vec4<u32>(2u)), 0x04040404u);",
        interleave: true,
        scale: "vec2<f32>(mscale(r, 2u * kb + h), 0.0)",
        ks: 2,
        has_min: false,
        xmode: 0,
        init: "",
    },
    // 2 u32 per block, scales and mins as in the file (see `W_Q2_16`).
    IntFmt {
        format: Format::Q2,
        decl: "@group(0) @binding(2) var<storage, read> wq: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
fn q2sm(row: u32, blk: u32) -> vec2<f32> {
    let hb = p.k / 256u;
    let base = row * 5u * hb;
    let dd = unpack2x16float(wsc[base + blk / 16u]);
    let b = wsc[base + hb + blk / 4u] >> (8u * (blk % 4u));
    return dd * vec2<f32>(f32(b & 15u), f32((b >> 4u) & 15u));
}
",
        load: "let w = wq[r * (p.k / 32u) + kb];
        let lo = vec4<u32>(w.x, w.x >> 16u, w.y, w.y >> 16u);
        let ea = cen4(spread2(lo), 0x02020202u);
        let eb = cen4(spread2(lo >> vec4<u32>(8u)), 0x02020202u);",
        interleave: true,
        scale: "center(q2sm(r, 2u * kb + h), 2.0)",
        ks: 2,
        has_min: true,
        xmode: 0,
        init: "",
    },
];

pub fn format(format: Format) -> Option<&'static IntFmt> {
    FORMATS.iter().find(|f| f.format == format)
}

/// Source of the kernel for exactly `t` activation rows of `planes` int8 planes (1: 7 bits
/// and a sign per block of 32; 2: 15 bits, `128 hi + lo`), each 32-lane group taking `rw`
/// weight rows. With `glu`, lane groups 0-3 take gate rows `u` and groups 4-7 the up rows
/// `n + u` (`p.n` the intermediate size), and the kernel stores `silu(gate) * up`.
///
/// Bindings: 0 `y [T][N]` f32, 1 the planes from `xquant`, 2 and 3 the weights, 4 the
/// activation units and sums. Immediates: N, K, T, first row (of `y` and the planes).
///
/// With `inline` (one row only), binding 1 is the f32 row itself and there is no binding
/// 4: each workgroup rounds the 32 blocks of a step into workgroup memory first (a lane
/// per 4 values, the block's maximum and sums by subgroup shuffles), with the operations
/// of `xquant_source`, so the results are the same bits. That saves the `xquant` dispatch,
/// which costs more than its work when a pass is bound by reading the weights.
///
/// With `moe` (inline only), the rows are pairs of a token and an expert (`experts` of
/// `MoeWeights`): workgroup `pair * gpp + g` takes lane-group block `g` of pair `pair`, whose
/// weights are the rows `ids[pair] * es ..` (binding 4) and whose activation row is
/// `pair / div`; it stores row `pair` of `y`. Immediates: N, K, T (1), first row (0), then
/// es, div, gpp and the number of pairs.
pub fn source(f: &IntFmt, t: usize, planes: usize, rw: usize, glu: bool, inline: bool) -> String {
    source_moe(f, t, planes, rw, glu, inline, false, false, false)
}

/// [`source`], with `moe` the variants over (token, expert) pairs.
///
/// With `moe` and not `inline`, the rows are tiles of `t` pairs that take the same expert
/// (`ops::moe`'s `MOE_TILES`): binding 5 holds the number of tiles, then per tile its expert
/// and `t` pairs (`u32::MAX` past the last). Workgroup `tile * gpp + g` reads the planes of
/// row `pair / div` for each pair of the tile, and stores row `pair` of `y`.
///
/// With `half` (not `glu`), 16 lanes take a weight row: for rows of at most 16 blocks
/// (K <= 512, which `inline` requires: its steps are of 32 blocks), which would leave half of
/// 32 lanes idle. A workgroup then takes `16 rw` rows.
///
/// With `gelu`, `glu` is `gelu(gate) * up` (tanh's approximation).
#[allow(clippy::too_many_arguments)]
pub fn source_moe(
    f: &IntFmt,
    t: usize,
    planes: usize,
    rw: usize,
    glu: bool,
    inline: bool,
    moe: bool,
    half: bool,
    gelu: bool,
) -> String {
    assert!(!inline || t == 1);
    assert!(!half || !glu);
    let lanes = if half { 16 } else { 32 };
    let tiles = moe && !inline;
    let xrow = if moe { "xr" } else { "p.r0" };
    let yrow = |j: usize| match (moe, tiles) {
        (_, true) => format!("pr{j}"),
        (true, false) => "pair".to_string(),
        _ => format!("(p.r0 + {j}u)"),
    };
    // (the stores of the padding pairs of a tile are skipped)
    let guard = |j: usize| -> (String, &'static str) {
        if tiles { (format!("if (pr{j} != 0xffffffffu) {{ "), " }") } else { (String::new(), "") }
    };
    let ebase = if moe { "ebase + " } else { "" };
    let ks = f.ks;
    let np = 2 * planes; // vec4<u32> per row and block
    let top = if planes == 2 { "16383.0" } else { "127.0" };
    let mut s = String::new();
    let w = &mut s;
    write!(
        w,
        "{pstruct}
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
{xdecl}
{decl}{SSTRIDE}{META_SCALE}
// Unsigned bytes minus `c` as signed bytes.
fn cen4(v: vec4<u32>, c: u32) -> vec4<u32> {{
    return ((v | vec4<u32>(0x80808080u)) - vec4<u32>(c)) ^ vec4<u32>(0x80808080u);
}}
// 2-bit fields 0..4 of `v` in the low bits of four bytes; fields 0, 2, 4, 6; bits 0..4.
fn spread2(v: vec4<u32>) -> vec4<u32> {{
    return (v & vec4<u32>(3u)) | ((v & vec4<u32>(0xcu)) << vec4<u32>(6u))
        | ((v & vec4<u32>(0x30u)) << vec4<u32>(12u)) | ((v & vec4<u32>(0xc0u)) << vec4<u32>(18u));
}}
fn spread2e(v: vec4<u32>) -> vec4<u32> {{
    return (v & vec4<u32>(3u)) | ((v & vec4<u32>(0x30u)) << vec4<u32>(4u))
        | ((v & vec4<u32>(0x300u)) << vec4<u32>(8u)) | ((v & vec4<u32>(0x3000u)) << vec4<u32>(12u));
}}
fn spread1(v: vec4<u32>) -> vec4<u32> {{
    return (v & vec4<u32>(1u)) | ((v & vec4<u32>(2u)) << vec4<u32>(7u))
        | ((v & vec4<u32>(4u)) << vec4<u32>(14u)) | ((v & vec4<u32>(8u)) << vec4<u32>(21u));
}}
// (scale, min) of `q * scale - min` for `q - c` in place of `q`.
fn center(sm: vec2<f32>, c: f32) -> vec2<f32> {{ return vec2<f32>(sm.x, sm.y - c * sm.x); }}
fn pk(v: vec4<i32>) -> u32 {{
    let u = bitcast<vec4<u32>>(v) & vec4<u32>(255u);
    return u.x | (u.y << 8u) | (u.z << 16u) | (u.w << 24u);
}}
// The weights' (scale, min) as computed, whatever their uses. Metal compiles with fast
// math, which may reassociate `(d * sc) * unit` (`d * sc` is exact) in one kernel and not
// in another, and a row's result would then depend on the size of its pass. A select on
// a value the kernel does not otherwise read (`p.t`, never 0) keeps the product whole.
// That the compiler does not see through it is observed, not promised: the kernel tests
// on Metal in CI (`integer_rows_do_not_depend_on_the_pass`) are what would catch a
// compiler that does.
fn keep(v: vec2<f32>) -> vec2<f32> {{ return select(v, vec2<f32>(0.0), p.t == 0u); }}
",
        decl = f.decl,
        pstruct = if moe {
            if tiles {
                "struct P { n: u32, k: u32, t: u32, r0: u32, es: u32, div: u32, gpp: u32, pairs: u32 }
@group(0) @binding(5) var<storage, read> tab: array<u32>;"
            } else {
                "struct P { n: u32, k: u32, t: u32, r0: u32, es: u32, div: u32, gpp: u32, pairs: u32 }
@group(0) @binding(4) var<storage, read> ids: array<u32>;"
            }
        } else {
            "struct P { n: u32, k: u32, t: u32, r0: u32 }"
        },
        xdecl = if inline {
            format!(
                "@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
var<workgroup> xq: array<vec4<u32>, {}>;  // [block of the step][plane][2]
var<workgroup> xs: array<vec4<f32>, 32>;",
                32 * np
            )
        } else {
            "@group(0) @binding(1) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> xs: array<vec4<f32>>;"
                .to_string()
        },
    )
    .unwrap();
    if glu {
        writeln!(w, "var<workgroup> red: array<f32, {}>;  // [8 lane groups][R][T]", 8 * rw * t).unwrap();
    }
    write!(
        w,
        "
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {{
    let grp = li / 32u;
    let lane = li % 32u;
"
    )
    .unwrap();
    if tiles {
        write!(
            w,
            "    let gid = wg.y * nw.x + wg.x;
    let tile = gid / p.gpp;
    if (tile >= tab[0]) {{ return; }}
    let group = gid % p.gpp;
    let tb = 1u + tile * {}u;
    let ebase = tab[tb] * p.es;
",
            t + 1
        )
        .unwrap();
        for j in 0..t {
            writeln!(w, "    let pr{j} = tab[tb + {}u];", j + 1).unwrap();
            writeln!(w, "    let xr{j} = select(0u, pr{j} / p.div, pr{j} != 0xffffffffu);").unwrap();
        }
    } else if moe {
        write!(
            w,
            "    let gid = wg.y * nw.x + wg.x;
    let pair = gid / p.gpp;
    if (pair >= p.pairs) {{ return; }}
    let group = gid % p.gpp;
    let ebase = ids[pair] * p.es;
    let xr = pair / p.div;
"
        )
        .unwrap();
    } else {
        writeln!(w, "    let group = wg.y * nw.x + wg.x;").unwrap();
    }
    if !f.init.is_empty() {
        writeln!(w, "    {}\n    workgroupBarrier();", f.init).unwrap();
    }
    // Rows past the end compute a copy of the last row and do not store it.
    if glu {
        writeln!(w, "    let row0 = (group * 4u + (grp % 4u)) * {rw}u;").unwrap();
        for a in 0..rw {
            writeln!(w, "    let rw{a} = {ebase}select(0u, p.n, grp >= 4u) + min(row0 + {a}u, p.n - 1u);").unwrap();
        }
    } else {
        if half {
            writeln!(w, "    let row0 = ((group * 8u + grp) * 2u + lane / 16u) * {rw}u;").unwrap();
        } else {
            writeln!(w, "    let row0 = (group * 8u + grp) * {rw}u;").unwrap();
        }
        for a in 0..rw {
            writeln!(w, "    let rw{a} = {ebase}min(row0 + {a}u, p.n - 1u);").unwrap();
        }
    }
    for a in 0..rw {
        for j in 0..t {
            writeln!(w, "    var r{a}_{j} = 0.0;").unwrap();
        }
    }
    writeln!(w, "    let nb = p.k / 32u;").unwrap();
    if inline {
        // Lanes 8 b .. 8 b + 8 round block b of the step, 4 values each: lane i ends up
        // with the block's u32 number i of each plane.
        write!(
            w,
            "    let qb = li / 8u;
    let qi = li % 8u;
    for (var c0 = 0u; c0 < nb; c0 += 32u) {{
        let v = x[({xrow} * nb + min(c0 + qb, nb - 1u)) * 8u + qi];
        let av = abs(v);
        var amax = max(max(av.x, av.y), max(av.z, av.w));
        amax = max(amax, subgroupShuffleXor(amax, 1u));
        amax = max(amax, subgroupShuffleXor(amax, 2u));
        amax = max(amax, subgroupShuffleXor(amax, 4u));
        let inv = select(0.0, {top} / amax, amax > 0.0);
        let q = vec4<i32>(round(v * inv));
        var sv = (v.x + v.y) + (v.z + v.w);
        sv += subgroupShuffleXor(sv, 1u);
        sv += subgroupShuffleXor(sv, 2u);
        let so = subgroupShuffleXor(sv, 4u);
"
        )
        .unwrap();
        for pl in 0..planes {
            let e = match (planes, pl) {
                (1, _) => "q",
                (_, 0) => "(q >> vec4<u32>(7u))",
                _ => "(q & vec4<i32>(127))",
            };
            if f.xmode == 1 {
                // Even elements of each 8 (two lanes), then the odd ones.
                write!(
                    w,
                    "        let pa{pl} = pk({e});
        let pb{pl} = subgroupShuffleXor(pa{pl}, 1u);
        let odd{pl} = (qi & 1u) == 1u;
        let fa{pl} = select(pa{pl}, pb{pl}, odd{pl}) >> select(0u, 8u, odd{pl});
        let fb{pl} = select(pb{pl}, pa{pl}, odd{pl}) >> select(0u, 8u, odd{pl});
        let u{pl} = (fa{pl} & 255u) | ((fa{pl} >> 8u) & 0xff00u) | ((fb{pl} & 255u) << 16u) | ((fb{pl} & 0xff0000u) << 8u);
"
                )
                .unwrap();
            } else {
                writeln!(w, "        let u{pl} = pk({e});").unwrap();
            }
            // (lane `qi` holds component `qi % 4` of vector `qi / 4`: the first lane of
            // each 4 gathers and stores the whole vector, since Metal loses concurrent
            // stores to different components of one workgroup vector. Metal does not run
            // this kernel today (`plan::gemv_int_inline`: fast math); this keeps it right
            // there should that change. No cost measured on a 780M.)
            write!(
                w,
                "        let u{pl}a = subgroupShuffleXor(u{pl}, 1u);
        let u{pl}b = subgroupShuffleXor(u{pl}, 2u);
        let u{pl}c = subgroupShuffleXor(u{pl}, 3u);
        if ((qi & 3u) == 0u) {{ xq[qb * {np}u + {}u + qi / 4u] = vec4<u32>(u{pl}, u{pl}a, u{pl}b, u{pl}c); }}
",
                2 * pl
            )
            .unwrap();
        }
        write!(
            w,
            "        if (qi == 0u) {{ xs[qb] = vec4<f32>(amax / {top}, sv, so, sv + so); }}
        workgroupBarrier();
        let kb = c0 + lane % {lanes}u;
        if (kb < nb) {{
"
        )
        .unwrap();
    } else {
        if !tiles {
            writeln!(w, "    let xb = p.r0 * {np}u * nb;").unwrap();
        }
        writeln!(w, "    for (var kb = lane % {lanes}u; kb < nb; kb += {lanes}u) {{").unwrap();
    }
    // Activations: [row][plane][2][block] of vec4<u32>, units and sums [row][block]: the
    // 32 lanes of a row read 512 contiguous bytes per load. (With the block outermost,
    // strides of 256 and 512 bytes between lanes made T = 4, 8 and 16 1.3-1.5x slower.)
    let xload = |w: &mut String, j: usize| {
        for pl in 0..planes {
            for v in 0..2 {
                if inline {
                    writeln!(w, "        let x{j}_{pl}_{v} = xq[(lane % {lanes}u) * {np}u + {}u];", 2 * pl + v)
                        .unwrap();
                } else {
                    if tiles {
                        writeln!(w, "        let x{j}_{pl}_{v} = xq[(xr{j} * {np}u + {}u) * nb + kb];", 2 * pl + v)
                            .unwrap();
                    } else {
                        writeln!(w, "        let x{j}_{pl}_{v} = xq[xb + {}u * nb + kb];", j * np + 2 * pl + v)
                            .unwrap();
                    }
                }
            }
        }
        if inline {
            writeln!(w, "        let xv{j} = xs[lane % {lanes}u];").unwrap();
        } else {
            if tiles {
                writeln!(w, "        let xv{j} = xs[xr{j} * nb + kb];").unwrap();
            } else {
                writeln!(w, "        let xv{j} = xs[(p.r0 + {j}u) * nb + kb];").unwrap();
            }
        }
    };
    // The first rows' loads go out before the weights'.
    let early = t.min(2);
    for j in 0..early {
        xload(w, j);
    }
    for a in 0..rw {
        writeln!(w, "        var ea{a}: vec4<u32>;\n        var eb{a}: vec4<u32>;").unwrap();
        for h in 0..ks {
            writeln!(w, "        var ws{a}_{h}: vec2<f32>;").unwrap();
        }
        writeln!(w, "        {{\n        let r = rw{a};\n        {}", f.load).unwrap();
        writeln!(w, "        ea{a} = ea;\n        eb{a} = eb;").unwrap();
        for h in 0..ks {
            writeln!(w, "        ws{a}_{h} = keep({});", f.scale.replace(" h)", &format!(" {h}u)"))).unwrap();
        }
        writeln!(w, "        }}").unwrap();
    }
    // The 8 u32 of the block, in the order of the activation planes.
    let e = |a: usize, i: usize| -> String {
        let c = ["x", "y", "z", "w"];
        if f.interleave {
            format!("{}{a}.{}", if i.is_multiple_of(2) { "ea" } else { "eb" }, c[i / 2])
        } else {
            format!("{}{a}.{}", if i < 4 { "ea" } else { "eb" }, c[i % 4])
        }
    };
    let steps = 8 / ks;
    for j in 0..t {
        if j >= early {
            xload(w, j);
        }
        for a in 0..rw {
            for h in 0..ks {
                let mut sums = Vec::new();
                for pl in 0..planes {
                    let terms: Vec<String> = (h * steps..(h + 1) * steps)
                        .map(|i| format!("dot4I8Packed({}, x{j}_{pl}_{}[{}])", e(a, i), i / 4, i % 4))
                        .collect();
                    writeln!(w, "        let a{a}_{j}_{h}_{pl} = {};", terms.join(" + ")).unwrap();
                    sums.push(format!("a{a}_{j}_{h}_{pl}"));
                }
                let sum = if planes == 2 {
                    format!("f32({} * 128 + {})", sums[0], sums[1])
                } else {
                    format!("f32({})", sums[0])
                };
                if f.has_min {
                    let xm = if ks == 1 {
                        "w"
                    } else if h == 0 {
                        "y"
                    } else {
                        "z"
                    };
                    writeln!(
                        w,
                        "        r{a}_{j} = fma(-ws{a}_{h}.y, xv{j}.{xm}, fma({sum}, ws{a}_{h}.x * xv{j}.x, r{a}_{j}));"
                    )
                    .unwrap();
                } else {
                    writeln!(w, "        r{a}_{j} = fma({sum}, ws{a}_{h}.x * xv{j}.x, r{a}_{j});").unwrap();
                }
            }
        }
    }
    if inline {
        writeln!(w, "        }}\n        workgroupBarrier();").unwrap();
    }
    writeln!(w, "    }}").unwrap();
    for a in 0..rw {
        for j in 0..t {
            for sh in [16, 8, 4, 2, 1].into_iter().filter(|&sh| sh < lanes) {
                writeln!(w, "    r{a}_{j} += subgroupShuffleXor(r{a}_{j}, {sh}u);").unwrap();
            }
        }
    }
    if glu {
        writeln!(w, "    if (lane == 0u) {{").unwrap();
        for a in 0..rw {
            for j in 0..t {
                writeln!(w, "        red[(grp * {rw}u + {a}u) * {t}u + {j}u] = r{a}_{j};").unwrap();
            }
        }
        writeln!(w, "    }}\n    workgroupBarrier();").unwrap();
        for a in 0..rw {
            writeln!(w, "    if (li < 4u && (group * 4u + li) * {rw}u + {a}u < p.n) {{").unwrap();
            writeln!(w, "        let o = (group * 4u + li) * {rw}u + {a}u;").unwrap();
            for j in 0..t {
                writeln!(w, "        let g{j} = red[(li * {rw}u + {a}u) * {t}u + {j}u];").unwrap();
                let (o, c) = guard(j);
                writeln!(
                    w,
                    "        {o}y[{} * p.n + o] = {} * red[((li + 4u) * {rw}u + {a}u) * {t}u + {j}u];{c}",
                    yrow(j),
                    if gelu {
                        format!("0.5 * g{j} * (1.0 + tanh(0.7978845608 * (g{j} + 0.044715 * g{j} * g{j} * g{j})))")
                    } else {
                        format!("g{j} / (1.0 + exp(-g{j}))")
                    }
                )
                .unwrap();
            }
            writeln!(w, "    }}").unwrap();
        }
    } else {
        for a in 0..rw {
            writeln!(w, "    if (lane % {lanes}u == 0u && row0 + {a}u < p.n) {{").unwrap();
            for j in 0..t {
                let (o, c) = guard(j);
                writeln!(w, "        {o}y[{} * p.n + row0 + {a}u] = r{a}_{j};{c}", yrow(j)).unwrap();
            }
            writeln!(w, "    }}").unwrap();
        }
    }
    writeln!(w, "}}").unwrap();
    s
}

/// Activation rows as int8 planes for the integer GEMV, rounded as `gemm_int`'s `xquant`
/// does (so a row has the same integers in both). One lane per row and block of 32:
/// `xq [row][plane][2][block]` of `vec4<u32>` (the block's 8 u32 in order, 4 per vector)
/// and `xs [row][block]` of `vec4<f32>` (unit, sum of the first 16 values, of the last 16,
/// of all 32). `mode` 1 stores the even elements of each 8, then the odd ones.
pub fn xquant_source(planes: usize) -> String {
    let top = if planes == 2 { "16383.0" } else { "127.0" };
    let np = 2 * planes;
    let mut s = format!(
        "struct P {{ k: u32, t: u32, mode: u32, _a: u32 }}
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> xq: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xs: array<vec4<f32>>;

fn pk(v: vec4<i32>) -> u32 {{
    let u = bitcast<vec4<u32>>(v) & vec4<u32>(255u);
    return u.x | (u.y << 8u) | (u.z << 16u) | (u.w << 24u);
}}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {{
    let idx = (wg.y * nw.x + wg.x) * 64u + li;
    let row = idx / (p.k / 32u);
    if (row >= p.t) {{ return; }}
    let b = idx % (p.k / 32u);
    let src = row * (p.k / 4u) + b * 8u;
    var v: array<vec4<f32>, 8>;
    var sv: array<f32, 8>;
    var m = vec4<f32>(0.0);
    for (var i = 0u; i < 8u; i++) {{
        v[i] = x[src + i];
        m = max(m, abs(v[i]));
        sv[i] = (v[i].x + v[i].y) + (v[i].z + v[i].w);
    }}
    let amax = max(max(m.x, m.y), max(m.z, m.w));
    let inv = select(0.0, {top} / amax, amax > 0.0);
    // (the order of these sums is also that of the GEMV's own rounding, `source`)
    let lo = (sv[0] + sv[1]) + (sv[2] + sv[3]);
    let hi = (sv[4] + sv[5]) + (sv[6] + sv[7]);
    var q: array<u32, {nq}>;
    for (var i = 0u; i < 4u; i++) {{
        let a = vec4<i32>(round(v[2u * i] * inv));
        let c = vec4<i32>(round(v[2u * i + 1u] * inv));
",
        nq = 8 * planes,
    );
    for pl in 0..planes {
        let (ea, ec) = match (planes, pl) {
            (1, _) => ("a", "c"),
            (_, 0) => ("(a >> vec4<u32>(7u))", "(c >> vec4<u32>(7u))"),
            _ => ("(a & vec4<i32>(127))", "(c & vec4<i32>(127))"),
        };
        write!(
            s,
            "        {{
            var u0 = {ea};
            var u1 = {ec};
            if (p.mode == 1u) {{
                u0 = vec4<i32>({ea}.x, {ea}.z, {ec}.x, {ec}.z);
                u1 = vec4<i32>({ea}.y, {ea}.w, {ec}.y, {ec}.w);
            }}
            q[{pl}u * 8u + 2u * i] = pk(u0);
            q[{pl}u * 8u + 2u * i + 1u] = pk(u1);
        }}
"
        )
        .unwrap();
    }
    write!(
        s,
        "    }}
    let nb = p.k / 32u;
    for (var i = 0u; i < {np}u; i++) {{
        xq[(row * {np}u + i) * nb + b] = vec4<u32>(q[4u * i], q[4u * i + 1u], q[4u * i + 2u], q[4u * i + 3u]);
    }}
    xs[row * nb + b] = vec4<f32>(amax / {top}, lo, hi, lo + hi);
}}
"
    )
    .unwrap();
    s
}
