//! Prefill GEMM with packed integer dot products: generated WGSL.
//!
//! The weights enter as their integer values (int8 per weight, unpacked from the stored
//! bits), the activations as int8 planes made by `xquant` per row and block of 32. One
//! `dot4I8Packed` (a single instruction on GPUs with integer dot products) does four
//! multiply-adds, against one for a float FMA, and the prefill GEMM is bound by
//! arithmetic. Per scale block the integer sums are exact; they are converted once:
//! `y += f32(sum) * w scale * x scale - w min * x sum`.
//!
//! The loops are written out here: drivers do not unroll them (the looped form of the
//! same kernel ran 1.7x slower on RADV).

use std::fmt::Write;

use crate::Format;

use crate::shaders::{W_Q2, W_Q3, W_Q4, W_Q4K, W_Q5K, W_Q6, W_Q8};

/// A weight format the integer GEMM reads.
pub struct IntFmt {
    pub format: Format,
    /// WGSL declaring `wq` and `wsc` (bindings 2 and 3) and the format's helpers.
    loader: &'static str,
    /// WGSL giving `e0` and `e1`, int8 x 4 each: weights `8 c .. 8 c + 8` of block `kb` in
    /// row `wrow` (see `xmode` for their order).
    stage: &'static str,
    /// WGSL expression of (scale, min) as `vec2<f32>` for sub-block `h` of block `kb`.
    scale: &'static str,
    /// Scale sub-blocks per block of 32.
    pub ks: usize,
    /// Whether weights are `q * scale - min` with a nonzero `min`.
    has_min: bool,
    /// Order of the 8 activations of a u32 pair: 0 as stored, 1 even elements then odd.
    pub xmode: u32,
    /// WGSL every lane runs first (then a barrier): a table into workgroup memory.
    init: &'static str,
    /// The part of `stage` that depends on `wrow` alone (`""`: none worth lifting), and the
    /// same of `scale` on `wr`: where every lane stages (`all`), the kernel computes them once
    /// before the loop and the staging reads them (`stage_hoisted`, `scale_hoisted`).
    rowmul: &'static str,
    srowmul: &'static str,
}

/// 2-bit fields `0..4` of `v` spread to the low bits of four bytes.
const SPREAD2: &str = "fn spread2(v: u32) -> u32 {
    return (v & 3u) | ((v & 0xcu) << 6u) | ((v & 0x30u) << 12u) | ((v & 0xc0u) << 18u);
}
";

pub const FORMATS: [IntFmt; 11] = [
    // 6-bit values as signed bytes: `((q | 0x80) - 32) ^ 0x80` per byte is `q - 32`. The
    // unsigned formats (`q * scale - min`) are centered the same way, with `min` reduced
    // to match: the rounding error of the activations then multiplies values around zero
    // (about half the error with Q4_K's 0..15).
    IntFmt {
        format: Format::Q4K,
        loader: W_Q4K,
        stage: "let v = wq[(wrow * (p.k / 256u) + kb / 8u) * 36u + 4u + (kb % 8u) * 4u + c];
        let e0 = (((v & 0x0f0f0f0fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
        let e1 = ((((v >> 4u) & 0x0f0f0f0fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;",
        scale: "center(q4k_sm(wr, kb), 8.0)",
        ks: 1,
        has_min: true,
        xmode: 1,
        init: "",
        rowmul: "",
        srowmul: "",
    },
    // (the fifth bits of weights 8 c .. 8 c + 8: bits 8 c .. of the block's u32 `kb % 8`)
    IntFmt {
        format: Format::Q5K,
        loader: W_Q5K,
        stage: "let m = (wrow * (p.k / 256u) + kb / 8u) * 44u;
        let v = wq[m + 4u + (kb % 8u) * 4u + c];
        let h = wq[m + 36u + kb % 8u] >> (8u * c);
        let he = (h & 1u) | ((h & 4u) << 6u) | ((h & 16u) << 12u) | ((h & 64u) << 18u);
        let ho = ((h >> 1u) & 1u) | (((h >> 1u) & 4u) << 6u) | (((h >> 1u) & 16u) << 12u) | (((h >> 1u) & 64u) << 18u);
        let e0 = (((v & 0x0f0f0f0fu) | (he << 4u) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        let e1 = ((((v >> 4u) & 0x0f0f0f0fu) | (ho << 4u) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;",
        scale: "center(q5k_sm(wr, kb), 16.0)",
        ks: 1,
        has_min: true,
        xmode: 1,
        init: "",
        rowmul: "",
        srowmul: "",
    },
    IntFmt {
        format: Format::Iq3s,
        loader: crate::shaders::W_IQ3S_TABLE,
        stage: "let blk = wrow * (p.k / 256u) + kb / 8u;
        let ib = kb % 8u;
        let base = blk * 27u;
        let qw = wq[base + 2u * ib + c / 2u] >> (16u * (c & 1u));
        let qh = (wq[base + 16u + ib / 4u] >> (8u * (ib % 4u))) & 255u;
        let s = (wq[base + 18u + ib] >> (8u * c)) & 255u;
        let i = iq3sidx(qw, qh, c);
        let e0 = sgn4(g3s(i.x), s);
        let e1 = sgn4(g3s(i.y), s >> 4u);",
        scale: "vec2<f32>(iq3sscale(wr, kb), 0.0)",
        ks: 1,
        has_min: false,
        xmode: 0,
        init: crate::shaders::IQ3S_TABLE_INIT,
        rowmul: "",
        srowmul: "",
    },
    IntFmt {
        format: Format::Iq2s,
        loader: crate::shaders::W_IQ2S_TABLE,
        stage: "let blk = wrow * (p.k / 256u) + kb / 8u;
        let ib = kb % 8u;
        let base = blk * 20u;
        let qh = (wq[base + 16u + ib / 4u] >> (8u * (ib % 4u))) & 255u;
        let e = g2s(((wq[base + ib] >> (8u * c)) & 255u) | (((qh >> (2u * c)) & 3u) << 8u));
        let s = (wq[base + 8u + ib] >> (8u * c)) & 255u;
        let e0 = sgn4(e.x, s);
        let e1 = sgn4(e.y, s >> 4u);",
        scale: "vec2<f32>(iq2sscale(wr, kb, h), 0.0)",
        ks: 2,
        has_min: false,
        xmode: 0,
        init: crate::shaders::IQ2S_TABLE_INIT,
        rowmul: "",
        srowmul: "",
    },
    IntFmt {
        format: Format::Iq3x,
        loader: crate::shaders::W_IQ3X_TABLE,
        stage: "let blk = wrow * (p.k / 256u) + kb / 8u;
        let iw = wq[blk * 24u + (kb % 8u) * 2u + c / 2u] >> (16u * (c & 1u));
        let s = iq3signs((wq[blk * 24u + 16u + kb % 8u] >> (7u * c)) & 127u);
        let e0 = sgn4(g3(iw & 255u), s);
        let e1 = sgn4(g3((iw >> 8u) & 255u), s >> 4u);",
        scale: "vec2<f32>(iq3scale(wr, kb), 0.0)",
        ks: 1,
        has_min: false,
        xmode: 0,
        init: crate::shaders::IQ3_TABLE_INIT,
        rowmul: "",
        srowmul: "",
    },
    IntFmt {
        format: Format::Iq4,
        loader: crate::shaders::W_IQ4_TABLE,
        stage: "let v = wq[wrow * qstride(p.k / 8u) + kb * 4u + c];
        let l = lut8(v);
        let e0 = l.x;
        let e1 = l.y;",
        scale: "vec2<f32>(iq4s(wr, kb), 0.0)",
        ks: 1,
        has_min: false,
        xmode: 1,
        init: crate::shaders::IQ4_TABLE_INIT,
        rowmul: "",
        srowmul: "",
    },
    IntFmt {
        format: Format::Q4,
        loader: W_Q4,
        stage: "let v = wq[wrow * qstride(p.k / 8u) + kb * 4u + c];
        let e0 = (((v & 0x0f0f0f0fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
        let e1 = ((((v >> 4u) & 0x0f0f0f0fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;",
        scale: "f16scale(wr * sstride(p.k / 32u) + kb) * vec2<f32>(1.0, 0.0)",
        ks: 1,
        has_min: false,
        xmode: 1,
        init: "",
        rowmul: "wrow * qstride(p.k / 8u)",
        srowmul: "wr * sstride(p.k / 32u)",
    },
    IntFmt {
        format: Format::Q8,
        loader: W_Q8,
        stage: "let o = wrow * qstride(p.k / 4u) + kb * 8u + 2u * c;
        let e0 = wq[o];
        let e1 = wq[o + 1u];",
        scale: "f16scale(wr * sstride(p.k / 32u) + kb) * vec2<f32>(1.0, 0.0)",
        ks: 1,
        has_min: false,
        xmode: 0,
        init: "",
        rowmul: "wrow * qstride(p.k / 4u)",
        srowmul: "wr * sstride(p.k / 32u)",
    },
    IntFmt {
        format: Format::Q6,
        loader: W_Q6,
        stage:
            "let g = wrow * (3u * p.k / 16u) + kb * 6u;
        let lo = wq[g + c];
        let hi = wq[g + 4u + c / 2u] >> (16u * (c & 1u));
        let e0 = (((lo & 0x0f0f0f0fu) | (spread2e(hi) << 4u) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        let e1 = ((((lo >> 4u) & 0x0f0f0f0fu) | (spread2e(hi >> 2u) << 4u) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;",
        scale: "vec2<f32>(q6scale(wr, 2u * kb + h), 0.0)",
        ks: 2,
        has_min: false,
        xmode: 1,
        init: "",
        rowmul: "",
        srowmul: "",
    },
    IntFmt {
        format: Format::Q3,
        loader: W_Q3,
        stage: "let g = wrow * (3u * p.k / 32u) + kb * 3u;
        let lo = wq[g + c / 2u] >> (16u * (c & 1u));
        let hi = wq[g + 2u] >> (8u * c);
        let e0 = ((spread2(lo) | (spread1(hi) << 2u) | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
        let e1 = ((spread2(lo >> 8u) | (spread1(hi >> 4u) << 2u) | 0x80808080u) - 0x04040404u) ^ 0x80808080u;",
        scale: "vec2<f32>(q3scale(wr, 2u * kb + h), 0.0)",
        ks: 2,
        has_min: false,
        xmode: 0,
        init: "",
        rowmul: "",
        srowmul: "",
    },
    IntFmt {
        format: Format::Q2,
        loader: W_Q2,
        stage: "let lo = wq[wrow * (p.k / 16u) + kb * 2u + c / 2u] >> (16u * (c & 1u));
        let e0 = ((spread2(lo) | 0x80808080u) - 0x02020202u) ^ 0x80808080u;
        let e1 = ((spread2(lo >> 8u) | 0x80808080u) - 0x02020202u) ^ 0x80808080u;",
        scale: "center(unpack2x16float(wsc[wr * sstride(p.k / 16u) + 2u * kb + h]), 2.0)",
        ks: 2,
        has_min: true,
        xmode: 0,
        init: "",
        rowmul: "",
        srowmul: "",
    },
];

impl IntFmt {
    /// Whether the kernel first fills a table in workgroup memory (with 256 lanes).
    #[cfg(test)]
    pub fn has_table(&self) -> bool {
        !self.init.is_empty()
    }
}

pub fn format(format: Format) -> Option<&'static IntFmt> {
    FORMATS.iter().find(|f| f.format == format)
}

/// Source of the kernel for `f` with lanes covering 4 outputs x `tn` tokens (a workgroup:
/// 64 outputs x `16 tn` tokens) and `planes` int8 planes per activation (1: 7 bits and a
/// sign per block of 32; 2: 15 bits, `128 hi + lo`).
///
/// The weights of a block go through workgroup memory (unpacked once, read by the 16
/// lanes of a row group); the activations are read directly, a `vec4` per 4 tokens.
/// Measured on a 780M (2B Q4_K, 20480 x 2560, 256 tokens; the f16 matrix-core GEMM takes
/// 11.4 ms): 4 x 8 lanes 4.9 ms, 4 x 4 6.4 ms, 8 x 8 slower than 4 x 8; of the 4.9 ms the
/// dot products are 2.2, staging the weights 0.4 and the barriers 0.1.
///
/// Bindings: 0 `y [T][N]` f32, 1 the planes from `xquant`, 2 and 3 the weights, 4 the
/// activation scales and sums. Immediates: N, K, T, first token row (a multiple of 4).
pub fn source(f: &IntFmt, tn: usize, planes: usize, tail: bool) -> String {
    source_moe(f, tn, 16, planes, false, 0, tail)
}

/// The gate/up GEMM of a dense MLP with the GLU (`glu` 1: SiLU, 2: GELU) and the rounding of
/// its output to int8 planes for the down GEMM, as [`source_moe`]'s with `moe` off: `n` is the
/// columns of the output (`ff`), the weight matrix `[gate; up]` of `2 ff` rows, 32 columns a
/// workgroup. Bindings: 0 the planes of the output, 1-4 as [`source`], 5 their units and sums;
/// immediates N, K, T, first token row, and the `xmode` of the down matrix's format.
pub fn source_glu(f: &IntFmt, tn: usize, glu: usize, tail: bool) -> String {
    assert!(glu == 1 || glu == 2);
    source_moe(f, tn, 16, 1, false, glu, tail)
}

/// Blocks of 32 staged per step (9B at 4096 rows: 320 tok/s with 1, 338 with 2, 346 with 4,
/// 340 with 8; Gemma 4 at 512: 426, 456, 467 with 1, 2, 4, HISTORY 8.42).
pub const KC: usize = 4;

/// [`source`], with `moe` the variant over tiles of pairs of one expert (`ops::moe`), of
/// `groups * tn` rows (`groups` of 16 lanes, `tn` rows each). Tile `wg.y` begins at entry
/// `r0 / 32 + wg.y * tile / 32` of `MOE_TILES_GEMM`'s table (binding 5; workgroups past its
/// `tab[cnt]` tiles return), whose expert `e` gives the weight rows `e * es ..`; lanes whose
/// rows are past the expert's last pair skip the products. The rows are those of the
/// entries laid end to end (`xquant` with `moe`). Immediates: N (rows per expert), K, T (the
/// entries' rows), first row, es, cnt, and with `glu` the activation layout's `xmode`.
///
/// `glu` (1: SiLU, 2: GELU with tanh's approximation, 0: none) makes it the experts' gate/up
/// GEMM with the GLU and the rounding of its output for the next GEMM: a workgroup computes
/// 32 gate rows (`n0 ..`, lanes 0-7 of a group) and the 32 up rows of the same columns
/// (`N + n0 ..`, lanes 8-15), then `act(gate) * up` for 32 columns, one block of 32 of the
/// output, which it rounds to int8 as `xquant` does (the same values and the same order of
/// the sums) and writes in its layout: binding 0 the planes, 6 the units and sums. N is then
/// the columns of the output (`ff`), es `2 ff`.
pub fn source_moe(f: &IntFmt, tn: usize, groups: usize, planes: usize, moe: bool, glu: usize, tail: bool) -> String {
    assert!(tn == 2 || tn == 4 || tn == 8);
    assert!(glu == 0 || planes == 1, "the GLU in the gate/up GEMM, to one plane");
    assert!(!moe || (groups * tn).is_multiple_of(32), "tiles of whole entries of the table");
    assert!(groups == 4 || groups == 8 || groups == 16);
    assert!(groups == 16 || f.init.is_empty(), "tables filled by 256 lanes");
    let lanes = 16 * groups;
    let nt = groups * tn; // tokens per workgroup
    // (the 64 lanes staging the weights)
    let s0 = if groups == 16 { 128 } else { lanes - 64 };
    let gv = tn.div_ceil(4); // vec4 of activations per lane and u32 of K
    // With 2 tokens per lane a lane uses half of a vec4 of 4 tokens.
    let (xgroup, half) = if tn == 2 {
        ("st / 2u", true)
    } else if tn == 4 {
        ("st", false)
    } else {
        ("st * 2u", false)
    };
    let pick = |e: String| if half { format!("select({e}.xy, {e}.zw, (st & 1u) == 1u)") } else { e };
    let ks = f.ks;
    // (where every lane stages, the weights' row offsets are computed before the loop)
    let hoist = lanes == 64 * KC && !f.rowmul.is_empty();
    assert!(!hoist || ks == 1);
    let mut s = String::new();
    let w = &mut s;
    write!(
        w,
        "{pstruct}
var<immediate> p: P;
{out}
@group(0) @binding(1) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> xs: array<vec4<f32>>;
{loader}
{SPREAD2}
// 2-bit fields 0, 2, 4, 6 of `v` in the low bits of four bytes.
fn spread2e(v: u32) -> u32 {{
    return (v & 3u) | ((v & 0x30u) << 4u) | ((v & 0x300u) << 8u) | ((v & 0x3000u) << 12u);
}}
fn spread1(v: u32) -> u32 {{
    return (v & 1u) | ((v & 2u) << 7u) | ((v & 4u) << 14u) | ((v & 8u) << 21u);
}}
fn f16scale(b: u32) -> f32 {{
    let s2 = unpack2x16float(wsc[b / 2u]);
    return select(s2.x, s2.y, (b & 1u) == 1u);
}}
// (scale, min) of `q * scale - min` for `q - c` in place of `q`.
fn center(sm: vec2<f32>, c: f32) -> vec2<f32> {{ return vec2<f32>(sm.x, sm.y - c * sm.x); }}
// (e0, e1): weights `8 c .. 8 c + 8` of block `kb` in row `wrow`.
fn stage(wrow: u32, c: u32, kb: u32) -> vec2<u32> {{
    {stage}
    return vec2<u32>(e0, e1);
}}
{stage_m}
// (two dimensions: with one index to clamp, the products' reads are that index and constant offsets)
var<workgroup> wl: array<array<vec4<u32>, 16>, {wllen}>;  // [block * 8 + u32 of the block][16 groups of 4 outputs]
var<workgroup> wsl: array<array<vec2<f32>, 4>, {wslen}>;  // [(block * ks + sub-block) * 16 + group][4 outputs]
// The weight row of output `o` of the workgroup's 64.
fn orow(n0: u32, o: u32) -> u32 {{ {orow} }}
{glu_decl}
@compute @workgroup_size({lanes})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    {moe_head}
    {init}
    let n0 = wg.x * {ncols}u;
    {t0}
    let sn = li % 16u;  // the lane's 4 outputs
    let st = li / 16u;  // the lane's tokens
    // Staging (lanes 128-191): 8 weights of the block in 4 rows each, stored transposed,
    // a whole vector per u32 of K. (Metal loses concurrent stores to different components
    // of one workgroup vector.)
    let sc = (li - {s0}u) % 4u;
    let sg = (li - {s0}u) / 4u;
    // Activations: [block][group of 4 tokens][plane][8 u32 of K], a vec4 holding the
    // u32 of the group's 4 tokens; token rows padded to 128 (`xquant`).
    let tp4 = ((p.t + 127u) / 128u) * 32u;
    let xg = t0 / 4u + {xgroup};
",
        loader = f.loader.replace("fn load4", "fn load4_unused"),
        out = if glu > 0 {
            // (the experts' GEMM binds its table at 5; the dense one has none)
            format!(
                "@group(0) @binding(0) var<storage, read_write> yq: array<vec4<u32>>;
@group(0) @binding({}) var<storage, read_write> ys: array<vec4<f32>>;",
                if moe { 6 } else { 5 }
            )
        } else {
            "@group(0) @binding(0) var<storage, read_write> y: array<f32>;".to_string()
        },
        orow = if glu > 0 {
            "return select(p.n + n0 + o - 32u, n0 + o, o < 32u);"
        } else {
            "return min(n0 + o, p.n - 1u);"
        },
        ncols = if glu > 0 { 32 } else { 64 },
        glu_decl = if glu > 0 {
            format!(
                "// [token][32 columns]: the up rows' values, then the GLU's; per token its unit and sums.
var<workgroup> ex: array<f32, {}>;
var<workgroup> tq: array<vec4<f32>, {nt}>;
fn pk(v: vec4<i32>) -> u32 {{
    let u = bitcast<vec4<u32>>(v) & vec4<u32>(255u);
    return u.x | (u.y << 8u) | (u.z << 16u) | (u.w << 24u);
}}",
                nt * 32
            )
        } else {
            String::new()
        },
        pstruct = if moe {
            "struct P { n: u32, k: u32, t: u32, r0: u32, es: u32, cnt: u32, xmode: u32, _c: u32 }
@group(0) @binding(5) var<storage, read> tab: array<u32>;"
        } else if glu > 0 {
            "struct P { n: u32, k: u32, t: u32, r0: u32, xmode: u32 }"
        } else {
            "struct P { n: u32, k: u32, t: u32, r0: u32 }"
        },
        moe_head = if moe {
            // (big tiles from entry 0 up, small ones from entry `r0 / 32` down)
            format!(
                "if (wg.y >= tab[p.cnt]) {{ return; }}
    let ti = select(p.r0 / 32u - wg.y, wg.y * {}u, p.cnt == 0u);
    let ebase = tab[2u + ti * 33u] * p.es;",
                nt / 32
            )
        } else {
            "let ebase = 0u;".to_string()
        },
        t0 = if moe { "let t0 = ti * 32u;" } else { "let t0 = p.r0 + wg.y * {nt}u;" }.replace("{nt}", &nt.to_string()),
        stage = f.stage,
        stage_m = if hoist {
            format!(
                "// (`stage` with `{}` given as `wrm`)
fn stage_m(wrm: u32, c: u32, kb: u32) -> vec2<u32> {{
    {}
    return vec2<u32>(e0, e1);
}}",
                f.rowmul,
                f.stage.replace(f.rowmul, "wrm")
            )
        } else {
            String::new()
        },
        wslen = 16 * ks * KC,
        wllen = 8 * KC,
        init = if f.init.is_empty() { String::new() } else { format!("{}\n    workgroupBarrier();", f.init) },
    )
    .unwrap();
    for i in 0..4 {
        for j in 0..tn {
            writeln!(w, "    var r{i}_{j} = 0.0;").unwrap();
        }
    }
    // Per step: the weights and scales of `KC` blocks into workgroup memory, each row's
    // `16 KC` bytes read at once (with one block per step, a row's cache line served 8 steps
    // and was evicted between them while many workgroups streamed other rows: HISTORY 8.42).
    assert!(lanes >= 64 * ks);
    let wn = 64 * ks;
    let mut load = String::new();
    // With 256 lanes every lane stages: lane `li` the 4 rows of group `sg` and u32 pair `sc`
    // of block `li / 64` of the step, then `ks` of the scales, past the end zeros. (One wave
    // staging them all while the others waited at the barrier was slower: HISTORY 8.57.)
    let all = lanes == 64 * KC;
    let stage_call = |i: usize| {
        if hoist {
            format!("stage_m(wrm{i}, hsc, kq + hu)")
        } else {
            format!("stage(ebase + orow(n0, sg * 4u + {i}u), sc, kq + u)")
        }
    };
    if all {
        write!(
            load,
            "        {{
            {uscg}
            var e0 = vec4<u32>(0u);
            var e1 = vec4<u32>(0u);
            if (kq + u < p.k / 32u) {{
                let s0 = {st0};
                let s1 = {st1};
                let s2 = {st2};
                let s3 = {st3};
                e0 = vec4<u32>(s0.x, s1.x, s2.x, s3.x);
                e1 = vec4<u32>(s0.y, s1.y, s2.y, s3.y);
            }}
            wl[u * 8u + 2u * sc][sg] = e0;
            wl[u * 8u + 2u * sc + 1u][sg] = e1;
        }}
",
            uscg = if hoist {
                "let u = hu;\n            let sc = hsc;\n            let sg = hsg;"
            } else {
                "let u = li / 64u;\n            let sc = li % 4u;\n            let sg = (li / 4u) % 16u;"
            },
            st0 = stage_call(0),
            st1 = stage_call(1),
            st2 = stage_call(2),
            st3 = stage_call(3),
        )
        .unwrap();
        for rep in 0..ks {
            write!(
                load,
                "        {{
            let q = li + {off}u;
            let kb = kq + q / {wn}u;
            var sm = vec2<f32>(0.0);
            if (kb < p.k / 32u) {{
                {wr}
                sm = {scale};
            }}
            wsl[q / 4u][q % 4u] = sm;
        }}
",
                off = rep * lanes,
                wr = if hoist {
                    String::new()
                } else {
                    format!("let wr = ebase + orow(n0, q % 64u);\n                let h = (q % {wn}u) / 64u;")
                },
                scale = if hoist { f.scale.replace(f.srowmul, "wsm") } else { f.scale.to_string() },
            )
            .unwrap();
        }
    }
    for u in (0..KC).filter(|_| !all) {
        write!(
            load,
            "        if (kq + {u}u < p.k / 32u) {{
            if (stager) {{
                let s0 = stage(ebase + orow(n0, sg * 4u), sc, kq + {u}u);
                let s1 = stage(ebase + orow(n0, sg * 4u + 1u), sc, kq + {u}u);
                let s2 = stage(ebase + orow(n0, sg * 4u + 2u), sc, kq + {u}u);
                let s3 = stage(ebase + orow(n0, sg * 4u + 3u), sc, kq + {u}u);
                wl[{o0}u + 2u * sc][sg] = vec4<u32>(s0.x, s1.x, s2.x, s3.x);
                wl[{o0}u + 2u * sc + 1u][sg] = vec4<u32>(s0.y, s1.y, s2.y, s3.y);
            }}
            if (li < {wn}u) {{
                let wr = ebase + orow(n0, li % 64u);
                let h = li / 64u;
                let kb = kq + {u}u;
                wsl[{o1}u + li / 4u][li % 4u] = {scale};
            }}
        }}
",
            o0 = u * 8,
            o1 = u * wn / 4,
            scale = f.scale,
        )
        .unwrap();
    }
    write!(
        w,
        "    let stager = li >= {s0}u && li < {s1}u;
    {live}
",
        live = if moe {
            format!("let live = tab[3u + (ti + (st * {tn}u) / 32u) * 33u + (st * {tn}u) % 32u] != 0xffffffffu;")
        } else {
            "let live = true;".to_string()
        },
        s1 = s0 + 64,
    )
    .unwrap();
    // The products of block `kb`, its weights at `wl[128 u ..]`.
    // The dense kernel of the K-quants keeps fewer registers alive: a group of 4 tokens' u32 is
    // read just before its 16 products, a group's scales just before their use, and one
    // register walks the lane's activations. The order of independent operations changes, no
    // result. Measured (HISTORY 8.60, 512 rows): Q4_K 34816 x 5120 30.9 -> 30.4 ms (VGPR 128 ->
    // 96), Q5_K and Q6_K 0 to 3% faster; Q4_0 and Q8_0 5 to 15% slower, so not for them.
    let lean = !moe && matches!(f.format, Format::Q4K | Format::Q5K | Format::Q6);
    // (the place of group `v`'s activations: lean, one register for the lane's groups)
    let xb = |v: usize| if lean && v > 0 { format!("(xb0 + {v}u)") } else { format!("xb{v}") };
    let body = |u: usize| {
        let mut b = String::new();
        let w = &mut b;
        // (lanes whose tokens are all past their expert's last pair skip the products)
        // (where every lane stages, blocks past the end have zero weights and scales, and the
        // reads of the activations past theirs stay in bounds: no branch splits the step)
        let checked = moe || !all;
        if checked {
            writeln!(w, "        if (live && kb < p.k / 32u) {{").unwrap();
        } else {
            writeln!(w, "        {{").unwrap();
        }
        // Per block and group of 4 tokens: their units, sums of the first 16 values, of the
        // last 16, of all 32.
        // (`h`: the sub-block whose sums are wanted; None: all of them)
        // (Without the branch, the units and sums of a block past K are read from where `xquant`
        // wrote none: whatever an earlier pass left there, NaN or infinity among it, times the
        // zero scales would be NaN. So they are zeros, with `tail`: K is not a whole number of
        // steps of `KC` blocks, and no block is past it otherwise.)
        let rd = |idx: String| {
            if checked || !tail {
                format!("xs[{idx}]")
            } else {
                format!("select(vec4<f32>(0.0), xs[{idx}], kb < p.k / 32u)")
            }
        };
        let xs_of = |v: usize, h: Option<usize>| {
            let mut t = format!("        let xu{v} = {};\n", pick(rd(format!("{} * 4u", xb(v)))));
            if f.has_min && ks == 1 {
                t += &format!("        let xm0_{v} = {};\n", pick(rd(format!("{} * 4u + 3u", xb(v)))));
            } else if f.has_min {
                for hh in (0..2).filter(|&hh| h.is_none_or(|h| h == hh)) {
                    t += &format!("        let xm{hh}_{v} = {};\n", pick(rd(format!("{} * 4u + {}u", xb(v), hh + 1))));
                }
            }
            t
        };
        for v in 0..gv {
            if !lean {
                writeln!(w, "        let xb{v} = kb * tp4 + xg + {v}u;").unwrap();
            } else if v == 0 {
                writeln!(w, "        let xb0 = xp;\n        xp += tp4;").unwrap();
            }
            if !lean {
                w.push_str(&xs_of(v, None));
            }
        }
        let steps = 8 / ks; // u32 of K per scale sub-block
        for h in 0..ks {
            for pl in 0..planes {
                for i in 0..4 {
                    for j in 0..tn {
                        writeln!(w, "        var a{h}{pl}_{i}_{j} = 0;").unwrap();
                    }
                }
            }
            for k in h * steps..(h + 1) * steps {
                writeln!(w, "        let w{k} = wl[{}u][sn];", u * 8 + k).unwrap();
                for pl in 0..planes {
                    if lean {
                        // (a group of 4 tokens at a time: its u32 read, then its 16 products)
                        for v in 0..gv {
                            let e = pick(format!("xq[({} * {planes}u + {pl}u) * 8u + {k}u]", xb(v)));
                            writeln!(w, "        {{\n        let xv = {e};").unwrap();
                            for i in 0..4 {
                                for j in (0..tn).filter(|j| j / 4 == v) {
                                    writeln!(w, "        a{h}{pl}_{i}_{j} += dot4I8Packed(w{k}[{i}], xv[{}]);", j % 4)
                                        .unwrap();
                                }
                            }
                            writeln!(w, "        }}").unwrap();
                        }
                        continue;
                    }
                    for v in 0..gv {
                        let e = pick(format!("xq[(xb{v} * {planes}u + {pl}u) * 8u + {k}u]"));
                        writeln!(w, "        let x{k}_{pl}_{v} = {e};").unwrap();
                    }
                    for i in 0..4 {
                        for j in 0..tn {
                            writeln!(
                                w,
                                "        a{h}{pl}_{i}_{j} += dot4I8Packed(w{k}[{i}], x{k}_{pl}_{}[{}]);",
                                j / 4,
                                j % 4
                            )
                            .unwrap();
                        }
                    }
                }
            }
            let update = |w: &mut String, i: usize, j: usize| {
                let sum = if planes == 2 {
                    format!("f32(a{h}0_{i}_{j} * 128 + a{h}1_{i}_{j})")
                } else {
                    format!("f32(a{h}0_{i}_{j})")
                };
                let (v, c) = (j / 4, j % 4);
                if f.has_min {
                    writeln!(
                        w,
                        "        r{i}_{j} += {sum} * (ws{h}_{i}.x * xu{v}[{c}]) - ws{h}_{i}.y * xm{h}_{v}[{c}];"
                    )
                    .unwrap();
                } else {
                    writeln!(w, "        r{i}_{j} += {sum} * (ws{h}_{i}.x * xu{v}[{c}]);").unwrap();
                }
            };
            if lean {
                for v in 0..gv {
                    writeln!(w, "        {{\n{}", xs_of(v, Some(h))).unwrap();
                    for i in 0..4 {
                        writeln!(w, "        {{ let ws{h}_{i} = wsl[{}u + sn][{i}u];", (u * wn + h * 64) / 4).unwrap();
                        for j in (0..tn).filter(|j| j / 4 == v) {
                            update(w, i, j);
                        }
                        writeln!(w, "        }}").unwrap();
                    }
                    writeln!(w, "        }}").unwrap();
                }
            } else {
                for i in 0..4 {
                    writeln!(w, "        let ws{h}_{i} = wsl[{}u + sn][{i}u];", (u * wn + h * 64) / 4).unwrap();
                    for j in 0..tn {
                        update(w, i, j);
                    }
                }
            }
        }
        writeln!(w, "        }}").unwrap();
        b
    };
    if lean {
        writeln!(w, "    var xp = xg;").unwrap();
    }
    if hoist {
        // (the staging lane's block, u32 pair and group of 4 rows, and their offsets in the weights
        // and scales)
        writeln!(w, "    let hu = li / 64u;\n    let hsc = li % 4u;\n    let hsg = (li / 4u) % 16u;").unwrap();
        for i in 0..4 {
            let row = format!("(ebase + orow(n0, hsg * 4u + {i}u))");
            writeln!(w, "    let wrm{i} = {};", f.rowmul.replace("wrow", &row)).unwrap();
        }
        let wr = "(ebase + orow(n0, li % 64u))";
        writeln!(w, "    let wsm = {};", f.srowmul.replace("wr", wr)).unwrap();
    }
    writeln!(w, "    for (var kq = 0u; kq < p.k / 32u; kq += {KC}u) {{\n{load}        workgroupBarrier();").unwrap();
    for u in 0..KC {
        writeln!(w, "        {{\n        let kb = kq + {u}u;\n{}        }}", body(u)).unwrap();
    }
    writeln!(w, "        workgroupBarrier();\n    }}").unwrap();

    if glu > 0 {
        glu_epilogue(w, tn, nt, lanes, glu);
    } else {
        for j in 0..tn {
            // (lean: the lane's tokens from `li` again, not a register kept through the loop)
            let st = if lean { "(li / 16u)" } else { "st" };
            writeln!(w, "    if (t0 + {st} * {tn}u + {j}u < p.t) {{").unwrap();
            writeln!(w, "        let o = (t0 + {st} * {tn}u + {j}u) * p.n + n0 + sn * 4u;").unwrap();
            for i in 0..4 {
                writeln!(w, "        if (n0 + sn * 4u + {i}u < p.n) {{ y[o + {i}u] = r{i}_{j}; }}").unwrap();
            }
            writeln!(w, "    }}").unwrap();
        }
    }
    writeln!(w, "}}").unwrap();
    s
}

/// The end of [`source_moe`] with `glu`: the up rows' values to the gate rows' lanes through
/// `ex`, the GLU, then per token the unit and sums of its 32 values (`tq`), then per group of
/// 4 tokens and u32 of the block the int8 values, as `xquant_moe` with one plane.
fn glu_epilogue(w: &mut String, tn: usize, nt: usize, lanes: usize, glu: usize) {
    let act = if glu == 1 {
        "g / (1.0 + exp(-g))"
    } else {
        "0.5 * g * (1.0 + tanh(clamp(0.7978845608 * (g + 0.044715 * g * g * g), -10.0, 10.0)))"
    };
    writeln!(w, "    if (sn >= 8u) {{").unwrap();
    for j in 0..tn {
        for i in 0..4 {
            writeln!(w, "        ex[(st * {tn}u + {j}u) * 32u + (sn - 8u) * 4u + {i}u] = r{i}_{j};").unwrap();
        }
    }
    writeln!(w, "    }}\n    workgroupBarrier();\n    if (sn < 8u) {{").unwrap();
    for j in 0..tn {
        for i in 0..4 {
            writeln!(
                w,
                "        {{ let g = r{i}_{j}; let e = (st * {tn}u + {j}u) * 32u + sn * 4u + {i}u; ex[e] = {act} * ex[e]; }}"
            )
            .unwrap();
        }
    }
    write!(
        w,
        "    }}
    workgroupBarrier();
    // (per token: as `xquant`, the values in vec4 `v[i]`, `i` < 8)
    for (var tl = li; tl < {nt}u; tl += {lanes}u) {{
        var m = vec4<f32>(0.0);
        var s0 = vec4<f32>(0.0);
        var s1 = vec4<f32>(0.0);
        for (var i = 0u; i < 4u; i++) {{
            let a = vec4<f32>(ex[tl * 32u + 4u * i], ex[tl * 32u + 4u * i + 1u], ex[tl * 32u + 4u * i + 2u], ex[tl * 32u + 4u * i + 3u]);
            let c = vec4<f32>(ex[tl * 32u + 16u + 4u * i], ex[tl * 32u + 17u + 4u * i], ex[tl * 32u + 18u + 4u * i], ex[tl * 32u + 19u + 4u * i]);
            m = max(m, max(abs(a), abs(c)));
            s0 += a;
            s1 += c;
        }}
        let amax = max(max(m.x, m.y), max(m.z, m.w));
        tq[tl] = vec4<f32>(amax / 127.0, s0.x + s0.y + s0.z + s0.w, s1.x + s1.y + s1.z + s1.w, select(0.0, 127.0 / amax, amax > 0.0));
    }}
    workgroupBarrier();
    // (per group of 4 tokens and u32 `k` of the block: values `4 k ..` as stored, or with
    // `xmode` 1 the even ones of `8 (k / 2) ..` for even `k`, the odd ones for odd `k`)
    let tp4w = ((p.t + 127u) / 128u) * 32u;
    for (var q = li; q < {groups4}u; q += {lanes}u) {{
        let g4 = q / 8u;
        let k = q % 8u;
        var o4 = vec4<u32>(0u);
        for (var r = 0u; r < 4u; r++) {{
            let tl = g4 * 4u + r;
            let b = tl * 32u + 8u * (k / 2u);
            let v = select(
                vec4<f32>(ex[b + 4u * (k % 2u)], ex[b + 4u * (k % 2u) + 1u], ex[b + 4u * (k % 2u) + 2u], ex[b + 4u * (k % 2u) + 3u]),
                vec4<f32>(ex[b + k % 2u], ex[b + k % 2u + 2u], ex[b + k % 2u + 4u], ex[b + k % 2u + 6u]),
                p.xmode == 1u);
            o4[r] = pk(vec4<i32>(round(v * tq[tl].w)));
        }}
        let o = wg.x * tp4w + t0 / 4u + g4;
        yq[o * 8u + k] = o4;
        if (k == 0u) {{
            let u0 = tq[g4 * 4u];
            let u1 = tq[g4 * 4u + 1u];
            let u2 = tq[g4 * 4u + 2u];
            let u3 = tq[g4 * 4u + 3u];
            ys[o * 4u] = vec4<f32>(u0.x, u1.x, u2.x, u3.x);
            let lo = vec4<f32>(u0.y, u1.y, u2.y, u3.y);
            let hi = vec4<f32>(u0.z, u1.z, u2.z, u3.z);
            ys[o * 4u + 1u] = lo;
            ys[o * 4u + 2u] = hi;
            ys[o * 4u + 3u] = lo + hi;
        }}
    }}
",
        groups4 = nt / 4 * 8,
    )
    .unwrap();
}

/// Activation rows as int8 planes for the integer GEMM. Per row and block of 32 values:
/// with one plane, `round(x / (max|x| / 127))`; with two, `round(x / (max|x| / 16383))`
/// split as `128 hi + lo` (`lo` in 0..128), `hi` first. Packed 4 per u32; `mode` 1 stores
/// the even elements of each 8, then the odd ones (as the nibble formats unpack).
///
/// Laid out for the GEMM's loads: `xq [block][group of 4 tokens][plane][8]` of `vec4<u32>`
/// (one u32 per token of the group) and `xs [block][group][4]` of `vec4<f32>` (units, sums
/// of the first 16 values, of the last 16, of all 32), token rows padded to 128. A lane
/// handles one block of one group.
pub fn xquant_source(planes: usize) -> String {
    xquant_moe(planes, 0)
}

/// [`xquant_source`]; with `tile` > 0 the rows are those of `MOE_TILES`'s tiles of `tile`
/// pairs laid end to end (binding 3): row `i` is row `pair / div` of `x` for the pair in
/// slot `i % tile` of tile `i / tile`, zeros for padding and past the last tile.
pub fn xquant_moe(planes: usize, tile: usize) -> String {
    let top = if planes == 2 { "16383.0" } else { "127.0" };
    let nq = 8 * planes;
    let gather = if tile > 0 {
        assert_eq!(tile, 32, "entries of 32 rows (`MOE_TILES_GEMM`)");
        "@group(0) @binding(3) var<storage, read> tab: array<u32>;
fn src_row(i: u32) -> u32 {
    let j = i / 32u;
    let live = j < tab[0] * p.big || j + tab[1] >= p.ne;
    if (!live) { return 0xffffffffu; }
    let pr = tab[3u + j * 33u + i % 32u];
    return select(pr / p.div, 0xffffffffu, pr == 0xffffffffu);
}"
        .to_string()
    } else {
        "fn src_row(i: u32) -> u32 { return i; }".to_string()
    };
    let mut s = format!(
        "struct P {{ k: u32, t: u32, mode: u32, div: u32, ne: u32, big: u32, _a: u32, _b: u32 }}
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> xq: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> xs: array<vec4<f32>>;
{gather}

fn pk(v: vec4<i32>) -> u32 {{
    let u = bitcast<vec4<u32>>(v) & vec4<u32>(255u);
    return u.x | (u.y << 8u) | (u.z << 16u) | (u.w << 24u);
}}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {{
    let idx = (wg.y * nw.x + wg.x) * 64u + li;
    let tp4 = ((p.t + 127u) / 128u) * 32u;
    let b = idx / tp4;
    if (b >= p.k / 32u) {{ return; }}
    let tg = idx % tp4;
    var q: array<vec4<u32>, {nq}>;
    var unit = vec4<f32>(0.0);
    var lo = vec4<f32>(0.0);
    var hi = vec4<f32>(0.0);
    for (var r = 0u; r < 4u; r++) {{
        let row = tg * 4u + r;
        let sr = select(0xffffffffu, src_row(row), row < p.t);
        if (sr == 0xffffffffu) {{
            for (var i = 0u; i < {nq}u; i++) {{ q[i][r] = 0u; }}
            continue;
        }}
        let src = sr * (p.k / 4u) + b * 8u;
        var v: array<vec4<f32>, 8>;
        var m = vec4<f32>(0.0);
        var s0 = vec4<f32>(0.0);
        var s1 = vec4<f32>(0.0);
        for (var i = 0u; i < 4u; i++) {{
            v[i] = x[src + i];
            v[i + 4u] = x[src + i + 4u];
            m = max(m, max(abs(v[i]), abs(v[i + 4u])));
            s0 += v[i];
            s1 += v[i + 4u];
        }}
        let amax = max(max(m.x, m.y), max(m.z, m.w));
        let inv = select(0.0, {top} / amax, amax > 0.0);
        unit[r] = amax / {top};
        lo[r] = s0.x + s0.y + s0.z + s0.w;
        hi[r] = s1.x + s1.y + s1.z + s1.w;
        for (var i = 0u; i < 4u; i++) {{
            let a = vec4<i32>(round(v[2u * i] * inv));
            let c = vec4<i32>(round(v[2u * i + 1u] * inv));
"
    );
    for pl in 0..planes {
        let (ea, ec) = match (planes, pl) {
            (1, _) => ("a", "c"),
            (_, 0) => ("(a >> vec4<u32>(7u))", "(c >> vec4<u32>(7u))"),
            _ => ("(a & vec4<i32>(127))", "(c & vec4<i32>(127))"),
        };
        write!(
            s,
            "            {{
                var u0 = {ea};
                var u1 = {ec};
                if (p.mode == 1u) {{
                    u0 = vec4<i32>({ea}.x, {ea}.z, {ec}.x, {ec}.z);
                    u1 = vec4<i32>({ea}.y, {ea}.w, {ec}.y, {ec}.w);
                }}
                q[{pl}u * 8u + 2u * i][r] = pk(u0);
                q[{pl}u * 8u + 2u * i + 1u][r] = pk(u1);
            }}
"
        )
        .unwrap();
    }
    write!(
        s,
        "        }}
    }}
    let o = b * tp4 + tg;
    for (var i = 0u; i < {nq}u; i++) {{ xq[o * {nq}u + i] = q[i]; }}
    xs[o * 4u] = unit;
    xs[o * 4u + 1u] = lo;
    xs[o * 4u + 2u] = hi;
    xs[o * 4u + 3u] = lo + hi;
}}
"
    )
    .unwrap();
    s
}
