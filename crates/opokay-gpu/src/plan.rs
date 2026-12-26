//! Which kernels run a matrix product or an attention, from the shapes, the device and
//! its tuning only. `steps` turns a matrix product's plan into its dispatches, and the ops
//! carry the plans out.

use crate::device::{AppleTuning, DeviceCaps, Tuning};
use crate::msl;
use crate::qwen::shaders::{ATTN_COOP_BYTES, ATTN_TILE_BYTES};
use crate::{Format, GEMV_MAX_T, GEMVM_MAX_T, GemmKind, Gemv};

/// The kernels of `x [t, k] · w [n, k]^T`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatmulPlan {
    /// Integer GEMVs (`gemv_int`) of up to 16 rows each, with activations in `planes`
    /// int8 planes; a single row rounds them inside the kernel with `inline` (see
    /// [`gemv_int_inline`]).
    GemvInt { planes: usize, inline: bool },
    /// The integer GEMM (`gemm_int`), for more than 16 rows.
    GemmInt { planes: usize },
    /// Multi-row f32 GEMVs (`gemvm`): the first `first` rows in one dispatch, the rest
    /// (if any) in a second; each reads the weights once.
    GemvMulti { first: usize },
    /// The f32 GEMV of `gemv_f32` for up to 16 rows, in one dispatch.
    GemvF32,
    /// `msl::gemv2` for up to 16 rows ([`gemv2_pieces`]).
    Gemv2,
    /// `msl::gemm` for more than 16 rows ([`gemm_msl_pieces`]; `gemv2`: whether gemv2
    /// may take a short rest). Reads the decode layout.
    GemmMsl { f16: bool, gemv2: bool },
    /// The single-row f32 GEMV.
    Gemv1,
    /// The f32 GEMV for up to `GEMV_MAX_T` rows, without subgroups.
    Gemv8,
    /// The matrix-core GEMM (f16 operands; f32 on Metal's 8x8 matrices), after the last
    /// `gemv2_rest` rows, past the last whole 64-row tile, go to gemv2.
    GemmCoop { gemv2_rest: usize },
    /// The f32 GEMM.
    GemmF32,
}

impl MatmulPlan {
    /// Rows the output of a `t`-row pass has room for: the tiled GEMMs store whole 64-row
    /// tiles (the integer one's 128-row tiles and its rest stay within them).
    pub(crate) fn output_rows(self, t: usize) -> usize {
        match self {
            MatmulPlan::GemmInt { .. } | MatmulPlan::GemmCoop { .. } | MatmulPlan::GemmMsl { .. } => {
                t.div_ceil(64) * 64
            }
            _ => t,
        }
    }
}

/// The integer GEMV dispatches of a `t`-row pass, `(first row, rows)`: up to 16 rows each
/// (each reads the weights once), as even as they come.
pub(crate) fn gemv_int_parts(t: usize) -> Vec<(usize, usize)> {
    let parts = t.div_ceil(GEMVM_MAX_T);
    let mut r0 = 0;
    (0..parts)
        .map(|i| {
            let rows = (t - r0).div_ceil(parts - i);
            r0 += rows;
            (r0 - rows, rows)
        })
        .collect()
}

/// The integer GEMM tiles of a `t`-row pass, `(lanes tn, first row, tiles)`: 128-row
/// tiles (`tn` 8), then one of 64 or 32 rows for the rest (a tile costs its full size
/// whatever it holds); a rest of more than 64 rows takes another 128-row one.
pub(crate) fn gemm_int_tiles(t: usize) -> Vec<(usize, usize, usize)> {
    let rest = t % 128;
    let wide = t / 128 + usize::from(rest > 64);
    let tail = match rest {
        0 | 65.. => None,
        33.. => Some(4),
        _ => Some(2),
    };
    let mut tiles = Vec::new();
    if wide > 0 {
        tiles.push((8, 0, wide));
    }
    if let Some(tn) = tail {
        tiles.push((tn, wide * 128, 1));
    }
    tiles
}

/// Whether the gate/up product `gate` and the down product `down` of a dense MLP both take the
/// integer GEMM with one plane, and the first can end with the GLU and the rounding for the
/// second (`gemm_int::source_glu`): its output is `[gate; up]`, `ff` a whole number of blocks.
pub(crate) fn glu_gemm(gate: &MatmulCase, down: &MatmulCase, caps: &DeviceCaps, tuning: &Tuning) -> bool {
    tuning.glu_fuse
        && matches!(gate.plan(caps, tuning), MatmulPlan::GemmInt { planes: 1 })
        && matches!(down.plan(caps, tuning), MatmulPlan::GemmInt { planes: 1 })
        && gate.n == 2 * down.k
        && down.k.is_multiple_of(32)
        && gate.fmt.gemm_int().is_some()
        && down.fmt.gemm_int().is_some()
}

/// Whether `rmsnorm` and `add_norm` run their MSL kernels.
pub(crate) fn msl_small(caps: &DeviceCaps, tuning: &Tuning) -> bool {
    tuning.apple.msl_small && caps.msl
}

/// What a matrix product's plan depends on besides the device.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MatmulCase {
    pub t: usize,
    pub n: usize,
    pub k: usize,
    pub fmt: Format,
    /// The prefill GEMM chosen for the device.
    pub gemm: GemmKind,
    /// The decode kernels of the model's handle.
    pub gemv: Gemv,
}

impl MatmulCase {
    pub(crate) fn plan(&self, caps: &DeviceCaps, tuning: &Tuning) -> MatmulPlan {
        let &MatmulCase { t, n, k, fmt, gemm, gemv } = self;
        if t <= tuning.gemv_max_rows(gemm)
            && caps.subgroups
            && let Some(planes) = gemv.planes(t)
            && fmt.gemv_int().is_some()
        {
            return MatmulPlan::GemvInt { planes, inline: gemv_int_inline(caps, t) };
        }
        if t > GEMVM_MAX_T
            && let Some(planes) = gemm.planes()
            && fmt.gemm_int().is_some()
        {
            return MatmulPlan::GemmInt { planes };
        }
        if t <= GEMVM_MAX_T && tuning.gemv_f32 && caps.subgroups && k.is_multiple_of(16) {
            return if gemv2_takes(caps, tuning, fmt, k) { MatmulPlan::Gemv2 } else { MatmulPlan::GemvF32 };
        }
        // The multi-row GEMVs reduce with subgroup shuffles over blocks of 512 values.
        let multi = caps.subgroups && k.is_multiple_of(512);
        if multi && t > 1 && t <= 2 * GEMVM_MAX_T && (t <= GEMVM_MAX_T || t <= tuning.multi_split_max_rows) {
            let first = if t <= GEMVM_MAX_T { t } else { t.div_ceil(2) };
            return MatmulPlan::GemvMulti { first };
        }
        if t == 1 {
            MatmulPlan::Gemv1
        } else if t <= GEMV_MAX_T {
            MatmulPlan::Gemv8
        } else if gemm != GemmKind::F32 && n.is_multiple_of(64) && caps.coop {
            let gemv2 = gemv2_takes(caps, tuning, fmt, k);
            if gemm_msl_takes(caps, tuning, fmt) {
                // (with f16 tiles every row of the pass takes a tile: gemv2 does not round to
                // half, and a row would depend on where the pass's other rows put it)
                let f16 = gemm == GemmKind::CoopF16;
                return MatmulPlan::GemmMsl { f16, gemv2: gemv2 && !f16 };
            }
            // A tile costs its 64 rows whatever it holds: a short rest goes to gemv2.
            let rest = t % 64;
            let gemv2_rest = if gemv2 && rest <= tuning.apple.gemv2_tail_rows { rest } else { 0 };
            MatmulPlan::GemmCoop { gemv2_rest }
        } else {
            MatmulPlan::GemmF32
        }
    }

    /// The kernels of `swiglu(x · w^T)` for a fused gate/up matrix `w`.
    pub(crate) fn plan_glu(&self, caps: &DeviceCaps, tuning: &Tuning) -> GluPlan {
        match self.plan(caps, tuning) {
            MatmulPlan::GemvInt { planes, inline } => GluPlan::GemvInt { planes, inline },
            MatmulPlan::GemvF32 => GluPlan::GemvF32,
            MatmulPlan::Gemv2 => GluPlan::Gemv2,
            MatmulPlan::GemmMsl { f16, gemv2 } if tuning.apple.gemm_glu => GluPlan::GemmMsl { f16, gemv2 },
            _ if self.t == 1 => GluPlan::Glu1,
            _ => GluPlan::MatmulThenSwiglu,
        }
    }
}

/// Whether an integer GEMV of `t` rows rounds its activations inside the kernel rather
/// than in an `xquant` dispatch of their own (which costs more than its work when a pass
/// is bound by reading the weights): single rows, except where the compiler uses fast
/// math. The rounding inside the kernel then need not give the bits of `xquant`'s, and a
/// row's result would depend on whether it ran alone.
pub(crate) fn gemv_int_inline(caps: &DeviceCaps, t: usize) -> bool {
    t == 1 && !caps.fast_math
}

/// Whether the device runs `msl::gemv2` on matrices of `fmt` (with K a multiple of 256).
pub(crate) fn gemv2_for(caps: &DeviceCaps, tuning: &Tuning, fmt: Format) -> bool {
    tuning.apple.gemv2 && caps.msl && msl::gemv2_reads(fmt)
}

/// Whether passes of up to 16 rows over a matrix of `fmt` with `k` columns run
/// `msl::gemv2` (every row count alike, so that a row's bits do not depend on the pass).
pub(crate) fn gemv2_takes(caps: &DeviceCaps, tuning: &Tuning, fmt: Format, k: usize) -> bool {
    gemv2_for(caps, tuning, fmt) && k.is_multiple_of(256)
}

/// Whether the matrix GEMM over a matrix of `fmt` runs `msl::gemm`.
pub(crate) fn gemm_msl_takes(caps: &DeviceCaps, tuning: &Tuning, fmt: Format) -> bool {
    tuning.apple.gemm_msl && caps.msl && msl::gemm_reads(fmt)
}

/// One dispatch of a matrix product split over the pass's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Piece {
    /// Rows `r0 .. r0 + kernel.t` on gemv2.
    Gemv2 { r0: usize, kernel: msl::Gemv2 },
    /// Rows `r0 .. r0 + rows` on `msl::gemm`.
    Gemm { r0: usize, rows: usize, kernel: msl::Gemm },
}

/// The gemv2 dispatches of rows `r0 .. r0 + rows`: up to `gemv2_max_rows` each.
pub(crate) fn gemv2_pieces(
    r0: usize,
    rows: usize,
    glu: Option<msl::GluAct>,
    apple: &AppleTuning,
    fmt: Format,
) -> Vec<Piece> {
    let max = apple.gemv2_max_rows.max(1);
    (r0..r0 + rows)
        .step_by(max)
        .map(|start| Piece::Gemv2 {
            r0: start,
            kernel: msl::Gemv2::for_rows(max.min(r0 + rows - start), glu, apple, fmt),
        })
        .collect()
}

/// The `msl::gemm` dispatches of a `t`-row pass: 64-row tiles, then the rest past the last
/// whole one by what costs least (M2, 2B Q4_K_M, ms: a 64-row tile 136, a 32-row one
/// about 78, gemv2 16 rows 56): up to 16 rows by gemv2 (where `gemv2`), up to 32 by a
/// 32-row tile, more by another 64-row one. `glu`: of a GLU.
pub(crate) fn gemm_msl_pieces(
    t: usize,
    f16: bool,
    gemv2: bool,
    apple: &AppleTuning,
    fmt: Format,
    glu: Option<msl::GluAct>,
) -> Vec<Piece> {
    let whole = t / 64 * 64;
    let rest = t - whole;
    let tile = |r0, rows, rb| Piece::Gemm { r0, rows, kernel: msl::Gemm { f16, rb, glu } };
    let mut pieces: Vec<Piece> = Vec::new();
    let wide = if rest > 32 { t } else { whole };
    if wide > 0 {
        pieces.push(tile(0, wide, 2));
    }
    match rest {
        1..=16 if gemv2 => pieces.extend(gemv2_pieces(whole, rest, glu, apple, fmt)),
        1..=32 => pieces.push(tile(whole, rest, 1)),
        _ => {}
    }
    pieces
}

/// The kernels of `swiglu(x · w^T)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GluPlan {
    /// Integer GEMVs that store `silu(gate) * up` themselves.
    GemvInt { planes: usize, inline: bool },
    /// `gemv_f32` storing `silu(gate) * up` itself.
    GemvF32,
    /// `msl::gemv2` storing `silu(gate) * up` itself.
    Gemv2,
    /// `msl::gemm` storing `act(gate) * up` itself (a rest on gemv2 as `MatmulPlan::GemmMsl`'s,
    /// SiLU only).
    GemmMsl { f16: bool, gemv2: bool },
    /// The single-row f32 GLU kernel.
    Glu1,
    /// The matrix product's plan, then the `swiglu` kernel.
    MatmulThenSwiglu,
}

/// Rows per attention tile (`attn_tile`'s `BM`).
pub(crate) const ATTN_TILE_ROWS: usize = 32;

#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // (the model layers are native only)
/// Passes of more rows than this take a prefill attention kernel; fewer (decode,
/// verification) the one that splits the keys over workgroups.
pub(crate) const TILE_MIN_ROWS: usize = 16;

#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // (the model layers are native only)
/// Which model's attention: Qwen3.5's and the plain ones of Qwen2 and Llama (a layer's gate may
/// share the query projection; heads of 256, or 64 and 128 on cooperative matrices) or Gemma 4's (no gate, heads of 256 or 512).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttentionFamily {
    Qwen35 { gated: bool },
    Gemma,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // (the model layers are native only)
/// What a layer's attention kernel depends on besides the device.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttentionCase {
    pub family: AttentionFamily,
    pub rows: usize,
    pub hd: usize,
    /// Query heads per KV head.
    pub g: usize,
    pub kv_f16: bool,
    /// The caller allows the matrix units (`QwenGpu::coop_attention`).
    pub matrices: bool,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // (the model layers are native only)
/// The kernel a layer's attention runs in a pass (the keys are always split by the
/// `Split` one's own rules).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum AttentionPlan {
    /// Tiles of 32 rows on cooperative matrices (16x16).
    Coop,
    /// The same on Apple's 8x8 simdgroup matrices.
    Msl(msl::Attn),
    /// Tiles of rows sharing the keys' loads, in f32 (Qwen3.5 only).
    Tile,
    /// A workgroup per row, the keys split over more when the rows alone give few.
    Split,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // (the model layers are native only)
impl AttentionCase {
    pub(crate) fn plan(&self, caps: &DeviceCaps, tuning: &Tuning) -> AttentionPlan {
        let &AttentionCase { family, rows, hd, g, kv_f16, matrices } = self;
        if rows <= TILE_MIN_ROWS {
            return AttentionPlan::Split;
        }
        let (gated, coop_hd) = match family {
            AttentionFamily::Qwen35 { gated } => (gated, matches!(hd, 64 | 128 | 256)),
            AttentionFamily::Gemma => (true, hd == 256 || hd == 512),
        };
        let matrices = matrices && kv_f16 && tuning.matrix_attention;
        let coop = caps.coop && caps.coop_size == 16 && caps.max_workgroup_storage >= ATTN_COOP_BYTES;
        if coop_hd && matrices && caps.subgroups && coop {
            return AttentionPlan::Coop;
        }
        if gated && matrices && caps.msl && tuning.apple.attn_msl && msl::attn_takes(hd, g) {
            let a = tuning.apple;
            return AttentionPlan::Msl(msl::Attn::new(hd, g, a.attn_msl_heads, a.attn_msl_rows));
        }
        if family != AttentionFamily::Gemma
            && gated
            && hd == 256
            && caps.subgroups
            && caps.max_workgroup_storage >= ATTN_TILE_BYTES
        {
            return AttentionPlan::Tile;
        }
        AttentionPlan::Split
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // (the model layers are native only)
/// Gemma 4's `msl::decode` kernel for head size `hd`, `g` query heads per KV head, where the
/// device takes it.
pub(crate) fn decode_attention(
    caps: &DeviceCaps,
    a: &AppleTuning,
    hd: usize,
    g: usize,
    f16: bool,
) -> Option<msl::AttnDec> {
    (caps.msl && a.attn_dec && msl::AttnDec::takes(hd, g, 1)).then(|| {
        let gt = (1..=a.attn_dec_heads.min(g)).rev().find(|d| g.is_multiple_of(*d)).unwrap_or(1);
        msl::AttnDec { hd, gt, sgs: a.attn_dec_sgs, f16 }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Vendor;

    #[test]
    fn msl_pieces_cover_the_pass() {
        let apple = AppleTuning { gemv2_max_rows: 16, ..AppleTuning::default() };
        let q8 = Format::Q8;
        let gemv = |r0, t| Piece::Gemv2 { r0, kernel: msl::Gemv2::for_rows(t, None, &apple, q8) };
        let gemm = |r0, rows, rb| Piece::Gemm { r0, rows, kernel: msl::Gemm { f16: false, rb, glu: None } };
        assert_eq!(gemv2_pieces(0, 16, None, &apple, q8), vec![gemv(0, 16)]);
        assert_eq!(gemv2_pieces(64, 22, None, &apple, q8), vec![gemv(64, 16), gemv(80, 6)]);
        // A rest of up to 16 rows by gemv2, up to 32 by a 32-row tile, more by a 64-row one.
        assert_eq!(gemm_msl_pieces(140, false, true, &apple, q8, None), vec![gemm(0, 128, 2), gemv(128, 12)]);
        assert_eq!(gemm_msl_pieces(150, false, true, &apple, q8, None), vec![gemm(0, 128, 2), gemm(128, 22, 1)]);
        assert_eq!(gemm_msl_pieces(70, false, false, &apple, q8, None), vec![gemm(0, 64, 2), gemm(64, 6, 1)]);
        assert_eq!(gemm_msl_pieces(20, false, true, &apple, q8, None), vec![gemm(0, 20, 1)]);
        assert_eq!(gemm_msl_pieces(40, false, true, &apple, q8, None), vec![gemm(0, 40, 2)]);
        assert_eq!(gemm_msl_pieces(256, false, true, &apple, q8, None), vec![gemm(0, 256, 2)]);
        // The scalar kernel for up to `gemv2_scalar_max` rows, then 4 tiles to 8 rows, 2 to 16.
        let tiles = |t, f| msl::Gemv2::for_rows(t, None, &apple, f).tiles;
        assert_eq!((tiles(2, q8), tiles(3, q8), tiles(9, q8)), (None, Some(4), Some(2)));
        // (Q4_0's scalar kernel takes 3 rows)
        assert_eq!((tiles(3, Format::Q4), tiles(4, Format::Q4), tiles(16, Format::Q4)), (None, Some(4), Some(2)));
    }

    fn caps(subgroups: bool, coop: bool) -> DeviceCaps {
        DeviceCaps {
            name: "test".into(),
            api: crate::device::Api::Vulkan,
            vendor: Vendor::Amd,
            kind: crate::device::DeviceKind::Integrated,
            f16: true,
            subgroups,
            coop,
            fast_math: false,
            msl: false,
            coop_size: if coop { 16 } else { 0 },
            timestamps: false,
            max_workgroup_storage: 65536,
        }
    }

    fn tuning() -> Tuning {
        Tuning::for_device(&caps(true, true))
    }

    fn mm(t: usize, fmt: Format, gemm: GemmKind, gemv: Gemv) -> MatmulCase {
        MatmulCase { t, n: 2048, k: 2048, fmt, gemm, gemv }
    }

    #[test]
    fn matmul_plans_follow_the_pass_size() {
        let (c, tu) = (caps(true, true), tuning());
        let int = |t, fmt| mm(t, fmt, GemmKind::Int16, Gemv::INT16).plan(&c, &tu);
        // Integer GEMVs up to 48 rows, then the integer GEMM.
        assert_eq!(int(1, Format::Q8), MatmulPlan::GemvInt { planes: 2, inline: true });
        assert_eq!(int(48, Format::Q4K), MatmulPlan::GemvInt { planes: 2, inline: false });
        assert_eq!(int(49, Format::Q4K), MatmulPlan::GemmInt { planes: 2 });
        // With fast math (Metal) single rows are rounded by `xquant`, as longer passes are.
        let fast = DeviceCaps { fast_math: true, ..c.clone() };
        let one = mm(1, Format::Q8, GemmKind::Int16, Gemv::INT16).plan(&fast, &tu);
        assert_eq!(one, MatmulPlan::GemvInt { planes: 2, inline: false });
        // bf16 has no integer kernels: multi-row GEMVs, two for 17..=20 rows, then the GEMM.
        assert_eq!(int(1, Format::Bf16), MatmulPlan::Gemv1);
        assert_eq!(int(16, Format::Bf16), MatmulPlan::GemvMulti { first: 16 });
        assert_eq!(int(19, Format::Bf16), MatmulPlan::GemvMulti { first: 10 });
        assert_eq!(int(21, Format::Bf16), MatmulPlan::GemmCoop { gemv2_rest: 0 });
        // The f32 reference: GEMVs up to 16 rows, the f32 GEMM beyond.
        let f32 = |t| mm(t, Format::Q8, GemmKind::F32, Gemv::F32).plan(&c, &tu);
        assert_eq!(f32(8), MatmulPlan::GemvMulti { first: 8 });
        assert_eq!(f32(64), MatmulPlan::GemmF32);
        // Without subgroups (software renderers): the plain kernels.
        let plain = caps(false, false);
        let p = |t| mm(t, Format::Q8, GemmKind::Int16, Gemv::INT16).plan(&plain, &tu);
        assert_eq!(
            (p(1), p(8), p(9), p(100)),
            (MatmulPlan::Gemv1, MatmulPlan::Gemv8, MatmulPlan::GemmF32, MatmulPlan::GemmInt { planes: 2 })
        );
        // The tiled GEMMs' outputs have room for whole tiles.
        assert_eq!((p(100).output_rows(100), p(8).output_rows(8)), (128, 8));
    }

    #[test]
    fn integer_passes_are_cut_into_parts_and_tiles() {
        assert_eq!(gemv_int_parts(16), [(0, 16)]);
        assert_eq!(gemv_int_parts(33), [(0, 11), (11, 11), (22, 11)]);
        assert_eq!(gemm_int_tiles(128), [(8, 0, 1)]);
        assert_eq!(gemm_int_tiles(150), [(8, 0, 1), (2, 128, 1)]);
        assert_eq!(gemm_int_tiles(170), [(8, 0, 1), (4, 128, 1)]);
        assert_eq!(gemm_int_tiles(100), [(8, 0, 1)]);
        assert_eq!(gemm_int_tiles(20), [(2, 0, 1)]);
    }

    #[test]
    fn a_draft_handle_decodes_single_rows_in_f32() {
        let (c, tu) = (caps(true, true), tuning());
        let case = |t| mm(t, Format::Q2, GemmKind::Int16, Gemv::INT16.for_draft());
        assert_eq!(case(1).plan(&c, &tu), MatmulPlan::Gemv1);
        assert_eq!(case(1).plan_glu(&c, &tu), GluPlan::Glu1);
        assert_eq!(case(4).plan_glu(&c, &tu), GluPlan::GemvInt { planes: 2, inline: false });
        let bf16 = MatmulCase { fmt: Format::Bf16, ..case(4) };
        assert_eq!(bf16.plan_glu(&c, &tu), GluPlan::MatmulThenSwiglu);
    }

    #[test]
    fn attention_takes_the_kernel_of_its_device_and_model() {
        let (c, tu) = (caps(true, true), tuning());
        let qwen = |rows, hd| AttentionCase {
            family: AttentionFamily::Qwen35 { gated: true },
            rows,
            hd,
            g: 6,
            kv_f16: true,
            matrices: true,
        };
        let gemma = |rows, hd| AttentionCase { family: AttentionFamily::Gemma, g: 4, ..qwen(rows, hd) };
        // decode and verification passes split the keys; prompts take the matrix kernel
        assert_eq!(qwen(1, 256).plan(&c, &tu), AttentionPlan::Split);
        assert_eq!(qwen(16, 256).plan(&c, &tu), AttentionPlan::Split);
        assert_eq!(qwen(512, 256).plan(&c, &tu), AttentionPlan::Coop);
        // Gemma's global heads of 512 take it too; Qwen's kernels are for 256
        assert_eq!(gemma(512, 512).plan(&c, &tu), AttentionPlan::Coop);
        assert_eq!(qwen(512, 512).plan(&c, &tu), AttentionPlan::Split);
        // without matrices (f32 KV, the caller or `OPOKAY_ATTN_COOP=0`): Qwen's f32 tiles, Gemma splits
        let f32kv = |c: AttentionCase| AttentionCase { kv_f16: false, ..c };
        assert_eq!(f32kv(qwen(512, 256)).plan(&c, &tu), AttentionPlan::Tile);
        assert_eq!(f32kv(gemma(512, 256)).plan(&c, &tu), AttentionPlan::Split);
        let off = Tuning { matrix_attention: false, ..tu.clone() };
        assert_eq!(qwen(512, 256).plan(&c, &off), AttentionPlan::Tile);
        assert_eq!(AttentionCase { matrices: false, ..qwen(512, 256) }.plan(&c, &tu), AttentionPlan::Tile);
        // no cooperative matrices, or no subgroups
        assert_eq!(qwen(512, 256).plan(&caps(true, false), &tu), AttentionPlan::Tile);
        assert_eq!(qwen(512, 256).plan(&caps(false, false), &tu), AttentionPlan::Split);
        // an ungated layer (Qwen2's, Llama's), with its smaller heads, takes the 16x16 matrices only
        let plain = AttentionCase { family: AttentionFamily::Qwen35 { gated: false }, ..qwen(512, 256) };
        for hd in [64, 128, 256] {
            assert_eq!(AttentionCase { hd, ..plain }.plan(&c, &tu), AttentionPlan::Coop);
            assert_eq!(AttentionCase { hd, rows: 16, ..plain }.plan(&c, &tu), AttentionPlan::Split);
            assert_eq!(f32kv(AttentionCase { hd, ..plain }).plan(&c, &tu), AttentionPlan::Split);
        }
        // Apple: the simdgroup matrices where the device has no 16x16 ones
        let mut m = caps(true, false);
        m.msl = true;
        let mut apple = tu.clone();
        apple.apple.attn_msl = true;
        assert!(matches!(qwen(512, 256).plan(&m, &apple), AttentionPlan::Msl(_)));
        assert!(matches!(gemma(512, 512).plan(&m, &apple), AttentionPlan::Msl(_)));
        assert_eq!(qwen(512, 128).plan(&m, &apple), AttentionPlan::Split);
    }
}
