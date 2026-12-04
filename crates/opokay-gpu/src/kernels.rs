//! The kernels: what identifies one ([`KernelId`]) and, in one place per family, its
//! name, storage bindings and source; the base set compiled when the device opens; the
//! set a model's matrices take, compiled ahead of use; and [`KernelCache`], which compiles
//! them and holds them.

use std::collections::{HashMap, HashSet};

use crate::dev::{Dev, Kernel};
use crate::device::{CompileSettings, DeviceCaps, Tuning};
use crate::plan::{self, MatmulCase};
use crate::{
    Format, GEMV_MAX_T, GEMVM_MAX_T, GemmKind, Gemv, QROW_MOD, QROW_PAD, SCALE_PAD, gemm_int, gemv_f32, gemv_int, msl,
    shaders, steps,
};

/// Which `add_norm` kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AddNormKind {
    Plain,
    /// The subgroup kernel, which holds a row in registers (`ops::ADD_NORM_SG_MAX_COLS`).
    Subgroup,
    Msl,
}

/// A kernel: its family and what its source is generated for. The ops dispatch by it,
/// `Gpu::precompile` compiles by it, and its name, bindings and source are given here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KernelId {
    /// The single-row f32 GEMV.
    Gemv1(Format),
    /// The f32 GEMV of up to `GEMV_MAX_T` rows (without subgroups).
    Gemv8(Format),
    /// The multi-row f32 GEMV of exactly `t` rows.
    Gemvm {
        t: usize,
        fmt: Format,
    },
    /// The single-row f32 GEMV with SwiGLU.
    Glu1(Format),
    /// The matrix-core GEMM (16x16 f16 matrices on Vulkan, Metal's 8x8 ones in f32).
    GemmCoop(Format),
    /// The f32 GEMM.
    GemmF32(Format),
    /// `gemv_f32` for `t` rows with `rw` weight rows per lane group.
    GemvF32 {
        fmt: Format,
        t: usize,
        rw: usize,
        glu: bool,
    },
    /// An `msl::gemv2` kernel.
    Gemv2 {
        fmt: Format,
        k: msl::Gemv2,
    },
    /// `msl::gemv2`'s scalar kernel for one row over the weight rows a list names (a two-stage
    /// head's candidates).
    Gemv2Gather(Format),
    /// An `msl::gemm` kernel.
    GemmMsl {
        fmt: Format,
        k: msl::Gemm,
    },
    /// The rounding of activation rows to `planes` int8 planes for the integer GEMM.
    Xquant {
        planes: usize,
    },
    /// The same for the integer GEMVs.
    XquantRows {
        planes: usize,
    },
    /// The integer GEMM tile of `tn` lanes.
    GemmInt {
        fmt: Format,
        planes: usize,
        tn: usize,
        /// K is not a whole number of steps of the kernel's blocks (`gemm_int::KC`): the last
        /// step reaches past it.
        tail: bool,
    },
    /// The gate/up GEMM of a dense MLP with the GLU (1: SiLU, 2: GELU) and the rounding of its
    /// output to the int8 planes the down GEMM reads (`gemm_int::source_glu`).
    GemmGlu {
        fmt: Format,
        tn: usize,
        glu: usize,
        /// As `GemmInt`'s.
        tail: bool,
    },
    /// The integer GEMV of `t` rows with `rw` weight rows per lane group (`inline`: the
    /// single-row one that rounds its row).
    GemvInt {
        fmt: Format,
        planes: usize,
        t: usize,
        rw: usize,
        glu: bool,
        inline: bool,
    },
    /// `gemv_int::source_moe`: the integer GEMV over the experts' rows of (token, expert)
    /// pairs: one row per pair (inline) for `tile` 0, else tiles of `tile` pairs.
    GemvMoe {
        fmt: Format,
        planes: usize,
        rw: usize,
        glu: bool,
        tile: usize,
        /// 16 lanes per weight row (`gemv_int::source_moe`).
        half: bool,
        /// GELU in place of SiLU (with `glu`).
        gelu: bool,
    },
    /// The mixture of experts' routing, grouping into tiles and weighted sum (`ops::moe`).
    MoeRoute,
    MoeTiles {
        tile: usize,
    },
    /// The table of `shaders::moe_tiles_gemm` with big tiles of `big` entries of 32.
    MoeTilesGemm {
        big: usize,
    },
    /// The integer GEMM over tiles of pairs of one expert, and the rounding of the rows it
    /// reads (gathered from the tiles with `tile` > 0).
    GemmMoe {
        fmt: Format,
        planes: usize,
        tn: usize,
        /// Groups of `tn` tokens of a workgroup (16 lanes each, a tile of `groups * tn` pairs).
        groups: usize,
        /// The gate/up GEMM with the GLU (1: SiLU, 2: GELU) and the rounding of its output
        /// (`gemm_int::source_moe`), 0 without.
        glu: usize,
    },
    XquantMoe {
        planes: usize,
        tile: usize,
    },
    MoeCombine,
    RmsNorm {
        msl: bool,
    },
    AddNorm(AddNormKind),
    /// `msl::small::add_norm_scale` (Apple GPUs).
    AddNormScale,
    /// `shaders::norm2`, `shaders::add_then_norm`, `shaders::gemma_tail` (subgroups, rows of at
    /// most `ops::ADD_NORM_SG_MAX_COLS`).
    Norm2,
    AddThenNorm,
    GemmaTail,
    /// The per-row attention.
    Attention,
    /// The split attention for `g` query heads per KV head, `hg` of them per workgroup and
    /// chunks of `ch` keys.
    AttnSplit {
        g: usize,
        ch: usize,
        hg: usize,
    },
    AttnCombine,
    AttnTile,
    Embed,
    EmbedQ4k,
    Argmax1,
    Argmax2,
    Swiglu,
    GeluGlu,
    /// `a = gelu(a) * p[.., off..]` (Gemma 4's per-layer inputs).
    GeluMulCols,
    Scale,
    Add,
    /// qwen35 (`qwen::shaders`): the DeltaNet's convolution, its state, the q/k
    /// normalisation, the gates, the recurrence and the gated norm.
    QwConv,
    QwConvState,
    QwL2Norm,
    QwGates,
    QwRecurrence {
        /// State columns per workgroup (`qwen::shaders::recurrence_cols`).
        cols: usize,
    },
    QwGatedNorm,
    /// qwen35: q/k norm, RoPE and the KV write; the gated attention for `g` query heads per
    /// KV head and head size `hd`.
    QwQkPrep {
        f16: bool,
    },
    /// (and groups of up to `r` rows of a sequence sharing the loads of the KV)
    QwAttention {
        g: usize,
        hd: usize,
        f16: bool,
        r: usize,
        sg: bool,
    },
    QwAttnCombine,
    /// qwen35: the tiled attention of prefill passes, for head size `hd`.
    QwAttnTile {
        hd: usize,
        f16: bool,
    },
    /// qwen35: the prefill attention on cooperative matrices (head size 256, or Gemma 4's 512;
    /// f16 KV), and the zeroing of the V it reads past the sequences' ends.
    QwAttnCoop {
        hd: usize,
    },
    QwVTail,
    /// qwen35: the prefill attention of `QwAttnCoop` in MSL on Apple GPUs (`msl::attn`).
    QwAttnMsl(msl::Attn),
    /// Gemma 4's attention of rows that see few keys, on Apple GPUs (`msl::decode`).
    GmAttnDec(msl::AttnDec),
    /// Gemma 4: q/k/v norms, RoPE and the KV write; the attention without a gate, within a
    /// window, for `g` query heads per KV head and head size `hd`; its merge.
    GmPrep {
        f16: bool,
    },
    GmAttention {
        g: usize,
        hd: usize,
        f16: bool,
    },
    GmAttnCombine,
}

impl KernelId {
    /// Its name, for the compile log, the profile and the device's labels.
    pub(crate) fn name(self) -> String {
        use KernelId::*;
        let kv = |f16: bool| if f16 { "_kvh" } else { "" };
        let gl = |glu: bool| if glu { "g" } else { "" };
        match self {
            Gemv1(f) => format!("gemv1_{}", f.suffix()),
            Gemv8(f) => format!("gemv8_{}", f.suffix()),
            Gemvm { t, fmt } => format!("gemvm{t}_{}", fmt.suffix()),
            Glu1(f) => format!("glu_{}", f.suffix()),
            GemmCoop(f) => format!("gemmcoop_{}", f.suffix()),
            GemmF32(f) => format!("gemm2f32_{}", f.suffix()),
            GemvF32 { fmt, t, rw, glu } => format!("gemvf{t}x{rw}{}_{}", gl(glu), fmt.suffix()),
            Gemv2 { fmt, k } => {
                let glu = match k.glu {
                    None => "",
                    Some(msl::GluAct::Silu) => "g",
                    Some(msl::GluAct::Gelu) => "ge",
                };
                match k.tiles {
                    None => format!("gemv2_{}{glu}_{}", k.t, fmt.suffix()),
                    Some(nt) => format!("gemv2m{nt}_{}{glu}_{}", k.t, fmt.suffix()),
                }
            }
            Gemv2Gather(f) => format!("gemv2g_{}", f.suffix()),
            GemmMsl { fmt, k } => {
                let glu = match k.glu {
                    None => "",
                    Some(msl::GluAct::Silu) => "_silu",
                    Some(msl::GluAct::Gelu) => "_gelu",
                };
                format!("gemm{}{}{glu}_{}", if k.f16 { "h" } else { "f" }, k.rb, fmt.suffix())
            }
            Xquant { planes } => format!("xquant{planes}"),
            XquantRows { planes } => format!("xquantr{planes}"),
            GemmInt { fmt, planes, tn, tail } => {
                format!("gemmint{planes}_{tn}_{}{}", fmt.suffix(), if tail { "_tail" } else { "" })
            }
            GemmGlu { fmt, tn, glu, tail } => {
                format!("gemmglu{glu}_{tn}_{}{}", fmt.suffix(), if tail { "_tail" } else { "" })
            }
            GemvInt { fmt, planes, t, rw, glu, inline } => {
                let rows = if inline { "1i".to_string() } else { t.to_string() };
                format!("gemvi{planes}_{rows}x{rw}{}_{}", gl(glu), fmt.suffix())
            }
            GemvMoe { fmt, planes, rw, glu, tile, half, gelu } => format!(
                "gemve{planes}_{tile}x{rw}{}{}{}_{}",
                gl(glu),
                if half { "h" } else { "" },
                if gelu { "e" } else { "" },
                fmt.suffix()
            ),
            MoeRoute => "moe_route".into(),
            MoeTiles { tile } => format!("moe_tiles{tile}"),
            MoeTilesGemm { big } => format!("moe_tiles_gemm{big}"),
            GemmMoe { fmt, planes, tn, groups, glu } => {
                let g = ["", "_silu", "_gelu"][glu];
                format!("gemme{planes}_{tn}x{groups}{g}_{}", fmt.suffix())
            }
            XquantMoe { planes, tile } => format!("xquante{planes}_{tile}"),
            MoeCombine => "moe_combine".into(),
            RmsNorm { msl } => if msl { "rmsnorm_msl" } else { "rmsnorm" }.into(),
            AddNorm(AddNormKind::Plain) => "add_norm".into(),
            Norm2 => "norm2".into(),
            AddThenNorm => "add_then_norm".into(),
            GemmaTail => "gemma_tail".into(),
            AddNorm(AddNormKind::Subgroup) => "add_norm_sg".into(),
            AddNorm(AddNormKind::Msl) => "add_norm_msl".into(),
            AddNormScale => "add_norm_scale_msl".into(),
            Attention => "attention".into(),
            AttnSplit { g, ch, hg } => format!("attn_split{g}_{ch}_{hg}"),
            AttnCombine => "attn_combine".into(),
            AttnTile => "attn_tile".into(),
            Embed => "embed".into(),
            EmbedQ4k => "embed_q4k".into(),
            Argmax1 => "argmax1".into(),
            Argmax2 => "argmax2".into(),
            Swiglu => "swiglu".into(),
            GeluGlu => "gelu_glu".into(),
            GeluMulCols => "gelu_mul_cols".into(),
            Scale => "scale".into(),
            Add => "add".into(),
            QwConv => "qw_conv".into(),
            QwConvState => "qw_conv_state".into(),
            QwL2Norm => "qw_l2norm".into(),
            QwGates => "qw_gates".into(),
            QwRecurrence { cols } => {
                if cols == 128 {
                    "qw_recurrence".into()
                } else {
                    format!("qw_recurrence_c{cols}")
                }
            }
            QwGatedNorm => "qw_gated_norm".into(),
            QwQkPrep { f16 } => format!("qw_qk_prep{}", kv(f16)),
            QwAttention { g, hd, f16, r, sg } => {
                format!("qw_attention_g{g}_d{hd}_r{r}{}{}", if sg { "_sg" } else { "" }, kv(f16))
            }
            QwAttnCombine => "qw_attn_combine".into(),
            QwAttnTile { hd, f16 } => format!("qw_attn_tile_d{hd}{}", kv(f16)),
            QwAttnCoop { hd: 256 } => "qw_attn_coop".into(),
            QwAttnCoop { hd } => format!("qw_attn_coop_d{hd}"),
            QwVTail => "qw_v_tail".into(),
            QwAttnMsl(k) => format!("qw_attn_msl_d{}_g{}_h{}_r{}", k.hd, k.g, k.gt, k.r),
            GmAttnDec(k) => format!("gm_attn_dec_d{}_h{}_s{}{}", k.hd, k.gt, k.sgs, kv(k.f16)),
            GmPrep { f16 } => format!("gm_prep{}", kv(f16)),
            GmAttention { g, hd, f16 } => format!("gm_attention_g{g}_d{hd}{}", kv(f16)),
            GmAttnCombine => "gm_attn_combine".into(),
        }
    }

    /// Whether each of its storage bindings is read-only.
    pub(crate) fn read_only(self) -> &'static [bool] {
        use KernelId::*;
        // (the output, the planes from `xquant`, the weights, the rows' scales and sums)
        const PLANES: &[bool] = &[false, true, true, true, true];
        match self {
            Gemv1(f) | Gemv8(f) | Glu1(f) | GemmCoop(f) | GemmF32(f) => weight_bindings(f),
            Gemvm { fmt, .. } | GemvF32 { fmt, .. } | Gemv2 { fmt, .. } | GemmMsl { fmt, .. } => weight_bindings(fmt),
            Gemv2Gather(f) => {
                if f == Format::Bf16 {
                    &[false, true, true, true]
                } else {
                    &[false, true, true, true, true]
                }
            }
            Xquant { .. } | XquantRows { .. } => &[false, true, false],
            GemmInt { .. } | GemvInt { inline: false, .. } => PLANES,
            // (the output's planes, the input's planes, the weights, the input's scales and sums, the output's)
            GemmGlu { .. } => &[false, true, true, true, true, false],
            // (the f32 row in place of the planes, and no scales of its own)
            GemvInt { inline: true, .. } => &[false, true, true, true],
            // (and the pairs' experts)
            GemvMoe { tile: 0, .. } => &[false, true, true, true, true],
            // (the planes, the weights, the rows' scales and sums, the tiles)
            GemvMoe { .. } => &[false, true, true, true, true, true],
            MoeRoute => &[false, false, true, true],
            MoeTiles { .. } | MoeTilesGemm { .. } => &[false, true, false],
            MoeCombine => &[false, true, true, true, true],
            GemmMoe { glu: 0, .. } => &[false, true, true, true, true, true],
            GemmMoe { .. } => &[false, true, true, true, true, true, false],
            XquantMoe { tile: 0, .. } => &[false, true, false],
            XquantMoe { .. } => &[false, true, false, true],
            RmsNorm { .. } | Embed | AttnCombine => &[false, true, true],
            AddNorm(_) | AddNormScale => &[false, false, true, true, true],
            Norm2 => &[false, false, true, true, true],
            AddThenNorm => &[false, false, true, true],
            GemmaTail => &[false, false, true, true, true, true, true, true],
            Attention => &[false, true, true, true, true, true],
            AttnSplit { .. } => &[false, false, true, true, true, true, true],
            AttnTile => &[false, false, false, true, true, true, true, true, true],
            EmbedQ4k => &[false, true, true, true],
            Argmax1 | Argmax2 | Swiglu | GeluGlu | GeluMulCols | Add => &[false, true],
            Scale => &[false],
            QwConv => &[false, true, true, true, true, false],
            QwConvState => &[false, true, true],
            QwL2Norm => &[false, true],
            QwGates | QwGatedNorm => &[false, true, true, true],
            QwRecurrence { .. } => &[false, false, true, true, true, true, false],
            QwQkPrep { .. } => &[false, false, false, true, true, true, true, true, true, true],
            QwAttention { .. } => &[false, true, true, true, true, true, true, false, false, true],
            QwAttnCombine => &[false, true, true, true],
            QwAttnTile { .. } => &[false, true, true, true, true, true, true, true],
            // (and the queries in f16)
            QwAttnCoop { .. } => &[false, true, true, true, true, true, true, true, false],
            QwVTail => &[false, true, true, true],
            QwAttnMsl(_) => &[false, true, true, true, true, true, true, true],
            GmAttnDec(_) => &[false, true, true, true, true, true],
            GmPrep { .. } => &[false, false, false, true, true, true, true, true, true, true],
            GmAttention { .. } => &[false, true, true, true, true, true, false, false],
            GmAttnCombine => &[false, true, true],
        }
    }

    /// Its source (WGSL, or MSL marked by `msl::header`) for a device with `caps`.
    pub(crate) fn source(self, caps: &DeviceCaps, tuning: &Tuning) -> String {
        use KernelId::*;
        use shaders::*;
        let gemv = |t: usize| GEMV.replace("{MAXT}", &t.to_string()).replace("{RED}", &(t * 256).to_string());
        let src = match self {
            // Decode GEMV: the subgroup kernel where available.
            Gemv1(f) if caps.subgroups => format!("{MM_PARAMS}{}{GEMV_T1}", w16(f)),
            Gemv1(f) => format!("{MM_PARAMS}{}{}", w16(f), gemv(1)),
            Gemv8(f) => format!("{MM_PARAMS}{}{}", w16(f), gemv(GEMV_MAX_T)),
            Glu1(f) => format!("{MM_PARAMS}{}{GEMV_GLU}", w16(f)),
            Gemvm { t, fmt } => {
                let r = tuning.gemvm_rows;
                let body = GEMV_MULTI
                    .replace("{T}", &t.to_string())
                    .replace("{R}", &r.to_string())
                    .replace("{RT}", &(r * t).to_string())
                    .replace("{T128}", &(128 * t).to_string());
                format!("{MM_PARAMS}{}{body}", w16(fmt))
            }
            // The decode kernels read the weights 16 at a time (`W_*_16`), the prefill
            // GEMMs through `load4` (`W_*`), except `gemm_coop8`, which decodes 16 at a time.
            GemmCoop(f) => match caps.coop_size {
                16 => format!("enable f16;\nenable wgpu_cooperative_matrix;\n{MM_PARAMS}{}{GEMM_COOP}", w4(f)),
                8 => format!("enable wgpu_cooperative_matrix;\n{MM_PARAMS}{}{}", w16(f), gemm_coop8()),
                n => panic!("no matrix-core GEMM on {n}x{n} matrices"),
            },
            GemmF32(f) => format!("{MM_PARAMS}{}{GEMM2}", w4(f)),
            GemvF32 { fmt, t, rw, glu } => {
                let stage = gemv_f32::stages(t, rw, glu, caps.max_workgroup_storage);
                format!("{MM_PARAMS}{}{}", w16(fmt), gemv_f32::source(t, rw, glu, stage))
            }
            Gemv2 { fmt, k } => k.source(fmt).expect("the plan takes gemv2 only for its formats"),
            Gemv2Gather(f) => crate::msl::gemv2_gather_source(f).expect("gathers only where gemv2 reads"),
            GemmMsl { fmt, k } => k.source(fmt).expect("the plan takes msl::gemm only for its formats"),
            Xquant { planes } => gemm_int::xquant_source(planes),
            XquantRows { planes } => gemv_int::xquant_source(planes),
            GemmInt { fmt, planes, tn, tail } => {
                gemm_int::source(fmt.gemm_int().expect("an integer GEMM format"), tn, planes, tail)
            }
            GemmGlu { fmt, tn, glu, tail } => {
                gemm_int::source_glu(fmt.gemm_int().expect("an integer GEMM format"), tn, glu, tail)
            }
            GemvInt { fmt, planes, t, rw, glu, inline } => {
                gemv_int::source(fmt.gemv_int().expect("an integer GEMV format"), t, planes, rw, glu, inline)
            }
            GemvMoe { fmt, planes, rw, glu, tile, half, gelu } => gemv_int::source_moe(
                fmt.gemv_int().expect("an integer GEMV format"),
                tile.max(1),
                planes,
                rw,
                glu,
                tile == 0,
                true,
                half,
                gelu,
            ),
            MoeRoute => MOE_ROUTE.into(),
            MoeTiles { tile } => MOE_TILES
                .replace("{T1}", &(tile - 1).to_string())
                .replace("{T2}", &(tile + 1).to_string())
                .replace("{T}", &tile.to_string()),
            MoeTilesGemm { big } => shaders::moe_tiles_gemm(big),
            MoeCombine => MOE_COMBINE.into(),
            GemmMoe { fmt, planes, tn, groups, glu } => gemm_int::source_moe(
                fmt.gemm_int().expect("an integer GEMM format"),
                tn,
                groups,
                planes,
                true,
                glu,
                false,
            ),
            XquantMoe { planes, tile } => gemm_int::xquant_moe(planes, tile),
            RmsNorm { msl: false } => RMSNORM.into(),
            RmsNorm { msl: true } => msl::rmsnorm_source(),
            AddNorm(AddNormKind::Plain) => ADD_NORM.into(),
            Norm2 => shaders::norm2(),
            AddThenNorm => shaders::add_then_norm(),
            GemmaTail => shaders::gemma_tail(),
            AddNorm(AddNormKind::Subgroup) => ADD_NORM_SG.into(),
            AddNorm(AddNormKind::Msl) => msl::add_norm_source(),
            AddNormScale => msl::add_norm_scale_source(),
            Attention => ATTENTION.into(),
            AttnSplit { g, ch, hg } => ATTN_SPLIT
                .replace("{GF}", &g.to_string())
                .replace("{G}", &hg.to_string())
                .replace("{CH}", &ch.to_string())
                .replace("{GCH}", &(16 * ch).to_string()),
            AttnCombine => ATTN_COMBINE.into(),
            AttnTile => attn_tile(plan::tile_stages_queries(caps)),
            Embed => EMBED.into(),
            EmbedQ4k => EMBED_Q4K.replace("{LOADER}", W_Q4K),
            Argmax1 => ARGMAX1.into(),
            Argmax2 => ARGMAX2.into(),
            Swiglu => SWIGLU.into(),
            GeluGlu => GELU_GLU.into(),
            GeluMulCols => GELU_MUL_COLS.into(),
            Scale => SCALE.into(),
            Add => ADD.into(),
            QwConv => crate::qwen::shaders::CONV.into(),
            QwConvState => crate::qwen::shaders::CONV_STATE.into(),
            QwL2Norm => crate::qwen::shaders::L2NORM.into(),
            QwGates => crate::qwen::shaders::GATES.into(),
            QwRecurrence { cols } => crate::qwen::shaders::recurrence(cols),
            QwGatedNorm => crate::qwen::shaders::GATED_NORM.into(),
            QwQkPrep { f16 } => crate::qwen::shaders::qk_prep(f16),
            QwAttention { g, hd, f16, r, sg } => crate::qwen::shaders::with_min_span(
                crate::qwen::shaders::attention_with(g, hd, f16, r, sg, crate::qwen::shaders::scalar_pw(caps)),
                tuning.attn_min_span,
            ),
            QwAttnCombine => crate::qwen::shaders::ATTN_COMBINE.into(),
            QwAttnTile { hd, f16 } => crate::qwen::shaders::attn_tile(hd, f16),
            QwAttnCoop { hd } => crate::qwen::shaders::attn_coop(hd),
            QwVTail => crate::qwen::shaders::V_TAIL.into(),
            QwAttnMsl(k) => k.source(),
            GmAttnDec(k) => k.source(),
            GmPrep { f16 } => crate::qwen::shaders::gemma_prep(f16),
            GmAttention { g, hd, f16 } => crate::qwen::shaders::with_min_span(
                crate::qwen::shaders::attention_plain(g, hd, f16),
                tuning.attn_min_span,
            ),
            GmAttnCombine => crate::qwen::shaders::ATTN_COMBINE_PLAIN.into(),
        };
        fill_pads(&src)
    }
}

/// `src` with the paddings of the weight layouts filled in: `{SPAD}` of the scale rows
/// (`pad_scales`), `{QPAD}` and `{QMOD}` of the value rows of Q8, Q4 and IQ4 (`pad_rows`).
pub(crate) fn fill_pads(src: &str) -> String {
    src.replace("{SPAD}", &SCALE_PAD.to_string())
        .replace("{QPAD}", &QROW_PAD.to_string())
        .replace("{QMOD}", &QROW_MOD.to_string())
}

/// The bindings of a matrix product over a matrix of `f`: the output, the activations,
/// then the weights (values and scales, or the bf16 matrix alone).
fn weight_bindings(f: Format) -> &'static [bool] {
    if f == Format::Bf16 { &[false, true, true] } else { &[false, true, true, true] }
}

/// The decode kernels' weight access for `f` (16 values at a time).
fn w16(f: Format) -> &'static str {
    use shaders::*;
    match f {
        Format::Q8 => W_Q8_16,
        Format::Q4 => W_Q4_16,
        Format::Bf16 => W_BF16_16,
        Format::Q4K => W_Q4K_16,
        Format::Q5K => W_Q5K_16,
        Format::Iq4 => W_IQ4_16,
        Format::Iq3x => W_IQ3X_16,
        Format::Iq3s => W_IQ3S_16,
        Format::Iq2s => W_IQ2S_16,
        Format::Q6 => W_Q6_16,
        Format::Q3 => W_Q3_16,
        Format::Q2 => W_Q2_16,
    }
}

/// The prefill GEMMs' weight access for `f` (`load4`).
fn w4(f: Format) -> &'static str {
    use shaders::*;
    match f {
        Format::Q8 => W_Q8,
        Format::Q4 => W_Q4,
        Format::Bf16 => W_BF16,
        Format::Q4K => W_Q4K,
        Format::Q5K => W_Q5K,
        Format::Iq4 => W_IQ4,
        Format::Iq3x => W_IQ3X,
        Format::Iq3s => W_IQ3S,
        Format::Iq2s => W_IQ2S,
        Format::Q6 => W_Q6,
        Format::Q3 => W_Q3,
        Format::Q2 => W_Q2,
    }
}

/// The kernels every model uses, compiled when the device is opened.
pub(crate) fn base_kernels(caps: &DeviceCaps) -> Vec<KernelId> {
    use KernelId::*;
    let sg = caps.subgroups;
    let mut out = Vec::new();
    for f in Format::ALL {
        out.extend([Gemv1(f), Gemv8(f), Glu1(f)]);
        if sg {
            out.extend((2..=GEMVM_MAX_T).map(|t| Gemvm { t, fmt: f }));
        }
        if matches!(caps.coop_size, 8 | 16) {
            out.push(GemmCoop(f));
        }
        out.push(GemmF32(f));
    }
    out.extend([RmsNorm { msl: false }, AddNorm(AddNormKind::Plain)]);
    if sg {
        out.extend([AddNorm(AddNormKind::Subgroup), Norm2, AddThenNorm, GemmaTail]);
    }
    out.extend([Argmax1, Argmax2, Attention, Embed, EmbedQ4k]);
    // (the split attention reduces with subgroup shuffles; without them the per-row
    // kernel takes every pass)
    if sg {
        for g in plan::SPLIT_GROUPS {
            for ch in plan::SPLIT_CHUNKS {
                out.extend(plan::SPLIT_HEAD_GROUPS.into_iter().filter(|h| g % h == 0).map(|hg| AttnSplit {
                    g,
                    ch,
                    hg,
                }));
            }
        }
    }
    out.push(AttnCombine);
    // Without subgroups, prefill attention takes the per-row kernel.
    if plan::tile_compiled(caps) {
        out.push(AttnTile);
    }
    // (the MSL ones beside them, chosen at dispatch: `plan::msl_small`)
    if caps.msl {
        out.extend([RmsNorm { msl: true }, AddNorm(AddNormKind::Msl), AddNormScale]);
    }
    out.extend([Swiglu, Add]);
    out.extend([
        QwConv,
        QwConvState,
        QwL2Norm,
        QwGates,
        QwRecurrence { cols: crate::qwen::shaders::recurrence_cols(caps) },
        QwGatedNorm,
        QwAttnCombine,
    ]);
    // (those of Qwen3.5-0.8B/4B and Qwen3.8-27B)
    for f16 in [false, true] {
        out.push(QwQkPrep { f16 });
        for g in [4, 6] {
            let sg = caps.subgroups;
            for r in 1..=crate::qwen::shaders::attention_rows(g, 256, sg, caps.max_workgroup_storage) {
                out.push(QwAttention { g, hd: 256, f16, r, sg });
            }
        }
        if caps.subgroups && caps.max_workgroup_storage >= crate::qwen::shaders::ATTN_TILE_BYTES {
            out.push(QwAttnTile { hd: 256, f16 });
        }
    }
    if caps.subgroups && caps.coop_size == 16 && caps.max_workgroup_storage >= crate::qwen::shaders::ATTN_COOP_BYTES {
        out.extend([QwAttnCoop { hd: 256 }, QwVTail]);
    }
    // (chosen at dispatch where `AppleTuning::attn_msl`; those of Qwen3.5-0.8B/9B and Qwen3.8-27B)
    if caps.msl {
        let t = crate::device::AppleTuning::default();
        out.extend([4, 6].map(|g| QwAttnMsl(msl::Attn::new(256, g, t.attn_msl_heads, t.attn_msl_rows))));
        out.push(QwVTail);
    }
    out
}

/// A matrix a model's matrix products read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    pub fmt: Format,
    pub n: usize,
    pub k: usize,
}

/// Passes of up to this many rows have their kernels compiled ahead of use. Longer ones
/// take the kernels of a shorter pass: the GEMMs' tiles and rests repeat every 128 rows.
pub(crate) const AHEAD_ROWS: usize = 256;

/// The kernels the matrix products over `shapes` take (their [`steps`]), as plain
/// products and as GLUs, in passes of any size, with `gemm` and `gemv`.
pub(crate) fn ahead_kernels(
    caps: &DeviceCaps,
    tuning: &Tuning,
    gemm: GemmKind,
    gemv: Gemv,
    shapes: &[Shape],
) -> Vec<KernelId> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &Shape { fmt, n, k } in shapes {
        for t in 1..=AHEAD_ROWS {
            let case = MatmulCase { t, n, k, fmt, gemm, gemv };
            let mut ids: Vec<KernelId> = steps::matmul(&case, caps, tuning).kernels().collect();
            for (act, apart) in [(msl::GluAct::Silu, KernelId::Swiglu), (msl::GluAct::Gelu, KernelId::GeluGlu)] {
                match steps::glu(&case, caps, tuning, act) {
                    Some(s) => ids.extend(s.kernels()),
                    None => ids.push(apart),
                }
            }
            out.extend(ids.into_iter().filter(|id| seen.insert(*id)));
        }
    }
    // (the dense MLPs' gate/up GEMMs that end with the GLU: `ops::mlp_glu`)
    for &Shape { fmt, n, k } in shapes {
        for down in shapes.iter().filter(|d| d.n == k && d.k * 2 == n) {
            for t in 1..=AHEAD_ROWS {
                let cg = MatmulCase { t, n, k, fmt, gemm, gemv };
                let cd = MatmulCase { t, n: down.n, k: down.k, fmt: down.fmt, gemm, gemv };
                if !plan::glu_gemm(&cg, &cd, caps, tuning) {
                    continue;
                }
                let tail = !(k / 32).is_multiple_of(crate::gemm_int::KC);
                for (tn, _, _) in plan::gemm_int_tiles(t) {
                    for glu in [1, 2] {
                        let id = KernelId::GemmGlu { fmt, tn, glu, tail };
                        if seen.insert(id) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }
    out
}

/// The compiled kernels of a device.
pub(crate) struct KernelCache {
    kernels: HashMap<KernelId, Kernel>,
    settings: CompileSettings,
    /// `OPOKAY_COMPILE_LOG`: compilations and their times go to stderr.
    log: bool,
}

impl KernelCache {
    pub(crate) fn new(settings: CompileSettings, log: bool) -> Self {
        KernelCache { kernels: HashMap::new(), settings, log }
    }

    /// The settings kernels compile with (for the test hooks that compile WGSL of their own).
    #[cfg(all(feature = "test-hooks", not(target_arch = "wasm32")))]
    pub(crate) fn settings(&self) -> CompileSettings {
        self.settings
    }

    /// Compiles those of `ids` that are not yet, on all cores (a cold shader cache makes a
    /// kernel cost a compiler run: on CI's virtual Apple GPUs, ~0.2 s each). `what` names
    /// them in the compile log.
    pub(crate) fn compile_ahead(
        &mut self,
        dev: &Dev,
        caps: &DeviceCaps,
        tuning: &Tuning,
        ids: &[KernelId],
        what: &str,
    ) {
        let ids: Vec<KernelId> = ids.iter().copied().filter(|id| !self.kernels.contains_key(id)).collect();
        if ids.is_empty() {
            return;
        }
        let t0 = web_time::Instant::now();
        let compiler = dev.compiler(self.settings);
        let compile = |id: KernelId| compiler.compile(&id.name(), &id.source(caps, tuning), id.read_only());
        for (id, k) in ids.iter().copied().zip(compile_all(&ids, compile)) {
            self.insert(id, k);
        }
        if self.log {
            eprintln!("[compile] {} {what}, {:.0} ms", ids.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// The kernel `id`, compiled now if it was not compiled ahead (a line in the compile
    /// log then means a stall mid-request).
    pub(crate) fn get(&mut self, dev: &Dev, caps: &DeviceCaps, tuning: &Tuning, id: KernelId) -> &Kernel {
        if !self.kernels.contains_key(&id) {
            let t0 = web_time::Instant::now();
            let name = id.name();
            let k = dev.compiler(self.settings).compile(&name, &id.source(caps, tuning), id.read_only());
            self.insert(id, k);
            if self.log {
                eprintln!("[compile] {name} on first use, {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        &self.kernels[&id]
    }

    fn insert(&mut self, id: KernelId, mut k: Kernel) {
        // (its number in the set: bind groups are cached by it)
        k.id = self.kernels.len();
        self.kernels.insert(id, k);
    }
}

/// `compile` of every one of `ids`, in their order: on the threads of all cores natively,
/// in turn in the browser (WebGPU's device is not `Send`, and the page has no worker
/// threads here).
#[cfg(target_arch = "wasm32")]
fn compile_all(ids: &[KernelId], compile: impl Fn(KernelId) -> Kernel) -> Vec<Kernel> {
    ids.iter().map(|&id| compile(id)).collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn compile_all(ids: &[KernelId], compile: impl Fn(KernelId) -> Kernel + Sync) -> Vec<Kernel> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(ids.len()).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut built: Vec<(usize, Kernel)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&id) = ids.get(i) else { break };
                        out.push((i, compile(id)));
                    }
                    out
                })
            })
            .collect();
        workers.into_iter().flat_map(|w| w.join().unwrap()).collect()
    });
    built.sort_by_key(|(i, _)| *i);
    built.into_iter().map(|(_, k)| k).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Api, DeviceKind, Vendor};

    /// Why `src` may hold a loop that does not end, if it may: the kernels are compiled
    /// without naga's loop counters (`CompileSettings::loop_bounding`), and wgpu then
    /// requires that none loops forever. Every loop must be a `for` whose variable only
    /// its header changes, either counting up (`i++`, `i += C` with a positive constant
    /// `C`, to a bound) or halving to zero (`s >>= 1u` while `s > 0u`), or doubling to a
    /// constant (`s <<= 1u` from a positive start while `s < C`).
    fn unbounded_loop(src: &str) -> Option<String> {
        let code: String = src.lines().map(|l| l.split("//").next().unwrap()).collect::<Vec<_>>().join("\n");
        // (MSL: no string literals, which hold only `_Pragma` arguments; the unrolled loops
        // are loops too; `constant constexpr uint` is a module-scope constant)
        let code: String = code.split('"').step_by(2).collect();
        let code = code.replace("FOR_UNROLL (", "for (").replace("constant constexpr uint ", "const ");
        let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        let words = || code.split(|c: char| !is_word(c));
        if let Some(w) = words().find(|&w| w == "loop" || w == "while") {
            return Some(format!("a `{w}` loop"));
        }
        // A positive constant: a literal, or a `const` of the module set to one.
        let positive = |c: &str| {
            let lit = |v: &str| v.trim_end_matches('u').parse::<u64>().is_ok_and(|n| n > 0);
            lit(c)
                || code.lines().any(|l| {
                    let l = l.trim();
                    l.strip_prefix("const ").and_then(|r| r.split_once('=')).is_some_and(|(name, v)| {
                        name.split(':').next().unwrap().trim() == c && lit(v.trim().trim_end_matches(';').trim())
                    })
                })
        };
        // A module-scope `const` (a value fixed when the source is generated).
        let constant = |c: &str| {
            code.lines().any(|l| {
                l.trim().strip_prefix("const ").is_some_and(|r| r.split([':', '=']).next().unwrap().trim() == c)
            })
        };
        let mut rest = code.as_str();
        while let Some(i) = rest.find("for (") {
            let after = &rest[i + "for (".len()..];
            // (to the `)` that closes the header: conditions may hold parentheses)
            let mut open = 1;
            let close = after.char_indices().find_map(|(j, c)| {
                open += (c == '(') as i32 - (c == ')') as i32;
                (open == 0).then_some(j)
            })?;
            let header = &after[..close];
            // The body: from the `{` after the header to its matching `}`.
            let body = after[header.len() + 1..].trim_start();
            if !body.starts_with('{') {
                return Some(format!("`for ({header})` without a block"));
            }
            let mut depth = 0;
            let end = body.char_indices().find_map(|(j, c)| {
                depth += (c == '{') as i32 - (c == '}') as i32;
                (depth == 0).then_some(j)
            })?;
            let body = &body[..end];
            let parts: Vec<&str> = header.split(';').map(str::trim).collect();
            let fail = || Some(format!("`for ({header})`"));
            let [init, cond, step] = parts[..] else { return fail() };
            // (the variable is declared in the header, or before the loop when the header
            // leaves it out: `for (; k < n; k++)`)
            // (`var` in WGSL; `uint` and `int` in the MSL kernels)
            let v = match init.strip_prefix("var ").or(init.strip_prefix("uint ")).or(init.strip_prefix("int ")) {
                Some(r) => r.split('=').next().unwrap().trim(),
                None if init.is_empty() => step.split([' ', '+']).next().unwrap(),
                None => return fail(),
            };
            // `v < e`, `v <= e`, or `v + c <= e` with a positive constant `c`.
            let up = cond.starts_with(&format!("{v} <"))
                || cond
                    .strip_prefix(&format!("{v} + "))
                    .and_then(|r| r.split_once(" <"))
                    .is_some_and(|(c, _)| positive(c));
            let bounded = if step == format!("{v}++") {
                up
            } else if let Some(c) = step.strip_prefix(&format!("{v} += ")) {
                positive(c) && up
            } else if step == format!("{v} >>= 1u") {
                cond == format!("{v} > 0u")
            } else if step == format!("{v} <<= 1u") {
                // (from a positive start to a small constant: all of them are lane counts)
                let start = init.split('=').nth(1).map(str::trim).is_some_and(positive);
                start && cond.strip_prefix(&format!("{v} < ")).is_some_and(|c| positive(c) || constant(c))
            } else {
                false
            };
            // (the body leaves the variable alone)
            let ops = ["=", "+=", "-=", "*=", "/=", ">>=", "<<=", "++", "--"];
            let assigned = body.match_indices(v).any(|(j, _)| {
                let (head, tail) = (&body[..j], &body[j + v.len()..]);
                let word_start = !head.ends_with(is_word) && !head.ends_with("let ") && !head.ends_with("var ");
                let t = tail.trim_start();
                word_start
                    && !tail.starts_with(is_word)
                    && ops.iter().any(|op| t.starts_with(op))
                    && !t.starts_with("==")
            });
            if !bounded || assigned {
                return fail();
            }
            rest = after;
        }
        None
    }

    #[test]
    fn the_checker_finds_unbounded_loops() {
        let ok = "const BN: u32 = 32u;\nfn main() {\n    for (var i = 0u; i < p.n; i += BN) { x[i] = 1.0; }\n    for (var s = 16u; s > 0u; s >>= 1u) { }\n    var k = 0u;\n    for (; k + 4u <= p.n; k += 4u) { }\n}";
        assert_eq!(unbounded_loop(ok), None);
        for bad in [
            "fn main() {\n    loop { if (x[0] > 0.0) { break; } }\n}",
            "fn main() {\n    while (x[0] > 0.0) { }\n}",
            "fn main() {\n    for (var i = 0u; i < p.n; i += p.step) { }\n}",
            "fn main() {\n    for (var i = 0u; i != p.n; i += 2u) { }\n}",
            "fn main() {\n    for (var s = 16u; s > 0u; s <<= 1u) { }\n}",
            "fn main() {\n    for (var i = 0u; i < p.n; i++) { i = 0u; }\n}",
            "fn main() {\n    var k = 0u;\n    for (; k + 4u <= n; k += 0u) { }\n}",
        ] {
            assert!(unbounded_loop(bad).is_some(), "{bad}");
        }
        // (comments and words that merely contain the keywords do not count)
        assert_eq!(unbounded_loop("// loop over the keys\nfn main() { let loops = 1u; }"), None);
    }

    fn vulkan() -> DeviceCaps {
        DeviceCaps {
            name: "test".into(),
            api: Api::Vulkan,
            vendor: Vendor::Amd,
            kind: DeviceKind::Integrated,
            f16: true,
            subgroups: true,
            coop: true,
            coop_size: 16,
            fast_math: false,
            msl: true,
            timestamps: false,
            max_workgroup_storage: 65536,
        }
    }

    /// Shapes of the 2B's matrices, and odd ones that change the plans (K not a multiple
    /// of 256 or 512, N not of 64).
    const SHAPES: [(usize, usize); 4] = [(2048, 2048), (16384, 2048), (2048, 8192), (1000, 1536)];

    fn shapes() -> Vec<Shape> {
        Format::ALL.iter().flat_map(|&fmt| SHAPES.map(|(n, k)| Shape { fmt, n, k })).collect()
    }

    /// Every kernel source, for every device and every option that changes the source.
    #[test]
    fn every_kernel_loop_ends() {
        let gemvs = [Gemv::INT16, Gemv { planes: Some(1), single_f32: false }, Gemv::INT16.for_draft(), Gemv::F32];
        let mut sources = Vec::new();
        // (Vulkan with matrix cores, Metal with its 8x8 matrices, no subgroups)
        for (subgroups, fast_math, coop_size) in [(true, false, 16), (true, true, 8), (false, false, 0)] {
            // (Apple's 32 KiB of workgroup memory: `gemv_f32` both staged and not)
            let max_workgroup_storage = if coop_size == 8 { 32768 } else { 65536 };
            let caps =
                DeviceCaps { subgroups, coop: coop_size != 0, coop_size, fast_math, max_workgroup_storage, ..vulkan() };
            // (with and without the MSL kernels where the device takes them)
            for (rows, msl) in [(1, false), (4, false), (2, true)] {
                let tuning = Tuning {
                    gemvm_rows: rows,
                    gemvi_rows: rows,
                    gemv_f32: true,
                    gemv_f32_rows: rows,
                    apple: crate::device::AppleTuning { gemv2: msl, gemm_msl: msl, ..Tuning::for_device(&caps).apple },
                    ..Tuning::for_device(&caps)
                };
                let mut ids = base_kernels(&caps);
                for gemm in [GemmKind::Int16, GemmKind::Int8, GemmKind::Coop, GemmKind::F32] {
                    for gemv in gemvs {
                        ids.extend(ahead_kernels(&caps, &tuning, gemm, gemv, &shapes()));
                    }
                }
                sources.extend(ids.into_iter().map(|id| (id.name(), id.source(&caps, &tuning))));
            }
        }
        // (the same source comes from many of the combinations)
        let mut seen = HashSet::new();
        sources.retain(|(_, src)| seen.insert(src.clone()));
        assert!(sources.len() > 500, "{} sources", sources.len());
        for (name, src) in &sources {
            if let Some(why) = unbounded_loop(src) {
                panic!("{name}: {why} may not end (the kernels are compiled without loop counters)");
            }
        }
    }

    /// The decode attention holds the softmax weights as scalars on Apple GPUs only (two lanes
    /// writing components of one vec4 lose each other's there), and as vec4s elsewhere.
    #[test]
    fn attention_weights_are_scalars_on_apple_only() {
        let apple = DeviceCaps { vendor: Vendor::Apple, api: Api::Metal, ..vulkan() };
        let id = KernelId::QwAttention { g: 7, hd: 64, f16: true, r: 4, sg: true };
        let tuning = Tuning::for_device(&vulkan());
        let (on_apple, elsewhere) = (id.source(&apple, &tuning), id.source(&vulkan(), &tuning));
        assert!(on_apple.contains("var<workgroup> pw: array<f32,"), "{on_apple}");
        assert!(elsewhere.contains("var<workgroup> pw: array<vec4<f32>,"), "{elsewhere}");
        assert!(!on_apple.contains("pw[pi / 4u]") && elsewhere.contains("pw[pi / 4u][pi % 4u] = ev;"));
    }

    /// Passes longer than [`AHEAD_ROWS`] take no kernel the ahead set lacks.
    #[test]
    fn the_ahead_set_covers_longer_passes() {
        let apple = DeviceCaps {
            vendor: Vendor::Apple,
            api: Api::Metal,
            coop_size: 8,
            fast_math: true,
            max_workgroup_storage: 32768,
            ..vulkan()
        };
        for caps in [vulkan(), apple] {
            let tuning = Tuning::for_device(&caps);
            for (gemm, gemv) in
                [(tuning.gemm, tuning.gemv), (GemmKind::Int8, Gemv::INT16), (GemmKind::CoopF16, Gemv::F32)]
            {
                let ahead: HashSet<KernelId> =
                    ahead_kernels(&caps, &tuning, gemm, gemv, &shapes()).into_iter().collect();
                for Shape { fmt, n, k } in shapes() {
                    for t in AHEAD_ROWS + 1..=3 * AHEAD_ROWS {
                        let case = MatmulCase { t, n, k, fmt, gemm, gemv };
                        for id in steps::matmul(&case, &caps, &tuning).kernels() {
                            assert!(ahead.contains(&id), "{} for {t} rows of {fmt:?} {n}x{k}", id.name());
                        }
                    }
                }
            }
        }
    }

    /// No two kernels share a name (the compile log and the profile go by it).
    #[test]
    fn kernel_names_are_unique() {
        let caps = vulkan();
        let tuning = Tuning::for_device(&caps);
        let mut ids = base_kernels(&caps);
        for gemm in [GemmKind::Int16, GemmKind::Int8, GemmKind::CoopF16] {
            for gemv in [Gemv::INT16, Gemv::F32, Gemv::INT16.for_draft()] {
                ids.extend(ahead_kernels(&caps, &Tuning { gemv_f32: true, ..tuning.clone() }, gemm, gemv, &shapes()));
            }
        }
        let ids: HashSet<KernelId> = ids.into_iter().collect();
        let names: HashSet<String> = ids.iter().map(|id| id.name()).collect();
        assert_eq!(names.len(), ids.len());
    }

    /// The qwen35 kernels (some need more workgroup memory than WebGPU's validation test
    /// allows) parse and validate, and the tiled attention's memory is what it declares.
    #[test]
    fn qwen_kernels_parse_and_validate() {
        let srcs = [
            crate::qwen::shaders::attn_tile(256, false),
            crate::qwen::shaders::attn_tile(256, true),
            crate::qwen::shaders::attention(6, 256, false, 1, false),
            crate::qwen::shaders::attention(6, 256, true, 1, false),
            crate::qwen::shaders::attention(6, 256, true, 4, false),
            crate::qwen::shaders::attention(6, 256, true, 1, true),
            crate::qwen::shaders::attention(6, 256, true, 4, true),
            crate::qwen::shaders::attention_with(6, 256, true, 4, true, false),
            crate::qwen::shaders::attention_with(7, 64, true, 4, true, false),
            crate::qwen::shaders::attention(4, 256, false, 4, true),
            // (Qwen2.5's 64 and 128: head sizes under 256)
            crate::qwen::shaders::attention(7, 64, false, 4, false),
            crate::qwen::shaders::attention(7, 64, true, 1, true),
            crate::qwen::shaders::attention(7, 64, true, 4, true),
            crate::qwen::shaders::attention(6, 128, true, 2, true),
            crate::qwen::shaders::qk_prep(true),
            crate::qwen::shaders::recurrence(128),
            crate::qwen::shaders::recurrence(64),
            crate::qwen::shaders::recurrence(32),
            crate::qwen::shaders::recurrence(16),
            crate::qwen::shaders::attn_coop(256),
            crate::qwen::shaders::attn_coop(512),
            crate::qwen::shaders::V_TAIL.to_string(),
            crate::shaders::GELU_MUL_COLS.to_string(),
            crate::qwen::shaders::gemma_prep(false),
            crate::qwen::shaders::gemma_prep(true),
            crate::qwen::shaders::attention_plain(2, 256, true),
            crate::qwen::shaders::attention_plain(8, 512, true),
            crate::qwen::shaders::attention_plain(8, 512, false),
            crate::qwen::shaders::ATTN_COMBINE_PLAIN.to_string(),
            shaders::GELU_GLU.to_string(),
            shaders::SCALE.to_string(),
        ];
        // (the mixture of experts' kernels: the routing, the sum, the expert GEMVs)
        let tiles = shaders::MOE_TILES.replace("{T1}", "7").replace("{T2}", "9").replace("{T}", "8");
        let mut moe =
            vec![shaders::MOE_ROUTE.to_string(), shaders::MOE_COMBINE.to_string(), tiles, gemm_int::xquant_moe(1, 32)];
        for big in [2, 4] {
            moe.push(shaders::moe_tiles_gemm(big));
        }
        for f in gemm_int::FORMATS.iter() {
            for (tn, groups) in [(8, 16), (4, 8)] {
                if groups < 16 && f.has_table() {
                    continue;
                }
                for glu in 0..3 {
                    let src = gemm_int::source_moe(f, tn, groups, 1, true, glu, false);
                    moe.push(fill_pads(&src));
                }
            }
        }
        // (the dense MLP's gate/up GEMM with the GLU, in every tile)
        for f in gemm_int::FORMATS.iter() {
            for tn in [2, 4, 8] {
                for (glu, tail) in [(1, false), (2, true)] {
                    moe.push(fill_pads(&gemm_int::source_glu(f, tn, glu, tail)));
                }
            }
        }
        for f in gemv_int::FORMATS.iter() {
            for glu in [false, true] {
                for (t, inline, half) in [(1, true, false), (1, true, !glu), (8, false, false), (8, false, !glu)] {
                    let src = gemv_int::source_moe(f, t, 2, 4, glu, inline, true, half, glu);
                    moe.push(fill_pads(&src));
                }
            }
        }
        for src in srcs.iter().chain(&moe) {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            let mut v =
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
            v.validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
        }
        let module = naga::front::wgsl::parse_str(&srcs[0]).unwrap();
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let bytes: u32 = module
            .global_variables
            .iter()
            .filter(|(_, g)| g.space == naga::AddressSpace::WorkGroup)
            .map(|(_, g)| layouter[g.ty].size)
            .sum();
        assert_eq!(bytes, crate::qwen::shaders::ATTN_TILE_BYTES);
    }

    /// The workgroup memory `ATTN_TILE_SHARED_BYTES` counts is that of the kernel's
    /// `var<workgroup>` arrays, in both of its variants.
    #[test]
    fn the_tile_attention_memory_matches_its_source() {
        let bytes = |src: &str| {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            let mut layouter = naga::proc::Layouter::default();
            layouter.update(module.to_ctx()).unwrap();
            module
                .global_variables
                .iter()
                .filter(|(_, g)| g.space == naga::AddressSpace::WorkGroup)
                .map(|(_, g)| layouter[g.ty].size)
                .sum::<u32>()
        };
        assert_eq!(bytes(&shaders::attn_tile(true)), crate::ATTN_TILE_SHARED_BYTES);
        assert_eq!(bytes(&shaders::attn_tile(false)), crate::ATTN_TILE_SHARED_BYTES_NO_QS);
    }
}

#[cfg(test)]
mod webgpu {
    use super::*;
    use crate::device::{Api, DeviceCaps, DeviceKind, Tuning, Vendor};

    /// The browser's variant of every kernel (push constants as a uniform binding) has
    /// to parse and pass naga's validator, including the uniform layout rules. This is
    /// the part that cannot be run without a browser.
    #[test]
    fn transformed_kernels_parse_and_validate() {
        let caps = DeviceCaps {
            name: "webgpu".into(),
            api: Api::WebGpu,
            vendor: Vendor::Other,
            kind: DeviceKind::Other,
            f16: true,
            subgroups: false,
            coop: false,
            fast_math: false,
            msl: false,
            coop_size: 0,
            timestamps: false,
            max_workgroup_storage: 32768,
        };
        let tuning = Tuning::for_device(&caps);
        assert_eq!(tuning.gemm, GemmKind::F32);
        for id in base_kernels(&caps) {
            let name = id.name();
            let src = crate::dev::wgpu::webgpu_source(&id.source(&caps, &tuning));
            assert!(
                src.contains("@group(0) @binding(15) var<uniform> p: P;"),
                "{name}: the per-dispatch struct was not turned into a uniform"
            );
            let module =
                naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            );
            validator.validate(&module).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }
}
