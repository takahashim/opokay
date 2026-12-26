//! The kernels of the qwen35 and Gemma 4 layers (`qwen::shaders`, `msl`): one family of
//! [`KernelId`](crate::kernels::KernelId), with what the registry asks of each kernel (its
//! name, which bindings it only reads, its source) side by side.

use crate::device::{DeviceCaps, Tuning};
use crate::msl;
use crate::qwen::shaders as sh;
use crate::qwen::shaders_gemma as gm;
use crate::qwen::shaders_q4 as q4;

/// A kernel of the model layers: the Gated DeltaNet's, and the attentions of both models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ModelKernel {
    /// qwen35: the DeltaNet's convolution, its state, the q/k normalisation, the gates, the
    /// recurrence and the gated norm.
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
    /// qwen35: the prefill attention on cooperative matrices (head size 256, Gemma 4's 512, Llama's and Qwen2's 64 and 128;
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
    /// Qwen4: the hyper-connections (`Q4RepeatCols`, `Q4GroupNorm`, `Q4HcAct`, `Q4HcMix`,
    /// `Q4HcCombine`), the PLE layer (`Q4PleGate`, `Q4PleConv`, `Q4PleState`) and the indexed
    /// attention (`Q4Idx*`; head size `hd`, `g` query heads per KV head, KV in f16 or not).
    Q4RepeatCols,
    Q4GroupNorm,
    Q4HcAct,
    Q4HcMix,
    Q4HcCombine,
    Q4PleGate,
    Q4PleConv,
    Q4PleState,
    Q4PleCkpt,
    Q4IdxPrep,
    Q4IdxPool,
    Q4IdxScore {
        ih: usize,
    },
    Q4IdxSelect,
    Q4IdxAttn {
        hd: usize,
        g: usize,
        f16: bool,
        split: bool,
    },
    Q4IdxMerge {
        g: usize,
    },
}

impl ModelKernel {
    pub(crate) fn name(self) -> String {
        use ModelKernel::*;
        let kv = |f16: bool| if f16 { "_kvh" } else { "" };
        match self {
            QwConv => "qw_conv".into(),
            QwConvState => "qw_conv_state".into(),
            QwL2Norm => "qw_l2norm".into(),
            QwGates => "qw_gates".into(),
            QwRecurrence { cols: 128 } => "qw_recurrence".into(),
            QwRecurrence { cols } => format!("qw_recurrence_c{cols}"),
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
            Q4RepeatCols => "q4_repeat_cols".into(),
            Q4GroupNorm => "q4_group_norm".into(),
            Q4HcAct => "q4_hc_act".into(),
            Q4HcMix => "q4_hc_mix".into(),
            Q4HcCombine => "q4_hc_combine".into(),
            Q4PleGate => "q4_ple_gate".into(),
            Q4PleConv => "q4_ple_conv".into(),
            Q4PleState => "q4_ple_state".into(),
            Q4PleCkpt => "q4_ple_ckpt".into(),
            Q4IdxPrep => "q4_idx_prep".into(),
            Q4IdxPool => "q4_idx_pool".into(),
            Q4IdxScore { ih } => format!("q4_idx_score_h{ih}"),
            Q4IdxSelect => "q4_idx_select".into(),
            Q4IdxAttn { hd, g, f16, split } => {
                format!("q4_idx_attn_d{hd}_g{g}{}{}", kv(f16), if split { "_sp" } else { "" })
            }
            Q4IdxMerge { g } => format!("q4_idx_merge_g{g}"),
        }
    }

    /// Whether each of its storage bindings is read-only.
    pub(crate) fn read_only(self) -> &'static [bool] {
        use ModelKernel::*;
        match self {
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
            Q4RepeatCols => &[false, true],
            Q4GroupNorm => &[false, true, true],
            Q4HcAct => &[false],
            Q4HcMix => &[false, true, true],
            Q4HcCombine => &[false, true, true, true],
            Q4PleGate => &[false, false, true, true, true, true, true, true],
            Q4PleConv => &[false, true, true, true, true, true, true],
            Q4PleState => &[false, true, true],
            Q4PleCkpt => &[false, true, true, true],
            Q4IdxPrep => &[false, false, true, true, true, true],
            Q4IdxPool => &[false, true, true, true, true, true, true],
            Q4IdxScore { .. } => &[false, true, true, true, true],
            Q4IdxSelect => &[false, true, true],
            Q4IdxAttn { .. } => &[false, true, true, true, true, true, true, true],
            Q4IdxMerge { .. } => &[false, true, true],
        }
    }

    pub(crate) fn source(self, caps: &DeviceCaps, tuning: &Tuning) -> String {
        use ModelKernel::*;
        match self {
            QwConv => sh::CONV.into(),
            QwConvState => sh::CONV_STATE.into(),
            QwL2Norm => sh::L2NORM.into(),
            QwGates => sh::GATES.into(),
            QwRecurrence { cols } => sh::recurrence(cols),
            QwGatedNorm => sh::GATED_NORM.into(),
            QwQkPrep { f16 } => sh::qk_prep(f16),
            QwAttention { g, hd, f16, r, sg } => {
                sh::attention_with(g, hd, f16, r, sg, sh::scalar_pw(caps), tuning.attn_min_span)
            }
            QwAttnCombine => sh::ATTN_COMBINE.into(),
            QwAttnTile { hd, f16 } => sh::attn_tile(hd, f16),
            QwAttnCoop { hd } => sh::attn_coop(hd),
            QwVTail => sh::V_TAIL.into(),
            QwAttnMsl(k) => k.source(),
            GmAttnDec(k) => k.source(),
            GmPrep { f16 } => gm::gemma_prep(f16),
            GmAttention { g, hd, f16 } => gm::attention_plain(g, hd, f16, tuning.attn_min_span),
            GmAttnCombine => gm::ATTN_COMBINE_PLAIN.into(),
            Q4RepeatCols => q4::REPEAT_COLS.into(),
            Q4GroupNorm => q4::GROUP_NORM.into(),
            Q4HcAct => q4::HC_ACT.into(),
            Q4HcMix => q4::HC_MIX.into(),
            Q4HcCombine => q4::HC_COMBINE.into(),
            Q4PleGate => q4::PLE_GATE.into(),
            Q4PleConv => q4::PLE_CONV.into(),
            Q4PleState => q4::PLE_STATE.into(),
            Q4PleCkpt => q4::PLE_CKPT.into(),
            Q4IdxPrep => q4::IDX_PREP.into(),
            Q4IdxPool => q4::IDX_POOL.into(),
            Q4IdxScore { ih } => q4::idx_score(ih),
            Q4IdxSelect => q4::IDX_SELECT.into(),
            Q4IdxAttn { hd, g, f16, split } => q4::idx_attn(hd, g, f16, split),
            Q4IdxMerge { g } => q4::idx_merge(g),
        }
    }

    /// The ones compiled when the device opens, for the models measured on it: those of
    /// Qwen3.5-0.8B/4B and Qwen3.8-27B (and, on Apple GPUs, 0.8B/9B and 27B's matrix attention).
    pub(crate) fn base(caps: &DeviceCaps) -> Vec<ModelKernel> {
        use ModelKernel::*;
        let mut out = vec![
            QwConv,
            QwConvState,
            QwL2Norm,
            QwGates,
            QwRecurrence { cols: sh::recurrence_cols(caps) },
            QwGatedNorm,
            QwAttnCombine,
        ];
        for f16 in [false, true] {
            out.push(QwQkPrep { f16 });
            for g in [4, 6] {
                let sg = caps.subgroups;
                for r in 1..=sh::attention_rows(g, 256, sg, caps.max_workgroup_storage) {
                    out.push(QwAttention { g, hd: 256, f16, r, sg });
                }
            }
            if caps.subgroups && caps.max_workgroup_storage >= sh::ATTN_TILE_BYTES {
                out.push(QwAttnTile { hd: 256, f16 });
            }
        }
        if caps.subgroups && caps.coop_size == 16 && caps.max_workgroup_storage >= sh::ATTN_COOP_BYTES {
            out.extend([QwAttnCoop { hd: 256 }, QwVTail]);
        }
        // (chosen at dispatch where `AppleTuning::attn_msl`)
        if caps.msl {
            let t = crate::device::AppleTuning::default();
            out.extend([4, 6].map(|g| QwAttnMsl(msl::Attn::new(256, g, t.attn_msl_heads, t.attn_msl_rows))));
            out.push(QwVTail);
        }
        out
    }
}
