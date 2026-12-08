//! Loading a model's weights into a backend: the layers of each architecture from the tensors
//! of either checkpoint format ([`Source`]), counting the bytes of the matrices as the file
//! stores them.

use anyhow::{Context, Result, ensure};
use opokay_core::{KvCache, PAGE, TensorRef};

use super::qwen4::{self, Q4Layer, Q4Weights};
use super::{Ffn, Layer, Mixer, Model, Options, OutputHead, PerLayer, PerLayerInputs, SeqPool, Source};
use crate::backend::{Act, AttnSpec, Backend, DeltaNetWeights, HcWeights, IndexerWeights, MoeWeights, PleWeights};
use crate::config::{Config, Gemma4, LayerKind, Moe};

/// Puts tensors into a backend and counts the bytes of the matrices among them.
struct Loader<'a, B: Backend> {
    s: &'a Source,
    b: &'a mut B,
    bytes: usize,
}

impl<B: Backend> Loader<'_, B> {
    fn count(&mut self, t: &TensorRef) {
        self.bytes += t.bytes().len();
    }

    fn mat(&mut self, t: &TensorRef) -> Result<B::Weight> {
        self.count(t);
        let w = self.b.load_matrix(t)?;
        self.name(&w, &[t]);
        Ok(w)
    }

    fn stacked(&mut self, parts: &[&TensorRef]) -> Result<B::Weight> {
        parts.iter().for_each(|t| self.count(t));
        let w = self.b.load_stacked(parts)?;
        self.name(&w, parts);
        Ok(w)
    }

    /// Tells a backend that wants them ([`Backend::collects_imatrix`]) the checkpoint's names of the
    /// tensors `w` was loaded from, found by where their bytes are.
    fn name(&mut self, w: &B::Weight, parts: &[&TensorRef]) {
        if !self.b.collects_imatrix() {
            return;
        }
        let names: Vec<String> = parts
            .iter()
            .filter_map(|t| {
                let at = t.bytes().as_ptr();
                self.s.map.iter().find(|(_, v)| std::ptr::eq(v.bytes().as_ptr(), at)).map(|(n, _)| n.clone())
            })
            .collect();
        self.b.name_weight(w, names);
    }

    fn vector(&mut self, v: &[f32]) -> Result<B::Weight> {
        self.b.load_vector(v)
    }

    /// The experts of an MoE layer (`gate_up`: `[experts * 2 * ff, hidden]`, `down`:
    /// `[experts * hidden, ff]`), and the scale of each expert's output if it has one.
    #[allow(clippy::too_many_arguments)]
    fn experts(
        &mut self,
        moe: Moe,
        router: &TensorRef,
        gate_up: &TensorRef,
        down: &TensorRef,
        act: Act,
        expert_scale: Option<&[f32]>,
        shared_gate: bool,
    ) -> Result<MoeWeights<B::Weight>> {
        self.count(router);
        self.count(gate_up);
        self.count(down);
        let experts = MoeWeights {
            router: self.b.load_router(router)?,
            gate_up: self.b.load_matrix(gate_up)?,
            down: self.b.load_matrix(down)?,
            experts: moe.experts,
            used: moe.used,
            act,
            expert_scale: expert_scale.map(|v| self.b.load_vector(v)).transpose()?,
            shared_gate,
        };
        self.b.loaded_moe(&experts);
        Ok(experts)
    }

    /// Layer `i` of Gemma 4 (`sliding`: a sliding-window layer).
    fn gemma_layer(&mut self, cfg: &Config, gm: &Gemma4, i: usize, sliding: bool) -> Result<Layer<B::Weight>> {
        let s = self.s;
        let g = format!("blk.{i}.");
        let get = |n: &str| s.get("", &format!("{g}{n}"));
        let vec = |n: &str| s.vec("", &format!("{g}{n}"));
        let norm = |n: &str| s.norm("", &format!("{g}{n}"));
        let (kv_heads, head_dim, window) = cfg.attention_of(i);
        let spec = AttnSpec { heads: cfg.num_heads, kv_heads, head_dim, window, global_rope: !sliding, scale: 1.0 };
        let v = match s.map.get(&format!("{g}attn_v.weight")) {
            Some(t) => Some(self.mat(t)?),
            None => None,
        };
        let kv = match gm.kv_source(i) {
            src if src == i => Ok((self.mat(get("attn_k.weight")?)?, self.vector(&norm("attn_k_norm.weight")?)?)),
            src => Err(src),
        };
        let mixer = Mixer::Attn {
            spec,
            q: self.mat(get("attn_q.weight")?)?,
            kv,
            v,
            o: self.mat(get("attn_output.weight")?)?,
            q_norm: self.vector(&norm("attn_q_norm.weight")?)?,
        };
        let h = cfg.hidden_size;
        let mlp = |ld: &mut Self| -> Result<(B::Weight, B::Weight)> {
            Ok((ld.stacked(&[get("ffn_gate.weight")?, get("ffn_up.weight")?])?, ld.mat(get("ffn_down.weight")?)?))
        };
        let per_layer = match gm.per_layer_dim {
            0 => None,
            _ => Some(PerLayer {
                gate: self.mat(get("inp_gate.weight")?)?,
                proj: self.mat(get("proj.weight")?)?,
                post: self.vector(&norm("post_norm.weight")?)?,
            }),
        };
        let out_scale = s.map.get(&format!("{g}layer_output_scale.weight")).map_or(1.0, |t| t.to_f32_vec()[0]);
        let ffn = match cfg.moe {
            None => {
                let (gate_up, down) = mlp(self)?;
                Ffn::GemmaDense { gate_up, down, post: self.vector(&norm("post_ffw_norm.weight")?)? }
            }
            Some(moe) => {
                let gate_up = get("ffn_gate_up_exps.weight")?;
                ensure!(
                    gate_up.shape == [moe.experts, 2 * moe.expert_ff, h],
                    "layer {i}: ffn_gate_up_exps {:?}",
                    gate_up.shape
                );
                let gate_up = gate_up.reshaped(vec![moe.experts * 2 * moe.expert_ff, h])?;
                let down = get("ffn_down_exps.weight")?.reshaped(vec![moe.experts * h, moe.expert_ff])?;
                let scale = vec("ffn_down_exps.scale")?;
                let experts =
                    self.experts(moe, get("ffn_gate_inp.weight")?, &gate_up, &down, Act::Gelu, Some(&scale), false)?;
                let r = (h as f32).sqrt();
                let router_norm: Vec<f32> = vec("ffn_gate_inp.scale")?.iter().map(|v| v / r - 1.0).collect();
                let (gate_up, down) = mlp(self)?;
                Ffn::Gemma {
                    gate_up,
                    down,
                    post_mlp: self.vector(&norm("post_ffw_norm_1.weight")?)?,
                    experts,
                    router_norm: self.vector(&router_norm)?,
                    pre_moe: self.vector(&norm("pre_ffw_norm_2.weight")?)?,
                    post_moe: self.vector(&norm("post_ffw_norm_2.weight")?)?,
                    post: self.vector(&norm("post_ffw_norm.weight")?)?,
                }
            }
        };
        Ok(Layer {
            in_norm: self.vector(&norm("attn_norm.weight")?)?,
            post_norm: self.vector(&norm("post_attention_norm.weight")?)?,
            mixer,
            ffn,
            ffn_norm: Some(self.vector(&norm("ffn_norm.weight")?)?),
            per_layer,
            out_scale,
        })
    }

    /// The mixer of layer `i` of Qwen3.5, Qwen4, Qwen2 or Llama (`hf`: the HF checkpoint's prefix of
    /// the layers' names).
    fn qwen_mixer(&mut self, cfg: &Config, hf: &str, i: usize, kind: LayerKind) -> Result<Mixer<B::Weight>> {
        let s = self.s;
        let (p, g) = (format!("{hf}layers.{i}."), format!("blk.{i}."));
        let get = |a: &str, n: &str| s.get(&format!("{p}{a}"), &format!("{g}{n}"));
        let vec = |a: &str, n: &str| s.vec(&format!("{p}{a}"), &format!("{g}{n}"));
        let norm = |a: &str, n: &str| s.norm(&format!("{p}{a}"), &format!("{g}{n}"));
        let mixer = match kind {
            LayerKind::Linear => {
                let mut a_neg = vec("linear_attn.A_log", "ssm_a")?;
                if !s.gguf {
                    a_neg.iter_mut().for_each(|v| *v = -v.exp());
                }
                let conv = vec("linear_attn.conv1d.weight", "ssm_conv1d.weight")?;
                let d = cfg.deltanet().context("DeltaNet layers without their shape")?;
                ensure!(conv.len() == d.conv_dim() * d.conv_kernel, "layer {i}: conv1d has the wrong size");
                let (ba, qkv, z, out) = if s.gguf && cfg.qwen4().is_some() {
                    // (llama.cpp's converter writes Qwen4's projections that read the same input as one
                    // weight: `[beta; alpha]` and `[qkv; z]`)
                    let fused = get("", "attn_qkv_gate.weight")?;
                    let conv_dim = d.conv_dim();
                    (
                        self.mat(get("", "ssm_beta_alpha.weight")?)?,
                        self.mat(&fused.rows(0, conv_dim)?)?,
                        self.mat(&fused.rows(conv_dim, fused.shape[0])?)?,
                        self.mat(get("", "ssm_out.weight")?)?,
                    )
                } else {
                    let ba = self.stacked(&[
                        get("linear_attn.in_proj_b.weight", "ssm_beta.weight")?,
                        get("linear_attn.in_proj_a.weight", "ssm_alpha.weight")?,
                    ])?;
                    (
                        ba,
                        self.mat(get("linear_attn.in_proj_qkv.weight", "attn_qkv.weight")?)?,
                        self.mat(get("linear_attn.in_proj_z.weight", "attn_gate.weight")?)?,
                        self.mat(get("linear_attn.out_proj.weight", "ssm_out.weight")?)?,
                    )
                };
                let small = DeltaNetWeights {
                    conv: self.vector(&conv)?,
                    a_neg: self.vector(&a_neg)?,
                    dt_bias: self.vector(&vec("linear_attn.dt_bias", "ssm_dt.bias")?)?,
                    norm: self.vector(&vec("linear_attn.norm.weight", "ssm_norm.weight")?)?,
                    sigmoid_gate: cfg.qwen4().is_some_and(|q| q.sigmoid_gate),
                };
                Mixer::Linear { qkv, z, ba, out, small }
            }
            LayerKind::Full => {
                let (q_t, k_t) = (
                    get("self_attn.q_proj.weight", "attn_q.weight")?,
                    get("self_attn.k_proj.weight", "attn_k.weight")?,
                );
                // (a llama GGUF file's q and k rows are permuted for GGML's rope; see
                // TensorRef::llama_unpermute. A checkpoint's are not, and neither are Qwen2's)
                let (q_u, k_u) = if cfg.is_llama() && s.gguf {
                    (Some(q_t.llama_unpermute(cfg.num_heads)?), Some(k_t.llama_unpermute(cfg.num_kv_heads)?))
                } else {
                    (None, None)
                };
                let (q, k, v, o) = (
                    self.mat(q_u.as_ref().unwrap_or(q_t))?,
                    self.mat(k_u.as_ref().unwrap_or(k_t))?,
                    self.mat(get("self_attn.v_proj.weight", "attn_v.weight")?)?,
                    self.mat(get("self_attn.o_proj.weight", "attn_output.weight")?)?,
                );
                if cfg.is_qwen2() {
                    let bias = [
                        self.vector(&vec("self_attn.q_proj.bias", "attn_q.bias")?)?,
                        self.vector(&vec("self_attn.k_proj.bias", "attn_k.bias")?)?,
                        self.vector(&vec("self_attn.v_proj.bias", "attn_v.bias")?)?,
                    ];
                    Mixer::Full { q, k, v, o, q_norm: None, k_norm: None, bias: Some(bias) }
                } else if cfg.is_llama() {
                    // (Llama: no bias on q, k or v, and no norms on them either)
                    Mixer::Full { q, k, v, o, q_norm: None, k_norm: None, bias: None }
                } else {
                    Mixer::Full {
                        q,
                        k,
                        v,
                        o,
                        q_norm: Some(self.vector(&norm("self_attn.q_norm.weight", "attn_q_norm.weight")?)?),
                        k_norm: Some(self.vector(&norm("self_attn.k_norm.weight", "attn_k_norm.weight")?)?),
                        bias: None,
                    }
                }
            }
        };
        Ok(mixer)
    }

    /// Layer `i` of Qwen3.5 or Qwen2 (`hf`: the HF checkpoint's prefix of the layers' names).
    fn qwen_layer(&mut self, cfg: &Config, hf: &str, i: usize, kind: LayerKind) -> Result<Layer<B::Weight>> {
        let s = self.s;
        let (p, g) = (format!("{hf}layers.{i}."), format!("blk.{i}."));
        let get = |a: &str, n: &str| s.get(&format!("{p}{a}"), &format!("{g}{n}"));
        let norm = |a: &str, n: &str| s.norm(&format!("{p}{a}"), &format!("{g}{n}"));
        let mixer = self.qwen_mixer(cfg, hf, i, kind)?;
        let ffn = match cfg.moe {
            None => Ffn::Dense {
                gate_up: self.stacked(&[
                    get("mlp.gate_proj.weight", "ffn_gate.weight")?,
                    get("mlp.up_proj.weight", "ffn_up.weight")?,
                ])?,
                down: self.mat(get("mlp.down_proj.weight", "ffn_down.weight")?)?,
            },
            Some(moe) => {
                ensure!(s.gguf, "mixture-of-experts models load from GGUF files only");
                let h = cfg.hidden_size;
                let router = get("", "ffn_gate_inp.weight")?;
                let sgate = get("", "ffn_gate_inp_shexp.weight")?.reshaped(vec![1, h])?;
                ensure!(router.shape == [moe.experts, h], "layer {i}: the router has shape {:?}", router.shape);
                let router = TensorRef::stack_rows(&[router, &sgate])?;
                let gate_up =
                    TensorRef::stack_experts(&[get("", "ffn_gate_exps.weight")?, get("", "ffn_up_exps.weight")?])?;
                let down = get("", "ffn_down_exps.weight")?.reshaped(vec![moe.experts * h, moe.expert_ff])?;
                let experts = self.experts(moe, &router, &gate_up, &down, Act::Silu, None, true)?;
                Ffn::Moe {
                    experts,
                    gate_up: self.stacked(&[get("", "ffn_gate_shexp.weight")?, get("", "ffn_up_shexp.weight")?])?,
                    down: self.mat(get("", "ffn_down_shexp.weight")?)?,
                }
            }
        };
        // (llama.cpp names Qwen2's and Llama's norm before the MLP for the MLP, Qwen3.5's for
        // the attention)
        let post = if cfg.is_plain_stack() { "ffn_norm.weight" } else { "post_attention_norm.weight" };
        Ok(Layer {
            in_norm: self.vector(&norm("input_layernorm.weight", "attn_norm.weight")?)?,
            post_norm: self.vector(&norm("post_attention_layernorm.weight", post)?)?,
            mixer,
            ffn,
            ffn_norm: None,
            per_layer: None,
            out_scale: 1.0,
        })
    }

    /// One of Qwen4's hyper-connections: in an HF checkpoint the tensors under `hf` (`{hf}hc_norm.weight`,
    /// `input_mix_weight_down`, `input_mix_weight_up` and, with `inject`, `block_inject_weight`); in a GGUF
    /// file `{gg}_norm`, `{gg}_up` and `{gg}_down_inject` (the down projection's rows, then the
    /// injection's) or, for the last one that has no injection, `{gg}_down`.
    fn hc(&mut self, hf: &str, gg: &str, hc: usize, lowrank: usize, inject: bool) -> Result<HcWeights<B::Weight>> {
        let s = self.s;
        let norm = s.norm(&format!("{hf}hc_norm.weight"), &format!("{gg}_norm.weight"))?;
        let norm = self.vector(&norm)?;
        let (down, up, inj) = if s.gguf {
            let up = s.get("", &format!("{gg}_up.weight"))?;
            if inject {
                let both = s.get("", &format!("{gg}_down_inject.weight"))?;
                ensure!(both.shape[0] == lowrank + hc, "{gg}_down_inject has shape {:?}", both.shape);
                let (down, inj) = (both.rows(0, lowrank)?, both.rows(lowrank, lowrank + hc)?);
                (self.mat(&down)?, self.mat(up)?, Some(self.mat(&inj)?))
            } else {
                (self.mat(s.get("", &format!("{gg}_down.weight"))?)?, self.mat(up)?, None)
            }
        } else {
            let get = |n: &str| s.get(&format!("{hf}{n}"), "");
            let inj = if inject { Some(self.mat(get("block_inject_weight.weight")?)?) } else { None };
            (self.mat(get("input_mix_weight_down.weight")?)?, self.mat(get("input_mix_weight_up.weight")?)?, inj)
        };
        Ok(HcWeights { norm, down, up, inject: inj, hc })
    }

    /// Layer `i` of Qwen4 (`hf`: the prefix of the layers' names in an HF checkpoint).
    fn qwen4_layer(&mut self, cfg: &Config, hf: &str, i: usize, kind: LayerKind) -> Result<Q4Layer<B::Weight>> {
        let q4 = cfg.qwen4().context("a Qwen4 model")?;
        let s = self.s;
        let (p, g) = (format!("{hf}layers.{i}."), format!("blk.{i}."));
        let get = |a: &str, n: &str| s.get(&format!("{p}{a}"), &format!("{g}{n}"));
        let norm = |a: &str, n: &str| s.norm(&format!("{p}{a}"), &format!("{g}{n}"));
        let mixer = self.qwen_mixer(cfg, hf, i, kind)?;
        let idx = match kind {
            LayerKind::Full => {
                // (HF has one projection for the indexer's queries and key, rows of the queries first;
                // llama.cpp's converter splits it in two)
                let qk = if s.gguf {
                    TensorRef::stack_rows(&[get("", "indexer.q_proj.weight")?, get("", "indexer.k_proj.weight")?])?
                } else {
                    get("self_attn.indexer.index_qk_proj.weight", "")?.clone()
                };
                Some(IndexerWeights {
                    qk: self.mat(&qk)?,
                    q_norm: self.vector(&norm("self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight")?)?,
                    k_norm: self.vector(&norm("self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight")?)?,
                })
            }
            LayerKind::Linear => None,
        };
        let moe = cfg.moe.context("Qwen4's experts")?;
        let h = cfg.hidden_size;
        let (router, sgate) = if s.gguf {
            (get("", "ffn_gate_inp.weight")?.clone(), get("", "ffn_gate_inp_shexp.weight")?.reshaped(vec![1, h])?)
        } else {
            (get("mlp.gate.weight", "")?.clone(), get("mlp.shared_expert_gate.weight", "")?.clone())
        };
        ensure!(router.shape == [moe.experts, h], "layer {i}: the router has shape {:?}", router.shape);
        let router = TensorRef::stack_rows(&[&router, &sgate])?;
        let (gate_up, down) = if s.gguf {
            (
                TensorRef::stack_experts(&[get("", "ffn_gate_exps.weight")?, get("", "ffn_up_exps.weight")?])?,
                get("", "ffn_down_exps.weight")?.reshaped(vec![moe.experts * h, moe.expert_ff])?,
            )
        } else {
            let gate_up = get("mlp.experts.gate_up_proj", "")?;
            ensure!(
                gate_up.shape == [moe.experts, 2 * moe.expert_ff, h],
                "layer {i}: gate_up_proj {:?}",
                gate_up.shape
            );
            let down = get("mlp.experts.down_proj", "")?;
            ensure!(down.shape == [moe.experts, h, moe.expert_ff], "layer {i}: down_proj {:?}", down.shape);
            (
                gate_up.reshaped(vec![moe.experts * 2 * moe.expert_ff, h])?,
                down.reshaped(vec![moe.experts * h, moe.expert_ff])?,
            )
        };
        let experts = self.experts(moe, &router, &gate_up, &down, Act::Silu, None, true)?;
        let ffn = Ffn::Moe {
            experts,
            gate_up: self.stacked(&[
                get("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight")?,
                get("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight")?,
            ])?,
            down: self.mat(get("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight")?)?,
        };
        let ple = match q4.ple.as_ref().filter(|pl| pl.layer == i) {
            None => None,
            Some(pl) => {
                // (the n-gram table is the model's, not the layer's, in a GGUF file)
                let table = if s.gguf {
                    s.get("", "per_layer_token_embd.weight")?
                } else {
                    get("ple.ple_embedding.ngram_embedding.weight", "")?
                };
                ensure!(
                    table.shape.len() == 2 && table.shape[0] >= pl.rows() && table.shape[1] == pl.row_dim(),
                    "layer {i}: the n-gram table has shape {:?}, expected [{}.., {}]",
                    table.shape,
                    pl.rows(),
                    pl.row_dim()
                );
                self.count(table);
                Some(PleWeights {
                    table: self.b.load_table(table)?,
                    key: self.mat(get("ple.key_proj.weight", "ple_key.weight")?)?,
                    value: self.mat(get("ple.value_proj.weight", "ple_value.weight")?)?,
                    norm_key: self.vector(&norm("ple.norm_key.weight", "ple_norm_key.weight")?)?,
                    norm_query: self.vector(&norm("ple.norm_query.weight", "ple_norm_query.weight")?)?,
                    norm_conv: self.vector(&norm("ple.norm_conv.weight", "ple_norm_conv.weight")?)?,
                    conv: self.vector(&s.vec(&format!("{p}ple.conv1d.weight"), &format!("{g}ple_conv1d.weight"))?)?,
                })
            }
        };
        let (hc, lr) = (q4.hc, q4.hc_lowrank);
        Ok(Q4Layer {
            mixer,
            ffn,
            hc_attn: self.hc(&format!("{p}attn_hyper_connection."), &format!("{g}hc_attn"), hc, lr, true)?,
            hc_ffn: self.hc(&format!("{p}mlp_hyper_connection."), &format!("{g}hc_ffn"), hc, lr, true)?,
            idx,
            ple,
        })
    }

    /// Gemma 4's per-layer inputs (E2B, E4B), if the model has them.
    fn per_layer_inputs(&mut self, cfg: &Config) -> Result<Option<PerLayerInputs<B::Weight>>> {
        let s = self.s;
        let dim = cfg.gemma().map_or(0, |g| g.per_layer_dim);
        if dim == 0 {
            return Ok(None);
        }
        let table = s.get("", "per_layer_token_embd.weight")?;
        ensure!(table.shape == [cfg.vocab_size, dim * cfg.num_layers()], "per_layer_token_embd {:?}", table.shape);
        let norm: Vec<f32> = s.vec("", "per_layer_proj_norm.weight")?.iter().map(|w| w / 2f32.sqrt() - 1.0).collect();
        Ok(Some(PerLayerInputs {
            table: self.b.load_lookup(table)?,
            proj: self.mat(s.get("", "per_layer_model_proj.weight")?)?,
            norm: self.vector(&norm)?,
            dim,
        }))
    }
}

impl<B: Backend> Model<B> {
    /// Loads Qwen4's MTP block (`blk.N.*` after the model's layers, and `blk.N.nextn.*`) from the
    /// model's GGUF file.
    pub(super) fn load_mtp_q4(&mut self, path: &std::path::Path) -> Result<()> {
        let map = opokay_core::gguf::Gguf::open(path)?.tensors.into_iter().collect();
        let s = Source { map, gguf: true, plain_norm: false };
        let cfg = self.cfg.clone();
        let q = cfg.qwen4().context("a Qwen4 model")?;
        let (n, h) = (cfg.num_layers(), cfg.hidden_size);
        let g = format!("blk.{n}.");
        let mut ld = Loader { s: &s, b: &mut self.backend, bytes: 0 };
        let layer = ld.qwen4_layer(&cfg, "", n, LayerKind::Full)?;
        let fc = s.get("", &format!("{g}nextn.eh_proj.weight"))?;
        ensure!(fc.shape == [h, 2 * h], "the MTP block's eh_proj has shape {:?}", fc.shape);
        let (fc_e, fc_h) = fc.split_cols(h)?;
        let enorm = ld.vector(&s.norm("", &format!("{g}nextn.enorm.weight"))?)?;
        let hnorm = ld.vector(&s.norm("", &format!("{g}nextn.hnorm.weight"))?)?;
        let mtp = qwen4::Mtp4 {
            layer,
            fc_e: ld.mat(&fc_e)?,
            fc_h: ld.mat(&fc_h)?,
            enorm,
            hnorm,
            head: ld.hc("", &format!("{g}nextn.hc_head"), q.hc, q.hc_lowrank, false)?,
        };
        self.mtp4 = Some(mtp);
        self.mtp_full = cfg.layers.iter().filter(|k| **k == LayerKind::Full).count();
        self.rebuild_store()
    }

    pub(super) fn build(cfg: Config, s: Source, mut b: B, opts: Options) -> Result<Self> {
        let mut ld = Loader { s: &s, b: &mut b, bytes: 0 };
        let hf = if cfg.is_plain_stack() { "model." } else { "model.language_model." };
        let embed_t = s.get(&format!("{hf}embed_tokens.weight"), "token_embd.weight")?;
        ensure!(embed_t.shape == [cfg.vocab_size, cfg.hidden_size], "embedding table has the wrong shape");
        let embed = ld.b.load_embedding(embed_t)?;
        let head_t = if cfg.tie_embeddings { embed_t } else { s.get("lm_head.weight", "output.weight")? };
        ld.count(head_t);
        let lm_head = ld.b.load_output(head_t)?;
        ld.name(&lm_head, &[head_t]);
        let head_t = head_t.clone();
        let softcap = cfg.gemma().map_or(0.0, |g| g.logit_softcap);
        // (Qwen4 has no final norm: its last hyper-connection, `q4`'s head, mixes the streams)
        let final_norm = match cfg.qwen4() {
            Some(_) => ld.vector(&[])?,
            None => ld.vector(&s.norm(&format!("{hf}norm.weight"), "output_norm.weight")?)?,
        };
        let q4 = match cfg.qwen4() {
            Some(q) => {
                ensure!(ld.b.qwen4(), "{} does not run Qwen4", ld.b.name());
                let layers = cfg
                    .layers
                    .iter()
                    .enumerate()
                    .map(|(i, &kind)| ld.qwen4_layer(&cfg, hf, i, kind))
                    .collect::<Result<Vec<_>>>()?;
                let head = ld.hc(&format!("{hf}hyper_connection_mixer."), "output_hc", q.hc, q.hc_lowrank, false)?;
                Some(Q4Weights { layers, head })
            }
            None => None,
        };
        let mut layers = Vec::new();
        match cfg.gemma() {
            Some(gm) => {
                for (i, &sliding) in gm.sliding.iter().enumerate().take(cfg.num_layers()) {
                    layers.push(ld.gemma_layer(&cfg, gm, i, sliding)?);
                }
            }
            None if q4.is_some() => {}
            None => {
                for (i, &kind) in cfg.layers.iter().enumerate() {
                    layers.push(ld.qwen_layer(&cfg, hf, i, kind)?);
                }
            }
        }
        let embed_scale = if cfg.gemma().is_some() { (cfg.hidden_size as f32).sqrt() } else { 1.0 };
        let per_layer = ld.per_layer_inputs(&cfg)?;
        let weight_bytes = ld.bytes;
        let kv_pages = opts.kv_tokens.div_ceil(PAGE);
        let slots = opts.slots + opts.snapshots;
        let store = b.new_store(&cfg, kv_pages, slots, 1)?;
        let mut kv = KvCache::new(kv_pages, opts.kv_tokens);
        // (a DeltaNet state cannot be resumed from the middle of another sequence)
        kv.set_prefix_reuse(false);
        // (longer passes for experts: more pairs per expert, so larger tiles of them on the
        // GEMM, HISTORY 8.41; a dense model's prefill is no faster past 512)
        let chunk = if cfg.moe.is_some() { 2048 } else { 512 };
        Ok(Model {
            cfg,
            backend: b,
            chunk,
            embed,
            head: OutputHead::new(lm_head, head_t, softcap),
            final_norm,
            layers,
            store,
            pool: SeqPool::new(kv, slots, opts.snapshots),
            mtp: None,
            mtp4: None,
            mtp_full: 0,
            seqs: opts.slots.max(1),
            weight_bytes,
            embed_scale,
            per_layer,
            q4,
        })
    }
}
