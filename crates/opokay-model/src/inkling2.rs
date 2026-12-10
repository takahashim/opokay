//! Inkling 2 Mini (`inkling2_loop`): a looped mixture of experts with attention residuals over
//! blocks of layers, a learned relative-position bias, short convolutions and a sink. A plain f32
//! CPU reference that follows HF's `modeling_inkling2_loop.py` (the spec: `docs/inkling2-spec.md`);
//! it holds its own state, apart from [`crate::Model`]'s paged store.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use opokay_core::ggml::dequantize;
use opokay_core::gguf::{Gguf, Value as Meta};
use opokay_core::{TensorRef, Weights};
use rayon::prelude::*;
use serde_json::Value;

/// The text model's hyper-parameters.
#[derive(Debug, Clone)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub swa_heads: usize,
    pub swa_kv_heads: usize,
    pub swa_head_dim: usize,
    pub window: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub log_floor: f32,
    pub log_alpha: f32,
    /// `true`: a sliding-window layer.
    pub sliding: Vec<bool>,
    pub eps: f32,
    pub conv_kernel: usize,
    pub expert_ff: usize,
    pub experts: usize,
    pub used: usize,
    pub route_scale: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub block: usize,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub logit_softcap: f32,
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    pub gate_rank: usize,
    pub vocab: usize,
    pub vocab_unpadded: usize,
}

impl Config {
    /// From a checkpoint's `config.json` (the text model's keys, at the top or in `text_config`).
    pub fn from_json(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text).context("config.json")?;
        let c = root.get("text_config").unwrap_or(&root);
        let int = |k: &str| c.get(k).and_then(Value::as_u64).map(|v| v as usize);
        let float = |k: &str| c.get(k).and_then(Value::as_f64).map(|v| v as f32);
        let need = |k: &str| int(k).with_context(|| format!("config.json: {k}"));
        let layers = need("num_hidden_layers")?;
        let hidden = need("hidden_size")?;
        let heads = need("num_attention_heads")?;
        let kv_heads = need("num_key_value_heads")?;
        let head_dim = int("head_dim").unwrap_or(hidden / heads);
        let lp = c.get("loop_config");
        let lget = |k: &str, alt: &str| {
            lp.and_then(|l| l.get(k)).and_then(Value::as_u64).map(|v| v as usize).or_else(|| int(alt))
        };
        let sliding: Vec<bool> = if let Some(t) = c.get("layer_types").and_then(Value::as_array) {
            t.iter().map(|v| v.as_str() == Some("hybrid_sliding")).collect()
        } else if let Some(l) = c.get("local_layer_ids").and_then(Value::as_array) {
            let local: Vec<usize> = l.iter().filter_map(|v| v.as_u64().map(|v| v as usize)).collect();
            (0..layers).map(|i| local.contains(&i)).collect()
        } else {
            (0..layers).map(|i| (i + 1) % 6 != 0).collect()
        };
        ensure!(sliding.len() == layers, "layer_types has {} entries for {layers} layers", sliding.len());
        let cfg = Config {
            hidden,
            layers,
            heads,
            kv_heads,
            head_dim,
            swa_heads: int("swa_num_attention_heads").unwrap_or(heads),
            swa_kv_heads: int("swa_num_key_value_heads").unwrap_or(kv_heads),
            swa_head_dim: int("swa_head_dim").unwrap_or(head_dim),
            window: int("sliding_window_size").or_else(|| int("sliding_window")).unwrap_or(1024),
            d_rel: int("d_rel").unwrap_or(16),
            rel_extent: int("rel_extent").unwrap_or(1024),
            log_floor: float("log_scaling_n_floor").unwrap_or(8192.0),
            log_alpha: float("log_scaling_alpha").unwrap_or(0.1),
            sliding,
            eps: float("rms_norm_eps").unwrap_or(1e-6),
            conv_kernel: int("conv_kernel_size").or_else(|| int("sconv_kernel_size")).unwrap_or(4),
            expert_ff: int("moe_intermediate_size").or_else(|| int("intermediate_size")).unwrap_or(1152),
            experts: int("n_routed_experts").or_else(|| int("num_local_experts")).unwrap_or(128),
            used: int("num_experts_per_tok").unwrap_or(8),
            route_scale: float("route_scale").or_else(|| float("routed_scaling_factor")).unwrap_or(8.0),
            qk_clip: float("qk_l2_clip_threshold").unwrap_or(22.627417),
            rel_clip: float("rel_l2_clip_threshold").unwrap_or(8.0),
            block: int("n_layers_per_attn_res_block").unwrap_or(6),
            gate_softcap: float("mlp_gate_softcap").unwrap_or(4.0),
            up_softcap: float("mlp_up_softcap").unwrap_or(25.0),
            logit_softcap: float("final_logit_softcapping").unwrap_or(30.0),
            loop_start: lget("core_start", "loop_layer_index_start").unwrap_or(6),
            loop_end: lget("core_end", "loop_layer_index_end").unwrap_or(18),
            passes: lget("num_passes", "loop_num_passes").unwrap_or(3),
            gate_rank: lget("gate_rank", "loop_gate_rank").unwrap_or(64),
            vocab: need("vocab_size")?,
            vocab_unpadded: int("unpadded_vocab_size").unwrap_or(int("vocab_size").unwrap_or(0)),
        };
        cfg.check()?;
        Ok(cfg)
    }

    /// From a GGUF file's metadata (llama.cpp's `inkling2_loop` keys).
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        ensure!(
            g.meta.get("general.architecture").and_then(Meta::as_str) == Some("inkling2_loop"),
            "not an inkling2_loop GGUF"
        );
        let key =
            |k: &str| g.meta.get(&format!("inkling2_loop.{k}")).with_context(|| format!("GGUF: inkling2_loop.{k}"));
        let int = |k: &str| -> Result<usize> { Ok(key(k)?.as_u64().with_context(|| k.to_string())? as usize) };
        let float = |k: &str| -> Result<f32> { Ok(key(k)?.as_f64().with_context(|| k.to_string())? as f32) };
        let first = |k: &str| -> Result<usize> {
            match key(k)? {
                Meta::Array(a) => Ok(a.first().and_then(Meta::as_u64).with_context(|| k.to_string())? as usize),
                v => Ok(v.as_u64().with_context(|| k.to_string())? as usize),
            }
        };
        let layers = int("block_count")?;
        let sliding: Vec<bool> = match key("attention.sliding_window_pattern")? {
            Meta::Array(a) => a.iter().map(|v| matches!(v, Meta::Bool(true))).collect(),
            _ => anyhow::bail!("sliding_window_pattern is not an array"),
        };
        ensure!(sliding.len() == layers, "sliding_window_pattern has {} entries", sliding.len());
        ensure!(matches!(key("loop.varying")?, Meta::Bool(false)), "a variable loop is not supported");
        let heads = first("attention.head_count")?;
        let kv_heads = first("attention.head_count_kv")?;
        let cfg = Config {
            hidden: int("embedding_length")?,
            layers,
            heads,
            kv_heads,
            head_dim: int("attention.key_length")?,
            swa_heads: heads,
            swa_kv_heads: kv_heads,
            swa_head_dim: int("attention.key_length_swa")?,
            window: int("attention.sliding_window")?,
            d_rel: int("attention.relative_length")?,
            rel_extent: int("attention.relative_extent")?,
            log_floor: float("attention.log_scale_floor")?,
            log_alpha: float("attention.log_scale_alpha")?,
            sliding,
            eps: float("attention.layer_norm_rms_epsilon")?,
            conv_kernel: int("shortconv.l_cache")?,
            expert_ff: int("expert_feed_forward_length")?,
            experts: int("expert_count")?,
            used: int("expert_used_count")?,
            route_scale: float("expert_weights_scale")?,
            qk_clip: float("attention.qk_clip")?,
            rel_clip: float("attention.relative_clip")?,
            block: int("attn_res.block_size")?,
            gate_softcap: float("activation.situ_beta")?,
            up_softcap: float("activation.situ_linear_beta")?,
            logit_softcap: float("final_logit_softcapping")?,
            loop_start: int("loop.start")?,
            loop_end: int("loop.end")?,
            passes: int("loop.count")?,
            gate_rank: int("loop.gate_rank")?,
            vocab: int("vocab_size")?,
            vocab_unpadded: int("vocab_size_unpadded")?,
        };
        cfg.check()?;
        Ok(cfg)
    }

    fn check(&self) -> Result<()> {
        ensure!(self.loop_start > 0 && self.loop_start < self.loop_end && self.loop_end <= self.layers, "invalid loop");
        ensure!(
            self.loop_start.is_multiple_of(self.block) && self.loop_end.is_multiple_of(self.block),
            "the loop must follow the blocks"
        );
        ensure!(self.passes >= 1, "at least one pass");
        Ok(())
    }

    /// (heads, kv heads, head dim) of layer `ip`.
    fn dims(&self, ip: usize) -> (usize, usize, usize) {
        if self.sliding[ip] {
            (self.swa_heads, self.swa_kv_heads, self.swa_head_dim)
        } else {
            (self.heads, self.kv_heads, self.head_dim)
        }
    }

    /// The layer visits in order: physical layer indices (the loop's layers once per pass).
    pub fn visits(&self) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.loop_start).collect();
        for _ in 0..self.passes {
            v.extend(self.loop_start..self.loop_end);
        }
        v.extend(self.loop_end..self.layers);
        v
    }
}

/// A message gate (`Inkling2LoopMessageGate`).
struct MsgGate {
    down: Vec<f32>,
    forget: Vec<f32>,
    gain: Vec<f32>,
}

struct Conv {
    /// `[channels, kernel]`, tap `j` weights the input `kernel - 1 - j` tokens back.
    w: Vec<f32>,
}

/// The convolution of a full-attention layer's keys or values: `static_w[lag * channels + c]` plus
/// the tokens' own taps from `proj` (`[heads * kernel, hidden]`), lag 0 the current token.
struct DynConv {
    static_w: Vec<f32>,
    proj: Vec<f32>,
}

enum KvConv {
    Static(Conv),
    Dynamic(DynConv),
}

struct Layer {
    sliding: bool,
    /// `[queries, hidden]`: 1 (sliding) or 3 (full); none for layer 0.
    attention_input: Option<Vec<f32>>,
    mlp_input: Vec<f32>,
    /// Sliding: `input_layernorm` in slot 0; full: the q, k, v input norms.
    norms: Vec<Vec<f32>>,
    post_attn_norm: Vec<f32>,
    q: Vec<f32>,
    q_scale: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    k_conv: KvConv,
    v_conv: KvConv,
    o_gate: Vec<f32>,
    o: Vec<f32>,
    sink: Vec<f32>,
    rel_linear: Vec<f32>,
    rel_scale: Vec<f32>,
    /// `[d_rel, extent]`
    rel_proj: Vec<f32>,
    post_attn_conv: Conv,
    post_mlp_conv: Conv,
    router: Vec<f32>,
    router_bias: Vec<f32>,
    /// `[experts, 2 * expert_ff, hidden]`, the gate rows before the up rows; kept as stored (the
    /// experts alone would be ~100 GB in f32) and dequantized an expert at a time.
    gate_up: TensorRef,
    /// `[experts, hidden, expert_ff]`
    down: TensorRef,
    /// q, k, v, mlp (loop layers only).
    msg_gates: Vec<MsgGate>,
}

pub struct Model {
    pub cfg: Config,
    embed: TensorRef,
    embed_norm: Vec<f32>,
    layers: Vec<Layer>,
    /// `[loop layers, 4, hidden]`
    message_query: Vec<f32>,
    final_query: Vec<f32>,
    norm: Vec<f32>,
    lm_head: Vec<f32>,
}

/// What a layer visit keeps for the next tokens.
#[derive(Default, Clone)]
struct VisitState {
    /// The last `kernel - 1` inputs of the key, value, post-attention and post-MLP convolutions.
    conv: [Vec<f32>; 4],
    /// `[positions, kv_heads * head_dim]`
    keys: Vec<f32>,
    values: Vec<f32>,
}

#[derive(Clone)]
pub struct State {
    visits: Vec<VisitState>,
    /// Tokens consumed.
    pub pos: usize,
}

fn tensor(w: &Weights, name: &str, numel: usize) -> Result<Vec<f32>> {
    let v = w.get(name)?.to_f32_vec();
    ensure!(v.len() == numel, "{name}: {} values, expected {numel}", v.len());
    Ok(v)
}

impl Model {
    /// From an HF checkpoint's directory (f32, bf16 or f16 safetensors).
    pub fn open(dir: &Path) -> Result<Self> {
        let cfg = Config::from_json(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
        let w = Weights::open(dir)?;
        Self::load(cfg, &w)
    }

    pub fn load(cfg: Config, w: &Weights) -> Result<Self> {
        let h = cfg.hidden;
        let k = cfg.conv_kernel;
        let mut layers = Vec::new();
        for ip in 0..cfg.layers {
            let p = |s: &str| format!("model.layers.{ip}.{s}");
            let sliding = cfg.sliding[ip];
            let (nh, nkv, hd) = cfg.dims(ip);
            let extent = if sliding { cfg.window } else { cfg.rel_extent };
            let in_loop = ip >= cfg.loop_start && ip < cfg.loop_end;
            let conv = |name: &str, c: usize| -> Result<Conv> { Ok(Conv { w: tensor(w, &p(name), c * k)? }) };
            let kv_conv = |name: &str| -> Result<KvConv> {
                if sliding {
                    Ok(KvConv::Static(conv(&format!("self_attn.{name}.sconv.conv1d.weight"), nkv * hd)?))
                } else {
                    Ok(KvConv::Dynamic(DynConv {
                        static_w: tensor(w, &p(&format!("self_attn.{name}.sconv.static_weight")), k * nkv * hd)?,
                        proj: tensor(w, &p(&format!("self_attn.{name}.sconv.weight_proj.weight")), nkv * k * h)?,
                    }))
                }
            };
            let queries = if sliding { 1 } else { 3 };
            let norms = if sliding {
                vec![tensor(w, &p("input_layernorm.weight"), h)?]
            } else {
                ["q", "k", "v"]
                    .iter()
                    .map(|n| tensor(w, &p(&format!("{n}_input_layernorm.weight")), h))
                    .collect::<Result<_>>()?
            };
            let gates = |n: &str| -> Result<MsgGate> {
                Ok(MsgGate {
                    down: tensor(w, &p(&format!("{n}_message_gate.down_proj.weight")), cfg.gate_rank * 2 * h)?,
                    forget: tensor(w, &p(&format!("{n}_message_gate.forget_gate_proj.weight")), h * cfg.gate_rank)?,
                    gain: tensor(w, &p(&format!("{n}_message_gate.message_gate_proj.weight")), h * cfg.gate_rank)?,
                })
            };
            layers.push(Layer {
                sliding,
                attention_input: if ip > 0 { Some(tensor(w, &p("attention_input.query"), queries * h)?) } else { None },
                mlp_input: tensor(w, &p("mlp_input.query"), h)?,
                norms,
                post_attn_norm: tensor(w, &p("post_attention_layernorm.weight"), h)?,
                q: tensor(w, &p("self_attn.q_proj.linear.weight"), nh * hd * h)?,
                q_scale: tensor(w, &p("self_attn.q_proj.norm.scale"), nh * hd)?,
                k: tensor(w, &p("self_attn.k_proj.linear.weight"), nkv * hd * h)?,
                v: tensor(w, &p("self_attn.v_proj.linear.weight"), nkv * hd * h)?,
                k_conv: kv_conv("k_proj")?,
                v_conv: kv_conv("v_proj")?,
                o_gate: tensor(w, &p("self_attn.o_proj.gate_proj.weight"), nh * hd * h)?,
                o: tensor(w, &p("self_attn.o_proj.linear.weight"), h * nh * hd)?,
                sink: tensor(w, &p("self_attn.sink_proj.weight"), nh * h)?,
                rel_linear: tensor(w, &p("self_attn.relative_position_bias.linear.weight"), nh * cfg.d_rel * h)?,
                rel_scale: tensor(w, &p("self_attn.relative_position_bias.norm.scale"), nh * cfg.d_rel)?,
                rel_proj: tensor(w, &p("self_attn.relative_position_bias.proj"), cfg.d_rel * extent)?,
                post_attn_conv: conv("post_attention_convolution.conv1d.weight", h)?,
                post_mlp_conv: conv("post_mlp_convolution.conv1d.weight", h)?,
                router: tensor(w, &p("mlp.gate.weight"), cfg.experts * h)?,
                router_bias: tensor(w, &p("mlp.gate.e_score_correction_bias"), cfg.experts)?,
                gate_up: experts(w.get(&p("mlp.experts.gate_up_proj"))?, cfg.experts * 2 * cfg.expert_ff * h)?,
                down: experts(w.get(&p("mlp.experts.down_proj"))?, cfg.experts * h * cfg.expert_ff)?,
                msg_gates: if in_loop {
                    ["q", "k", "v", "mlp"].iter().map(|n| gates(n)).collect::<Result<_>>()?
                } else {
                    Vec::new()
                },
            });
        }
        let lm_name =
            if w.names().any(|n| n == "lm_head.weight") { "lm_head.weight" } else { "model.embed_tokens.weight" };
        Ok(Model {
            embed: experts(w.get("model.embed_tokens.weight")?, cfg.vocab * h)?,
            embed_norm: tensor(w, "model.embed_tokens.embed_norm.weight", h)?,
            message_query: tensor(w, "model.message_input.query", (cfg.loop_end - cfg.loop_start) * 4 * h)?,
            final_query: tensor(w, "model.final_input.query", h)?,
            norm: tensor(w, "model.norm.weight", h)?,
            lm_head: w.get(lm_name)?.to_f32_vec().into_iter().take(cfg.vocab_unpadded * h).collect(),
            layers,
            cfg,
        })
    }

    /// From an `inkling2_loop` GGUF (llama.cpp's layout: the convolutions' taps are in `[channels,
    /// kernel]` order, a full layer's static taps reversed in lag; the relative bias table is
    /// `[extent, d_rel]`). The matrices are dequantized to f32 except the experts and the
    /// embeddings.
    pub fn open_gguf(path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let cfg = Config::from_gguf(&g)?;
        let t: std::collections::HashMap<&str, &TensorRef> = g.tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let get = |name: &str, numel: usize| -> Result<Vec<f32>> {
            let r = t.get(name).with_context(|| format!("missing tensor {name}"))?;
            ensure!(r.numel() == numel, "{name}: {} values, expected {numel}", r.numel());
            Ok(r.to_f32_vec())
        };
        let raw = |name: &str, numel: usize| -> Result<TensorRef> {
            experts(t.get(name).with_context(|| format!("missing tensor {name}"))?, numel)
                .with_context(|| name.to_string())
        };
        let h = cfg.hidden;
        let k = cfg.conv_kernel;
        let mut layers = Vec::new();
        let mut message_query = Vec::new();
        for ip in 0..cfg.layers {
            let p = |s: &str| format!("blk.{ip}.{s}");
            let sliding = cfg.sliding[ip];
            let (nh, nkv, hd) = cfg.dims(ip);
            let kvc = nkv * hd;
            let in_loop = ip >= cfg.loop_start && ip < cfg.loop_end;
            let conv = |name: &str, c: usize| -> Result<Conv> { Ok(Conv { w: get(&p(name), c * k)? }) };
            let kv_conv = |n: &str| -> Result<KvConv> {
                if sliding {
                    Ok(KvConv::Static(conv(&format!("attn_{n}_conv.weight"), kvc)?))
                } else {
                    // (the static taps are stored `[channels, kernel]` with the lags reversed)
                    let g = get(&p(&format!("attn_{n}_conv.weight")), kvc * k)?;
                    let mut static_w = vec![0f32; k * kvc];
                    for c in 0..kvc {
                        for lag in 0..k {
                            static_w[lag * kvc + c] = g[c * k + (k - 1 - lag)];
                        }
                    }
                    Ok(KvConv::Dynamic(DynConv {
                        static_w,
                        proj: get(&p(&format!("attn_{n}_conv_proj.weight")), nkv * k * h)?,
                    }))
                }
            };
            let queries = if sliding { 1 } else { 3 };
            let norms = if sliding {
                vec![get(&p("attn_norm.weight"), h)?]
            } else {
                ["q", "k", "v"]
                    .iter()
                    .map(|n| get(&p(&format!("attn_{n}_inp_norm.weight")), h))
                    .collect::<Result<_>>()?
            };
            let gates = |n: &str| -> Result<MsgGate> {
                Ok(MsgGate {
                    down: get(&p(&format!("loop_{n}_ctrl_down.weight")), cfg.gate_rank * 2 * h)?,
                    forget: get(&p(&format!("loop_{n}_ctrl_forget.weight")), h * cfg.gate_rank)?,
                    gain: get(&p(&format!("loop_{n}_ctrl_gain.weight")), h * cfg.gate_rank)?,
                })
            };
            // (the table is stored `[extent, d_rel]`)
            let extent = if sliding { cfg.window } else { cfg.rel_extent };
            let table = get(&p("attn_rel_bias.weight"), extent * cfg.d_rel)?;
            let mut rel_proj = vec![0f32; table.len()];
            for d in 0..extent {
                for j in 0..cfg.d_rel {
                    rel_proj[j * extent + d] = table[d * cfg.d_rel + j];
                }
            }
            if in_loop {
                message_query.extend(get(&p("loop_msg_query.weight"), 4 * h)?);
            }
            layers.push(Layer {
                sliding,
                attention_input: if ip > 0 { Some(get(&p("attn_res_query.weight"), queries * h)?) } else { None },
                mlp_input: get(&p("ffn_res_query.weight"), h)?,
                norms,
                post_attn_norm: get(&p("ffn_norm.weight"), h)?,
                q: get(&p("attn_q.weight"), nh * hd * h)?,
                q_scale: get(&p("attn_q_clip.weight"), nh * hd)?,
                k: get(&p("attn_k.weight"), kvc * h)?,
                v: get(&p("attn_v.weight"), kvc * h)?,
                k_conv: kv_conv("k")?,
                v_conv: kv_conv("v")?,
                o_gate: get(&p("attn_gate.weight"), nh * hd * h)?,
                o: get(&p("attn_output.weight"), h * nh * hd)?,
                sink: get(&p("attn_sink_proj.weight"), nh * h)?,
                rel_linear: get(&p("attn_rel.weight"), nh * cfg.d_rel * h)?,
                rel_scale: get(&p("attn_rel_clip.weight"), nh * cfg.d_rel)?,
                rel_proj,
                post_attn_conv: conv("attn_post_conv.weight", h)?,
                post_mlp_conv: conv("ffn_post_conv.weight", h)?,
                router: get(&p("ffn_gate_inp.weight"), cfg.experts * h)?,
                router_bias: get(&p("exp_probs_b.bias"), cfg.experts)?,
                gate_up: raw(&p("ffn_gate_up_exps.weight"), cfg.experts * 2 * cfg.expert_ff * h)?,
                down: raw(&p("ffn_down_exps.weight"), cfg.experts * h * cfg.expert_ff)?,
                msg_gates: if in_loop {
                    ["q", "k", "v", "ffn"].iter().map(|n| gates(n)).collect::<Result<_>>()?
                } else {
                    Vec::new()
                },
            });
        }
        let head = get("output.weight", cfg.vocab * h)?;
        Ok(Model {
            embed: raw("token_embd.weight", cfg.vocab * h)?,
            embed_norm: get("token_embd_norm.weight", h)?,
            message_query,
            final_query: get("output_res_query.weight", h)?,
            norm: get("output_norm.weight", h)?,
            lm_head: head[..cfg.vocab_unpadded * h].to_vec(),
            layers,
            cfg,
        })
    }

    pub fn new_state(&self) -> State {
        State { visits: vec![VisitState::default(); self.cfg.visits().len()], pos: 0 }
    }

    /// Runs `ids` (the next tokens of the sequence in `st`) and returns the logits of every
    /// row `[ids.len(), vocab_unpadded]`. With `trace`, each layer visit's output is pushed.
    pub fn forward(&self, st: &mut State, ids: &[u32], trace: Option<&mut Vec<Vec<f32>>>) -> Result<Vec<f32>> {
        self.forward_from(st, ids, 0, trace)
    }

    /// [`Model::forward`] with the logits of the rows from `head_from` on only (`[ids.len() - head_from, vocab_unpadded]`).
    pub fn forward_from(
        &self,
        st: &mut State,
        ids: &[u32],
        head_from: usize,
        mut trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let (h, rows) = (cfg.hidden, ids.len());
        let pos0 = st.pos;
        let mut x = vec![0f32; rows * h];
        for (r, &id) in ids.iter().enumerate() {
            ensure!((id as usize) < cfg.vocab, "token {id} is outside the vocabulary");
            let row = self.embed.row_f32(id as usize);
            rms_norm_into(&row, Some(&self.embed_norm), cfg.eps, &mut x[r * h..(r + 1) * h]);
        }
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut visit = 0usize;
        let mut run = |ip: usize,
                       x: &mut Vec<f32>,
                       blocks: &mut Vec<Vec<f32>>,
                       messages: Option<&[Vec<f32>; 4]>,
                       st: &mut State,
                       visit: &mut usize| {
            let out = self.layer(ip, x, blocks, messages, &mut st.visits[*visit], pos0);
            if ip.is_multiple_of(cfg.block) {
                blocks.push(std::mem::replace(x, out));
            } else {
                *x = out;
            }
            if let Some(t) = trace.as_deref_mut() {
                t.push(x.clone());
            }
            *visit += 1;
        };
        for ip in 0..cfg.loop_start {
            run(ip, &mut x, &mut blocks, None, st, &mut visit);
        }
        let (pre_x, pre_blocks) = (x.clone(), blocks.clone());
        for ip in cfg.loop_start..cfg.loop_end {
            run(ip, &mut x, &mut blocks, None, st, &mut visit);
        }
        for _ in 1..cfg.passes {
            // (the previous pass's blocks after the first one it added, and its output)
            let prev_blocks: Vec<Vec<f32>> = blocks[pre_blocks.len() + 1..].to_vec();
            let prev_x = x.clone();
            x = pre_x.clone();
            blocks = pre_blocks.clone();
            for ip in cfg.loop_start..cfg.loop_end {
                let q = &self.message_query[(ip - cfg.loop_start) * 4 * h..(ip - cfg.loop_start + 1) * 4 * h];
                let m = depth_mix(&prev_blocks, &prev_x, q, 4, h, rows);
                let m: [Vec<f32>; 4] = m.try_into().ok().context("four messages")?;
                run(ip, &mut x, &mut blocks, Some(&m), st, &mut visit);
            }
        }
        for ip in cfg.loop_end..cfg.layers {
            run(ip, &mut x, &mut blocks, None, st, &mut visit);
        }
        let mixed = depth_mix(&blocks, &x, &self.final_query, 1, h, rows).remove(0);
        ensure!(head_from <= rows, "head_from {head_from} is beyond the {rows} rows");
        let vu = cfg.vocab_unpadded;
        let mut out = vec![0f32; (rows - head_from) * vu];
        let mut normed = vec![0f32; h];
        for r in head_from..rows {
            rms_norm_into(&mixed[r * h..(r + 1) * h], Some(&self.norm), cfg.eps, &mut normed);
            out[(r - head_from) * vu..(r - head_from + 1) * vu].par_iter_mut().enumerate().for_each(|(v, o)| {
                let l = dot(&normed, &self.lm_head[v * h..(v + 1) * h]);
                *o = cfg.logit_softcap * (l / cfg.logit_softcap).tanh();
            });
        }
        st.pos += rows;
        Ok(out)
    }

    /// One visit of physical layer `ip`: `x` `[rows, hidden]` is the layer's input, `blocks` the
    /// states of the blocks before it, `messages` the previous pass's (q, k, v, mlp).
    fn layer(
        &self,
        ip: usize,
        x: &[f32],
        blocks: &[Vec<f32>],
        messages: Option<&[Vec<f32>; 4]>,
        vs: &mut VisitState,
        pos0: usize,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let (h, rows) = (cfg.hidden, x.len() / cfg.hidden);
        let l = &self.layers[ip];
        let block_residual = x.to_vec();
        // the attention's inputs: q, k, v (the same for a sliding layer)
        let mut inputs: [Vec<f32>; 3] = match &l.attention_input {
            None => [x.to_vec(), x.to_vec(), x.to_vec()],
            Some(q) => {
                let mut m = depth_mix(blocks, x, q, if l.sliding { 1 } else { 3 }, h, rows);
                if l.sliding {
                    let a = m.remove(0);
                    [a.clone(), a.clone(), a]
                } else {
                    let c = m.remove(2);
                    let b = m.remove(1);
                    let a = m.remove(0);
                    [a, b, c]
                }
            }
        };
        if let Some(m) = messages {
            for (j, input) in inputs.iter_mut().enumerate() {
                *input = message_gate(input, &m[j], &l.msg_gates[j], cfg.gate_rank, h, cfg.eps);
            }
        }
        // (a sliding layer has one norm, a full layer one each)
        for (j, input) in inputs.iter_mut().enumerate() {
            let w = if l.sliding { &l.norms[0] } else { &l.norms[j] };
            *input = rms_norm_rows(input, Some(w), cfg.eps, h);
        }
        let attn = self.attention(ip, &inputs, vs, pos0);
        let mut y = short_conv(&attn, &l.post_attn_conv, &mut vs.conv[2], h, cfg.conv_kernel, false);
        let residual;
        let mixed_blocks;
        let blocks_for_mlp: &[Vec<f32>] = if ip.is_multiple_of(cfg.block) {
            mixed_blocks = blocks.iter().cloned().chain(std::iter::once(block_residual.clone())).collect::<Vec<_>>();
            residual = y.clone();
            &mixed_blocks
        } else {
            for (a, b) in y.iter_mut().zip(&block_residual) {
                *a += b;
            }
            residual = y.clone();
            blocks
        };
        let mut m = depth_mix(blocks_for_mlp, &y, &l.mlp_input, 1, h, rows).remove(0);
        if let Some(msg) = messages {
            m = message_gate(&m, &msg[3], &l.msg_gates[3], cfg.gate_rank, h, cfg.eps);
        }
        let normed = rms_norm_rows(&m, Some(&l.post_attn_norm), cfg.eps, h);
        let moe = self.moe(l, &normed, rows);
        let mut out = short_conv(&moe, &l.post_mlp_conv, &mut vs.conv[3], h, cfg.conv_kernel, false);
        for (a, b) in out.iter_mut().zip(&residual) {
            *a += b;
        }
        out
    }

    /// The attention of layer `ip` on its q, k, v inputs; returns `o_proj(attn * sigmoid(gate))`.
    fn attention(&self, ip: usize, inputs: &[Vec<f32>; 3], vs: &mut VisitState, pos0: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let l = &self.layers[ip];
        let (nh, nkv, hd) = cfg.dims(ip);
        let (h, rows) = (cfg.hidden, inputs[0].len() / cfg.hidden);
        let k = cfg.conv_kernel;
        let tau = |pos: usize| -> f32 {
            if l.sliding { 1.0 } else { 1.0 + cfg.log_alpha * ((pos as f32 + 1.0) / cfg.log_floor).max(1.0).ln() }
        };
        // queries
        let mut q = linear(&inputs[0], h, &l.q, nh * hd);
        for r in 0..rows {
            for hh in 0..nh {
                let v = &mut q[(r * nh + hh) * hd..(r * nh + hh + 1) * hd];
                for (d, s) in v.iter_mut().zip(&l.q_scale[hh * hd..(hh + 1) * hd]) {
                    *d *= s;
                }
                l2_clip(v, cfg.qk_clip);
                let t = tau(pos0 + r);
                v.iter_mut().for_each(|d| *d *= t);
            }
        }
        // keys and values: the projection, the convolution (its inputs are kept for the next
        // tokens), then the clip / the norm
        let kv_c = nkv * hd;
        let mut kk = linear(&inputs[1], h, &l.k, kv_c);
        let mut vv = linear(&inputs[2], h, &l.v, kv_c);
        let kk_conv = kv_conv(&kk, &inputs[1], &l.k_conv, &mut vs.conv[0], kv_c, nkv, k, h);
        let vv_conv = kv_conv(&vv, &inputs[2], &l.v_conv, &mut vs.conv[1], kv_c, nkv, k, h);
        kk = kk_conv;
        vv = vv_conv;
        for r in 0..rows {
            for g in 0..nkv {
                l2_clip(&mut kk[(r * nkv + g) * hd..(r * nkv + g + 1) * hd], cfg.qk_clip);
                let v = &mut vv[(r * nkv + g) * hd..(r * nkv + g + 1) * hd];
                let ms = v.iter().map(|a| a * a).sum::<f32>() / hd as f32;
                let s = 1.0 / (ms + cfg.eps).sqrt();
                v.iter_mut().for_each(|a| *a *= s);
            }
        }
        vs.keys.extend_from_slice(&kk);
        vs.values.extend_from_slice(&vv);
        // the relative bias's states and the sinks
        let d_rel = cfg.d_rel;
        let mut rel = linear(&inputs[0], h, &l.rel_linear, nh * d_rel);
        for r in 0..rows {
            for hh in 0..nh {
                let v = &mut rel[(r * nh + hh) * d_rel..(r * nh + hh + 1) * d_rel];
                for (d, s) in v.iter_mut().zip(&l.rel_scale[hh * d_rel..(hh + 1) * d_rel]) {
                    *d *= s;
                }
                l2_clip(v, cfg.rel_clip);
                let t = tau(pos0 + r);
                v.iter_mut().for_each(|d| *d *= t);
            }
        }
        let sinks = linear(&inputs[0], h, &l.sink, nh);
        let extent = if l.sliding { cfg.window } else { cfg.rel_extent };
        let reach = if l.sliding { cfg.window } else { usize::MAX };
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let n_keys = vs.keys.len() / kv_c;
        let mut out = vec![0f32; rows * nh * hd];
        for r in 0..rows {
            let qpos = pos0 + r;
            let first = if reach == usize::MAX { 0 } else { (qpos + 1).saturating_sub(reach) };
            for hh in 0..nh {
                let g = hh / group;
                let qv = &q[(r * nh + hh) * hd..(r * nh + hh + 1) * hd];
                let rv = &rel[(r * nh + hh) * d_rel..(r * nh + hh + 1) * d_rel];
                let mut logits: Vec<f32> = Vec::with_capacity(qpos + 2 - first);
                for kp in first..=qpos.min(n_keys - 1) {
                    let kvec = &vs.keys[kp * kv_c + g * hd..kp * kv_c + (g + 1) * hd];
                    let mut s = dot(qv, kvec) * scale;
                    let dist = qpos - kp;
                    if dist < extent {
                        s += (0..d_rel).map(|j| rv[j] * l.rel_proj[j * extent + dist]).sum::<f32>();
                    }
                    logits.push(s);
                }
                let sink = sinks[r * nh + hh];
                let max = logits.iter().copied().fold(sink, f32::max);
                let denom: f32 = logits.iter().map(|s| (s - max).exp()).sum::<f32>() + (sink - max).exp();
                let o = &mut out[(r * nh + hh) * hd..(r * nh + hh + 1) * hd];
                for (i, s) in logits.iter().enumerate() {
                    let w = (s - max).exp() / denom;
                    let kp = first + i;
                    let vvec = &vs.values[kp * kv_c + g * hd..kp * kv_c + (g + 1) * hd];
                    for d in 0..hd {
                        o[d] += w * vvec[d];
                    }
                }
            }
        }
        // the output gate and projection
        let gate = linear(&inputs[0], h, &l.o_gate, nh * hd);
        for (o, g) in out.iter_mut().zip(&gate) {
            *o *= sigmoid(*g);
        }
        linear(&out, nh * hd, &l.o, h)
    }

    /// The mixture of experts on the normed rows: each expert is dequantized once and applied to
    /// all the rows that chose it.
    fn moe(&self, l: &Layer, x: &[f32], rows: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let (h, ff) = (cfg.hidden, cfg.expert_ff);
        let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.experts];
        for r in 0..rows {
            let xr = &x[r * h..(r + 1) * h];
            let scores: Vec<f32> = (0..cfg.experts).map(|e| sigmoid(dot(xr, &l.router[e * h..(e + 1) * h]))).collect();
            let mut order: Vec<usize> = (0..cfg.experts).collect();
            order.sort_by(|&a, &b| {
                (scores[b] + l.router_bias[b]).total_cmp(&(scores[a] + l.router_bias[a])).then(a.cmp(&b))
            });
            let chosen = &order[..cfg.used];
            let total: f32 = chosen.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20;
            for &e in chosen {
                per_expert[e].push((r, scores[e] / total * cfg.route_scale));
            }
        }
        let mut out = vec![0f32; rows * h];
        for (e, picked) in per_expert.iter().enumerate() {
            if picked.is_empty() {
                continue;
            }
            let gu = expert_matrix(&l.gate_up, e, 2 * ff, h);
            let dn = expert_matrix(&l.down, e, h, ff);
            let parts: Vec<Vec<f32>> = picked
                .par_iter()
                .map(|&(r, w)| {
                    let xr = &x[r * h..(r + 1) * h];
                    let act: Vec<f32> = (0..ff)
                        .map(|i| {
                            let gate = dot(xr, &gu[i * h..(i + 1) * h]);
                            let up = dot(xr, &gu[(ff + i) * h..(ff + i + 1) * h]);
                            cfg.gate_softcap
                                * (gate / cfg.gate_softcap).tanh()
                                * sigmoid(gate)
                                * (cfg.up_softcap * (up / cfg.up_softcap).tanh())
                        })
                        .collect();
                    (0..h).map(|o| w * dot(&act, &dn[o * ff..(o + 1) * ff])).collect()
                })
                .collect();
            for (&(r, _), part) in picked.iter().zip(&parts) {
                for (o, v) in out[r * h..(r + 1) * h].iter_mut().zip(part) {
                    *o += v;
                }
            }
        }
        out
    }
}

/// Expert `e` of a `[experts, rows, cols]` tensor as f32.
fn expert_matrix(t: &TensorRef, e: usize, rows: usize, cols: usize) -> Vec<f32> {
    let row = t.dtype.bytes_for(cols);
    dequantize(t.dtype, &t.bytes()[e * rows * row..(e + 1) * rows * row], rows * cols)
}

fn experts(t: &TensorRef, numel: usize) -> Result<TensorRef> {
    ensure!(t.numel() == numel, "{} values, expected {numel}", t.numel());
    Ok(t.clone())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The inner product, in eight running sums (so that it vectorizes).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// `x [rows, n_in] · wᵀ` for `w [n_out, n_in]`.
fn linear(x: &[f32], n_in: usize, w: &[f32], n_out: usize) -> Vec<f32> {
    let rows = x.len() / n_in;
    let mut out = vec![0f32; rows * n_out];
    for r in 0..rows {
        let xr = &x[r * n_in..(r + 1) * n_in];
        out[r * n_out..(r + 1) * n_out]
            .par_iter_mut()
            .enumerate()
            .for_each(|(o, y)| *y = dot(xr, &w[o * n_in..(o + 1) * n_in]));
    }
    out
}

/// `x / sqrt(mean(x²) + eps)`, times `w` when given (HF's weight, not `1 + w`).
fn rms_norm_into(x: &[f32], w: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|a| a * a).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    for (i, o) in out.iter_mut().enumerate() {
        *o = x[i] * s * w.map_or(1.0, |w| w[i]);
    }
}

fn rms_norm_rows(x: &[f32], w: Option<&[f32]>, eps: f32, width: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (xr, or) in x.chunks(width).zip(out.chunks_mut(width)) {
        rms_norm_into(xr, w, eps, or);
    }
    out
}

/// Scales `v` down to an L2 norm of at most `threshold`.
fn l2_clip(v: &mut [f32], threshold: f32) {
    let norm = v.iter().map(|a| a * a).sum::<f32>().sqrt();
    let s = (threshold / (norm + 1e-6)).min(1.0);
    v.iter_mut().for_each(|a| *a *= s);
}

/// Attention over the depth: for each row, the unweighted-RMS-normed `blocks` and `x` are the keys
/// and values, each of the `n` learned queries (`queries` `[n, h]`) takes their softmax-weighted
/// sum (scores scaled by `1 / sqrt(h)`). Returns `n` tensors of `[rows, h]`.
fn depth_mix(blocks: &[Vec<f32>], x: &[f32], queries: &[f32], n: usize, h: usize, rows: usize) -> Vec<Vec<f32>> {
    let mut out = vec![vec![0f32; rows * h]; n];
    let eps = 1e-6;
    let scale = (h as f32).powf(-0.5);
    for r in 0..rows {
        let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
        for b in blocks.iter().map(|b| &b[r * h..(r + 1) * h]).chain(std::iter::once(&x[r * h..(r + 1) * h])) {
            let mut s = vec![0f32; h];
            rms_norm_into(b, None, eps, &mut s);
            states.push(s);
        }
        for j in 0..n {
            let q = &queries[j * h..(j + 1) * h];
            let scores: Vec<f32> = states.iter().map(|s| dot(s, q) * scale).collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = ex.iter().sum();
            let o = &mut out[j][r * h..(r + 1) * h];
            for (s, e) in states.iter().zip(&ex) {
                for d in 0..h {
                    o[d] += e / sum * s[d];
                }
            }
        }
    }
    out
}

/// `(1 - forget) * x + gain * m` with both gates from `[norm(x); norm(m)]`.
fn message_gate(x: &[f32], m: &[f32], g: &MsgGate, rank: usize, h: usize, _eps: f32) -> Vec<f32> {
    let rows = x.len() / h;
    let mut out = vec![0f32; x.len()];
    let mut cat = vec![0f32; 2 * h];
    for r in 0..rows {
        let (xr, mr) = (&x[r * h..(r + 1) * h], &m[r * h..(r + 1) * h]);
        rms_norm_into(xr, None, 1e-6, &mut cat[..h]);
        rms_norm_into(mr, None, 1e-6, &mut cat[h..]);
        let gate: Vec<f32> = (0..rank).map(|i| dot(&cat, &g.down[i * 2 * h..(i + 1) * 2 * h])).collect();
        for d in 0..h {
            let forget = dot(&gate, &g.forget[d * rank..(d + 1) * rank]).tanh();
            let gain = dot(&gate, &g.gain[d * rank..(d + 1) * rank]).tanh();
            out[r * h + d] = (1.0 - forget) * xr[d] + gain * mr[d];
        }
    }
    out
}

/// A depthwise causal convolution of `kernel` taps with a residual: `(conv(x) + x) / sqrt(kernel + 1)`.
/// `hist` keeps the last `kernel - 1` inputs (`[kernel - 1, channels]`, oldest first).
fn short_conv(x: &[f32], c: &Conv, hist: &mut Vec<f32>, channels: usize, kernel: usize, _dyn: bool) -> Vec<f32> {
    let rows = x.len() / channels;
    if hist.is_empty() {
        *hist = vec![0f32; (kernel - 1) * channels];
    }
    let at = |t: isize, ch: usize, hist: &[f32]| -> f32 {
        // token t of this call (negative: the history, -1 the latest of it)
        if t >= 0 { x[t as usize * channels + ch] } else { hist[((kernel as isize - 1) + t) as usize * channels + ch] }
    };
    let mut out = vec![0f32; x.len()];
    for t in 0..rows {
        for ch in 0..channels {
            let mut s = 0.0;
            for j in 0..kernel {
                // tap j weights the input kernel - 1 - j tokens back
                s += c.w[ch * kernel + j] * at(t as isize - (kernel as isize - 1 - j as isize), ch, hist);
            }
            out[t * channels + ch] = (s + x[t * channels + ch]) / ((kernel + 1) as f32).sqrt();
        }
    }
    update_history(x, hist, channels, kernel);
    out
}

fn update_history(x: &[f32], hist: &mut [f32], channels: usize, kernel: usize) {
    let rows = x.len() / channels;
    let keep = kernel - 1;
    let mut new = vec![0f32; keep * channels];
    for i in 0..keep {
        // the i-th of the last `keep` inputs overall
        let t = rows as isize - keep as isize + i as isize;
        for ch in 0..channels {
            new[i * channels + ch] = if t >= 0 {
                x[t as usize * channels + ch]
            } else {
                hist[((keep as isize) + t) as usize * channels + ch]
            };
        }
    }
    hist.copy_from_slice(&new);
}

/// The key / value convolution: static taps (a sliding layer) or static plus per-token taps from
/// `dyn_in` (a full layer).
#[allow(clippy::too_many_arguments)]
fn kv_conv(
    x: &[f32],
    dyn_in: &[f32],
    conv: &KvConv,
    hist: &mut Vec<f32>,
    channels: usize,
    heads: usize,
    kernel: usize,
    h: usize,
) -> Vec<f32> {
    match conv {
        KvConv::Static(c) => short_conv(x, c, hist, channels, kernel, false),
        KvConv::Dynamic(d) => {
            let rows = x.len() / channels;
            if hist.is_empty() {
                *hist = vec![0f32; (kernel - 1) * channels];
            }
            let per_head = channels / heads;
            let taps = linear(dyn_in, h, &d.proj, heads * kernel);
            let mut out = vec![0f32; x.len()];
            for t in 0..rows {
                for ch in 0..channels {
                    let head = ch / per_head;
                    let mut s = 0.0;
                    for lag in 0..kernel {
                        let tt = t as isize - lag as isize;
                        let v = if tt >= 0 {
                            x[tt as usize * channels + ch]
                        } else {
                            hist[((kernel as isize - 1) + tt) as usize * channels + ch]
                        };
                        s += v * (d.static_w[lag * channels + ch] + taps[t * heads * kernel + head * kernel + lag]);
                    }
                    out[t * channels + ch] = (s + x[t * channels + ch]) / ((2 * kernel + 1) as f32).sqrt();
                }
            }
            update_history(x, hist, channels, kernel);
            out
        }
    }
}
