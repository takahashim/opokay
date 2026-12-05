//! The `qwen35` configuration, from an HF `config.json` or from GGUF metadata.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use opokay_core::gguf::{Gguf, Value as Meta};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet (linear attention).
    Linear,
    /// Gated attention with a KV cache.
    Full,
}

/// How the value heads of the Gated DeltaNet layers are ordered relative to the key heads.
///
/// There are `num_v_heads = ratio * num_k_heads` value heads and every key head serves
/// `ratio` of them. The HF checkpoint keeps them *grouped* (value head `h` uses key head
/// `h / ratio`); llama.cpp's converter reorders them to *tiled* order (key head `h % num_k`)
/// when `ratio > 1`, so a GGUF file is tiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VOrder {
    Grouped,
    Tiled,
}

/// The mixture of experts in place of each layer's MLP (`qwen35moe`): a router picks `used`
/// of `experts` per token, whose outputs are summed with the router's weights (a softmax
/// over the ones picked), plus a shared expert scaled by a sigmoid gate of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Moe {
    pub experts: usize,
    pub used: usize,
    /// Intermediate size of each expert, and of the shared expert.
    pub expert_ff: usize,
    pub shared_ff: usize,
}

/// What Gemma 4 (GGUF `gemma4`) has besides the fields of [`Config`], whose attention fields
/// (`num_kv_heads`, `head_dim`, `rotary_dim`, `rope_theta`) are then its sliding-window
/// layers'. Every layer is an attention layer ([`LayerKind::Full`] in `layers`); those with
/// `sliding[i]` attend to the last `window` positions only. The other ("global") layers have
/// heads of `global_head_dim`, `global_kv_heads` of them, whose values are their keys'
/// projection (`attention_k_eq_v`), and a RoPE of `global_rope_theta` over the head with
/// `rope_factors` dividing its frequencies (1e30 for the pairs left unrotated). The MLP and the
/// experts ([`Config::moe`]; 26B-A4B) run side by side in every layer, with GELU; without
/// experts (12B, 31B, E2B, E4B) a layer has the MLP alone.
#[derive(Debug, Clone)]
pub struct Gemma4 {
    pub sliding: Vec<bool>,
    pub window: usize,
    pub global_head_dim: usize,
    pub global_kv_heads: usize,
    pub global_rope_theta: f64,
    pub rope_factors: Vec<f32>,
    /// `c * tanh(logits / c)`.
    pub logit_softcap: f32,
    /// Layers `kv_layers..` have no K and V of their own (E2B, E4B): each reads those of
    /// [`Gemma4::kv_source`]. The number of layers when every layer has its own.
    pub kv_layers: usize,
    /// The chat template opens the model's turn with an empty thought channel when thinking is
    /// off (26B-A4B's does, E4B's does not; true without a template).
    pub empty_thought: bool,
    /// Width of a layer's per-layer input (E2B, E4B): a row of `per_layer_token_embd` holds
    /// one for every layer. 0 without.
    pub per_layer_dim: usize,
}

impl Gemma4 {
    /// The layer whose K and V layer `i` attends to: itself, or for a layer without its own the
    /// last one with its own of the same kind (sliding-window or global), as llama.cpp's
    /// `kv_source_impl`.
    pub fn kv_source(&self, i: usize) -> usize {
        if i < self.kv_layers { i } else { self.kv_layers - if self.sliding[i] { 2 } else { 1 } }
    }
}

/// The Gated DeltaNet layers' shape (Qwen3.5's [`LayerKind::Linear`] layers).
#[derive(Debug, Clone)]
pub struct DeltaNet {
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_kernel: usize,
    pub v_order: VOrder,
}

impl DeltaNet {
    /// Channels of the depthwise convolution: q, k and v concatenated.
    pub fn conv_dim(&self) -> usize {
        2 * self.k_heads * self.k_dim + self.v_heads * self.v_dim
    }

    /// The key head that value head `h` uses.
    pub fn key_head(&self, h: usize) -> usize {
        match self.v_order {
            VOrder::Grouped => h / (self.v_heads / self.k_heads),
            VOrder::Tiled => h % self.k_heads,
        }
    }

    /// Values of a sequence's convolution state (the last `conv_kernel - 1` inputs) in a layer.
    pub fn conv_state(&self) -> usize {
        self.conv_dim() * (self.conv_kernel - 1)
    }

    /// Values of a sequence's recurrent state in a layer.
    pub fn rec_state(&self) -> usize {
        self.v_heads * self.k_dim * self.v_dim
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.v_heads.is_multiple_of(self.k_heads), "value heads must be a multiple of key heads");
        ensure!(self.conv_kernel >= 1, "conv kernel must be positive");
        Ok(())
    }
}

/// The architecture, with what only it has.
#[derive(Debug, Clone)]
pub enum Family {
    /// Qwen3.5 (`qwen35`, `qwen35moe`): Gated DeltaNet layers and gated attention ones.
    Qwen35(DeltaNet),
    /// Qwen2 (`model_type: "qwen2"`): every layer is a plain attention layer (no output gate, no
    /// q/k norms, a bias on q, k and v) and an MLP, with the norms' weights used as they are (not
    /// as `1 + w`). `system` is what the chat template puts in a system turn when the
    /// conversation has none ([`Config::from_hf_dir`] reads it from the checkpoint's template).
    Qwen2 { system: Option<&'static str> },
    /// Gemma 4.
    Gemma4(Gemma4),
}

#[derive(Debug, Clone)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub layers: Vec<LayerKind>,
    // Attention.
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Leading dimensions of each head that RoPE rotates.
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub tie_embeddings: bool,
    /// Experts in place of the MLPs (`intermediate_size` is then unused), or beside them
    /// (Gemma 4).
    pub moe: Option<Moe>,
    pub family: Family,
}

impl Config {
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// The DeltaNet layers' shape (Qwen3.5).
    pub fn deltanet(&self) -> Option<&DeltaNet> {
        match &self.family {
            Family::Qwen35(d) => Some(d),
            _ => None,
        }
    }

    /// What Gemma 4 has besides the common fields.
    pub fn gemma(&self) -> Option<&Gemma4> {
        match &self.family {
            Family::Gemma4(g) => Some(g),
            _ => None,
        }
    }

    /// The architecture is Qwen2's.
    pub fn is_qwen2(&self) -> bool {
        matches!(self.family, Family::Qwen2 { .. })
    }

    /// Values of a sequence's convolution and recurrent states in a DeltaNet layer (none
    /// without such layers).
    pub fn state_sizes(&self) -> (usize, usize) {
        self.deltanet().map_or((0, 0), |d| (d.conv_state(), d.rec_state()))
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.num_heads.is_multiple_of(self.num_kv_heads), "heads must be a multiple of KV heads");
        ensure!(self.rotary_dim <= self.head_dim && self.rotary_dim.is_multiple_of(2), "bad rotary_dim");
        if let Some(d) = self.deltanet() {
            d.validate()?;
        }
        ensure!(
            self.layers.iter().all(|k| *k == LayerKind::Full) || self.deltanet().is_some(),
            "DeltaNet layers without their shape"
        );
        if let Some(m) = self.moe {
            ensure!(m.used >= 1 && m.used <= m.experts, "bad expert counts {m:?}");
        }
        Ok(())
    }

    /// From an HF checkpoint's directory: its `config.json`, and for Qwen2 the default system prompt
    /// of its chat template (`tokenizer_config.json`'s `chat_template`, or `chat_template.jinja`;
    /// a template with none gives no system turn, and a checkpoint with no template, such as a
    /// merged fine-tune, Qwen2.5's).
    pub fn from_hf_dir(dir: &Path) -> Result<Self> {
        let mut cfg =
            Self::from_hf_json(&std::fs::read_to_string(dir.join("config.json")).context("reading config.json")?)?;
        if let Family::Qwen2 { system } = &mut cfg.family {
            let from_config = std::fs::read_to_string(dir.join("tokenizer_config.json"))
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .and_then(|v| match v.get("chat_template")? {
                    Value::String(s) => Some(s.clone()),
                    // (named templates: the default one)
                    Value::Array(l) => l
                        .iter()
                        .find(|t| t.get("name").and_then(Value::as_str) == Some("default"))
                        .and_then(|t| t.get("template")?.as_str().map(str::to_string)),
                    _ => None,
                });
            let template = from_config.or_else(|| std::fs::read_to_string(dir.join("chat_template.jinja")).ok());
            if let Some(t) = template {
                *system = crate::chat::qwen2_default_system(&t);
            }
        }
        Ok(cfg)
    }

    /// From an HF `config.json` (`text_config` of a `Qwen3_5ForConditionalGeneration`, or a
    /// text-only config).
    pub fn from_hf_json(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text).context("parsing config.json")?;
        if root.get("model_type").and_then(Value::as_str) == Some("qwen2") {
            return Self::from_hf_qwen2(&root);
        }
        let t = root.get("text_config").unwrap_or(&root);
        let u = |k: &str| -> Result<usize> {
            t.get(k).and_then(Value::as_u64).map(|v| v as usize).with_context(|| format!("config.json: {k} missing"))
        };
        let kinds = t.get("layer_types").and_then(Value::as_array).context("config.json: layer_types missing")?;
        let layers = kinds
            .iter()
            .map(|k| match k.as_str() {
                Some("linear_attention") => Ok(LayerKind::Linear),
                Some("full_attention") => Ok(LayerKind::Full),
                other => bail!("unknown layer type {other:?}"),
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(layers.len() == u("num_hidden_layers")?, "layer_types and num_hidden_layers differ");
        let rope = t.get("rope_parameters").context("config.json: rope_parameters missing")?;
        let head_dim = u("head_dim")?;
        let factor = rope.get("partial_rotary_factor").and_then(Value::as_f64).unwrap_or(1.0);
        let tie = t.get("tie_word_embeddings").or_else(|| root.get("tie_word_embeddings"));
        let moe = match t.get("num_experts").and_then(Value::as_u64) {
            Some(experts) => Some(Moe {
                experts: experts as usize,
                used: u("num_experts_per_tok")?,
                expert_ff: u("moe_intermediate_size")?,
                shared_ff: u("shared_expert_intermediate_size")?,
            }),
            None => None,
        };
        let cfg = Config {
            hidden_size: u("hidden_size")?,
            intermediate_size: if moe.is_some() { 0 } else { u("intermediate_size")? },
            vocab_size: u("vocab_size")?,
            rms_norm_eps: t.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            layers,
            num_heads: u("num_attention_heads")?,
            num_kv_heads: u("num_key_value_heads")?,
            head_dim,
            rotary_dim: (head_dim as f64 * factor) as usize,
            rope_theta: rope.get("rope_theta").and_then(Value::as_f64).context("rope_theta missing")?,
            tie_embeddings: tie.and_then(Value::as_bool).unwrap_or(false),
            moe,
            family: Family::Qwen35(DeltaNet {
                k_heads: u("linear_num_key_heads")?,
                v_heads: u("linear_num_value_heads")?,
                k_dim: u("linear_key_head_dim")?,
                v_dim: u("linear_value_head_dim")?,
                conv_kernel: u("linear_conv_kernel_dim")?,
                v_order: VOrder::Grouped,
            }),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// From the `config.json` of a `Qwen2ForCausalLM` (Qwen2.5): GQA attention with a bias on
    /// q, k and v, RoPE over the whole head, SwiGLU. Sliding-window attention is refused.
    fn from_hf_qwen2(t: &Value) -> Result<Self> {
        let u = |k: &str| -> Result<usize> {
            t.get(k).and_then(Value::as_u64).map(|v| v as usize).with_context(|| format!("config.json: {k} missing"))
        };
        ensure!(
            !t.get("use_sliding_window").and_then(Value::as_bool).unwrap_or(false),
            "Qwen2 with use_sliding_window is not supported"
        );
        if let Some(act) = t.get("hidden_act").and_then(Value::as_str) {
            ensure!(act == "silu", "hidden_act {act:?} is not supported (expected silu)");
        }
        let rope_scaling = t.get("rope_scaling").filter(|v| !v.is_null());
        let rope_params = t.get("rope_parameters").filter(|v| !v.is_null());
        for r in rope_scaling.into_iter().chain(rope_params) {
            let kind = r.get("rope_type").or_else(|| r.get("type")).and_then(Value::as_str).unwrap_or("default");
            ensure!(kind == "default", "rope scaling {kind:?} is not supported");
        }
        let rope_theta = t
            .get("rope_theta")
            .or_else(|| rope_params.and_then(|r| r.get("rope_theta")))
            .and_then(Value::as_f64)
            .context("config.json: rope_theta missing")?;
        let heads = u("num_attention_heads")?;
        let hidden = u("hidden_size")?;
        let head_dim = match t.get("head_dim").and_then(Value::as_u64) {
            Some(d) => d as usize,
            None => {
                ensure!(hidden.is_multiple_of(heads), "hidden_size is not a multiple of the heads");
                hidden / heads
            }
        };
        let cfg = Config {
            hidden_size: hidden,
            intermediate_size: u("intermediate_size")?,
            vocab_size: u("vocab_size")?,
            rms_norm_eps: t.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            layers: vec![LayerKind::Full; u("num_hidden_layers")?],
            num_heads: heads,
            num_kv_heads: u("num_key_value_heads")?,
            head_dim,
            rotary_dim: head_dim,
            rope_theta,
            tie_embeddings: t.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false),
            moe: None,
            family: Family::Qwen2 { system: Some(crate::chat::QWEN2_SYSTEM) },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// From the `qwen35.*` (or `qwen35moe.*`) metadata of a GGUF file. The MTP layer
    /// (`nextn_predict_layers`) counts in `block_count` but is not part of the model proper.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.meta.get("general.architecture").and_then(Meta::as_str).unwrap_or("");
        match arch {
            "gemma4" => return Self::from_gguf_gemma4(g),
            "qwen2" => return Self::from_gguf_qwen2(g),
            _ => {}
        }
        ensure!(
            arch == "qwen35" || arch == "qwen35moe",
            "GGUF architecture {arch:?} is not supported (expected qwen35, qwen35moe, qwen2 or gemma4)"
        );
        let m = ArchMeta { g, arch };
        let (num, u) = (|k: &str| m.num(k), |k: &str| m.usize(k));
        let nextn = num("nextn_predict_layers").unwrap_or(0.0) as usize;
        let n_layers = u("block_count")? - nextn;
        let interval = u("full_attention_interval")?;
        let layers = (0..n_layers)
            .map(|i| if (i + 1).is_multiple_of(interval) { LayerKind::Full } else { LayerKind::Linear })
            .collect();
        let embd = gguf_tensor(g, "token_embd.weight").context("token_embd.weight missing")?;
        let v_heads = u("ssm.time_step_rank")?;
        let moe = if arch == "qwen35moe" {
            Some(Moe {
                experts: u("expert_count")?,
                used: u("expert_used_count")?,
                expert_ff: u("expert_feed_forward_length")?,
                shared_ff: u("expert_shared_feed_forward_length")?,
            })
        } else {
            None
        };
        let cfg = Config {
            hidden_size: u("embedding_length")?,
            intermediate_size: if moe.is_some() { 0 } else { u("feed_forward_length")? },
            vocab_size: embd.shape[0],
            rms_norm_eps: num("attention.layer_norm_rms_epsilon")? as f32,
            layers,
            num_heads: u("attention.head_count")?,
            num_kv_heads: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            rotary_dim: u("rope.dimension_count")?,
            rope_theta: num("rope.freq_base")?,
            tie_embeddings: gguf_tensor(g, "output.weight").is_none(),
            moe,
            family: Family::Qwen35(DeltaNet {
                k_heads: u("ssm.group_count")?,
                v_heads,
                k_dim: u("ssm.state_size")?,
                v_dim: u("ssm.inner_size")? / v_heads,
                conv_kernel: u("ssm.conv_kernel")?,
                v_order: VOrder::Tiled,
            }),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// From the `qwen2.*` metadata of a GGUF file (`opokay convert`'s, or llama.cpp's converter's,
    /// of a `Qwen2ForCausalLM`): the model [`Config::from_hf_qwen2`] reads from `config.json`.
    /// The default system prompt comes from the file's chat template, as `from_hf_dir` takes it
    /// from the checkpoint's (none in the file: Qwen2.5's).
    fn from_gguf_qwen2(g: &Gguf) -> Result<Self> {
        let m = ArchMeta { g, arch: "qwen2" };
        let (num, u) = (|k: &str| m.num(k), |k: &str| m.usize(k));
        if let Some(kind) = g.meta.get("qwen2.rope.scaling.type").and_then(Meta::as_str) {
            ensure!(kind == "none", "rope scaling {kind:?} is not supported");
        }
        // (`qwen2.attention.sliding_window` is not looked at: llama.cpp's converter does not write it
        // for Qwen2, and its `qwen2` model, which this one follows, attends to every position)
        let tensor = |name: &str| gguf_tensor(g, name);
        let embd = tensor("token_embd.weight").context("token_embd.weight missing")?;
        let (hidden, heads) = (u("embedding_length")?, u("attention.head_count")?);
        let head_dim = match num("attention.key_length") {
            Ok(d) => d as usize,
            Err(_) => {
                ensure!(hidden.is_multiple_of(heads), "embedding_length is not a multiple of the heads");
                hidden / heads
            }
        };
        let qwen2_system = match g.meta.get("tokenizer.chat_template").and_then(Meta::as_str) {
            Some(t) => crate::chat::qwen2_default_system(t),
            None => Some(crate::chat::QWEN2_SYSTEM),
        };
        let cfg = Config {
            hidden_size: hidden,
            intermediate_size: u("feed_forward_length")?,
            vocab_size: embd.shape[0],
            rms_norm_eps: num("attention.layer_norm_rms_epsilon")? as f32,
            layers: vec![LayerKind::Full; u("block_count")?],
            num_heads: heads,
            num_kv_heads: u("attention.head_count_kv")?,
            head_dim,
            rotary_dim: head_dim,
            // (llama.cpp's default when the file names none)
            rope_theta: num("rope.freq_base").unwrap_or(10000.0),
            tie_embeddings: tensor("output.weight").is_none(),
            moe: None,
            family: Family::Qwen2 { system: qwen2_system },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// From the `gemma4.*` metadata of a GGUF file (and its `rope_freqs.weight`): the 26B-A4B's
    /// kind (experts in every layer) and the E2B's and E4B's (a dense MLP, per-layer inputs, and
    /// the last layers reading the KV of earlier ones).
    fn from_gguf_gemma4(g: &Gguf) -> Result<Self> {
        let m = ArchMeta { g, arch: "gemma4" };
        let (num, u, list) = (|k: &str| m.num(k), |k: &str| m.usize(k), |k: &str| m.list(k));
        let n = u("block_count")?;
        let sliding: Vec<bool> = list("attention.sliding_window_pattern")?.iter().map(|&v| v != 0.0).collect();
        ensure!(sliding.len() == n, "gemma4.attention.sliding_window_pattern has {} entries", sliding.len());
        // (E2B, E4B: the last layers read the K and V of the last two that have their own)
        let shared = num("attention.shared_kv_layers").unwrap_or(0.0) as usize;
        ensure!(shared < n, "gemma4.attention.shared_kv_layers is {shared} of {n} layers");
        let kv_layers = n - shared;
        ensure!(
            shared == 0 || (kv_layers >= 2 && sliding[kv_layers - 2] && !sliding[kv_layers - 1]),
            "Gemma 4's shared KV layers need a sliding-window layer and a global one before them"
        );
        let per_layer_dim = num("embedding_length_per_layer_input").unwrap_or(0.0) as usize;
        // (one count for every layer, or one per layer)
        let mut kv_heads = list("attention.head_count_kv")?;
        if kv_heads.len() == 1 {
            kv_heads = vec![kv_heads[0]; n];
        }
        ensure!(kv_heads.len() == n, "gemma4.attention.head_count_kv is not per layer");
        let swa_kv = (0..n).find(|&i| sliding[i]).map(|i| kv_heads[i] as usize).context("no sliding-window layer")?;
        let glob_kv = (0..n).find(|&i| !sliding[i]).map_or(swa_kv, |i| kv_heads[i] as usize);
        let tensor = |name: &str| gguf_tensor(g, name);
        let embd = tensor("token_embd.weight").context("token_embd.weight missing")?;
        let global_head_dim = u("attention.key_length")?;
        let rope_factors = match tensor("rope_freqs.weight") {
            Some(t) => t.to_f32_vec(),
            None => vec![1.0; global_head_dim / 2],
        };
        ensure!(rope_factors.len() == global_head_dim / 2, "rope_freqs.weight has {} entries", rope_factors.len());
        let has_experts = tensor("blk.0.ffn_gate_inp.weight").is_some();
        ensure!(
            per_layer_dim == 0 || tensor("per_layer_token_embd.weight").is_some(),
            "per_layer_token_embd.weight missing"
        );
        let moe = match has_experts {
            true => Some(Moe {
                experts: u("expert_count")?,
                used: u("expert_used_count")?,
                expert_ff: u("expert_feed_forward_length")?,
                shared_ff: 0,
            }),
            false => None,
        };
        let cfg = Config {
            hidden_size: u("embedding_length")?,
            intermediate_size: u("feed_forward_length")?,
            vocab_size: embd.shape[0],
            rms_norm_eps: num("attention.layer_norm_rms_epsilon")? as f32,
            layers: vec![LayerKind::Full; n],
            num_heads: u("attention.head_count")?,
            num_kv_heads: swa_kv,
            head_dim: u("attention.key_length_swa")?,
            rotary_dim: u("rope.dimension_count_swa")?,
            rope_theta: num("rope.freq_base_swa")?,
            tie_embeddings: tensor("output.weight").is_none(),
            moe,
            family: Family::Gemma4(Gemma4 {
                sliding,
                window: u("attention.sliding_window")?,
                global_head_dim,
                global_kv_heads: glob_kv,
                global_rope_theta: num("rope.freq_base")?,
                rope_factors,
                logit_softcap: num("final_logit_softcapping").unwrap_or(0.0) as f32,
                kv_layers,
                per_layer_dim,
                empty_thought: g
                    .meta
                    .get("tokenizer.chat_template")
                    .and_then(Meta::as_str)
                    .is_none_or(crate::chat::gemma4_empty_thought),
            }),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// The attention of layer `i`: (KV heads, head size, sliding window if any).
    pub fn attention_of(&self, i: usize) -> (usize, usize, Option<usize>) {
        match self.gemma() {
            Some(g) if !g.sliding[i] => (g.global_kv_heads, g.global_head_dim, None),
            Some(g) => (self.num_kv_heads, self.head_dim, Some(g.window)),
            None => (self.num_kv_heads, self.head_dim, None),
        }
    }

    /// Attention layers that keep K and V in the arena: the full-attention layers, or for Gemma 4
    /// those with their own ([`Gemma4::kv_layers`]).
    pub fn kv_arenas(&self) -> usize {
        match self.gemma() {
            Some(g) => g.kv_layers,
            None => self.layers.iter().filter(|k| **k == LayerKind::Full).count(),
        }
    }

    /// Values per position of the KV arena (the widest layer's: Gemma 4's layers differ).
    pub fn kv_dim(&self) -> usize {
        (0..self.layers.len())
            .map(|i| self.attention_of(i))
            .map(|(h, d, _)| h * d)
            .max()
            .unwrap_or(0)
            .max(self.num_kv_heads * self.head_dim)
    }
}

/// A GGUF file's tensor by name.
fn gguf_tensor<'a>(g: &'a Gguf, name: &str) -> Option<&'a opokay_core::TensorRef> {
    g.tensors.iter().find(|(t, _)| t == name).map(|(_, t)| t)
}

/// A GGUF file's metadata under an architecture's prefix (`qwen35.`, `qwen2.`, `gemma4.`).
struct ArchMeta<'a> {
    g: &'a Gguf,
    arch: &'a str,
}

impl ArchMeta<'_> {
    fn get(&self, k: &str) -> Result<&Meta> {
        let arch = self.arch;
        self.g.meta.get(&format!("{arch}.{k}")).with_context(|| format!("GGUF metadata {arch}.{k} missing"))
    }

    fn num(&self, k: &str) -> Result<f64> {
        self.get(k)?.as_f64().with_context(|| format!("{}.{k} is not a number", self.arch))
    }

    fn usize(&self, k: &str) -> Result<usize> {
        self.num(k).map(|v| v as usize)
    }

    /// A per-layer array (booleans as 0 and 1), or one value as an array of one.
    fn list(&self, k: &str) -> Result<Vec<f64>> {
        Ok(match self.get(k)? {
            Meta::Array(v) => v
                .iter()
                .map(|x| match x {
                    Meta::Bool(b) => *b as u8 as f64,
                    x => x.as_f64().unwrap_or(0.0),
                })
                .collect(),
            v => vec![v.as_f64().unwrap_or(0.0)],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Gemma4;

    /// E4B: 42 layers, a global one after every 5 sliding-window ones, the last 18 without K and
    /// V. Those read layer 22's (sliding-window) or layer 23's (global), as llama.cpp's
    /// `kv_source_impl`.
    #[test]
    fn gemma4_shared_layers_read_the_last_kv_of_their_kind() {
        let g = Gemma4 {
            sliding: (0..42).map(|i| i % 6 != 5).collect(),
            window: 512,
            global_head_dim: 512,
            global_kv_heads: 2,
            global_rope_theta: 1e6,
            rope_factors: Vec::new(),
            logit_softcap: 30.0,
            kv_layers: 24,
            per_layer_dim: 256,
            empty_thought: false,
        };
        assert!((0..24).all(|i| g.kv_source(i) == i));
        assert_eq!([24, 28, 40].map(|i| g.kv_source(i)), [22; 3]);
        assert_eq!([29, 35, 41].map(|i| g.kv_source(i)), [23; 3]);
    }
}
