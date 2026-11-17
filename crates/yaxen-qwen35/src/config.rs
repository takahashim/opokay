//! The `qwen35` configuration, from an HF `config.json` or from GGUF metadata.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use yaxen_model::gguf::{Gguf, Value as Meta};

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

#[derive(Debug, Clone)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub layers: Vec<LayerKind>,
    // Gated attention.
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Leading dimensions of each head that RoPE rotates.
    pub rotary_dim: usize,
    pub rope_theta: f64,
    // Gated DeltaNet.
    pub lin_k_heads: usize,
    pub lin_v_heads: usize,
    pub lin_k_dim: usize,
    pub lin_v_dim: usize,
    pub conv_kernel: usize,
    pub tie_embeddings: bool,
    pub v_order: VOrder,
    /// Experts in place of the MLPs (`intermediate_size` is then unused).
    pub moe: Option<Moe>,
}

impl Config {
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Channels of the depthwise convolution: q, k and v concatenated.
    pub fn conv_dim(&self) -> usize {
        2 * self.lin_k_heads * self.lin_k_dim + self.lin_v_heads * self.lin_v_dim
    }

    /// The key head that value head `h` uses.
    pub fn key_head(&self, h: usize) -> usize {
        match self.v_order {
            VOrder::Grouped => h / (self.lin_v_heads / self.lin_k_heads),
            VOrder::Tiled => h % self.lin_k_heads,
        }
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.lin_v_heads.is_multiple_of(self.lin_k_heads), "value heads must be a multiple of key heads");
        ensure!(self.num_heads.is_multiple_of(self.num_kv_heads), "heads must be a multiple of KV heads");
        ensure!(self.rotary_dim <= self.head_dim && self.rotary_dim.is_multiple_of(2), "bad rotary_dim");
        ensure!(self.conv_kernel >= 1, "conv kernel must be positive");
        if let Some(m) = self.moe {
            ensure!(m.used >= 1 && m.used <= m.experts, "bad expert counts {m:?}");
        }
        Ok(())
    }

    /// From an HF `config.json` (`text_config` of a `Qwen3_5ForConditionalGeneration`, or a
    /// text-only config).
    pub fn from_hf_json(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text).context("parsing config.json")?;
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
            lin_k_heads: u("linear_num_key_heads")?,
            lin_v_heads: u("linear_num_value_heads")?,
            lin_k_dim: u("linear_key_head_dim")?,
            lin_v_dim: u("linear_value_head_dim")?,
            conv_kernel: u("linear_conv_kernel_dim")?,
            tie_embeddings: tie.and_then(Value::as_bool).unwrap_or(false),
            v_order: VOrder::Grouped,
            moe,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// From the `qwen35.*` (or `qwen35moe.*`) metadata of a GGUF file. The MTP layer
    /// (`nextn_predict_layers`) counts in `block_count` but is not part of the model proper.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.meta.get("general.architecture").and_then(Meta::as_str).unwrap_or("");
        ensure!(
            arch == "qwen35" || arch == "qwen35moe",
            "GGUF architecture {arch:?} is not supported (expected qwen35 or qwen35moe)"
        );
        let num = |k: &str| -> Result<f64> {
            g.meta
                .get(&format!("{arch}.{k}"))
                .and_then(Meta::as_f64)
                .with_context(|| format!("GGUF metadata {arch}.{k} missing"))
        };
        let u = |k: &str| num(k).map(|v| v as usize);
        let nextn = num("nextn_predict_layers").unwrap_or(0.0) as usize;
        let n_layers = u("block_count")? - nextn;
        let interval = u("full_attention_interval")?;
        let layers = (0..n_layers)
            .map(|i| if (i + 1).is_multiple_of(interval) { LayerKind::Full } else { LayerKind::Linear })
            .collect();
        let embd = g.tensors.iter().find(|(n, _)| n == "token_embd.weight").context("token_embd.weight missing")?;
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
            vocab_size: embd.1.shape[0],
            rms_norm_eps: num("attention.layer_norm_rms_epsilon")? as f32,
            layers,
            num_heads: u("attention.head_count")?,
            num_kv_heads: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            rotary_dim: u("rope.dimension_count")?,
            rope_theta: num("rope.freq_base")?,
            lin_k_heads: u("ssm.group_count")?,
            lin_v_heads: v_heads,
            lin_k_dim: u("ssm.state_size")?,
            lin_v_dim: u("ssm.inner_size")? / v_heads,
            conv_kernel: u("ssm.conv_kernel")?,
            tie_embeddings: !g.tensors.iter().any(|(n, _)| n == "output.weight"),
            v_order: VOrder::Tiled,
            moe,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}
