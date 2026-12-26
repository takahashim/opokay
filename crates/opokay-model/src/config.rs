//! The `qwen35` configuration, from an HF `config.json` or from GGUF metadata.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use opokay_core::PAGE;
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

/// What Qwen4 (`qwen4_moe`, GGUF `qwen4exp`) has besides the fields of [`Config`]: Qwen3.5's
/// layers (Gated DeltaNet, with a sigmoid output gate; gated attention) and mixture of experts,
/// in a residual stream that is `hc` streams wide (hyper-connections), whose attention layers
/// attend only to the keys a small indexer picks (QSA), and a layer whose input gets hashed
/// n-gram features of the tokens (PLE).
#[derive(Debug, Clone)]
pub struct Qwen4 {
    /// The DeltaNet layers' shape.
    pub delta: DeltaNet,
    /// The DeltaNet layers' output norm gates with `sigmoid` (Qwen3.5's: `silu`).
    pub sigmoid_gate: bool,
    /// Residual streams, and the width of the low-rank mixing of each hyper-connection.
    pub hc: usize,
    pub hc_lowrank: usize,
    /// QSA indexer of an attention layer: `idx_heads` query heads and one key of `idx_dim`.
    /// Keys are scored in groups of `ratio` positions, and a query attends to the `budget / ratio`
    /// best groups of the complete ones before it and to the positions of the group it is in.
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub budget: usize,
    pub ratio: usize,
    pub ple: Option<Ple>,
}

/// Qwen4's PLE: the n-gram hash of the tokens (HF's `Qwen4MoeTextNGramEmbedding`) that picks rows of
/// a table, whose features gate the layer's streams.
#[derive(Debug, Clone)]
pub struct Ple {
    /// The (linear-attention) layer whose input it changes.
    pub layer: usize,
    /// Width of the table's rows together: `heads * row_dim`.
    pub embed_dim: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    /// The token that ends a segment: the context before it is not looked at.
    pub eos: u32,
    /// `ngram` multipliers of the hash.
    pub multipliers: Vec<i64>,
    /// Per head (`(ngram - 1) * heads_per_ngram` of them): its first row in the table, and its
    /// number of rows (a prime).
    pub head_offsets: Vec<usize>,
    pub head_vocab: Vec<usize>,
}

impl Ple {
    /// Heads of the table: one per (n-gram length from 2 up, `heads_per_ngram`).
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Values of a table row.
    pub fn row_dim(&self) -> usize {
        self.embed_dim / self.heads()
    }

    /// Rows of the table.
    pub fn rows(&self) -> usize {
        self.head_offsets.last().map_or(0, |o| o + self.head_vocab.last().unwrap())
    }

    /// The rows of the table (one per head) that the token at `hist[at]` picks, `hist` being the tokens
    /// of the segment's history ahead of it (an earlier token that ends a segment, `eos`, cuts the context).
    pub fn rows_of(&self, hist: &[u32], at: usize) -> Vec<usize> {
        let tok = |shift: usize| -> i64 {
            // (a token `shift` back, if no segment ends between it and this one)
            if shift == 0 {
                return hist[at] as i64;
            }
            if at < shift || hist[at - shift..at].contains(&self.eos) {
                return self.eos as i64;
            }
            hist[at - shift] as i64
        };
        let shifted: Vec<i64> = (0..self.ngram).map(tok).collect();
        let mut rows = Vec::with_capacity(self.heads());
        for n in 2..=self.ngram {
            let mut mixed = shifted[0].wrapping_mul(self.multipliers[0]);
            for (p, &t) in shifted.iter().enumerate().take(n).skip(1) {
                mixed ^= t.wrapping_mul(self.multipliers[p]);
            }
            for h in 0..self.heads_per_ngram {
                let head = (n - 2) * self.heads_per_ngram + h;
                rows.push(self.head_offsets[head] + mixed.rem_euclid(self.head_vocab[head] as i64) as usize);
            }
        }
        rows
    }
}

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn is_prime(v: u64) -> bool {
    v >= 2
        && (v == 2
            || (!v.is_multiple_of(2) && (3..).step_by(2).take_while(|d| d * d <= v).all(|d| !v.is_multiple_of(d))))
}

/// The `count`-th prime after `start`.
fn nth_prime_after(start: u64, count: u64) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

impl Ple {
    /// The table's layout and the hash's constants as HF derives them from the configuration
    /// (`seed`, the vocabulary, the n-gram sizes), for the `index`-th PLE layer.
    #[allow(clippy::too_many_arguments)]
    pub fn derive(
        layer: usize,
        index: u64,
        embed_dim: usize,
        ngram: usize,
        heads_per_ngram: usize,
        conv_kernel: usize,
        vocab: usize,
        vocab_base: u64,
        seed: u64,
        eos: u32,
    ) -> Self {
        let heads = (ngram - 1) * heads_per_ngram;
        let (mut head_offsets, mut head_vocab, mut total) = (Vec::new(), Vec::new(), 0usize);
        for h in 0..heads as u64 {
            let size = nth_prime_after(vocab_base - 1, index * heads as u64 + h + 1) as usize;
            head_offsets.push(total);
            head_vocab.push(size);
            total += size;
        }
        let bound = (((1u64 << 63) - 1) / (vocab as u64).max(1) / 2).max(1);
        let base_seed = seed.wrapping_add(10007u64.wrapping_mul(index));
        let multipliers = (0..ngram as u64)
            .map(|i| {
                let value = base_seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i + 1));
                (2 * (splitmix64(value) % bound) + 1) as i64
            })
            .collect();
        Ple { layer, embed_dim, ngram, heads_per_ngram, conv_kernel, eos, multipliers, head_offsets, head_vocab }
    }
}

/// The chat template of the checkpoint in `dir`: `tokenizer_config.json`'s `chat_template` (a
/// string, or the one named `default` of a list), or else `chat_template.jinja`.
fn hf_chat_template(dir: &Path) -> Option<String> {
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
    from_config.or_else(|| std::fs::read_to_string(dir.join("chat_template.jinja")).ok())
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
    /// Llama (`model_type: "llama"`): every layer is a plain attention layer (no output gate, no
    /// q/k norms, no bias on q, k or v) and an MLP, with the norms' weights used as they are.
    /// `rope_factors` divides the RoPE frequencies, one per dimension pair, as llama.cpp's
    /// converter writes them in `rope_freqs.weight` for a `llama3` rope scaling (and as a plain
    /// `linear` scaling sets them all to its factor); empty without a scaling. `knowledge` is the
    /// date its chat template gives as the model's knowledge, if it does ([`Config::from_hf_dir`]
    /// reads it from the checkpoint's template).
    /// `harmony`: its template is a Harmony one (LLM-jp-4), and what it says of the model.
    Llama {
        rope_factors: Vec<f32>,
        knowledge: Option<&'static str>,
        default_system: Option<&'static str>,
        harmony: Option<crate::chat::Harmony>,
        /// The RoPE frequencies of an EAGLE-3 draft head, once one is loaded.
        draft_inv_freq: Option<Vec<f32>>,
    },
    /// Gemma 4.
    Gemma4(Gemma4),
    /// Qwen4 (`qwen4_moe`).
    Qwen4(Qwen4),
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

/// Keys before a row's sliding window that a kernel may still read (weighted 0): the prefill
/// kernels go over the keys in blocks of 32 from a multiple of 32.
pub const WINDOW_SLACK: usize = 32;

/// The fewest pages of a window arena: a pass of several thousand rows of one sequence fits.
const MIN_WINDOW_PAGES: usize = 64;

/// The sliding-window layers' arena ([`Config::kv_window`]): its pages, and the positions
/// before a sequence's end that stay readable in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvWindow {
    pub pages: usize,
    pub reach: usize,
}

impl Config {
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// The DeltaNet layers' shape (Qwen3.5).
    pub fn deltanet(&self) -> Option<&DeltaNet> {
        match &self.family {
            Family::Qwen35(d) => Some(d),
            Family::Qwen4(q) => Some(&q.delta),
            _ => None,
        }
    }

    /// What Qwen4 has besides the common fields.
    pub fn qwen4(&self) -> Option<&Qwen4> {
        match &self.family {
            Family::Qwen4(q) => Some(q),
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

    /// The architecture is Llama's.
    pub fn is_llama(&self) -> bool {
        matches!(self.family, Family::Llama { .. })
    }

    /// The layers are plain attention and MLP ones (Qwen2's and Llama's), which gives the
    /// checkpoint its shape: tensors under `model.` (not `model.language_model.`), norm weights
    /// used as they are (not as `1 + w`), and, in a GGUF file, `ffn_norm` for the norm before the MLP.
    pub fn is_plain_stack(&self) -> bool {
        self.is_qwen2() || self.is_llama()
    }

    /// The attention layers scale their output by a gate per head and dimension, which comes with
    /// the query projection (Qwen3.5's and Qwen4's; not the plain stacks', nor Gemma 4's).
    pub fn gated_attention(&self) -> bool {
        !self.is_plain_stack() && self.gemma().is_none()
    }

    /// The RoPE frequencies, one per dimension pair: `1 / theta^(2i/rotary_dim)`, divided by
    /// the family's factors where it has them (Llama's scaling; Gemma 4's global layers have
    /// their own, in [`Gemma4`]).
    pub fn inv_freq(&self) -> Vec<f32> {
        let dim = self.rotary_dim as f32;
        let mut v: Vec<f32> =
            (0..self.rotary_dim).step_by(2).map(|i| 1.0 / (self.rope_theta as f32).powf(i as f32 / dim)).collect();
        if let Family::Llama { rope_factors, .. } = &self.family {
            for (f, d) in v.iter_mut().zip(rope_factors) {
                *f /= d;
            }
        }
        v
    }

    /// The RoPE frequencies of an EAGLE-3 draft head, if one is loaded.
    pub fn draft_inv_freq(&self) -> Option<&[f32]> {
        match &self.family {
            Family::Llama { draft_inv_freq, .. } => draft_inv_freq.as_deref(),
            _ => None,
        }
    }

    /// Whether KV layer `full` is a draft head's with [`Config::draft_inv_freq`] (in the store's
    /// configuration, which has the head's layer as its last).
    pub fn is_draft_layer(&self, full: usize) -> bool {
        self.draft_inv_freq().is_some() && full + 1 == self.layers.len()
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
        if let Some(q) = self.qwen4() {
            ensure!(q.hc >= 2, "hyper-connections need at least 2 streams");
            ensure!(
                q.ratio >= 2 && q.budget.is_multiple_of(q.ratio),
                "the indexer's budget must be a multiple of its group size"
            );
            ensure!(self.rotary_dim <= q.idx_dim, "the indexer's keys are shorter than the rotated part");
        }
        Ok(())
    }

    /// From an HF checkpoint's directory: its `config.json`, and for Qwen2 the default system prompt
    /// of its chat template (`tokenizer_config.json`'s `chat_template`, or `chat_template.jinja`;
    /// a template with none gives no system turn, and a checkpoint with no template, such as a
    /// merged fine-tune, Qwen2.5's), for Llama the knowledge date of the template (a template
    /// without one is Llama 3's).
    pub fn from_hf_dir(dir: &Path) -> Result<Self> {
        let mut cfg =
            Self::from_hf_json(&std::fs::read_to_string(dir.join("config.json")).context("reading config.json")?)?;
        match &mut cfg.family {
            Family::Qwen2 { system } => {
                if let Some(t) = hf_chat_template(dir) {
                    *system = crate::chat::qwen2_default_system(&t);
                }
            }
            Family::Llama { knowledge, default_system, harmony, .. } => {
                let t = hf_chat_template(dir);
                *knowledge = t.as_deref().and_then(crate::chat::llama_knowledge_date);
                *default_system = t.as_deref().and_then(crate::chat::llama_default_system);
                *harmony = t.as_deref().and_then(crate::chat::harmony);
            }
            _ => {}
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
        if root.get("model_type").and_then(Value::as_str) == Some("llama") {
            return Self::from_hf_llama(&root);
        }
        if matches!(root.get("model_type").and_then(Value::as_str), Some("qwen4_moe" | "qwen4_moe_text")) {
            return Self::from_hf_qwen4(&root);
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

    /// From the `config.json` of a `Qwen4MoeForConditionalGeneration` (its `text_config`) or of a text-only
    /// Qwen4 model.
    fn from_hf_qwen4(root: &Value) -> Result<Self> {
        let t = root.get("text_config").unwrap_or(root);
        let u = |k: &str| -> Result<usize> {
            t.get(k).and_then(Value::as_u64).map(|v| v as usize).with_context(|| format!("config.json: {k} missing"))
        };
        let opt = |k: &str, d: usize| t.get(k).and_then(Value::as_u64).map_or(d, |v| v as usize);
        let layers = t
            .get("layer_types")
            .and_then(Value::as_array)
            .context("config.json: layer_types missing")?
            .iter()
            .map(|k| match k.as_str() {
                Some("linear_attention") => Ok(LayerKind::Linear),
                // (the checkpoint says `full_attention` of a layer that has an indexer, HF's class `indexed_attention`)
                Some("full_attention" | "indexed_attention") => Ok(LayerKind::Full),
                other => bail!("unknown layer type {other:?}"),
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(layers.len() == u("num_hidden_layers")?, "layer_types and num_hidden_layers differ");
        if let Some(act) = t.get("hidden_act").and_then(Value::as_str) {
            ensure!(act == "silu", "hidden_act {act:?} is not supported (expected silu)");
        }
        ensure!(!t.get("attention_bias").and_then(Value::as_bool).unwrap_or(false), "attention_bias is not supported");
        ensure!(
            t.get("norm_topk_prob").and_then(Value::as_bool).unwrap_or(true),
            "norm_topk_prob false is not supported"
        );
        let rope = t.get("rope_parameters").context("config.json: rope_parameters missing")?;
        let kind = rope.get("rope_type").and_then(Value::as_str).unwrap_or("default");
        ensure!(kind == "default", "rope scaling {kind:?} is not supported");
        let head_dim = u("head_dim")?;
        let factor = rope.get("partial_rotary_factor").and_then(Value::as_f64).unwrap_or(1.0);
        let gate = t.get("output_gate_type").and_then(Value::as_str).or(t.get("hidden_act").and_then(Value::as_str));
        let sigmoid_gate = match gate.unwrap_or("silu") {
            "sigmoid" => true,
            "silu" => false,
            other => bail!("output_gate_type {other:?} is not supported"),
        };
        let hidden = u("hidden_size")?;
        let vocab = u("vocab_size")?;
        let eos = match t.get("eos_token_id") {
            Some(Value::Array(a)) => a.first().and_then(Value::as_u64),
            Some(v) => v.as_u64(),
            None => None,
        };
        let ids: Vec<usize> = t
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_u64().map(|v| v as usize)).collect())
            .unwrap_or_default();
        let mut ids = ids;
        ids.sort_unstable();
        ids.dedup();
        ensure!(ids.len() <= 1, "more than one PLE layer is not supported");
        let ple = match ids.first() {
            None => None,
            Some(&id) => {
                ensure!(id >= 1 && id <= layers.len(), "PLE layer {id} out of range");
                ensure!(layers[id - 1] == LayerKind::Linear, "the PLE layer must be a linear-attention one");
                let ngram = opt("ngram_size", 3);
                let heads_per = opt("heads_per_ngram", 8);
                let embed_dim = opt("ple_embed_dim", hidden);
                ensure!(ngram >= 2 && embed_dim.is_multiple_of((ngram - 1) * heads_per), "bad PLE shape");
                Some(Ple::derive(
                    id - 1,
                    0,
                    embed_dim,
                    ngram,
                    heads_per,
                    opt("ple_conv_kernel_size", 4),
                    vocab,
                    opt("ngram_vocab_size_base", 20_000_000) as u64,
                    opt("seed", 1234) as u64,
                    eos.context("config.json: eos_token_id missing (the PLE needs it)")? as u32,
                ))
            }
        };
        let cfg = Config {
            hidden_size: hidden,
            intermediate_size: 0,
            vocab_size: vocab,
            rms_norm_eps: t.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            layers,
            num_heads: u("num_attention_heads")?,
            num_kv_heads: u("num_key_value_heads")?,
            head_dim,
            rotary_dim: (head_dim as f64 * factor) as usize,
            rope_theta: rope.get("rope_theta").and_then(Value::as_f64).context("rope_theta missing")?,
            tie_embeddings: root
                .get("tie_word_embeddings")
                .or_else(|| t.get("tie_word_embeddings"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            moe: Some(Moe {
                experts: u("num_experts")?,
                used: u("num_experts_per_tok")?,
                expert_ff: u("moe_intermediate_size")?,
                shared_ff: u("shared_expert_intermediate_size")?,
            }),
            family: Family::Qwen4(Qwen4 {
                delta: DeltaNet {
                    k_heads: u("linear_num_key_heads")?,
                    v_heads: u("linear_num_value_heads")?,
                    k_dim: u("linear_key_head_dim")?,
                    v_dim: u("linear_value_head_dim")?,
                    conv_kernel: u("linear_conv_kernel_dim")?,
                    v_order: VOrder::Grouped,
                },
                sigmoid_gate,
                hc: u("hc_count")?,
                hc_lowrank: u("hc_lowrank")?,
                idx_heads: u("indexer_n_heads")?,
                idx_dim: u("indexer_head_dim")?,
                budget: u("indexer_budget")?,
                ratio: u("indexer_compress_ratio")?,
                ple,
            }),
        };
        ensure!(opt("indexer_kv_heads", 1) == 1, "indexer_kv_heads other than 1 is not supported");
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

    /// From the `config.json` of a `LlamaForCausalLM` (Llama 3, and what is built to its shape):
    /// GQA attention with no bias and no q/k norms, RoPE over the whole head, SwiGLU. A
    /// `llama3` rope scaling becomes the frequency divisors llama.cpp's converter writes as
    /// `rope_freqs.weight`; a `linear` one sets them all. Sliding-window attention (Mistral's
    /// use of the shape) is refused, as are biases a plain Llama does not have.
    fn from_hf_llama(t: &Value) -> Result<Self> {
        let u = |k: &str| -> Result<usize> {
            t.get(k).and_then(Value::as_u64).map(|v| v as usize).with_context(|| format!("config.json: {k} missing"))
        };
        ensure!(
            !t.get("use_sliding_window").and_then(Value::as_bool).unwrap_or(false),
            "Llama with use_sliding_window is not supported"
        );
        ensure!(
            !t.get("attention_bias").and_then(Value::as_bool).unwrap_or(false),
            "Llama with attention_bias is not supported"
        );
        ensure!(!t.get("mlp_bias").and_then(Value::as_bool).unwrap_or(false), "Llama with mlp_bias is not supported");
        if let Some(act) = t.get("hidden_act").and_then(Value::as_str) {
            ensure!(act == "silu", "hidden_act {act:?} is not supported (expected silu)");
        }
        let heads = u("num_attention_heads")?;
        let hidden = u("hidden_size")?;
        let head_dim = match t.get("head_dim").and_then(Value::as_u64) {
            Some(d) => d as usize,
            None => {
                ensure!(hidden.is_multiple_of(heads), "hidden_size is not a multiple of the heads");
                hidden / heads
            }
        };
        // (as `opokay convert` reads them: `rope_parameters` of newer configs before the top level
        // and `rope_scaling` of older ones)
        let rope_params = t.get("rope_parameters").filter(|v| v.is_object());
        let scaling = rope_params.or_else(|| t.get("rope_scaling").filter(|v| !v.is_null()));
        let rope_theta = rope_params
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| t.get("rope_theta"))
            .and_then(Value::as_f64)
            // (HF's default, which `opokay convert` and llama.cpp take too when a file names none)
            .unwrap_or(10000.0);
        let rope_factors = match scaling {
            None => Vec::new(),
            Some(s) => {
                let kind = s.get("rope_type").or_else(|| s.get("type")).and_then(Value::as_str).unwrap_or("default");
                let num = |k: &str| -> Result<f64> {
                    s.get(k).and_then(Value::as_f64).with_context(|| format!("rope_scaling: {k} missing"))
                };
                match kind {
                    "default" => Vec::new(),
                    "linear" => vec![num("factor")? as f32; head_dim / 2],
                    "llama3" => llama3_rope_factors(
                        head_dim,
                        rope_theta,
                        num("factor")?,
                        num("low_freq_factor")?,
                        num("high_freq_factor")?,
                        num("original_max_position_embeddings")?,
                    ),
                    other => bail!("rope scaling {other:?} is not supported"),
                }
            }
        };
        let cfg = Config {
            hidden_size: hidden,
            intermediate_size: u("intermediate_size")?,
            vocab_size: u("vocab_size")?,
            rms_norm_eps: t.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            layers: vec![LayerKind::Full; u("num_hidden_layers")?],
            num_heads: heads,
            num_kv_heads: u("num_key_value_heads").unwrap_or(heads),
            head_dim,
            rotary_dim: head_dim,
            rope_theta,
            tie_embeddings: t.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false),
            moe: None,
            family: Family::Llama {
                rope_factors,
                knowledge: None,
                default_system: None,
                harmony: None,
                draft_inv_freq: None,
            },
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
            "llama" => return Self::from_gguf_llama(g),
            "qwen4exp" => return Self::from_gguf_qwen4(g),
            _ => {}
        }
        ensure!(
            arch == "qwen35" || arch == "qwen35moe",
            "GGUF architecture {arch:?} is not supported (expected qwen35, qwen35moe, qwen2, gemma4 or llama)"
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

    /// From the `qwen4exp.*` metadata of a GGUF file: llama.cpp's converter writes what HF's
    /// `config.json` has of a `Qwen4ExpForConditionalGeneration`, and the PLE's hash constants and
    /// table layout (which HF derives itself) as they are. The MTP block counts in `block_count`.
    fn from_gguf_qwen4(g: &Gguf) -> Result<Self> {
        let m = ArchMeta { g, arch: "qwen4exp" };
        let (num, u) = (|k: &str| m.num(k), |k: &str| m.usize(k));
        let nextn = num("nextn_predict_layers").unwrap_or(0.0) as usize;
        let n_layers = u("block_count")? - nextn;
        let recurrent = m.list("attention.recurrent_layers")?;
        ensure!(recurrent.len() >= n_layers, "attention.recurrent_layers lists {} layers", recurrent.len());
        let layers: Vec<LayerKind> =
            recurrent[..n_layers].iter().map(|&r| if r != 0.0 { LayerKind::Linear } else { LayerKind::Full }).collect();
        // (the compress ratio of the layers that have an indexer; the same for all of them)
        let ratios = m.list("attention.compress_ratios")?;
        let mut ratio = 0;
        for (i, &kind) in layers.iter().enumerate() {
            let r = ratios.get(i).copied().unwrap_or(0.0) as usize;
            ensure!((kind == LayerKind::Full) == (r > 0), "layer {i}: a compress ratio {r} for a {kind:?} layer");
            ensure!(ratio == 0 || r == 0 || r == ratio, "compress ratios differ between layers");
            ratio = ratio.max(r);
        }
        let embd = gguf_tensor(g, "token_embd.weight").context("token_embd.weight missing")?;
        let v_heads = u("ssm.time_step_rank")?;
        let hidden = u("embedding_length")?;
        let ple = match m.list("ple.layers") {
            Ok(ids) if !ids.is_empty() => {
                ensure!(ids.len() == 1, "more than one PLE layer is not supported");
                let layer = ids[0] as usize;
                ensure!(layers.get(layer) == Some(&LayerKind::Linear), "the PLE layer must be a linear-attention one");
                let ints = |k: &str| -> Result<Vec<i64>> { Ok(m.list(k)?.iter().map(|&v| v as i64).collect()) };
                let (ngram, heads_per_ngram) = (u("ple.ngram_size")?, u("ple.heads_per_ngram")?);
                let heads = (ngram - 1) * heads_per_ngram;
                let (multipliers, offsets, vocab) =
                    (ints("ple.layer_multipliers")?, ints("ple.head_offsets")?, ints("ple.head_vocab_sizes")?);
                ensure!(
                    multipliers.len() == ngram && offsets.len() == heads && vocab.len() == heads,
                    "PLE constants of {} multipliers, {} offsets and {} sizes for {ngram}-grams of {heads} heads",
                    multipliers.len(),
                    offsets.len(),
                    vocab.len()
                );
                Some(Ple {
                    layer,
                    embed_dim: u("embedding_length_per_layer_input")? * heads,
                    ngram,
                    heads_per_ngram,
                    conv_kernel: u("ple.conv_kernel")?,
                    eos: u("ple.eos_token_id")? as u32,
                    multipliers,
                    head_offsets: offsets.iter().map(|&v| v as usize).collect(),
                    head_vocab: vocab.iter().map(|&v| v as usize).collect(),
                })
            }
            _ => None,
        };
        let head_dim = u("attention.key_length")?;
        let cfg = Config {
            hidden_size: hidden,
            intermediate_size: 0,
            vocab_size: embd.shape[0],
            rms_norm_eps: num("attention.layer_norm_rms_epsilon")? as f32,
            layers,
            num_heads: u("attention.head_count")?,
            num_kv_heads: u("attention.head_count_kv")?,
            head_dim,
            rotary_dim: u("rope.dimension_count")?,
            rope_theta: num("rope.freq_base")?,
            tie_embeddings: gguf_tensor(g, "output.weight").is_none(),
            moe: Some(Moe {
                experts: u("expert_count")?,
                used: u("expert_used_count")?,
                expert_ff: u("expert_feed_forward_length")?,
                shared_ff: u("expert_shared_feed_forward_length")?,
            }),
            family: Family::Qwen4(Qwen4 {
                delta: DeltaNet {
                    k_heads: u("ssm.group_count")?,
                    v_heads,
                    k_dim: u("ssm.state_size")?,
                    v_dim: u("ssm.inner_size")? / v_heads,
                    conv_kernel: u("ssm.conv_kernel")?,
                    v_order: VOrder::Tiled,
                },
                // (every Qwen4 model gates the DeltaNet output with sigmoid; the file does not say)
                sigmoid_gate: true,
                hc: u("hyper_connection.count")?,
                hc_lowrank: u("hyper_connection.low_rank")?,
                idx_heads: u("attention.indexer.head_count")?,
                idx_dim: u("attention.indexer.key_length")?,
                budget: u("attention.indexer.top_k")?,
                ratio,
                ple,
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

    /// From the `llama.*` metadata of a GGUF file (llama.cpp's converter's, or `opokay
    /// convert`'s, of a `LlamaForCausalLM`): the model [`Config::from_hf_llama`] reads from
    /// `config.json`. A rope scaling rides in the file as the `rope_freqs.weight` tensor, as
    /// the converter writes it for `llama3` (a `linear` scaling's metadata is read as the
    /// constant divisor it names).
    fn from_gguf_llama(g: &Gguf) -> Result<Self> {
        let m = ArchMeta { g, arch: "llama" };
        let (num, u) = (|k: &str| m.num(k), |k: &str| m.usize(k));
        let tensor = |name: &str| gguf_tensor(g, name);
        // (llama.cpp files Mixtral under this architecture too)
        ensure!(num("expert_count").ok().is_none_or(|n| n == 0.0), "a Llama with experts is not supported");
        let embd = tensor("token_embd.weight").context("token_embd.weight missing")?;
        let (hidden, heads) = (u("embedding_length")?, u("attention.head_count")?);
        let head_dim = match num("attention.key_length") {
            Ok(d) => d as usize,
            Err(_) => {
                ensure!(hidden.is_multiple_of(heads), "embedding_length is not a multiple of the heads");
                hidden / heads
            }
        };
        let rotary_dim = num("rope.dimension_count").map_or(head_dim, |d| d as usize);
        let rope_factors = match tensor("rope_freqs.weight") {
            Some(t) => {
                // (llama.cpp writes the tensor for `llama3` and leaves the type at none)
                if let Some(kind) = g.meta.get("llama.rope.scaling.type").and_then(Meta::as_str) {
                    ensure!(matches!(kind, "none" | "linear" | "llama3"), "rope scaling {kind:?} is not supported");
                }
                let v = t.to_f32_vec();
                ensure!(v.len() == rotary_dim / 2, "rope_freqs.weight has {} entries", v.len());
                v
            }
            None => match g.meta.get("llama.rope.scaling.type").and_then(Meta::as_str) {
                None | Some("none") => Vec::new(),
                Some("linear") => {
                    vec![num("rope.scaling.factor")? as f32; rotary_dim / 2]
                }
                Some(kind) => {
                    bail!("rope scaling {kind:?} without a rope_freqs.weight tensor is not supported")
                }
            },
        };
        let template = g.meta.get("tokenizer.chat_template").and_then(Meta::as_str);
        let knowledge = template.and_then(crate::chat::llama_knowledge_date);
        let default_system = template.and_then(crate::chat::llama_default_system);
        let harmony = template.and_then(crate::chat::harmony);
        let cfg = Config {
            hidden_size: hidden,
            intermediate_size: u("feed_forward_length")?,
            vocab_size: embd.shape[0],
            rms_norm_eps: num("attention.layer_norm_rms_epsilon")? as f32,
            layers: vec![LayerKind::Full; u("block_count")?],
            num_heads: heads,
            num_kv_heads: u("attention.head_count_kv")?,
            head_dim,
            rotary_dim,
            // (llama.cpp's default when the file names none)
            rope_theta: num("rope.freq_base").unwrap_or(10000.0),
            tie_embeddings: tensor("output.weight").is_none(),
            moe: None,
            family: Family::Llama { rope_factors, knowledge, default_system, harmony, draft_inv_freq: None },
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

    /// Arena `i`'s values per position, and whether its layer attends within a sliding window.
    pub fn kv_arena(&self, i: usize) -> (usize, bool) {
        match self.gemma() {
            Some(_) => {
                let (heads, dim, window) = self.attention_of(i);
                (heads * dim, window.is_some())
            }
            None => (self.kv_dim(), false),
        }
    }

    /// Rows of a prefill pass (longer passes for experts: more pairs per expert, so larger
    /// tiles of them on the GEMM, HISTORY 8.41; a dense model's prefill is no faster past 512).
    pub fn prefill_chunk(&self) -> usize {
        if self.moe.is_some() { 2048 } else { 512 }
    }

    /// The arena of the sliding-window layers' own, for a backend that keeps one
    /// ([`opokay_core::KvCache::with_window`]): of those layers `seqs` sequences (and
    /// snapshots) hold only what their next rows read, so it is sized by the sequences and
    /// not by the positions (`kv_pages`, the other layers' arena, which it never exceeds).
    /// `None` without such layers.
    pub fn kv_window(&self, kv_pages: usize, seqs: usize) -> Option<KvWindow> {
        let g = self.gemma()?;
        if !g.sliding[..g.kv_layers].contains(&true) {
            return None;
        }
        let reach = g.window + WINDOW_SLACK;
        // A sequence's reach (and a page being copied from a snapshot), and the rows of the
        // pass that last appended to it, which it keeps until it is appended to again.
        let per_seq = reach.div_ceil(PAGE) + 2 + self.prefill_chunk().div_ceil(PAGE) + 1;
        Some(KvWindow { pages: (seqs.max(1) * per_seq).max(MIN_WINDOW_PAGES).min(kv_pages), reach })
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

/// The divisors of a `llama3` rope scaling, one per dimension pair, as llama.cpp's
/// converter computes them for `rope_freqs.weight` (and as HF's own formula divides): a pair
/// whose wavelength is longer than `original / low_freq_factor` is divided by `factor`, one
/// shorter than `original / high_freq_factor` is left alone, and between the two the divisor
/// interpolates smoothly.
pub fn llama3_rope_factors(
    head_dim: usize,
    theta: f64,
    factor: f64,
    low_freq_factor: f64,
    high_freq_factor: f64,
    original_context: f64,
) -> Vec<f32> {
    let low_len = original_context / low_freq_factor;
    let high_len = original_context / high_freq_factor;
    (0..head_dim / 2)
        .map(|j| {
            let freq = 1.0 / theta.powf(2.0 * j as f64 / head_dim as f64);
            let wavelen = 2.0 * std::f64::consts::PI / freq;
            if wavelen > low_len {
                factor as f32
            } else if wavelen < high_len {
                1.0
            } else {
                let smooth = (original_context / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
                (1.0 / ((1.0 - smooth) / factor + smooth)) as f32
            }
        })
        .collect()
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
    use super::{Config, Gemma4, llama3_rope_factors};

    /// Llama 3.2's scaling (factor 8, band 1..4, 8192 of original context, theta 500000,
    /// head_dim 128): the fast pairs keep their frequency, the slow ones are divided by 8,
    /// and the divisors between are smooth and in between.
    #[test]
    fn llama3_factors_divide_the_slow_pairs() {
        let f = llama3_rope_factors(128, 500000.0, 8.0, 1.0, 4.0, 8192.0);
        assert_eq!(f.len(), 64);
        assert_eq!(f[0], 1.0);
        assert_eq!(f[63], 8.0);
        assert!(f.iter().all(|&d| (1.0..=8.0).contains(&d)));
        assert!(f.windows(2).all(|w| w[0] <= w[1]));
        // (pair 32 by HF's formula, recomputed here: neither left alone nor fully divided)
        let freq = 1.0 / 500000f64.powf(64.0 / 128.0);
        let wavelen = 2.0 * std::f64::consts::PI / freq;
        let smooth = (8192.0 / wavelen - 1.0) / 3.0;
        let want = (1.0 / ((1.0 - smooth) / 8.0 + smooth)) as f32;
        assert!(want > 1.0 && want < 8.0, "the chosen pair is in the band: {want}");
        assert!((f[32] - want).abs() < 1e-6, "{} vs {want}", f[32]);
    }

    const LLAMA_JSON: &str = r#"{"model_type":"llama","architectures":["LlamaForCausalLM"],
        "hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,
        "num_key_value_heads":2,"rms_norm_eps":1e-5,"vocab_size":100,"rope_theta":500000.0,
        "tie_word_embeddings":true,"max_position_embeddings":131072,"rope_scaling":{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":8192}}"#;

    #[test]
    fn a_llama_config_reads_with_its_scaling() {
        let c = Config::from_hf_json(LLAMA_JSON).unwrap();
        assert!(c.is_llama());
        assert!(c.tie_embeddings);
        assert_eq!((c.head_dim, c.rotary_dim, c.num_kv_heads), (16, 16, 2));
        // (the scaled frequencies: the first pair untouched, the last divided by 8)
        let inv = c.inv_freq();
        let plain = 1.0 / 500000f32.powf(14.0 / 16.0);
        assert_eq!(inv[0], 1.0);
        assert!((inv[7] - plain / 8.0).abs() / plain < 1e-6, "{} vs {}", inv[7], plain / 8.0);
    }

    #[test]
    fn a_llama_config_refuses_what_it_cannot_run() {
        let yarn = LLAMA_JSON.replace("\"llama3\"", "\"yarn\"");
        assert!(Config::from_hf_json(&yarn).is_err());
        let biased = LLAMA_JSON.replace("\"tie_word_embeddings\":true", "\"attention_bias\":true");
        assert!(Config::from_hf_json(&biased).is_err());
        let windowed = LLAMA_JSON.replace("\"tie_word_embeddings\":true", "\"use_sliding_window\":true");
        assert!(Config::from_hf_json(&windowed).is_err());
        // (no scaling at all is a plain Llama: no divisors, the plain frequencies)
        let plain = LLAMA_JSON.replace(
            ",\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":1.0,\"high_freq_factor\":4.0,\"original_max_position_embeddings\":8192}",
            "",
        );
        let c = Config::from_hf_json(&plain).unwrap();
        assert_eq!(c.inv_freq()[7], 1.0 / 500000f32.powf(14.0 / 16.0));
    }

    #[test]
    fn a_llama_config_reads_its_rope_keys_as_convert_does() {
        // (`rope_parameters` before the top level's `rope_theta` and `rope_scaling`)
        let both = LLAMA_JSON.replace(
            "\"rope_theta\":500000.0,",
            "\"rope_theta\":1.0,\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":500000.0},",
        );
        let c = Config::from_hf_json(&both).unwrap();
        assert_eq!(c.rope_theta, 500000.0);
        assert_eq!(c.inv_freq()[7], 1.0 / 500000f32.powf(14.0 / 16.0));
    }

    #[test]
    fn a_llama_checkpoint_takes_the_knowledge_date_of_its_template() {
        let dir = std::env::temp_dir().join(format!("opokay-llama-template-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), LLAMA_JSON).unwrap();
        let knowledge = |c: &Config| match &c.family {
            super::Family::Llama { knowledge, .. } => *knowledge,
            _ => panic!("not a Llama"),
        };
        // (no template: Llama 3's way, no system turn)
        assert_eq!(knowledge(&Config::from_hf_dir(&dir).unwrap()), None);
        let template = r#"{{- "Cutting Knowledge Date: December 2023\n" }}"#;
        std::fs::write(dir.join("tokenizer_config.json"), serde_json::json!({ "chat_template": template }).to_string())
            .unwrap();
        assert_eq!(knowledge(&Config::from_hf_dir(&dir).unwrap()), Some("December 2023"));
        // (Swallow's template: its own default system prompt, and no knowledge turn)
        let swallow = include_str!("../../../tests/golden/swallow_template.jinja");
        std::fs::write(dir.join("tokenizer_config.json"), serde_json::json!({ "chat_template": swallow }).to_string())
            .unwrap();
        let cfg = Config::from_hf_dir(&dir).unwrap();
        assert_eq!(knowledge(&cfg), None);
        assert!(
            matches!(&cfg.family, super::Family::Llama { default_system: Some(s), .. } if s.starts_with("あなたは"))
        );
        assert!(matches!(crate::chat::Format::of(&cfg), crate::chat::Format::Llama { default_system: Some(_), .. }));
        std::fs::remove_dir_all(&dir).unwrap();
    }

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
