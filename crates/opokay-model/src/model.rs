//! The qwen35 forward pass over any [`Backend`], and loading its weights.
//!
//! One forward call takes consecutive tokens of one sequence, starting at `State::pos`, and
//! returns the logits of the last token (or of all of them). What the sequence carries
//! between calls (the KV cache of the full-attention layers, and the convolution window and
//! recurrent matrices of each Gated DeltaNet layer) lives in the backend's store, under the
//! sequence's KV pages and state slot. Feeding a sequence in one call or in several gives
//! the same result; this is also how decoding works (one token per call).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use opokay_core::{SeqId, TensorRef, Weights, gguf::Gguf};

use crate::backend::{AttnSpec, Backend, DeltaNetWeights, MAX_CHECKPOINTS, MoeWeights, Pass, Qkv};
use crate::config::{Config, LayerKind};
use crate::cpu::Cpu;
use crate::sampler::Draft;

mod eagle3;
mod head;
mod load;
mod qwen4;
mod seqs;

pub use eagle3::is_eagle3;
pub use head::CANDIDATES;
use head::OutputHead;
use seqs::SeqPool;

enum Mixer<W> {
    Linear {
        qkv: W,
        z: W,
        /// `[b; a]`
        ba: W,
        out: W,
        small: DeltaNetWeights<W>,
    },
    /// Qwen3.5's gated attention (`q` holds each head's query and gate) and, with `bias` and no
    /// norms, Qwen2's plain attention.
    Full {
        q: W,
        k: W,
        v: W,
        o: W,
        q_norm: Option<W>,
        k_norm: Option<W>,
        /// Qwen2's biases of q, k and v.
        bias: Option<[W; 3]>,
    },
    /// Gemma 4's attention (`GemmaOps::attention`): no output gate; `v` absent in 26B-A4B's
    /// global layers (the keys' projection serves). `kv`: the layer's own K projection and its
    /// norm, or (E2B, E4B's last layers) the layer whose K and V it reads.
    Attn { spec: AttnSpec, q: W, kv: Result<(W, W), usize>, v: Option<W>, o: W, q_norm: W },
}

/// The MTP head (multi-token prediction): one more decoder layer that predicts the token
/// after next from the main model's last hidden state (after its final norm) and the next
/// token. The row of the pair `(h_p, x_{p+1})` sits at position `p + 1`.
struct Mtp<W> {
    /// `fc` split by columns: the half that takes the token's normalised embedding, and the
    /// half that takes the normalised hidden state (`fc · [e; h] = fc_e · e + fc_h · h`).
    fc_e: W,
    fc_h: W,
    enorm: W,
    hnorm: W,
    in_norm: W,
    post_norm: W,
    q: W,
    k: W,
    v: W,
    o: W,
    q_norm: W,
    k_norm: W,
    gate_up: W,
    down: W,
    norm: W,
}

/// The MLP of a layer, or its experts.
enum Ffn<W> {
    Dense {
        /// `[gate; up]`
        gate_up: W,
        down: W,
    },
    Moe {
        experts: MoeWeights<W>,
        /// The shared expert: `[gate; up]` and down.
        gate_up: W,
        down: W,
    },
    /// Gemma 4's: an MLP and the experts side by side, each normed before and after, their
    /// sum normed again. The router reads the layer's input normed by `router_norm` (`1 +
    /// router_norm` = its scale over `sqrt(hidden)`), the experts read it normed by `pre_moe`.
    Gemma { gate_up: W, down: W, post_mlp: W, experts: MoeWeights<W>, router_norm: W, pre_moe: W, post_moe: W, post: W },
    /// Gemma 4's without experts (12B, 31B, E2B, E4B): the MLP, normed before (`ffn_norm`) and
    /// after (`post`).
    GemmaDense { gate_up: W, down: W, post: W },
}

/// A Gemma 4 layer's use of its per-layer input `p` (E2B, E4B), after the MLP's residual:
/// `x += rmsnorm(proj · (gelu(gate · x) * p), post)`.
struct PerLayer<W> {
    gate: W,
    proj: W,
    post: W,
}

/// Gemma 4's per-layer inputs (E2B, E4B): for a token and a layer, `dim` values, the token's
/// row of `table` (every layer's side by side) times `sqrt(dim / 2)` plus the same slice of
/// `rmsnorm(proj · x / sqrt(hidden), norm) / sqrt(2)`, `x` being the scaled embedding.
struct PerLayerInputs<W> {
    table: W,
    proj: W,
    /// `norm / sqrt(2) - 1` (as `QwenOps::rmsnorm` takes it).
    norm: W,
    dim: usize,
}

struct Layer<W> {
    in_norm: W,
    /// After the mixer (qwen35: with the residual, before the FFN; Gemma 4: on the mixer's
    /// output, before the residual).
    post_norm: W,
    mixer: Mixer<W>,
    ffn: Ffn<W>,
    /// Gemma 4: the norm before the MLP (`ffn_norm`).
    ffn_norm: Option<W>,
    /// Gemma 4 E2B, E4B.
    per_layer: Option<PerLayer<W>>,
    /// A factor on the layer's output (Gemma 4's `layer_output_scale`, else 1).
    out_scale: f32,
}

/// How much sequence state a model keeps.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Tokens the KV arena holds, over all live sequences.
    pub kv_tokens: usize,
    /// DeltaNet state slots: the most sequences alive at once.
    pub slots: usize,
    /// Snapshots kept for prefix reuse ([`Model::snapshot`], [`Model::resume`]), each with a
    /// state slot of its own (on top of `slots`) and KV pages shared with its sequence.
    pub snapshots: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { kv_tokens: 8192, slots: 4, snapshots: 0 }
    }
}

pub struct Model<B: Backend> {
    pub cfg: Config,
    pub backend: B,
    /// The most rows of one pass: longer inputs are fed in pieces of this many tokens
    /// (which gives the same result, and keeps the activations within a buffer).
    pub chunk: usize,
    embed: B::Weight,
    /// The output matrix, and its coarse copy for drafts and two-stage logits.
    head: OutputHead<B::Weight>,
    final_norm: B::Weight,
    layers: Vec<Layer<B::Weight>>,
    store: B::Store,
    /// The sequences' KV pages and state slots, and the snapshots.
    pool: SeqPool,
    mtp: Option<Mtp<B::Weight>>,
    /// Qwen4's MTP block (instead of `mtp`).
    mtp4: Option<qwen4::Mtp4<B::Weight>>,
    /// An EAGLE-3 draft head (instead of `mtp`).
    eagle3: Option<eagle3::Eagle3<B::Weight>>,
    /// The KV layer of the MTP head (after those of the full-attention layers).
    mtp_full: usize,
    /// Sequences generating at once (`Options::slots`): with the MTP head, up to
    /// [`SPEC_SEQS`] of them verify their drafts in one pass.
    seqs: usize,
    /// Bytes of the matrices in the file.
    weight_bytes: usize,
    /// A factor on the embeddings (Gemma 4: `sqrt(hidden)`, else 1).
    embed_scale: f32,
    /// Gemma 4 E2B, E4B.
    per_layer: Option<PerLayerInputs<B::Weight>>,
    /// Qwen4's layers (`layers` is then empty).
    q4: Option<qwen4::Q4Weights<B::Weight>>,
}

/// A sequence: its KV pages and its DeltaNet state slot. Give it back with
/// [`Model::free_state`].
pub struct State {
    seq: SeqId,
    slot: u32,
    /// Tokens consumed so far.
    pub pos: usize,
}

pub struct Forward {
    /// Number of logits rows: all the tokens, or one.
    pub rows: usize,
    /// `[rows, vocab]`
    pub logits: Vec<f32>,
    /// With `trace`: the activations `[T, hidden]` entering each layer, then the final norm's
    /// output (`layers + 1` entries, like HF's `hidden_states`).
    pub hidden: Vec<Vec<f32>>,
}

/// What a pass returns: the logits of the rows asked for, with `trace` every layer's input
/// (and the final norm's output), and with `keep_h` the final-normed hidden states.
type PassOut<T> = (Vec<f32>, Vec<Vec<f32>>, Option<T>);

/// What a forward pass keeps besides the logits of the rows asked for.
#[derive(Clone, Copy, Default)]
struct PassOpts {
    /// Every layer's input and the final norm's output (and no layer is skipped).
    trace: bool,
    /// The final norm's output of every row (the MTP head and a piece's hidden rows read it).
    keep_h: bool,
    /// The DeltaNet state after each row, for a rollback ([`Model::verify`]).
    ckpt: bool,
}

/// What a speculative round ([`Model::spec_round`]) asks of the sampler.
pub trait Speculate {
    /// A draft from the MTP head's logits (with the distribution it was drawn from).
    fn draft(&mut self, logits: &[f32]) -> Draft;
    /// The token at a verified position and whether it is `draft` (see
    /// `Sampler::sample_draft`); `draft` is `None` after every draft was kept.
    fn choose(&mut self, logits: &[f32], draft: Option<&Draft>) -> (u32, bool);
}

/// One sequence of [`Model::spec_rounds`]: its state, what it continues from, the drafts the
/// head is to make (`k`) or those `given` (from the context, the head then drafts none), and
/// its sampler.
pub struct SpecRound<'a, T> {
    pub st: &'a mut State,
    pub pend: &'a mut Pending<T>,
    pub k: usize,
    pub given: &'a [u32],
    pub sp: &'a mut dyn Speculate,
}

/// The most sequences of one speculative round ([`Model::spec_rounds`]): the store keeps
/// [`MAX_CHECKPOINTS`] DeltaNet states of each (27B: about 1 GB a sequence).
pub const SPEC_SEQS: usize = 3;

/// A piece of a prompt fed in the pass of other sequences' tokens ([`Model::forward_batch_with`],
/// [`Model::spec_rounds_with`]), so that the weights are read once for both. Its rows follow
/// the others' in the pass.
pub struct Piece<'a> {
    pub st: &'a mut State,
    pub ids: &'a [u32],
    /// Whether the logits of its last row are wanted (the prompt's end).
    pub logits: bool,
    /// Whether its rows' final-normed hidden states are wanted (the MTP head's input).
    pub hidden: bool,
}

/// What a [`Piece`] gives: the logits of its last row (if asked) and its rows' hidden states
/// (if asked).
pub struct PieceOut<T> {
    pub logits: Vec<f32>,
    pub h: Option<T>,
}

/// What a speculative round continues from: hidden states of the main model (final-normed)
/// at positions `first_pos - 1..`, each paired with the token after it (`next`, whose last one
/// is chosen but not yet fed).
pub struct Pending<T> {
    pub h: T,
    pub next: Vec<u32>,
    pub first_pos: usize,
}

impl<T> Pending<T> {
    /// The pending pairs of a prompt with `next`, the token chosen after it.
    pub fn then(mut self, next: u32) -> Self {
        self.next.push(next);
        self
    }
}

/// Tensors by name, with the naming of either checkpoint format.
struct Source {
    map: HashMap<String, TensorRef>,
    gguf: bool,
    /// The HF checkpoint's norm weights are used as they are (Qwen2's `w * x`), not as `1 + w`.
    plain_norm: bool,
}

impl Source {
    fn get(&self, hf: &str, gg: &str) -> Result<&TensorRef> {
        let name = if self.gguf { gg } else { hf };
        self.map.get(name).with_context(|| format!("tensor {name} missing"))
    }

    fn vec(&self, hf: &str, gg: &str) -> Result<Vec<f32>> {
        Ok(self.get(hf, gg)?.to_f32_vec())
    }

    /// An RMSNorm weight as the layer takes it (it computes `1 + w`): llama.cpp's converter adds
    /// the 1 to Qwen3.5's stored weight, and Qwen2's weight (in its checkpoint and in GGUF) is the
    /// factor itself, so either way the 1 is taken off.
    fn norm(&self, hf: &str, gg: &str) -> Result<Vec<f32>> {
        let mut v = self.vec(hf, gg)?;
        if self.gguf || self.plain_norm {
            v.iter_mut().for_each(|x| *x -= 1.0);
        }
        Ok(v)
    }
}

/// What a model's KV cache takes ([`Model::kv_bytes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBytes {
    /// Bytes a token of context takes in the layers that keep all of it.
    pub per_token: usize,
    /// The sliding-window layers' arena: bytes a position takes in them, and the arena's
    /// pages (at most: no more than the cache's own).
    pub window: (usize, usize),
}

impl KvBytes {
    /// Bytes of a cache of `kv_tokens` tokens.
    pub fn of(&self, kv_tokens: usize) -> u64 {
        let (per_pos, pages) = self.window;
        let positions = pages.min(kv_tokens.div_ceil(opokay_core::PAGE)) * opokay_core::PAGE;
        (kv_tokens * self.per_token + positions * per_pos) as u64
    }
}

impl Model<Cpu> {
    /// The f32 CPU reference of a checkpoint (see [`Model::load`]).
    pub fn open(path: &Path) -> Result<Self> {
        Self::load(path, Cpu::new(), Options::default())
    }
}

impl<B: Backend> Model<B> {
    /// A model from an HF checkpoint directory (`config.json` and safetensors) or a GGUF file.
    pub fn load(path: &Path, backend: B, opts: Options) -> Result<Self> {
        Self::load_with(path, backend, opts, None)
    }

    /// [`Model::load`] with a LoRA adapter (PEFT's directory) applied to the weights as they are
    /// read: `W + (alpha / r) B A`, with no merged model written. Only a Hugging Face checkpoint
    /// takes one: the weights of a GGUF file are quantized, and an adapter is not folded into those.
    /// (A GGUF file of Qwen2 is `opokay convert`'s or llama.cpp's converter's: its tensors are the
    /// checkpoint's under llama.cpp's names, with nothing permuted.)
    pub fn load_with(path: &Path, backend: B, opts: Options, lora: Option<&Path>) -> Result<Self> {
        if lora.is_some() {
            ensure!(
                path.is_dir(),
                "an adapter applies to a Hugging Face checkpoint directory, not to {}",
                path.display()
            );
        }
        if path.is_dir() {
            let cfg = Config::from_hf_dir(path)?;
            let w = Weights::open(path)?;
            let mut map = w.into_tensors();
            if let Some(dir) = lora {
                ensure!(
                    cfg.is_qwen2(),
                    "an adapter is applied to Qwen2 and Qwen2.5 models: the weights' names are the ones PEFT writes for them"
                );
                let applied = opokay_core::lora::apply(&mut map, dir)?;
                eprintln!(
                    "[adapter {}: rank {}, {} weights{}]",
                    dir.display(),
                    applied.rank,
                    applied.weights,
                    if applied.token_rows > 0 {
                        format!(", {} trained rows", applied.token_rows)
                    } else {
                        String::new()
                    }
                );
            }
            let plain_norm = cfg.is_plain_stack();
            Self::build(cfg, Source { map, gguf: false, plain_norm }, backend, opts)
        } else {
            let g = Gguf::open_split(path)?;
            let cfg = Config::from_gguf(&g)?;
            let map = g.tensors.into_iter().collect();
            Self::build(cfg, Source { map, gguf: true, plain_norm: false }, backend, opts)
        }
    }

    /// Bytes of KV cache for the model at `path` (K and V of every layer that keeps its own),
    /// from its configuration alone: to size the cache before loading. With `windowed` (a
    /// backend with [`QwenOps::windowed_kv`]) the sliding-window layers are counted apart, for
    /// `seqs` sequences and snapshots, and every layer as wide as its own heads.
    pub fn kv_bytes(path: &Path, f16: bool, windowed: bool, seqs: usize) -> Result<KvBytes> {
        let cfg = if path.is_dir() { Config::from_hf_dir(path)? } else { Config::from_gguf(&Gguf::open(path)?)? };
        let elem = if f16 { 2 } else { 4 };
        if !windowed {
            return Ok(KvBytes { per_token: cfg.kv_arenas() * 2 * cfg.kv_dim() * elem, window: (0, 0) });
        }
        let window = cfg.kv_window(usize::MAX, seqs);
        let mut b = KvBytes { per_token: 0, window: (0, window.as_ref().map_or(0, |w| w.pages)) };
        for i in 0..cfg.kv_arenas() {
            match (cfg.kv_arena(i), &window) {
                ((dim, true), Some(_)) => b.window.0 += 2 * dim * elem,
                ((dim, _), _) => b.per_token += 2 * dim * elem,
            }
        }
        Ok(b)
    }

    /// Tokens a sequence may reach (prompt and reply together).
    pub fn context(&self) -> usize {
        self.pool.kv.max_pos()
    }

    /// Bytes of the matrices as the file stores them.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Reads the value heads of the DeltaNet layers in another order (for the test that
    /// checks the order a file has). Every sequence is dropped.
    #[doc(hidden)]
    pub fn set_v_order(&mut self, order: crate::VOrder) -> Result<()> {
        match &mut self.cfg.family {
            crate::Family::Qwen35(d) => d.v_order = order,
            _ => anyhow::bail!("no DeltaNet layers"),
        }
        self.drop_snapshots();
        ensure!(self.pool.idle(), "free every state first");
        self.rebuild_store()
    }

    /// A new store for the layers there are now (every sequence freed).
    fn rebuild_store(&mut self) -> Result<()> {
        let (pages, slots) = (self.pool.kv.total_pages(), self.pool.slots());
        self.store = self.backend.new_store(&self.store_cfg(), pages, slots, self.spec_seqs())?;
        Ok(())
    }

    /// The layers the store keeps state for: the model's, and the MTP head's KV.
    fn store_cfg(&self) -> Config {
        let mut cfg = self.cfg.clone();
        if self.has_mtp() {
            cfg.layers.push(LayerKind::Full);
        }
        cfg
    }

    /// Loads the MTP head, or an EAGLE-3 draft head (a directory of `config.json` and its
    /// safetensors, for a Llama model). The MTP head: the checkpoint's `mtp.*` tensors (from its directory, or a
    /// safetensors file of them alone), or the `blk.N.nextn` block of a GGUF file (llama.cpp's
    /// converter keeps it in the model's file). Every sequence and snapshot is dropped (the
    /// store gains the head's KV layer).
    pub fn load_mtp(&mut self, path: &Path) -> Result<()> {
        self.load_mtp_as(path, None)
    }

    /// [`Model::load_mtp`], with the head's matrices quantized again to `requant` (Q4_K: a
    /// lighter head, so cheaper drafts) before the backend loads them.
    pub fn load_mtp_as(&mut self, path: &Path, requant: Option<opokay_core::ggml::GgmlType>) -> Result<()> {
        self.drop_snapshots();
        ensure!(self.pool.idle(), "free every state first");
        let gguf = !path.is_dir() && opokay_core::gguf::is_gguf(path);
        if self.cfg.qwen4().is_some() {
            ensure!(gguf && requant.is_none(), "Qwen4's MTP block is read from the model's GGUF file as it is");
            return self.load_mtp_q4(path);
        }
        ensure!(self.cfg.moe.is_none(), "an MTP head for a mixture-of-experts model is not supported");
        let map: HashMap<String, TensorRef> = if gguf {
            Gguf::open(path)?.tensors.into_iter().collect()
        } else {
            let w = if path.is_dir() { Weights::open(path)? } else { Weights::open_file(path)? };
            w.into_tensors()
        };
        if map.contains_key(eagle3::MARK) {
            let file = if path.is_dir() { path.join("model.safetensors") } else { path.to_path_buf() };
            return self.load_eagle3(&map, &file, requant);
        }
        let src = Source { map, gguf, plain_norm: false };
        let (p, g) = ("mtp.layers.0.".to_string(), format!("blk.{}.", self.cfg.num_layers()));
        let get = |hf: &str, gg: &str| src.get(hf, gg);
        let layer = |hf: &str, gg: &str| src.get(&format!("{p}{hf}"), &format!("{g}{gg}"));
        let norm = |hf: &str, gg: &str| src.norm(hf, gg);
        let h = self.cfg.hidden_size;
        let fc = get("mtp.fc.weight", &format!("{g}nextn.eh_proj.weight"))?;
        ensure!(fc.shape == [h, 2 * h], "the MTP head's fc has shape {:?}", fc.shape);
        let (fc_e, fc_h) = fc.split_cols(h)?;
        let gate_up = TensorRef::stack_rows(&[
            layer("mlp.gate_proj.weight", "ffn_gate.weight")?,
            layer("mlp.up_proj.weight", "ffn_up.weight")?,
        ])?;
        let mut mats = [
            fc_e,
            fc_h,
            layer("self_attn.q_proj.weight", "attn_q.weight")?.clone(),
            layer("self_attn.k_proj.weight", "attn_k.weight")?.clone(),
            layer("self_attn.v_proj.weight", "attn_v.weight")?.clone(),
            layer("self_attn.o_proj.weight", "attn_output.weight")?.clone(),
            gate_up,
            layer("mlp.down_proj.weight", "ffn_down.weight")?.clone(),
        ];
        if let Some(to) = requant {
            for m in &mut mats {
                *m = m.requantize(to)?;
            }
        }
        let b = &mut self.backend;
        let vector = |b: &mut B, v: Vec<f32>| b.load_vector(&v);
        let mtp = Mtp {
            fc_e: b.load_matrix(&mats[0])?,
            fc_h: b.load_matrix(&mats[1])?,
            q: b.load_matrix(&mats[2])?,
            k: b.load_matrix(&mats[3])?,
            v: b.load_matrix(&mats[4])?,
            o: b.load_matrix(&mats[5])?,
            gate_up: b.load_matrix(&mats[6])?,
            down: b.load_matrix(&mats[7])?,
            enorm: vector(b, norm("mtp.pre_fc_norm_embedding.weight", &format!("{g}nextn.enorm.weight"))?)?,
            hnorm: vector(b, norm("mtp.pre_fc_norm_hidden.weight", &format!("{g}nextn.hnorm.weight"))?)?,
            in_norm: vector(b, norm(&format!("{p}input_layernorm.weight"), &format!("{g}attn_norm.weight"))?)?,
            post_norm: vector(
                b,
                norm(&format!("{p}post_attention_layernorm.weight"), &format!("{g}post_attention_norm.weight"))?,
            )?,
            q_norm: vector(b, norm(&format!("{p}self_attn.q_norm.weight"), &format!("{g}attn_q_norm.weight"))?)?,
            k_norm: vector(b, norm(&format!("{p}self_attn.k_norm.weight"), &format!("{g}attn_k_norm.weight"))?)?,
            norm: vector(b, norm("mtp.norm.weight", &format!("{g}nextn.shared_head_norm.weight"))?)?,
        };
        self.mtp = Some(mtp);
        self.mtp_full = self.cfg.layers.iter().filter(|k| **k == LayerKind::Full).count();
        self.rebuild_store()
    }

    /// What one more draft costs, as a share of a decode step (estimated: decoding reads the
    /// weights, so it goes by the bytes the backend keeps them in): the MTP head reads its
    /// matrices and the output matrix (the coarse copy, if there is one), and the verification
    /// has one more row ([`ROW_COST`]).
    pub fn draft_cost(&self) -> f64 {
        let (head, out, main) = self.sizes();
        (head + out) as f64 / main.max(1) as f64 + self.row_cost()
    }

    /// What one more row of a verification pass costs, as a share of a decode step: [`ROW_COST`],
    /// and for a mixture of experts the experts the row reads of its own (the most it can: Qwen4's
    /// 4 rows took 1.6 steps, HISTORY 8.127).
    pub fn row_cost(&self) -> f64 {
        let (_, _, main, per_row) = self.sizes_with_experts();
        ROW_COST + per_row as f64 / main.max(1) as f64
    }

    /// What the MTP head costs (of a step) when it only takes the round's pairs into its KV
    /// cache, without drafting (a round of drafts from the context, [`Model::spec_round`]).
    pub fn mtp_feed_cost(&self) -> f64 {
        let (head, _, main) = self.sizes();
        head as f64 / main.max(1) as f64
    }

    /// Bytes read (as the backend stores them) by the MTP head's layers, by the output matrix a
    /// draft uses, and by a step of the main model.
    fn sizes(&self) -> (usize, usize, usize) {
        let (head, out, main, _) = self.sizes_with_experts();
        (head, out, main)
    }

    /// [`Model::sizes`], and the bytes of experts one more row of a pass reads (a row takes experts
    /// of its own).
    fn sizes_with_experts(&self) -> (usize, usize, usize, usize) {
        let b = &self.backend;
        let size = |ws: &[&B::Weight]| ws.iter().map(|w| b.stored_bytes(w)).sum::<usize>();
        let mut main = size(&[&self.head.lm_head]);
        let mut per_row = 0;
        let experts = |e: &crate::backend::MoeWeights<B::Weight>| size(&[&e.gate_up, &e.down]) * e.used / e.experts;
        for l in &self.layers {
            main += match &l.ffn {
                Ffn::Dense { gate_up, down } | Ffn::GemmaDense { gate_up, down, .. } => size(&[gate_up, down]),
                // (a token reads the router, the shared expert and `used` of the experts)
                Ffn::Moe { experts: e, gate_up, down } | Ffn::Gemma { experts: e, gate_up, down, .. } => {
                    per_row += experts(e);
                    size(&[&e.router, gate_up, down]) + experts(e)
                }
            };
            main += match &l.mixer {
                Mixer::Linear { qkv, z, ba, out, .. } => size(&[qkv, z, ba, out]),
                Mixer::Full { q, k, v, o, .. } => size(&[q, k, v, o]),
                Mixer::Attn { q, kv, v, o, .. } => {
                    size(&[q, o]) + kv.as_ref().map_or(0, |(k, _)| size(&[k])) + v.as_ref().map_or(0, |v| size(&[v]))
                }
            };
            main += l.per_layer.as_ref().map_or(0, |p| size(&[&p.gate, &p.proj]));
        }
        main += self.per_layer.as_ref().map_or(0, |p| size(&[&p.proj]));
        // (Qwen4: what a token reads of a layer: its mixer, indexer, two hyper-connections, the
        // router, the shared expert and `used` of the experts)
        let q4_layer = |l: &qwen4::Q4Layer<B::Weight>| {
            let hc = |h: &crate::backend::HcWeights<B::Weight>| {
                size(&[&h.down, &h.up]) + h.inject.as_ref().map_or(0, |w| size(&[w]))
            };
            let mixer = match &l.mixer {
                Mixer::Linear { qkv, z, ba, out, .. } => size(&[qkv, z, ba, out]),
                Mixer::Full { q, k, v, o, .. } => size(&[q, k, v, o]),
                Mixer::Attn { .. } => 0,
            };
            let ffn = match &l.ffn {
                Ffn::Moe { experts: e, gate_up, down } => {
                    size(&[&e.router, gate_up, down]) + size(&[&e.gate_up, &e.down]) * e.used / e.experts
                }
                _ => 0,
            };
            mixer + ffn + hc(&l.hc_attn) + hc(&l.hc_ffn) + l.idx.as_ref().map_or(0, |i| size(&[&i.qk]))
        };
        if let Some(w) = &self.q4 {
            main += w.layers.iter().map(q4_layer).sum::<usize>();
            per_row += w
                .layers
                .iter()
                .map(|l| match &l.ffn {
                    Ffn::Moe { experts: e, .. } => experts(e),
                    _ => 0,
                })
                .sum::<usize>();
        }
        let head = match (&self.mtp, &self.mtp4) {
            (Some(m), _) => size(&[&m.fc_e, &m.fc_h, &m.q, &m.k, &m.v, &m.o, &m.gate_up, &m.down]),
            (_, Some(m)) => q4_layer(&m.layer) + size(&[&m.fc_e, &m.fc_h, &m.head.down, &m.head.up]),
            _ => 0,
        };
        if let Some(e) = &self.eagle3 {
            return (size(&e.matrices()), size(&[e.lm_head()]), main, per_row);
        }
        (head, size(&[self.head.for_drafts()]), main, per_row)
    }

    /// Whether the layers' feed-forward is a mixture of experts (Qwen3.5-35B-A3B, Gemma 4).
    pub fn is_moe(&self) -> bool {
        self.q4.is_some() || self.layers.iter().any(|l| matches!(l.ffn, Ffn::Moe { .. } | Ffn::Gemma { .. }))
    }

    /// Whether the MTP head is loaded.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some() || self.mtp4.is_some() || self.eagle3.is_some()
    }

    /// The most sequences a speculative round ([`Model::spec_rounds`]) may take at once (the
    /// store keeps the DeltaNet checkpoints of that many runs).
    pub fn spec_seqs(&self) -> usize {
        if self.has_mtp() { self.seqs.min(SPEC_SEQS) } else { 1 }
    }

    /// Feeds `ids` (one pass: at most `chunk` tokens) and returns the logits of `rows` and the
    /// final-normed hidden states of every row (the MTP head's input).
    pub fn forward_hidden(&mut self, st: &mut State, ids: &[u32], rows: &[usize]) -> Result<(Vec<f32>, B::Tensor)> {
        ensure!(!ids.is_empty() && ids.len() <= self.chunk, "a pass of 1..=chunk tokens");
        let (logits, _, h) = self.pass(&mut [(st, ids)], rows, PassOpts { keep_h: true, ..PassOpts::default() })?;
        Ok((logits, h.expect("kept")))
    }

    /// The MTP head over `next.len()` rows: row `i` pairs row `i` of `h` (final-normed hidden
    /// states) with token `next[i]`, at position `first_pos + i` of `st`'s sequence (which
    /// may lie ahead of it). Returns the logits of the last row (the draft of the token after
    /// it) and the head's hidden state of that row (the input of a chained draft).
    pub fn mtp(&mut self, st: &State, h: &B::Tensor, next: &[u32], first_pos: usize) -> Result<(Vec<f32>, B::Tensor)> {
        let (l, last) = self.mtp_batch(h, &[(st, next, first_pos)], true)?;
        Ok((l.expect("asked for"), last))
    }

    /// [`Model::mtp`] over several sequences in one pass: item `i` is `(state, next,
    /// first_pos)`, its rows following the earlier items' in `h`. Returns, if `logits`, the
    /// logits of each item's last row (`[items, vocab]`; without, the rows just go into the
    /// head's KV cache), and the head's hidden states of those rows (`[items, hidden]`).
    fn mtp_batch(
        &mut self,
        h: &B::Tensor,
        items: &[(&State, &[u32], usize)],
        logits: bool,
    ) -> Result<(Option<Vec<f32>>, B::Tensor)> {
        ensure!(!items.is_empty(), "MTP rows of at least one sequence");
        let mut meta = opokay_core::PassMeta::default();
        let mut slot = Vec::new();
        let mut lasts = Vec::with_capacity(items.len());
        for &(st, next, first_pos) in items {
            let n = next.len();
            ensure!(n > 0 && first_pos >= 1, "MTP rows start at position 1");
            let end = first_pos + n;
            let len = self.pool.kv.seq_len(st.seq);
            let mut copies = Vec::new();
            if end > len {
                self.pool.kv.reserve_ahead(st.seq, end - len, &mut copies)?;
            }
            seqs::apply_copies(&mut self.backend, &mut self.store, &copies);
            let pages = self.pool.kv.seq_pages(st.seq);
            let off = meta.pages.len() as u32;
            for p in first_pos..end {
                meta.ids.push(next[p - first_pos]);
                meta.pos.push(p as u32);
                meta.kv_slot.push(opokay_core::page::slot(pages, p) as u32);
                meta.pt_off.push(off);
                slot.push(st.slot);
            }
            meta.pages.extend_from_slice(pages);
            lasts.push(meta.ids.len() - 1);
        }
        let rows = meta.ids.len();
        let b = &mut self.backend;
        b.begin_pass(&Pass { meta, slot, ckpt: false });
        let eps = self.cfg.rms_norm_eps;
        if let Some(m) = &self.mtp4 {
            // (each stream: fc_e · enorm(embedding) + fc_h · hnorm(h)'s stream)
            let (hc, hid) = (self.cfg.qwen4().map_or(1, |q| q.hc), self.cfg.hidden_size);
            let e = b.embed(&self.embed);
            let en = b.rmsnorm(&e, &m.enorm, eps);
            let hn = b.rmsnorm(h, &m.hnorm, eps);
            let ye = b.matmul(&en, &m.fc_e);
            let mut res = b.repeat_cols(&ye, hc);
            let streams = b.reshape(hn, hid);
            let yh = b.matmul(&streams, &m.fc_h);
            let yh = b.reshape(yh, hc * hid);
            b.add_assign(&mut res, &yh);
            let mut full = self.mtp_full;
            let res = qwen4::layer(b, &mut self.store, &m.layer, (&mut 0, &mut full), res, eps);
            let last = if lasts.len() == rows { res } else { b.select_rows(&res, &lasts) };
            if !logits {
                return Ok((None, last));
            }
            let x = qwen4::head(b, &m.head, &last, eps);
            let logits = b.matmul(&x, self.head.for_drafts());
            return Ok((Some(b.to_host(&logits)), last));
        }
        if let Some(m) = &self.eagle3 {
            let e = b.embed(&self.embed);
            let (mut y, mut yn) = m.layer(b, &mut self.store, self.mtp_full, &e, h, rows, eps);
            if lasts.len() != rows {
                y = b.select_rows(&y, &lasts);
                yn = b.select_rows(&yn, &lasts);
            }
            let logits = logits.then(|| m.logits(b, &yn, self.cfg.vocab_size));
            return Ok((logits, y));
        }
        let m = self.mtp.as_ref().context("no MTP head loaded")?;
        let e = b.embed(&self.embed);
        let en = b.rmsnorm(&e, &m.enorm, eps);
        let hn = b.rmsnorm(h, &m.hnorm, eps);
        let mut y = b.matmul(&en, &m.fc_e);
        let yh = b.matmul(&hn, &m.fc_h);
        b.add_assign(&mut y, &yh);
        let n1 = b.rmsnorm(&y, &m.in_norm, eps);
        let [q, k, v] = products(b, &n1, [&m.q, &m.k, &m.v]);
        let att = b.gated_attention(
            &mut self.store,
            self.mtp_full,
            1,
            &Qkv { q: &q, k: &k, v: &v, norms: Some((&m.q_norm, &m.k_norm)) },
        );
        let a = b.matmul(&att, &m.o);
        let n2 = b.add_rmsnorm(&mut y, &a, &m.post_norm, eps);
        let act = b.matmul_glu(&n2, &m.gate_up);
        let d = b.matmul(&act, &m.down);
        let hm = b.add_rmsnorm(&mut y, &d, &m.norm, eps);
        let last = if lasts.len() == rows { hm } else { b.select_rows(&hm, &lasts) };
        if !logits {
            return Ok((None, last));
        }
        // (a draft needs only the most likely token: the coarse copy, if there is one)
        let logits = b.matmul(&last, self.head.for_drafts());
        Ok((Some(b.to_host(&logits)), last))
    }

    /// Makes a coarse copy of the output matrix (Q2_K, quantized again at load): the MTP head's
    /// drafts take it (they only need the most likely token, and verification decides), and the
    /// logits are computed in two stages: the coarse copy picks [`CANDIDATES`] tokens of each row,
    /// whose logits are then computed exactly from the file's rows on the host; the others are
    /// `-inf`. A sampler that keeps at most the top 20 (as by default) is unaffected as long as
    /// those are among the candidates (on the 9B they were at every one of 955 steps of chat with
    /// 64; see [`CANDIDATES`]). Every row's full logits (perplexity, comparisons) need
    /// [`Model::set_two_stage_head`]`(false)`.
    pub fn enable_two_stage_head(&mut self) -> Result<()> {
        self.head.enable_two_stage(&mut self.backend)
    }

    /// Whether the output matrix can have a coarse (Q2_K) copy: its rows must be whole blocks of 256
    /// (Qwen2.5-0.5B's hidden size, 896, is not).
    pub fn two_stage_head_fits(&self) -> bool {
        self.head.two_stage_fits()
    }

    /// Whether the logits are computed in two stages (the coarse copy stays for the drafts).
    pub fn set_two_stage_head(&mut self, on: bool) {
        self.head.set_two_stage(on);
    }

    /// Feeds `ids` (one pass of at most `MAX_CHECKPOINTS + 1` tokens), keeping the DeltaNet
    /// state after each row: the verification of drafts. Returns every row's logits and
    /// final-normed hidden state; [`Model::rollback`] then keeps the accepted ones.
    pub fn verify(&mut self, st: &mut State, ids: &[u32]) -> Result<(Vec<f32>, B::Tensor)> {
        self.verify_batch(&mut [(st, ids)])
    }

    /// [`Model::verify`] of several sequences in one pass (at most [`Model::spec_seqs`]),
    /// their rows one after another; [`Model::rollback_run`] then keeps each one's accepted
    /// ones (run `i` is item `i`).
    pub fn verify_batch(&mut self, items: &mut [(&mut State, &[u32])]) -> Result<(Vec<f32>, B::Tensor)> {
        let (logits, h, _) = self.verify_with(items, None)?;
        Ok((logits, h))
    }

    /// [`Model::verify_batch`] with a piece of a prompt in the same pass (after the verified
    /// rows; its run counts among those whose checkpoints the store keeps).
    #[allow(clippy::type_complexity)]
    fn verify_with(
        &mut self,
        items: &mut [(&mut State, &[u32])],
        piece: Option<Piece<'_>>,
    ) -> Result<(Vec<f32>, B::Tensor, Option<PieceOut<B::Tensor>>)> {
        let max = MAX_CHECKPOINTS + 1;
        ensure!(items.iter().all(|(_, ids)| (1..=max).contains(&ids.len())), "verify 1..={max} tokens");
        let runs = items.len() + usize::from(piece.is_some());
        ensure!(runs <= self.spec_seqs(), "verify at most {} sequences at once", self.spec_seqs());
        let vrows: usize = items.iter().map(|(_, ids)| ids.len()).sum();
        let opts = PassOpts { keep_h: true, ckpt: true, ..PassOpts::default() };
        let (logits, h, out) = self.pass_with(items, piece, (0..vrows).collect(), opts)?;
        Ok((logits, h.expect("kept"), out))
    }

    /// One pass of `items` and `piece` (its rows after theirs): the logits of the items' rows
    /// `out` and, if asked, of the piece's last row; with `keep_h` (or the piece's `hidden`)
    /// the final-normed hidden states of the items' rows (all the pass's rows) and of the
    /// piece's.
    #[allow(clippy::type_complexity)]
    fn pass_with(
        &mut self,
        items: &mut [(&mut State, &[u32])],
        piece: Option<Piece<'_>>,
        mut out: Vec<usize>,
        opts: PassOpts,
    ) -> Result<(Vec<f32>, Option<B::Tensor>, Option<PieceOut<B::Tensor>>)> {
        let base: usize = items.iter().map(|(_, ids)| ids.len()).sum();
        let Some(piece) = piece else {
            let (logits, _, h) = self.pass(items, &out, opts)?;
            return Ok((logits, h, None));
        };
        let n = piece.ids.len();
        ensure!(n > 0 && base + n <= self.chunk, "a pass of 1..=chunk tokens");
        let n_out = out.len();
        if piece.logits {
            out.push(base + n - 1);
        }
        let hidden = piece.hidden;
        let mut all: Vec<(&mut State, &[u32])> = items.iter_mut().map(|(s, ids)| (&mut **s, *ids)).collect();
        all.push((piece.st, piece.ids));
        let (mut logits, _, h) = self.pass(&mut all, &out, PassOpts { keep_h: opts.keep_h || hidden, ..opts })?;
        let pl = if piece.logits { logits.split_off(n_out * self.cfg.vocab_size) } else { Vec::new() };
        let ph = match (&h, hidden) {
            (Some(h), true) => Some(self.backend.select_rows(h, &(base..base + n).collect::<Vec<_>>())),
            _ => None,
        };
        Ok((logits, if opts.keep_h { h } else { None }, Some(PieceOut { logits: pl, h: ph })))
    }

    /// Keeps the first `keep` of the `n` tokens of the last [`Model::verify`] of `st`: the
    /// sequence and its state return to what they were after them.
    pub fn rollback(&mut self, st: &mut State, n: usize, keep: usize) {
        self.rollback_run(st, 0, n, keep);
    }

    /// [`Model::rollback`] of the sequence of run `run` of the last [`Model::verify_batch`].
    pub fn rollback_run(&mut self, st: &mut State, run: usize, n: usize, keep: usize) {
        assert!((1..=n).contains(&keep), "keep 1..=n tokens");
        if keep == n {
            return;
        }
        self.backend.restore_checkpoint(&mut self.store, st.slot, run, keep - 1);
        st.pos -= n - keep;
        self.pool.kv.truncate(st.seq, st.pos);
    }

    /// Feeds a prompt (in passes of `chunk`) with the MTP head over it, and returns the
    /// logits of its last token and what a first [`Model::spec_round`] continues from once
    /// the next token is chosen ([`Pending::then`]).
    pub fn prefill_mtp(&mut self, st: &mut State, ids: &[u32]) -> Result<(Vec<f32>, Pending<B::Tensor>)> {
        ensure!(!ids.is_empty(), "a forward pass needs tokens");
        let mut start = 0;
        loop {
            let end = (start + self.chunk).min(ids.len());
            let p0 = st.pos;
            let last = end == ids.len();
            let row = [end - start - 1];
            let (logits, h) = self.forward_hidden(st, &ids[start..end], if last { &row } else { &[] })?;
            if last {
                return Ok((logits, Pending { h, next: ids[start + 1..end].to_vec(), first_pos: p0 + 1 }));
            }
            // (each row pairs with the token after it, the last with the next piece's first)
            self.mtp_batch(&h, &[(&*st, &ids[start + 1..=end], p0 + 1)], false)?;
            start = end;
        }
    }

    /// One round of speculative decoding with the MTP head: drafts `k` tokens (at most
    /// `MAX_CHECKPOINTS`), verifies them with the token chosen last in one pass, and keeps
    /// those `sp` accepts ([`Speculate`]). With `given` drafts (from the context, at most
    /// `MAX_CHECKPOINTS`) the head does not draft and `k` is unused. Returns the new tokens (the accepted drafts and one
    /// more), which `pend` (updated) has as the next round's input.
    pub fn spec_round(
        &mut self,
        st: &mut State,
        pend: &mut Pending<B::Tensor>,
        k: usize,
        given: &[u32],
        sp: &mut dyn Speculate,
    ) -> Result<Vec<u32>> {
        let mut r = self.spec_rounds(&mut [SpecRound { st, pend, k, given, sp }])?;
        Ok(r.remove(0))
    }

    /// [`Model::spec_round`] for several sequences at once (at most [`Model::spec_seqs`]):
    /// their drafts by the head in passes of all of them, and their verification in one pass.
    /// Returns each one's new tokens.
    pub fn spec_rounds(&mut self, rounds: &mut [SpecRound<'_, B::Tensor>]) -> Result<Vec<Vec<u32>>> {
        Ok(self.spec_rounds_with(rounds, None)?.0)
    }

    /// [`Model::spec_rounds`] with a piece of a prompt in the verification's pass (the
    /// sequences and the piece at most [`Model::spec_seqs`]).
    #[allow(clippy::type_complexity)]
    pub fn spec_rounds_with(
        &mut self,
        rounds: &mut [SpecRound<'_, B::Tensor>],
        piece: Option<Piece<'_>>,
    ) -> Result<(Vec<Vec<u32>>, Option<PieceOut<B::Tensor>>)> {
        let vocab = self.cfg.vocab_size;
        let n = rounds.len();
        ensure!((1..=self.spec_seqs()).contains(&n), "a round of 1..={} sequences", self.spec_seqs());
        for r in rounds.iter() {
            ensure!(!r.pend.next.is_empty(), "nothing to continue from");
            ensure!(r.given.len() <= MAX_CHECKPOINTS, "at most {MAX_CHECKPOINTS} drafts");
        }
        let ks: Vec<usize> =
            rounds.iter().map(|r| if r.given.is_empty() { r.k.clamp(1, MAX_CHECKPOINTS) } else { 0 }).collect();
        // Drafts: the head over each one's pending pairs (in one pass), then on its own hidden
        // states, for those that draft (those given drafts only feed the head's KV cache).
        let drafting = ks.iter().any(|&k| k > 0);
        let (logits, mut hm) = {
            let hs: Vec<&B::Tensor> = rounds.iter().map(|r| &r.pend.h).collect();
            let joined;
            let h = if n == 1 {
                hs[0]
            } else {
                joined = self.backend.concat_rows(&hs);
                &joined
            };
            let items: Vec<(&State, &[u32], usize)> =
                rounds.iter().map(|r| (&*r.st, &r.pend.next[..], r.pend.first_pos)).collect();
            self.mtp_batch(h, &items, drafting)?
        };
        let mut drafts: Vec<Vec<Draft>> = Vec::with_capacity(n);
        for (i, r) in rounds.iter_mut().enumerate() {
            drafts.push(if ks[i] == 0 {
                r.given.iter().map(|&t| Draft::one_hot(t)).collect()
            } else {
                let l = logits.as_ref().expect("asked for");
                vec![r.sp.draft(&l[i * vocab..(i + 1) * vocab])]
            });
        }
        let mut pos: Vec<usize> = rounds.iter().map(|r| r.pend.first_pos + r.pend.next.len()).collect();
        // (the items `hm`'s rows are of)
        let mut cur: Vec<usize> = (0..n).collect();
        loop {
            let want: Vec<usize> = (0..n).filter(|&i| ks[i] > 0 && drafts[i].len() < ks[i]).collect();
            if want.is_empty() {
                break;
            }
            let at: Vec<usize> = want.iter().map(|i| cur.iter().position(|c| c == i).expect("drafted")).collect();
            let h = if at.len() == cur.len() { hm } else { self.backend.select_rows(&hm, &at) };
            let toks: Vec<[u32; 1]> = want.iter().map(|&i| [drafts[i].last().expect("one").token]).collect();
            let items: Vec<(&State, &[u32], usize)> =
                want.iter().zip(&toks).map(|(&i, t)| (&*rounds[i].st, &t[..], pos[i])).collect();
            let (l, h2) = self.mtp_batch(&h, &items, true)?;
            let l = l.expect("asked for");
            for (j, &i) in want.iter().enumerate() {
                let d = rounds[i].sp.draft(&l[j * vocab..(j + 1) * vocab]);
                drafts[i].push(d);
                pos[i] += 1;
            }
            hm = h2;
            cur = want;
        }
        // Verification: each one's last token and its drafts, all in one pass.
        let z_pos: Vec<usize> = rounds.iter().map(|r| r.st.pos).collect();
        let ids: Vec<Vec<u32>> = rounds
            .iter()
            .zip(&drafts)
            .map(|(r, d)| std::iter::once(*r.pend.next.last().unwrap()).chain(d.iter().map(|d| d.token)).collect())
            .collect();
        let (logits, h, piece_out) = {
            let mut items: Vec<(&mut State, &[u32])> =
                rounds.iter_mut().zip(&ids).map(|(r, ids)| (&mut *r.st, &ids[..])).collect();
            self.verify_with(&mut items, piece)?
        };
        let mut news = Vec::with_capacity(n);
        let mut r0 = 0;
        for (i, r) in rounds.iter_mut().enumerate() {
            let k = drafts[i].len();
            let mut out = Vec::with_capacity(k + 1);
            for j in 0..=k {
                let row = r0 + j;
                let (tok, kept) = r.sp.choose(&logits[row * vocab..(row + 1) * vocab], drafts[i].get(j));
                out.push(tok);
                if j == k || !kept {
                    break;
                }
            }
            let keep = out.len();
            self.rollback_run(r.st, i, k + 1, keep);
            let rows: Vec<usize> = (r0..r0 + keep).collect();
            r.pend.h = self.backend.select_rows(&h, &rows);
            r.pend.next = out.clone();
            r.pend.first_pos = z_pos[i] + 1;
            news.push(out);
            r0 += k + 1;
        }
        Ok((news, piece_out))
    }

    /// A round of speculative decoding without the MTP head: verifies the drafts `given` (from
    /// the context, at most `MAX_CHECKPOINTS`) after `last`, the token chosen last, in one pass
    /// of one sequence, and keeps those `sp` accepts ([`Speculate::choose`]). Returns the new
    /// tokens (the accepted drafts and one more); the last of them is not fed.
    pub fn lookup_round(
        &mut self,
        st: &mut State,
        last: u32,
        given: &[u32],
        sp: &mut dyn Speculate,
    ) -> Result<Vec<u32>> {
        ensure!(given.len() <= MAX_CHECKPOINTS, "at most {MAX_CHECKPOINTS} drafts");
        let vocab = self.cfg.vocab_size;
        let ids: Vec<u32> = std::iter::once(last).chain(given.iter().copied()).collect();
        let n = ids.len();
        let opts = PassOpts { ckpt: true, ..PassOpts::default() };
        let (logits, _, _) = self.pass(&mut [(&mut *st, &ids[..])], &(0..n).collect::<Vec<_>>(), opts)?;
        let mut out = Vec::with_capacity(n);
        for j in 0..n {
            let d = given.get(j).map(|&t| Draft::one_hot(t));
            let (tok, kept) = sp.choose(&logits[j * vocab..(j + 1) * vocab], d.as_ref());
            out.push(tok);
            if j + 1 == n || !kept {
                break;
            }
        }
        self.rollback_run(st, 0, n, out.len());
        Ok(out)
    }

    /// A new, empty sequence.
    pub fn new_state(&mut self) -> Result<State> {
        self.pool.new_state(&mut self.backend, &mut self.store)
    }

    /// Drops every snapshot.
    pub fn drop_snapshots(&mut self) {
        self.pool.drop_snapshots();
    }

    /// Keeps the state of `st` (its tokens so far) for a later prompt that starts with
    /// them ([`Model::resume`]). Returns `false` when no room could be made for it.
    pub fn snapshot(&mut self, st: &State) -> Result<bool> {
        self.pool.snapshot(&mut self.backend, &mut self.store, st)
    }

    /// A sequence for `prompt` that starts from the longest snapshot whose tokens begin it
    /// (leaving at least one token to feed), or an empty one. Feed it `prompt[st.pos..]`.
    pub fn resume(&mut self, prompt: &[u32]) -> Result<State> {
        self.pool.resume(&mut self.backend, &mut self.store, prompt)
    }

    /// Ends a sequence, freeing its KV pages and state slot.
    pub fn free_state(&mut self, st: State) {
        self.pool.free_state(st);
    }

    /// Feeds `ids` (at positions `st.pos..`) through the model.
    pub fn forward(&mut self, st: &mut State, ids: &[u32], all_logits: bool, trace: bool) -> Result<Forward> {
        ensure!(!ids.is_empty(), "a forward pass needs tokens");
        let t = ids.len();
        let rows: Vec<usize> = if all_logits { (0..t).collect() } else { vec![t - 1] };
        if trace {
            // (the traced activations are of one pass)
            let (logits, hidden, _) =
                self.pass(&mut [(st, ids)], &rows, PassOpts { trace: true, ..PassOpts::default() })?;
            return Ok(Forward { rows: rows.len(), logits, hidden });
        }
        let logits = self.forward_rows(st, ids, &rows)?;
        Ok(Forward { rows: rows.len(), logits, hidden: Vec::new() })
    }

    /// Feeds `ids` and returns the logits of the given rows of the pass (`[rows.len(), vocab]`).
    pub fn forward_rows(&mut self, st: &mut State, ids: &[u32], rows: &[usize]) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "a forward pass needs tokens");
        ensure!(rows.iter().all(|&r| r < ids.len()), "a row beyond the pass");
        let mut logits = Vec::with_capacity(rows.len() * self.cfg.vocab_size);
        for start in (0..ids.len()).step_by(self.chunk.max(1)) {
            let end = (start + self.chunk).min(ids.len());
            let out: Vec<usize> = rows.iter().filter(|&&r| (start..end).contains(&r)).map(|&r| r - start).collect();
            logits.extend(self.pass(&mut [(&mut *st, &ids[start..end])], &out, PassOpts::default())?.0);
        }
        Ok(logits)
    }

    /// Feeds several sequences in one pass, each its tokens, and returns the logits of each
    /// one's last token.
    pub fn forward_batch(&mut self, items: &mut [(&mut State, &[u32])]) -> Result<Vec<Vec<f32>>> {
        Ok(self.forward_batch_with(items, None)?.0)
    }

    /// [`Model::forward_batch`] with a piece of a prompt in the same pass.
    #[allow(clippy::type_complexity)]
    pub fn forward_batch_with(
        &mut self,
        items: &mut [(&mut State, &[u32])],
        piece: Option<Piece<'_>>,
    ) -> Result<(Vec<Vec<f32>>, Option<PieceOut<B::Tensor>>)> {
        ensure!(items.iter().all(|(_, ids)| !ids.is_empty()), "a forward pass needs tokens");
        let mut last = Vec::with_capacity(items.len());
        let mut end = 0;
        for (_, ids) in items.iter() {
            end += ids.len();
            last.push(end - 1);
        }
        let (logits, _, out) = self.pass_with(items, piece, last, PassOpts::default())?;
        Ok((logits.chunks(self.cfg.vocab_size).map(<[f32]>::to_vec).collect(), out))
    }

    /// One forward pass over `items`; returns the logits of the pass's rows `out` (in order)
    /// and, with `trace`, every layer's input and the final norm's output.
    fn pass(
        &mut self,
        items: &mut [(&mut State, &[u32])],
        out: &[usize],
        opts: PassOpts,
    ) -> Result<PassOut<B::Tensor>> {
        let PassOpts { trace, keep_h, ckpt } = opts;
        let eps = self.cfg.rms_norm_eps;
        let q4 = self.q4.is_some();
        let seqs: Vec<_> = items.iter().map(|(st, ids)| (st.seq, *ids)).collect();
        let rows = self.pool.append(&mut self.backend, &mut self.store, &seqs)?;
        let slot = items.iter().flat_map(|(st, ids)| std::iter::repeat_n(st.slot, ids.len())).collect();
        let t = rows.meta.ids.len();
        let b = &mut self.backend;
        let pass = Pass { meta: rows.meta, slot, ckpt };
        b.begin_pass(&pass);

        let mut x = b.embed(&self.embed);
        if self.embed_scale != 1.0 {
            b.scale(&mut x, self.embed_scale);
        }
        let mut hidden = Vec::new();
        // (what an EAGLE-3 head takes of the pass)
        let eagle3 = self.eagle3.as_ref().filter(|_| keep_h);
        let mut mixed = None;
        // (`x` holds the rows `out` alone, in that order)
        let mut pruned = false;
        if self.cfg.gemma().is_some() {
            let per_layer = self.per_layer.as_ref().map(|p| {
                let all = per_layer_inputs(b, p, &x, self.layers.len(), eps * self.cfg.hidden_size as f32);
                (all, p.dim)
            });
            let per_layer = per_layer.as_ref().map(|(all, dim)| (all, *dim));
            // The layers without K and V of their own (E2B, E4B's last ones) write nothing a later
            // pass reads: only the rows whose logits are asked go through them, and a pass with
            // none skips them (as llama.cpp prunes the rows before its first KV-shared layer).
            let own = self.cfg.gemma().map_or(self.layers.len(), |g| g.kv_layers);
            // The last layer with K and V of its own passes on only its K and V to them: it writes
            // all rows' and goes on with the rows asked alone (HISTORY 8.99).
            if trace || keep_h || own == self.layers.len() || out.len() == t {
                let h = trace.then_some(&mut hidden);
                gemma_layers(b, &mut self.store, &self.layers, 0, eps, &mut x, per_layer, false, h);
            } else {
                let last = own - 1;
                gemma_layers(b, &mut self.store, &self.layers[..last], 0, eps, &mut x, per_layer, false, None);
                let layer = &self.layers[last];
                let Mixer::Attn { spec, kv: Ok((k, k_norm)), v, .. } = &layer.mixer else {
                    unreachable!("a Gemma 4 layer with K and V of its own")
                };
                let n = b.rmsnorm(&x, &layer.in_norm, eps);
                let ws: Vec<&B::Weight> = std::iter::once(k).chain(v).collect();
                let mut ys = b.matmul_many(&n, &ws).into_iter();
                let (kt, vt) = (ys.next().expect("k's product"), ys.next());
                b.store_kv(&mut self.store, last, spec, &kt, vt.as_ref(), k_norm);
                if !out.is_empty() {
                    x = b.select_rows(&x, out);
                    let picked = per_layer.map(|(all, dim)| (b.select_rows(all, out), dim));
                    let picked = picked.as_ref().map(|(all, dim)| (all, *dim));
                    let slot = out.iter().map(|&r| pass.slot[r]).collect();
                    b.begin_pass(&Pass { meta: pass.meta.select(out), slot, ckpt: false });
                    gemma_layers(b, &mut self.store, &self.layers[last..], last, eps, &mut x, picked, true, None);
                }
                pruned = true;
            }
        } else if let Some(w) = &self.q4 {
            let hc = self.cfg.qwen4().map_or(1, |q| q.hc);
            x = qwen4::layers(b, &mut self.store, w, hc, x, eps, trace.then_some(&mut hidden));
        } else {
            let mut n = b.rmsnorm(&x, &self.layers[0].in_norm, eps);
            let (mut lin, mut full) = (0, 0);
            for (li, layer) in self.layers.iter().enumerate() {
                if trace {
                    hidden.push(b.to_host(&x));
                }
                if let Some(e) = eagle3 {
                    e.mix(b, li, &x, &mut mixed);
                }
                let y = match &layer.mixer {
                    Mixer::Linear { qkv, z, ba, out, small } => {
                        let [qkv, z, ba] = products(b, &n, [qkv, z, ba]);
                        let core = b.deltanet(&mut self.store, lin, &qkv, &z, &ba, small);
                        lin += 1;
                        b.matmul(&core, out)
                    }
                    Mixer::Full { q, k, v, o, q_norm, k_norm, bias } => {
                        let [mut q, mut k, mut v] = products(b, &n, [q, k, v]);
                        if let Some([qb, kb, vb]) = bias {
                            b.add_bias(&mut q, qb);
                            b.add_bias(&mut k, kb);
                            b.add_bias(&mut v, vb);
                        }
                        let norms = q_norm.as_ref().zip(k_norm.as_ref());
                        let att = b.gated_attention(&mut self.store, full, 0, &Qkv { q: &q, k: &k, v: &v, norms });
                        full += 1;
                        b.matmul(&att, o)
                    }
                    Mixer::Attn { .. } => unreachable!("Gemma 4's layers run in `gemma_layers`"),
                };
                let n2 = b.add_rmsnorm(&mut x, &y, &layer.post_norm, eps);
                let d = match &layer.ffn {
                    Ffn::Dense { gate_up, down } => {
                        let act = b.matmul_glu(&n2, gate_up);
                        b.matmul(&act, down)
                    }
                    Ffn::Moe { experts, gate_up, down } => {
                        let act = b.matmul_glu(&n2, gate_up);
                        let shared = b.matmul(&act, down);
                        b.moe(&n2, &n2, experts, Some(&shared))
                    }
                    Ffn::Gemma { .. } | Ffn::GemmaDense { .. } => {
                        unreachable!("Gemma 4's layers run in `gemma_layers`")
                    }
                };
                match self.layers.get(li + 1) {
                    Some(next) => n = b.add_rmsnorm(&mut x, &d, &next.in_norm, eps),
                    None => b.add_assign(&mut x, &d),
                }
            }
        }
        for (st, ids) in items.iter_mut() {
            st.pos += ids.len();
        }
        if out.is_empty() && !trace && !keep_h {
            return Ok((Vec::new(), hidden, None));
        }
        let (all, out): (Vec<usize>, Vec<usize>) = match pruned {
            true => ((0..out.len()).collect(), (0..out.len()).collect()),
            false => ((0..t).collect(), out.to_vec()),
        };
        let out = &out[..];
        if trace || keep_h {
            // (Qwen4's last hyper-connection has normed `x` already)
            let xn = match &self.q4 {
                Some(w) => qwen4::head(b, &w.head, &x, eps),
                None => b.rmsnorm(&x, &self.final_norm, eps),
            };
            if trace {
                hidden.push(b.to_host(&xn));
            }
            let logits = match out {
                [] => Vec::new(),
                o if o == all => self.head.logits(b, &xn),
                o => {
                    let sel = b.select_rows(&xn, o);
                    self.head.logits(b, &sel)
                }
            };
            // (the MTP block reads Qwen4's streams, not what its head mixes of them)
            // (nor an EAGLE-3 head the last hidden state)
            return Ok((logits, hidden, keep_h.then_some(mixed.unwrap_or(if q4 { x } else { xn }))));
        }
        let xn = match (&self.q4, out == all) {
            (Some(w), true) => qwen4::head(b, &w.head, &x, eps),
            (Some(w), false) => {
                let sel = b.select_rows(&x, out);
                qwen4::head(b, &w.head, &sel, eps)
            }
            (None, true) => b.rmsnorm(&x, &self.final_norm, eps),
            (None, false) => {
                let sel = b.select_rows(&x, out);
                b.rmsnorm(&sel, &self.final_norm, eps)
            }
        };
        Ok((self.head.logits(b, &xn), hidden, None))
    }

    /// Greedy continuation of `ids` by `n` tokens (the prompt in one call, then one token at a
    /// time).
    pub fn generate(&mut self, ids: &[u32], n: usize) -> Result<Vec<u32>> {
        let mut st = self.new_state()?;
        let out = self.generate_in(&mut st, ids, n);
        self.free_state(st);
        out
    }

    fn generate_in(&mut self, st: &mut State, ids: &[u32], n: usize) -> Result<Vec<u32>> {
        let mut f = self.forward(st, ids, false, false)?;
        let mut out = Vec::new();
        while out.len() < n {
            let tok = argmax(&f.logits[f.logits.len() - self.cfg.vocab_size..]);
            out.push(tok);
            if out.len() < n {
                f = self.forward(st, &[tok], false, false)?;
            }
        }
        Ok(out)
    }
}

/// What one more row of a verification pass costs, of a step (9B: about 3 ms of 66, HISTORY 8.26).
pub const ROW_COST: f64 = 0.045;

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Gemma 4's per-layer inputs of the pass's rows (`PerLayerInputs`): `[rows, layers * dim]`,
/// every layer's side by side. `x`: the scaled embeddings; `eps`: the model's times the hidden
/// size (the projection is normed as it is, not divided by `sqrt(hidden)` first).
fn per_layer_inputs<B: Backend>(
    b: &mut B,
    p: &PerLayerInputs<B::Weight>,
    x: &B::Tensor,
    layers: usize,
    eps: f32,
) -> B::Tensor {
    let proj = b.matmul(x, &p.proj);
    let proj = b.reshape(proj, p.dim);
    let normed = b.rmsnorm(&proj, &p.norm, eps);
    let mut all = b.reshape(normed, layers * p.dim);
    let mut tokens = b.lookup(&p.table);
    b.scale(&mut tokens, (p.dim as f32 / 2.0).sqrt());
    b.add_assign(&mut all, &tokens);
    all
}

/// `x · wᵀ` for each of `ws` ([`QwenOps::matmul_many`]: a backend rounds `x` once for them).
fn products<B: Backend, const N: usize>(b: &mut B, x: &B::Tensor, ws: [&B::Weight; N]) -> [B::Tensor; N] {
    <[B::Tensor; N]>::try_from(b.matmul_many(x, &ws)).ok().expect("a product for each weight")
}

/// Gemma 4's layers `layers` (the model's from its layer `first` on) on `x` (the scaled
/// embeddings, or the output of the layer before), which becomes the last one's output.
/// `per_layer`: the rows' per-layer inputs and their width (E2B, E4B). `stored`: the first
/// layer's K and V of these rows are in its arena already ([`GemmaOps::store_kv`](crate::GemmaOps::store_kv)).
#[allow(clippy::too_many_arguments)]
fn gemma_layers<B: Backend>(
    b: &mut B,
    store: &mut B::Store,
    layers: &[Layer<B::Weight>],
    first: usize,
    eps: f32,
    x: &mut B::Tensor,
    per_layer: Option<(&B::Tensor, usize)>,
    stored: bool,
    mut hidden: Option<&mut Vec<Vec<f32>>>,
) {
    // (each layer's input norm is taken by the end of the layer before: `gemma_tail`)
    let Some(head) = layers.first() else { return };
    let mut n = b.rmsnorm(x, &head.in_norm, eps);
    for (i, layer) in layers.iter().enumerate() {
        let li = first + i;
        if let Some(h) = hidden.as_deref_mut() {
            h.push(b.to_host(x));
        }
        let Mixer::Attn { spec, q, kv, v, o, q_norm } = &layer.mixer else {
            unreachable!("a Gemma 4 layer's attention")
        };
        let att = match kv {
            Ok(_) if stored && i == 0 => {
                let qt = b.matmul(&n, q);
                b.attention_shared(store, li, spec, &qt, q_norm)
            }
            Ok((k, k_norm)) => {
                let ws: Vec<&B::Weight> = [q, k].into_iter().chain(v).collect();
                let mut ys = b.matmul_many(&n, &ws).into_iter();
                let (qt, kt, vt) = (ys.next().expect("q's product"), ys.next().expect("k's product"), ys.next());
                b.attention(store, li, spec, &qt, &kt, vt.as_ref(), q_norm, k_norm)
            }
            Err(src) => {
                let qt = b.matmul(&n, q);
                b.attention_shared(store, *src, spec, &qt, q_norm)
            }
        };
        let a = b.matmul(&att, o);
        let ffn_norm = layer.ffn_norm.as_ref().expect("a Gemma 4 layer's ffn_norm");
        let m_in = b.add_normed_rmsnorm(x, &a, &layer.post_norm, ffn_norm, eps);
        let next = layers.get(i + 1).map(|l| &l.in_norm);
        match &layer.ffn {
            Ffn::Gemma { gate_up, down, post_mlp, experts, router_norm, pre_moe, post_moe, post } => {
                let m = b.mlp_gelu_glu(&m_in, gate_up, down);
                let (r, e_in) = b.rmsnorm2(x, router_norm, pre_moe, eps);
                let e = b.moe(&e_in, &r, experts, None);
                if let Some(nn) = b.gemma_tail(x, &m, &e, (post_mlp, post_moe, post), layer.out_scale, next, eps) {
                    n = nn;
                }
            }
            Ffn::GemmaDense { gate_up, down, post } => {
                let m = b.mlp_gelu_glu(&m_in, gate_up, down);
                // (`x += rmsnorm(m, post)`, the per-layer input's `x += rmsnorm(e, pl.post)`, then
                // `x *= out_scale` and the next layer's input norm)
                let tail = if let (Some(pl), Some((all, dim))) = (&layer.per_layer, per_layer) {
                    b.add_normed_scaled(x, &m, post, 1.0, None, eps);
                    let mut g = b.matmul(x, &pl.gate);
                    b.gelu_mul_cols(&mut g, all, li * dim);
                    let e = b.matmul(&g, &pl.proj);
                    b.add_normed_scaled(x, &e, &pl.post, layer.out_scale, next, eps)
                } else {
                    b.add_normed_scaled(x, &m, post, layer.out_scale, next, eps)
                };
                if let Some(nn) = tail {
                    n = nn;
                }
            }
            _ => unreachable!("a Gemma 4 layer's MLP"),
        }
    }
}
