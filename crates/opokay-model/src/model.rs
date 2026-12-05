//! The qwen35 forward pass over any [`QwenOps`] backend, and loading its weights.
//!
//! One forward call takes consecutive tokens of one sequence, starting at `State::pos`, and
//! returns the logits of the last token (or of all of them). What the sequence carries
//! between calls (the KV cache of the full-attention layers, and the convolution window and
//! recurrent matrices of each Gated DeltaNet layer) lives in the backend's store, under the
//! sequence's KV pages and state slot. Feeding a sequence in one call or in several gives
//! the same result; this is also how decoding works (one token per call).

use std::cell::Cell;
use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use opokay_core::{KvCache, PAGE, SeqId, TensorRef, Weights, gguf::Gguf};
use rayon::prelude::*;

use crate::backend::{Act, AttnSpec, DeltaNetWeights, MAX_CHECKPOINTS, MoeWeights, Pass, QwenOps};
use crate::config::{Config, LayerKind};
use crate::cpu::Cpu;
use crate::sampler::Draft;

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
    /// Gemma 4's attention (`QwenOps::attention`): no output gate; `v` absent in 26B-A4B's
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

/// The state of a sequence at the end of its tokens, kept for a later prompt that starts
/// with them. A DeltaNet state cannot be wound back, so a prompt reuses a snapshot only as
/// a whole.
struct Snapshot {
    seq: SeqId,
    slot: u32,
    /// Last use (a counter).
    used: u64,
}

pub struct Model<B: QwenOps> {
    pub cfg: Config,
    pub backend: B,
    /// The most rows of one pass: longer inputs are fed in pieces of this many tokens
    /// (which gives the same result, and keeps the activations within a buffer).
    pub chunk: usize,
    embed: B::Weight,
    lm_head: B::Weight,
    /// The output matrix as in the file (its rows are read on the host for the two-stage head).
    head_t: TensorRef,
    /// A coarse (Q2_K) copy of the output matrix: the MTP head drafts with it, and with
    /// `two_stage_head` the logits' candidates are picked with it.
    coarse_head: Option<B::Weight>,
    /// Logits in two stages ([`Model::enable_two_stage_head`]).
    two_stage: bool,
    final_norm: B::Weight,
    layers: Vec<Layer<B::Weight>>,
    store: B::Store,
    kv: KvCache,
    free_slots: Vec<u32>,
    snapshots: Vec<Snapshot>,
    max_snapshots: usize,
    mtp: Option<Mtp<B::Weight>>,
    /// The KV layer of the MTP head (after those of the full-attention layers).
    mtp_full: usize,
    /// Sequences generating at once (`Options::slots`): with the MTP head, up to
    /// [`SPEC_SEQS`] of them verify their drafts in one pass.
    seqs: usize,
    clock: u64,
    /// Bytes of the matrices in the file.
    weight_bytes: usize,
    /// A factor on the embeddings (Gemma 4: `sqrt(hidden)`, else 1).
    embed_scale: f32,
    /// Gemma 4 E2B, E4B.
    per_layer: Option<PerLayerInputs<B::Weight>>,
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

impl Model<Cpu> {
    /// The f32 CPU reference of a checkpoint (see [`Model::load`]).
    pub fn open(path: &Path) -> Result<Self> {
        Self::load(path, Cpu::new(), Options::default())
    }
}

impl<B: QwenOps> Model<B> {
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
            let mut map: HashMap<String, TensorRef> =
                w.names().map(|n| (n.to_string(), w.get(n).unwrap().clone())).collect();
            if let Some(dir) = lora {
                ensure!(
                    cfg.qwen2,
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
            let plain_norm = cfg.qwen2;
            Self::build(cfg, Source { map, gguf: false, plain_norm }, backend, opts)
        } else {
            let g = Gguf::open(path)?;
            let cfg = Config::from_gguf(&g)?;
            let map = g.tensors.into_iter().collect();
            Self::build(cfg, Source { map, gguf: true, plain_norm: false }, backend, opts)
        }
    }

    fn build(cfg: Config, s: Source, mut b: B, opts: Options) -> Result<Self> {
        let weight_bytes = Cell::new(0);
        let count = |t: &TensorRef| weight_bytes.set(weight_bytes.get() + t.bytes().len());
        let mat = |b: &mut B, t: &TensorRef| {
            count(t);
            b.load_matrix(t)
        };
        let hf = if cfg.qwen2 { "model." } else { "model.language_model." };
        let embed_t = s.get(&format!("{hf}embed_tokens.weight"), "token_embd.weight")?;
        ensure!(embed_t.shape == [cfg.vocab_size, cfg.hidden_size], "embedding table has the wrong shape");
        let embed = b.load_embedding(embed_t)?;
        let head_t = if cfg.tie_embeddings { embed_t } else { s.get("lm_head.weight", "output.weight")? };
        count(head_t);
        let lm_head = b.load_output(head_t)?;
        let head_t = head_t.clone();
        let final_norm = b.load_vector(&s.norm(&format!("{hf}norm.weight"), "output_norm.weight")?)?;
        let mut layers = Vec::new();
        if let Some(gm) = &cfg.gemma {
            for (i, &sliding) in gm.sliding.iter().enumerate().take(cfg.num_layers()) {
                let g = format!("blk.{i}.");
                let get = |n: &str| s.get("", &format!("{g}{n}"));
                let vec = |n: &str| s.vec("", &format!("{g}{n}"));
                let norm = |n: &str| s.norm("", &format!("{g}{n}"));
                let (kv_heads, head_dim, window) = cfg.attention_of(i);
                let spec =
                    AttnSpec { heads: cfg.num_heads, kv_heads, head_dim, window, global_rope: !sliding, scale: 1.0 };
                let v = match s.map.get(&format!("{g}attn_v.weight")) {
                    Some(t) => Some(mat(&mut b, t)?),
                    None => None,
                };
                let kv = match gm.kv_source(i) {
                    src if src == i => {
                        Ok((mat(&mut b, get("attn_k.weight")?)?, b.load_vector(&norm("attn_k_norm.weight")?)?))
                    }
                    src => Err(src),
                };
                let mixer = Mixer::Attn {
                    spec,
                    q: mat(&mut b, get("attn_q.weight")?)?,
                    kv,
                    v,
                    o: mat(&mut b, get("attn_output.weight")?)?,
                    q_norm: b.load_vector(&norm("attn_q_norm.weight")?)?,
                };
                let h = cfg.hidden_size;
                let mlp = |b: &mut B| -> Result<(B::Weight, B::Weight)> {
                    let parts = [get("ffn_gate.weight")?, get("ffn_up.weight")?];
                    parts.iter().for_each(|t| count(t));
                    Ok((b.load_stacked(&parts)?, mat(b, get("ffn_down.weight")?)?))
                };
                let per_layer = match gm.per_layer_dim {
                    0 => None,
                    _ => Some(PerLayer {
                        gate: mat(&mut b, get("inp_gate.weight")?)?,
                        proj: mat(&mut b, get("proj.weight")?)?,
                        post: b.load_vector(&norm("post_norm.weight")?)?,
                    }),
                };
                let out_scale = s.map.get(&format!("{g}layer_output_scale.weight")).map_or(1.0, |t| t.to_f32_vec()[0]);
                let Some(moe) = cfg.moe else {
                    let (gate_up, down) = mlp(&mut b)?;
                    let ffn = Ffn::GemmaDense { gate_up, down, post: b.load_vector(&norm("post_ffw_norm.weight")?)? };
                    layers.push(Layer {
                        in_norm: b.load_vector(&norm("attn_norm.weight")?)?,
                        post_norm: b.load_vector(&norm("post_attention_norm.weight")?)?,
                        mixer,
                        ffn,
                        ffn_norm: Some(b.load_vector(&norm("ffn_norm.weight")?)?),
                        per_layer,
                        out_scale,
                    });
                    continue;
                };
                let gate_up = get("ffn_gate_up_exps.weight")?;
                ensure!(
                    gate_up.shape == [moe.experts, 2 * moe.expert_ff, h],
                    "layer {i}: ffn_gate_up_exps {:?}",
                    gate_up.shape
                );
                let gate_up = gate_up.reshaped(vec![moe.experts * 2 * moe.expert_ff, h])?;
                let down = get("ffn_down_exps.weight")?.reshaped(vec![moe.experts * h, moe.expert_ff])?;
                let router = get("ffn_gate_inp.weight")?;
                count(router);
                count(&gate_up);
                count(&down);
                let experts = MoeWeights {
                    router: b.load_router(router)?,
                    gate_up: b.load_matrix(&gate_up)?,
                    down: b.load_matrix(&down)?,
                    experts: moe.experts,
                    used: moe.used,
                    act: Act::Gelu,
                    expert_scale: Some(b.load_vector(&vec("ffn_down_exps.scale")?)?),
                    shared_gate: false,
                };
                b.loaded_moe(&experts);
                let r = (h as f32).sqrt();
                let router_norm: Vec<f32> = vec("ffn_gate_inp.scale")?.iter().map(|v| v / r - 1.0).collect();
                let (gate_up, down) = mlp(&mut b)?;
                let ffn = Ffn::Gemma {
                    gate_up,
                    down,
                    post_mlp: b.load_vector(&norm("post_ffw_norm_1.weight")?)?,
                    experts,
                    router_norm: b.load_vector(&router_norm)?,
                    pre_moe: b.load_vector(&norm("pre_ffw_norm_2.weight")?)?,
                    post_moe: b.load_vector(&norm("post_ffw_norm_2.weight")?)?,
                    post: b.load_vector(&norm("post_ffw_norm.weight")?)?,
                };
                layers.push(Layer {
                    in_norm: b.load_vector(&norm("attn_norm.weight")?)?,
                    post_norm: b.load_vector(&norm("post_attention_norm.weight")?)?,
                    mixer,
                    ffn,
                    ffn_norm: Some(b.load_vector(&norm("ffn_norm.weight")?)?),
                    per_layer,
                    out_scale,
                });
            }
        }
        for (i, kind) in cfg.layers.iter().enumerate().filter(|_| cfg.gemma.is_none()) {
            let (p, g) = (format!("{hf}layers.{i}."), format!("blk.{i}."));
            let get = |a: &str, n: &str| s.get(&format!("{p}{a}"), &format!("{g}{n}"));
            let vec = |a: &str, n: &str| s.vec(&format!("{p}{a}"), &format!("{g}{n}"));
            let norm = |a: &str, n: &str| s.norm(&format!("{p}{a}"), &format!("{g}{n}"));
            let stacked = |b: &mut B, parts: &[&TensorRef]| {
                parts.iter().for_each(|t| count(t));
                b.load_stacked(parts)
            };
            let m = |b: &mut B, a: &str, n: &str| mat(b, get(a, n)?);
            let mixer = match kind {
                LayerKind::Linear => {
                    let mut a_neg = vec("linear_attn.A_log", "ssm_a")?;
                    if !s.gguf {
                        a_neg.iter_mut().for_each(|v| *v = -v.exp());
                    }
                    let conv = vec("linear_attn.conv1d.weight", "ssm_conv1d.weight")?;
                    ensure!(conv.len() == cfg.conv_dim() * cfg.conv_kernel, "layer {i}: conv1d has the wrong size");
                    let ba = stacked(
                        &mut b,
                        &[
                            get("linear_attn.in_proj_b.weight", "ssm_beta.weight")?,
                            get("linear_attn.in_proj_a.weight", "ssm_alpha.weight")?,
                        ],
                    )?;
                    let (qkv, z, out) = (
                        m(&mut b, "linear_attn.in_proj_qkv.weight", "attn_qkv.weight")?,
                        m(&mut b, "linear_attn.in_proj_z.weight", "attn_gate.weight")?,
                        m(&mut b, "linear_attn.out_proj.weight", "ssm_out.weight")?,
                    );
                    let small = DeltaNetWeights {
                        conv: b.load_vector(&conv)?,
                        a_neg: b.load_vector(&a_neg)?,
                        dt_bias: b.load_vector(&vec("linear_attn.dt_bias", "ssm_dt.bias")?)?,
                        norm: b.load_vector(&vec("linear_attn.norm.weight", "ssm_norm.weight")?)?,
                    };
                    Mixer::Linear { qkv, z, ba, out, small }
                }
                LayerKind::Full => {
                    let (q, k, v, o) = (
                        m(&mut b, "self_attn.q_proj.weight", "attn_q.weight")?,
                        m(&mut b, "self_attn.k_proj.weight", "attn_k.weight")?,
                        m(&mut b, "self_attn.v_proj.weight", "attn_v.weight")?,
                        m(&mut b, "self_attn.o_proj.weight", "attn_output.weight")?,
                    );
                    if cfg.qwen2 {
                        let bias = [
                            b.load_vector(&vec("self_attn.q_proj.bias", "attn_q.bias")?)?,
                            b.load_vector(&vec("self_attn.k_proj.bias", "attn_k.bias")?)?,
                            b.load_vector(&vec("self_attn.v_proj.bias", "attn_v.bias")?)?,
                        ];
                        Mixer::Full { q, k, v, o, q_norm: None, k_norm: None, bias: Some(bias) }
                    } else {
                        Mixer::Full {
                            q,
                            k,
                            v,
                            o,
                            q_norm: Some(b.load_vector(&norm("self_attn.q_norm.weight", "attn_q_norm.weight")?)?),
                            k_norm: Some(b.load_vector(&norm("self_attn.k_norm.weight", "attn_k_norm.weight")?)?),
                            bias: None,
                        }
                    }
                }
            };
            let ffn = match cfg.moe {
                None => Ffn::Dense {
                    gate_up: stacked(
                        &mut b,
                        &[get("mlp.gate_proj.weight", "ffn_gate.weight")?, get("mlp.up_proj.weight", "ffn_up.weight")?],
                    )?,
                    down: m(&mut b, "mlp.down_proj.weight", "ffn_down.weight")?,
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
                    let down = get("", "ffn_down_exps.weight")?;
                    let down = down.reshaped(vec![moe.experts * h, moe.expert_ff])?;
                    count(&router);
                    count(&gate_up);
                    count(&down);
                    let experts = MoeWeights {
                        router: b.load_router(&router)?,
                        gate_up: b.load_matrix(&gate_up)?,
                        down: b.load_matrix(&down)?,
                        experts: moe.experts,
                        used: moe.used,
                        act: Act::Silu,
                        expert_scale: None,
                        shared_gate: true,
                    };
                    b.loaded_moe(&experts);
                    Ffn::Moe {
                        experts,
                        gate_up: stacked(
                            &mut b,
                            &[get("", "ffn_gate_shexp.weight")?, get("", "ffn_up_shexp.weight")?],
                        )?,
                        down: m(&mut b, "", "ffn_down_shexp.weight")?,
                    }
                }
            };
            // (llama.cpp names Qwen2's norm before the MLP for the MLP, Qwen3.5's for the attention)
            let post = if cfg.qwen2 { "ffn_norm.weight" } else { "post_attention_norm.weight" };
            layers.push(Layer {
                in_norm: b.load_vector(&norm("input_layernorm.weight", "attn_norm.weight")?)?,
                post_norm: b.load_vector(&norm("post_attention_layernorm.weight", post)?)?,
                mixer,
                ffn,
                ffn_norm: None,
                per_layer: None,
                out_scale: 1.0,
            });
        }
        let embed_scale = if cfg.gemma.is_some() { (cfg.hidden_size as f32).sqrt() } else { 1.0 };
        let per_layer = match cfg.gemma.as_ref().map_or(0, |g| g.per_layer_dim) {
            0 => None,
            dim => {
                let table = s.get("", "per_layer_token_embd.weight")?;
                ensure!(
                    table.shape == [cfg.vocab_size, dim * cfg.num_layers()],
                    "per_layer_token_embd {:?}",
                    table.shape
                );
                let norm: Vec<f32> =
                    s.vec("", "per_layer_proj_norm.weight")?.iter().map(|w| w / 2f32.sqrt() - 1.0).collect();
                Some(PerLayerInputs {
                    table: b.load_lookup(table)?,
                    proj: mat(&mut b, s.get("", "per_layer_model_proj.weight")?)?,
                    norm: b.load_vector(&norm)?,
                    dim,
                })
            }
        };
        let kv_pages = opts.kv_tokens.div_ceil(PAGE);
        let slots = opts.slots + opts.snapshots;
        let store = b.new_store(&cfg, kv_pages, slots, 1)?;
        let mut kv = KvCache::new(kv_pages, opts.kv_tokens);
        // (a DeltaNet state cannot be resumed from the middle of another sequence)
        kv.set_prefix_reuse(false);
        let free_slots = (0..slots as u32).rev().collect();
        // (longer passes for experts: more pairs per expert, so larger tiles of them on the
        // GEMM, HISTORY 8.41; a dense model's prefill is no faster past 512)
        let chunk = if cfg.moe.is_some() { 2048 } else { 512 };
        Ok(Model {
            cfg,
            backend: b,
            chunk,
            embed,
            lm_head,
            head_t,
            coarse_head: None,
            two_stage: false,
            final_norm,
            layers,
            store,
            kv,
            free_slots,
            snapshots: Vec::new(),
            max_snapshots: opts.snapshots,
            mtp: None,
            mtp_full: 0,
            seqs: opts.slots.max(1),
            clock: 0,
            weight_bytes: weight_bytes.get(),
            embed_scale,
            per_layer,
        })
    }

    /// Tokens a sequence may reach (prompt and reply together).
    pub fn context(&self) -> usize {
        self.kv.max_pos()
    }

    /// Bytes of the matrices as the file stores them.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Reads the value heads of the DeltaNet layers in another order (for the test that
    /// checks the order a file has). Every sequence is dropped.
    #[doc(hidden)]
    pub fn set_v_order(&mut self, order: crate::VOrder) -> Result<()> {
        self.cfg.v_order = order;
        self.drop_snapshots();
        let slots = self.free_slots.len();
        ensure!(self.kv.free_pages() == self.kv.total_pages(), "free every state first");
        self.store = self.backend.new_store(&self.store_cfg(), self.kv.total_pages(), slots, self.spec_seqs())?;
        Ok(())
    }

    /// The layers the store keeps state for: the model's, and the MTP head's KV.
    fn store_cfg(&self) -> Config {
        let mut cfg = self.cfg.clone();
        if self.mtp.is_some() {
            cfg.layers.push(LayerKind::Full);
        }
        cfg
    }

    /// Loads the MTP head: the checkpoint's `mtp.*` tensors (from its directory, or a
    /// safetensors file of them alone), or the `blk.N.nextn` block of a GGUF file (llama.cpp's
    /// converter keeps it in the model's file). Every sequence and snapshot is dropped (the
    /// store gains the head's KV layer).
    pub fn load_mtp(&mut self, path: &Path) -> Result<()> {
        self.load_mtp_as(path, None)
    }

    /// [`Model::load_mtp`], with the head's matrices quantized again to `requant` (Q4_K: a
    /// lighter head, so cheaper drafts) before the backend loads them.
    pub fn load_mtp_as(&mut self, path: &Path, requant: Option<opokay_core::ggml::GgmlType>) -> Result<()> {
        ensure!(self.cfg.moe.is_none(), "an MTP head for a mixture-of-experts model is not supported");
        self.drop_snapshots();
        ensure!(self.kv.free_pages() == self.kv.total_pages(), "free every state first");
        let gguf = !path.is_dir() && opokay_core::gguf::is_gguf(path);
        let map: HashMap<String, TensorRef> = if gguf {
            Gguf::open(path)?.tensors.into_iter().collect()
        } else {
            let w = if path.is_dir() { Weights::open(path)? } else { Weights::open_file(path)? };
            w.names().map(|n| (n.to_string(), w.get(n).unwrap().clone())).collect()
        };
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
        let slots = self.free_slots.len();
        self.store = self.backend.new_store(&self.store_cfg(), self.kv.total_pages(), slots, self.spec_seqs())?;
        Ok(())
    }

    /// What one more draft costs, as a share of a decode step (estimated: decoding reads the
    /// weights, so it goes by the bytes the backend keeps them in): the MTP head reads its
    /// matrices and the output matrix (the coarse copy, if there is one), and the verification
    /// has one more row ([`ROW_COST`]).
    pub fn draft_cost(&self) -> f64 {
        let (head, out, main) = self.sizes();
        (head + out) as f64 / main.max(1) as f64 + ROW_COST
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
        let b = &self.backend;
        let size = |ws: &[&B::Weight]| ws.iter().map(|w| b.stored_bytes(w)).sum::<usize>();
        let mut main = size(&[&self.lm_head]);
        for l in &self.layers {
            main += match &l.ffn {
                Ffn::Dense { gate_up, down } | Ffn::GemmaDense { gate_up, down, .. } => size(&[gate_up, down]),
                // (a token reads the router, the shared expert and `used` of the experts)
                Ffn::Moe { experts: e, gate_up, down } | Ffn::Gemma { experts: e, gate_up, down, .. } => {
                    size(&[&e.router, gate_up, down]) + size(&[&e.gate_up, &e.down]) * e.used / e.experts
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
        let head =
            self.mtp.as_ref().map_or(0, |m| size(&[&m.fc_e, &m.fc_h, &m.q, &m.k, &m.v, &m.o, &m.gate_up, &m.down]));
        (head, size(&[self.coarse_head.as_ref().unwrap_or(&self.lm_head)]), main)
    }

    /// Whether the layers' feed-forward is a mixture of experts (Qwen3.5-35B-A3B, Gemma 4).
    pub fn is_moe(&self) -> bool {
        self.layers.iter().any(|l| matches!(l.ffn, Ffn::Moe { .. } | Ffn::Gemma { .. }))
    }

    /// Whether the MTP head is loaded.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The most sequences a speculative round ([`Model::spec_rounds`]) may take at once (the
    /// store keeps the DeltaNet checkpoints of that many runs).
    pub fn spec_seqs(&self) -> usize {
        if self.mtp.is_some() { self.seqs.min(SPEC_SEQS) } else { 1 }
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
            let len = self.kv.seq_len(st.seq);
            let mut copies = Vec::new();
            if end > len {
                self.kv.reserve_ahead(st.seq, end - len, &mut copies)?;
            }
            for c in copies {
                self.backend.copy_kv_page(&mut self.store, c.src, c.dst);
            }
            let pages = self.kv.seq_pages(st.seq);
            let off = meta.pages.len() as u32;
            for p in first_pos..end {
                meta.ids.push(next[p - first_pos]);
                meta.pos.push(p as u32);
                meta.kv_slot.push(opokay_core::kv::slot(pages, p) as u32);
                meta.pt_off.push(off);
                slot.push(st.slot);
            }
            meta.pages.extend_from_slice(pages);
            lasts.push(meta.ids.len() - 1);
        }
        let rows = meta.ids.len();
        let b = &mut self.backend;
        b.begin_pass(&Pass { meta, slot, ckpt: false });
        let m = self.mtp.as_ref().context("no MTP head loaded")?;
        let eps = self.cfg.rms_norm_eps;
        let e = b.embed(&self.embed);
        let en = b.rmsnorm(&e, &m.enorm, eps);
        let hn = b.rmsnorm(h, &m.hnorm, eps);
        let mut y = b.matmul(&en, &m.fc_e);
        let yh = b.matmul(&hn, &m.fc_h);
        b.add_assign(&mut y, &yh);
        let n1 = b.rmsnorm(&y, &m.in_norm, eps);
        let (q, k, v) = (b.matmul(&n1, &m.q), b.matmul(&n1, &m.k), b.matmul(&n1, &m.v));
        let att = b.gated_attention(&mut self.store, self.mtp_full, 1, &q, &k, &v, Some(&m.q_norm), Some(&m.k_norm));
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
        let logits = b.matmul(&last, self.coarse_head.as_ref().unwrap_or(&self.lm_head));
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
        ensure!(self.two_stage_head_fits(), "the two-stage head needs a hidden size that is a multiple of 256");
        let t = self.head_t.requantize(opokay_core::ggml::GgmlType::Q2K)?;
        self.coarse_head = Some(self.backend.load_matrix(&t)?);
        self.two_stage = true;
        Ok(())
    }

    /// Whether the output matrix can have a coarse (Q2_K) copy: its rows must be whole blocks of 256
    /// (Qwen2.5-0.5B's hidden size, 896, is not).
    pub fn two_stage_head_fits(&self) -> bool {
        self.head_t.shape[1].is_multiple_of(256)
    }

    /// Whether the logits are computed in two stages (the coarse copy stays for the drafts).
    pub fn set_two_stage_head(&mut self, on: bool) {
        self.two_stage = on && self.coarse_head.is_some();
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
        self.kv.truncate(st.seq, st.pos);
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
        let slot = self.take_slot()?;
        self.backend.clear_slot(&mut self.store, slot);
        Ok(State { seq: self.kv.new_seq(), slot, pos: 0 })
    }

    /// A free state slot, evicting the least recently used snapshot if there is none.
    fn take_slot(&mut self) -> Result<u32> {
        if let Some(s) = self.free_slots.pop() {
            return Ok(s);
        }
        ensure!(self.evict_snapshot(), "every state slot is in use");
        Ok(self.free_slots.pop().expect("an evicted snapshot frees its slot"))
    }

    /// Drops the least recently used snapshot; `false` when there is none.
    fn evict_snapshot(&mut self) -> bool {
        let Some(i) = (0..self.snapshots.len()).min_by_key(|&i| self.snapshots[i].used) else { return false };
        let s = self.snapshots.swap_remove(i);
        self.kv.free_seq(s.seq);
        self.free_slots.push(s.slot);
        true
    }

    /// Drops every snapshot.
    pub fn drop_snapshots(&mut self) {
        while self.evict_snapshot() {}
    }

    /// Keeps the state of `st` (its tokens so far) for a later prompt that starts with
    /// them ([`Model::resume`]). Returns `false` when no room could be made for it.
    pub fn snapshot(&mut self, st: &State) -> Result<bool> {
        if self.max_snapshots == 0 || st.pos == 0 {
            return Ok(false);
        }
        self.clock += 1;
        let tokens = self.kv.seq_tokens(st.seq);
        if let Some(s) = self.snapshots.iter_mut().find(|s| self.kv.seq_tokens(s.seq) == tokens) {
            s.used = self.clock;
            return Ok(true);
        }
        if self.snapshots.len() >= self.max_snapshots {
            self.evict_snapshot();
        }
        let Ok(slot) = self.take_slot() else { return Ok(false) };
        let mut copies = Vec::new();
        let seq = loop {
            match self.kv.fork(st.seq, st.pos, &mut copies) {
                Ok(seq) => break seq,
                // (the KV arena is full: older snapshots go first)
                Err(e) if e.is::<opokay_core::KvFull>() && self.evict_snapshot() => continue,
                Err(_) => {
                    self.free_slots.push(slot);
                    return Ok(false);
                }
            }
        };
        for c in copies {
            self.backend.copy_kv_page(&mut self.store, c.src, c.dst);
        }
        self.backend.copy_slot(&mut self.store, st.slot, slot);
        self.snapshots.push(Snapshot { seq, slot, used: self.clock });
        Ok(true)
    }

    /// A sequence for `prompt` that starts from the longest snapshot whose tokens begin it
    /// (leaving at least one token to feed), or an empty one. Feed it `prompt[st.pos..]`.
    pub fn resume(&mut self, prompt: &[u32]) -> Result<State> {
        let best = (0..self.snapshots.len())
            .filter(|&i| {
                let t = self.kv.seq_tokens(self.snapshots[i].seq);
                t.len() < prompt.len() && prompt.starts_with(t)
            })
            .max_by_key(|&i| self.kv.seq_len(self.snapshots[i].seq));
        let Some(i) = best else { return self.new_state() };
        self.clock += 1;
        self.snapshots[i].used = self.clock;
        let (src_seq, src_slot) = (self.snapshots[i].seq, self.snapshots[i].slot);
        let len = self.kv.seq_len(src_seq);
        // (a slot for the new sequence: a free one, or one of another snapshot)
        let slot = match self.free_slots.pop() {
            Some(s) => s,
            None => {
                let other = (0..self.snapshots.len()).filter(|&j| j != i).min_by_key(|&j| self.snapshots[j].used);
                let Some(j) = other else {
                    // The only snapshot becomes the sequence itself.
                    let s = self.snapshots.swap_remove(i);
                    return Ok(State { seq: s.seq, slot: s.slot, pos: len });
                };
                let s = self.snapshots.swap_remove(j);
                self.kv.free_seq(s.seq);
                s.slot
            }
        };
        let mut copies = Vec::new();
        let seq = match self.kv.fork(src_seq, len, &mut copies) {
            Ok(seq) => seq,
            Err(e) => {
                self.free_slots.push(slot);
                return Err(e);
            }
        };
        for c in copies {
            self.backend.copy_kv_page(&mut self.store, c.src, c.dst);
        }
        self.backend.copy_slot(&mut self.store, src_slot, slot);
        Ok(State { seq, slot, pos: len })
    }

    /// Ends a sequence, freeing its KV pages and state slot.
    pub fn free_state(&mut self, st: State) {
        self.kv.free_seq(st.seq);
        self.free_slots.push(st.slot);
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
        let seqs: Vec<_> = items.iter().map(|(st, ids)| (st.seq, *ids)).collect();
        let mut copies = Vec::new();
        let rows = loop {
            match self.kv.append(&seqs, &mut copies) {
                Ok(rows) => break rows,
                // (the KV arena is full: snapshots go first)
                Err(e) if e.is::<opokay_core::KvFull>() && self.evict_snapshot() => copies.clear(),
                Err(e) => return Err(e),
            }
        };
        let slot = items.iter().flat_map(|(st, ids)| std::iter::repeat_n(st.slot, ids.len())).collect();
        let t = rows.meta.ids.len();
        let b = &mut self.backend;
        for c in copies {
            b.copy_kv_page(&mut self.store, c.src, c.dst);
        }
        let pass = Pass { meta: rows.meta, slot, ckpt };
        b.begin_pass(&pass);

        let mut x = b.embed(&self.embed);
        if self.embed_scale != 1.0 {
            b.scale(&mut x, self.embed_scale);
        }
        let mut hidden = Vec::new();
        // (`x` holds the rows `out` alone, in that order)
        let mut pruned = false;
        if self.cfg.gemma.is_some() {
            let per_layer = self.per_layer.as_ref().map(|p| {
                let all = per_layer_inputs(b, p, &x, self.layers.len(), eps * self.cfg.hidden_size as f32);
                (all, p.dim)
            });
            let per_layer = per_layer.as_ref().map(|(all, dim)| (all, *dim));
            // The layers without K and V of their own (E2B, E4B's last ones) write nothing a later
            // pass reads: only the rows whose logits are asked go through them, and a pass with
            // none skips them (as llama.cpp prunes the rows before its first KV-shared layer).
            let own = self.cfg.gemma.as_ref().map_or(self.layers.len(), |g| g.kv_layers);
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
                let kt = b.matmul(&n, k);
                let vt = v.as_ref().map(|v| b.matmul(&n, v));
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
        } else {
            let mut n = b.rmsnorm(&x, &self.layers[0].in_norm, eps);
            let (mut lin, mut full) = (0, 0);
            for (li, layer) in self.layers.iter().enumerate() {
                if trace {
                    hidden.push(b.to_host(&x));
                }
                let y = match &layer.mixer {
                    Mixer::Linear { qkv, z, ba, out, small } => {
                        let (qkv, z, ba) = (b.matmul(&n, qkv), b.matmul(&n, z), b.matmul(&n, ba));
                        let core = b.deltanet(&mut self.store, lin, &qkv, &z, &ba, small);
                        lin += 1;
                        b.matmul(&core, out)
                    }
                    Mixer::Full { q, k, v, o, q_norm, k_norm, bias } => {
                        let (mut q, mut k, mut v) = (b.matmul(&n, q), b.matmul(&n, k), b.matmul(&n, v));
                        if let Some([qb, kb, vb]) = bias {
                            b.add_bias(&mut q, qb);
                            b.add_bias(&mut k, kb);
                            b.add_bias(&mut v, vb);
                        }
                        let att =
                            b.gated_attention(&mut self.store, full, 0, &q, &k, &v, q_norm.as_ref(), k_norm.as_ref());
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
            let xn = b.rmsnorm(&x, &self.final_norm, eps);
            if trace {
                hidden.push(b.to_host(&xn));
            }
            let coarse = self.coarse_head.as_ref().filter(|_| self.two_stage);
            let mut logits = match out {
                [] => Vec::new(),
                o if o == all => head_logits(b, &xn, &self.lm_head, coarse, &self.head_t),
                o => {
                    let sel = b.select_rows(&xn, o);
                    head_logits(b, &sel, &self.lm_head, coarse, &self.head_t)
                }
            };
            softcap(&self.cfg, &mut logits);
            return Ok((logits, hidden, keep_h.then_some(xn)));
        }
        let xn = if out == all {
            b.rmsnorm(&x, &self.final_norm, eps)
        } else {
            let sel = b.select_rows(&x, out);
            b.rmsnorm(&sel, &self.final_norm, eps)
        };
        let coarse = self.coarse_head.as_ref().filter(|_| self.two_stage);
        let mut logits = head_logits(b, &xn, &self.lm_head, coarse, &self.head_t);
        softcap(&self.cfg, &mut logits);
        Ok((logits, hidden, None))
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

/// Candidates per row of the two-stage head. With the Q2_K copy, 128 let one of the top 20 slip
/// in 2 of 40 rows of a prompt of random tokens on the 0.8B and the 4B, 256 in 0 and 1, 512 in
/// none (HISTORY 8.24).
pub const CANDIDATES: usize = 512;

/// The logits of the rows `x` (final-normed): all of them with `w`, or with a coarse copy the
/// exact logits of its top [`CANDIDATES`] per row, from the file's rows `t`, and `-inf` elsewhere.
fn head_logits<B: QwenOps>(
    b: &mut B,
    x: &B::Tensor,
    w: &B::Weight,
    coarse: Option<&B::Weight>,
    t: &TensorRef,
) -> Vec<f32> {
    let Some(c) = coarse else {
        let l = b.matmul(x, w);
        return b.to_host(&l);
    };
    let l = b.matmul(x, c);
    let (mut logits, xh) = b.to_host2(&l, x);
    let (vocab, k) = (t.shape[0], t.shape[1]);
    let cands: Vec<Vec<u32>> = logits.chunks(vocab).map(|row| top_ids_fast(row, CANDIDATES)).collect();
    // (the backend's, from the output matrix it holds, or the host's from the file's rows)
    let flat: Vec<u32> = cands.iter().flatten().copied().collect();
    let same = cands.iter().all(|c| c.len() == cands[0].len());
    let on_backend = if same { b.candidate_logits(x, w, &flat) } else { None };
    let mut at = 0;
    for ((row, h), cand) in logits.chunks_mut(vocab).zip(xh.chunks(k)).zip(&cands) {
        let exact: Vec<f32> = match &on_backend {
            Some(v) => v[at..at + cand.len()].to_vec(),
            None => cand.par_iter().map(|&i| crate::ops::dot(&t.row_f32(i as usize), h)).collect(),
        };
        at += cand.len();
        row.fill(f32::NEG_INFINITY);
        for (&i, v) in cand.iter().zip(exact) {
            row[i as usize] = v;
        }
    }
    logits
}

/// [`top_ids`] for long `v`: a threshold from every 32nd value (the `c / 16`-th largest of
/// them: about `2 c` values above it), then the heap over the values above it only; with fewer
/// than `c` above, over all of them (the same ids either way).
fn top_ids_fast(v: &[f32], c: usize) -> Vec<u32> {
    const STRIDE: usize = 32;
    let r = c / 16;
    if r == 0 || v.len() < STRIDE * 4 * c {
        return top_ids(v, c);
    }
    let mut sample: Vec<f32> = v.iter().step_by(STRIDE).copied().collect();
    let (_, &mut t, _) = sample.select_nth_unstable_by(r, |a, b| b.total_cmp(a));
    let ids: Vec<u32> = (0..v.len() as u32).filter(|&i| v[i as usize] >= t).collect();
    if ids.len() < c {
        return top_ids(v, c);
    }
    let vals: Vec<f32> = ids.iter().map(|&i| v[i as usize]).collect();
    top_ids(&vals, c).into_iter().map(|j| ids[j as usize]).collect()
}

/// The ids of the `c` largest values of `v` (in no order).
fn top_ids(v: &[f32], c: usize) -> Vec<u32> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    struct F(f32);
    impl PartialEq for F {
        fn eq(&self, o: &Self) -> bool {
            self.0.total_cmp(&o.0).is_eq()
        }
    }
    impl Eq for F {}
    impl PartialOrd for F {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for F {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&o.0)
        }
    }
    let mut heap: BinaryHeap<Reverse<(F, u32)>> = BinaryHeap::with_capacity(c + 1);
    for (i, &x) in v.iter().enumerate() {
        if heap.len() < c {
            heap.push(Reverse((F(x), i as u32)));
        } else if x > heap.peek().unwrap().0.0.0 {
            heap.pop();
            heap.push(Reverse((F(x), i as u32)));
        }
    }
    heap.into_iter().map(|Reverse((_, i))| i).collect()
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Gemma 4's final logit soft-capping, `c * tanh(logits / c)` (none for other models).
fn softcap(cfg: &Config, logits: &mut [f32]) {
    if let Some(c) = cfg.gemma.as_ref().map(|g| g.logit_softcap).filter(|&c| c > 0.0) {
        logits.iter_mut().filter(|v| v.is_finite()).for_each(|v| *v = c * (*v / c).tanh());
    }
}

/// Gemma 4's per-layer inputs of the pass's rows (`PerLayerInputs`): `[rows, layers * dim]`,
/// every layer's side by side. `x`: the scaled embeddings; `eps`: the model's times the hidden
/// size (the projection is normed as it is, not divided by `sqrt(hidden)` first).
fn per_layer_inputs<B: QwenOps>(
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

/// Gemma 4's layers `layers` (the model's from its layer `first` on) on `x` (the scaled
/// embeddings, or the output of the layer before), which becomes the last one's output.
/// `per_layer`: the rows' per-layer inputs and their width (E2B, E4B). `stored`: the first
/// layer's K and V of these rows are in its arena already ([`QwenOps::store_kv`]).
#[allow(clippy::too_many_arguments)]
fn gemma_layers<B: QwenOps>(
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
        let qt = b.matmul(&n, q);
        let att = match kv {
            Ok(_) if stored && i == 0 => b.attention_shared(store, li, spec, &qt, q_norm),
            Ok((k, k_norm)) => {
                let kt = b.matmul(&n, k);
                let vt = v.as_ref().map(|v| b.matmul(&n, v));
                b.attention(store, li, spec, &qt, &kt, vt.as_ref(), q_norm, k_norm)
            }
            Err(src) => b.attention_shared(store, *src, spec, &qt, q_norm),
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

#[cfg(test)]
mod tests {
    use super::{top_ids, top_ids_fast};

    #[test]
    fn top_ids_are_the_largest() {
        let v: Vec<f32> = (0..1000).map(|i| ((i * 7919) % 1000) as f32).collect();
        let mut got = top_ids(&v, 10);
        got.sort_by_key(|&i| std::cmp::Reverse(v[i as usize] as i32));
        let vals: Vec<f32> = got.iter().map(|&i| v[i as usize]).collect();
        assert_eq!(vals, (990..1000).rev().map(|x| x as f32).collect::<Vec<_>>());
        assert_eq!(top_ids(&v[..5], 10).len(), 5);
    }

    #[test]
    fn top_ids_fast_picks_the_same() {
        let v: Vec<f32> = (0..300_000u64).map(|i| ((i * 2654435761) % 1_000_003) as f32).collect();
        let (mut a, mut b) = (top_ids(&v, 512), top_ids_fast(&v, 512));
        a.sort();
        b.sort();
        assert_eq!(a, b);
    }
}
