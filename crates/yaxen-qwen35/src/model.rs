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
use yaxen_model::{KvCache, PAGE, SeqId, TensorRef, Weights, gguf::Gguf};

use crate::backend::{DeltaNetWeights, Pass, QwenOps};
use crate::config::{Config, LayerKind};
use crate::cpu::Cpu;

enum Mixer<W> {
    Linear {
        qkv: W,
        z: W,
        /// `[b; a]`
        ba: W,
        out: W,
        small: DeltaNetWeights<W>,
    },
    Full {
        q: W,
        k: W,
        v: W,
        o: W,
        q_norm: W,
        k_norm: W,
    },
}

struct Layer<W> {
    in_norm: W,
    post_norm: W,
    mixer: Mixer<W>,
    /// `[gate; up]`
    gate_up: W,
    down: W,
}

/// How much sequence state a model keeps.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Tokens the KV arena holds, over all live sequences.
    pub kv_tokens: usize,
    /// DeltaNet state slots: the most sequences alive at once.
    pub slots: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { kv_tokens: 8192, slots: 4 }
    }
}

pub struct Model<B: QwenOps> {
    pub cfg: Config,
    pub backend: B,
    /// The most rows of one pass: longer inputs are fed in pieces of this many tokens
    /// (which gives the same result, and keeps the activations within a buffer).
    pub chunk: usize,
    embed: B::Weight,
    lm_head: B::Weight,
    final_norm: B::Weight,
    layers: Vec<Layer<B::Weight>>,
    store: B::Store,
    kv: KvCache,
    free_slots: Vec<u32>,
    /// Bytes of the matrices in the file.
    weight_bytes: usize,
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

/// Tensors by name, with the naming of either checkpoint format.
struct Source {
    map: HashMap<String, TensorRef>,
    gguf: bool,
}

impl Source {
    fn get(&self, hf: &str, gg: &str) -> Result<&TensorRef> {
        let name = if self.gguf { gg } else { hf };
        self.map.get(name).with_context(|| format!("tensor {name} missing"))
    }

    fn vec(&self, hf: &str, gg: &str) -> Result<Vec<f32>> {
        Ok(self.get(hf, gg)?.to_f32_vec())
    }

    /// An RMSNorm weight as the HF checkpoint has it (the layer computes `1 + w`); llama.cpp's
    /// converter adds the 1 to the stored weight, so it is taken off again.
    fn norm(&self, hf: &str, gg: &str) -> Result<Vec<f32>> {
        let mut v = self.vec(hf, gg)?;
        if self.gguf {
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
        if path.is_dir() {
            let cfg = Config::from_hf_json(&std::fs::read_to_string(path.join("config.json"))?)?;
            let w = Weights::open(path)?;
            let map = w.names().map(|n| (n.to_string(), w.get(n).unwrap().clone())).collect();
            Self::build(cfg, Source { map, gguf: false }, backend, opts)
        } else {
            let g = Gguf::open(path)?;
            let cfg = Config::from_gguf(&g)?;
            Self::build(cfg, Source { map: g.tensors.into_iter().collect(), gguf: true }, backend, opts)
        }
    }

    fn build(cfg: Config, s: Source, mut b: B, opts: Options) -> Result<Self> {
        let weight_bytes = Cell::new(0);
        let count = |t: &TensorRef| weight_bytes.set(weight_bytes.get() + t.bytes().len());
        let mat = |b: &mut B, t: &TensorRef| {
            count(t);
            b.load_matrix(t)
        };
        let hf = "model.language_model.";
        let embed_t = s.get(&format!("{hf}embed_tokens.weight"), "token_embd.weight")?;
        ensure!(embed_t.shape == [cfg.vocab_size, cfg.hidden_size], "embedding table has the wrong shape");
        let embed = b.load_embedding(embed_t)?;
        let lm_head = if cfg.tie_embeddings {
            mat(&mut b, embed_t)?
        } else {
            mat(&mut b, s.get("lm_head.weight", "output.weight")?)?
        };
        let final_norm = b.load_vector(&s.norm(&format!("{hf}norm.weight"), "output_norm.weight")?)?;
        let mut layers = Vec::new();
        for (i, kind) in cfg.layers.iter().enumerate() {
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
                    Mixer::Full {
                        q,
                        k,
                        v,
                        o,
                        q_norm: b.load_vector(&norm("self_attn.q_norm.weight", "attn_q_norm.weight")?)?,
                        k_norm: b.load_vector(&norm("self_attn.k_norm.weight", "attn_k_norm.weight")?)?,
                    }
                }
            };
            let gate_up = stacked(
                &mut b,
                &[get("mlp.gate_proj.weight", "ffn_gate.weight")?, get("mlp.up_proj.weight", "ffn_up.weight")?],
            )?;
            let down = m(&mut b, "mlp.down_proj.weight", "ffn_down.weight")?;
            layers.push(Layer {
                in_norm: b.load_vector(&norm("input_layernorm.weight", "attn_norm.weight")?)?,
                post_norm: b.load_vector(&norm("post_attention_layernorm.weight", "post_attention_norm.weight")?)?,
                mixer,
                gate_up,
                down,
            });
        }
        let kv_pages = opts.kv_tokens.div_ceil(PAGE);
        let store = b.new_store(&cfg, kv_pages, opts.slots)?;
        let mut kv = KvCache::new(kv_pages, opts.kv_tokens);
        // (a DeltaNet state cannot be resumed from the middle of another sequence)
        kv.set_prefix_reuse(false);
        let free_slots = (0..opts.slots as u32).rev().collect();
        Ok(Model {
            cfg,
            backend: b,
            chunk: 512,
            embed,
            lm_head,
            final_norm,
            layers,
            store,
            kv,
            free_slots,
            weight_bytes: weight_bytes.get(),
        })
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
        let slots = self.free_slots.len();
        ensure!(self.kv.free_pages() == self.kv.total_pages(), "free every state first");
        self.store = self.backend.new_store(&self.cfg, self.kv.total_pages(), slots)?;
        Ok(())
    }

    /// A new, empty sequence.
    pub fn new_state(&mut self) -> Result<State> {
        let slot = self.free_slots.pop().context("every state slot is in use")?;
        self.backend.clear_slot(&mut self.store, slot);
        Ok(State { seq: self.kv.new_seq(), slot, pos: 0 })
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
            let (logits, hidden) = self.pass(&mut [(st, ids)], &rows, true)?;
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
            logits.extend(self.pass(&mut [(&mut *st, &ids[start..end])], &out, false)?.0);
        }
        Ok(logits)
    }

    /// Feeds several sequences in one pass, each its tokens, and returns the logits of each
    /// one's last token.
    pub fn forward_batch(&mut self, items: &mut [(&mut State, &[u32])]) -> Result<Vec<Vec<f32>>> {
        ensure!(items.iter().all(|(_, ids)| !ids.is_empty()), "a forward pass needs tokens");
        let mut last = Vec::with_capacity(items.len());
        let mut end = 0;
        for (_, ids) in items.iter() {
            end += ids.len();
            last.push(end - 1);
        }
        let (logits, _) = self.pass(items, &last, false)?;
        Ok(logits.chunks(self.cfg.vocab_size).map(<[f32]>::to_vec).collect())
    }

    /// One forward pass over `items`; returns the logits of the pass's rows `out` (in order)
    /// and, with `trace`, every layer's input and the final norm's output.
    fn pass(
        &mut self,
        items: &mut [(&mut State, &[u32])],
        out: &[usize],
        trace: bool,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let eps = self.cfg.rms_norm_eps;
        let seqs: Vec<_> = items.iter().map(|(st, ids)| (st.seq, *ids)).collect();
        let mut copies = Vec::new();
        let rows = self.kv.append(&seqs, &mut copies)?;
        let slot = items.iter().flat_map(|(st, ids)| std::iter::repeat_n(st.slot, ids.len())).collect();
        let t = rows.meta.ids.len();
        let b = &mut self.backend;
        for c in copies {
            b.copy_kv_page(&mut self.store, c.src, c.dst);
        }
        b.begin_pass(&Pass { meta: rows.meta, slot });

        let mut x = b.embed(&self.embed);
        let mut hidden = Vec::new();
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
                Mixer::Full { q, k, v, o, q_norm, k_norm } => {
                    let (q, k, v) = (b.matmul(&n, q), b.matmul(&n, k), b.matmul(&n, v));
                    let att = b.gated_attention(&mut self.store, full, &q, &k, &v, q_norm, k_norm);
                    full += 1;
                    b.matmul(&att, o)
                }
            };
            let n2 = b.add_rmsnorm(&mut x, &y, &layer.post_norm, eps);
            let act = b.matmul_glu(&n2, &layer.gate_up);
            let d = b.matmul(&act, &layer.down);
            match self.layers.get(li + 1) {
                Some(next) => n = b.add_rmsnorm(&mut x, &d, &next.in_norm, eps),
                None => b.add_assign(&mut x, &d),
            }
        }
        for (st, ids) in items.iter_mut() {
            st.pos += ids.len();
        }
        if out.is_empty() && !trace {
            return Ok((Vec::new(), hidden));
        }
        let all: Vec<usize> = (0..t).collect();
        let xn = if trace {
            let xn = b.rmsnorm(&x, &self.final_norm, eps);
            hidden.push(b.to_host(&xn));
            if out == all { xn } else { b.select_rows(&xn, out) }
        } else if out == all {
            b.rmsnorm(&x, &self.final_norm, eps)
        } else {
            let sel = b.select_rows(&x, out);
            b.rmsnorm(&sel, &self.final_norm, eps)
        };
        let logits = b.matmul(&xn, &self.lm_head);
        Ok((b.to_host(&logits), hidden))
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

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}
