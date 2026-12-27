//! What a backend does for the qwen35 forward pass ([`QwenOps`]), and the description of a
//! pass that it runs.
//!
//! Tensors are row-major `[rows, cols]` f32 activations. A pass holds the rows of one or
//! more sequences; the rows of a sequence are consecutive and at consecutive positions. What
//! a sequence carries between passes lives in the backend's [`QwenOps::Store`]: the KV
//! arena of the full-attention layers (paged, see `opokay_core::kv`) and, per state slot,
//! the convolution window and recurrent matrices of every Gated DeltaNet layer.

use anyhow::Result;
use opokay_core::{PassMeta, TensorRef};

use crate::config::Config;

/// The rows of one forward pass.
#[derive(Debug, Clone, Default)]
pub struct Pass {
    /// Token ids, positions and KV slots of the rows, with the page tables of their sequences.
    pub meta: PassMeta,
    /// The DeltaNet state slot of each row's sequence.
    pub slot: Vec<u32>,
    /// Keep the DeltaNet state after each of the first [`MAX_CHECKPOINTS`] rows of each run
    /// (a pass that verifies drafts, of at most the store's checkpoint runs), for
    /// [`QwenOps::restore_checkpoint`].
    pub ckpt: bool,
}

/// Rows of a pass whose state can be restored: a verification of up to this many drafts.
pub const MAX_CHECKPOINTS: usize = 7;

impl Pass {
    pub fn rows(&self) -> usize {
        self.meta.ids.len()
    }

    /// The runs of rows that belong to one sequence: `(first row, rows)`.
    pub fn runs(&self) -> Vec<(usize, usize)> {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for r in 0..self.rows() {
            match runs.last_mut() {
                Some((r0, n)) if self.slot[*r0] == self.slot[r] && self.meta.pt_off[*r0] == self.meta.pt_off[r] => {
                    *n += 1
                }
                _ => runs.push((r, 1)),
            }
        }
        runs
    }
}

/// The activation of a gated MLP: `act(gate) * up`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Silu,
    /// GELU, tanh's approximation (Gemma's `gelu_pytorch_tanh`, ggml's `gelu`).
    Gelu,
}

/// A plain attention layer (Gemma 4): no output gate, values RMS-normalized (without a
/// weight), the scores not scaled by `1 / sqrt(head_dim)` but by `scale`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnSpec {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Keys at most this many positions back (the query's own included); `None`: all.
    pub window: Option<usize>,
    /// The store's second RoPE table (Gemma's global layers) rather than the first.
    pub global_rope: bool,
    pub scale: f32,
}

/// The projections an attention layer computes from ([`QwenOps::gated_attention`]): `q` `[rows,
/// heads * 2 * head_dim]` (per head the query, then its gate) where the model's attention is gated
/// ([`Config::gated_attention`]) and `[rows, heads * head_dim]` where not, `k` and `v` `[rows,
/// kv_heads * head_dim]`; and the weights that norm q and k, or `None` to leave both as they are.
pub struct Qkv<'a, T, W> {
    pub q: &'a T,
    pub k: &'a T,
    pub v: &'a T,
    pub norms: Option<(&'a W, &'a W)>,
}

/// The routed experts of a mixture-of-experts layer (`crate::config::Moe`).
pub struct MoeWeights<W> {
    /// `[experts + 1, hidden]`: the router's rows, then the shared expert's gate (`[experts,
    /// hidden]` without one, `shared_gate` false).
    pub router: W,
    /// `[experts * 2 * expert_ff, hidden]`: per expert, its gate rows then its up rows.
    pub gate_up: W,
    /// `[experts * hidden, expert_ff]`: per expert, its down projection.
    pub down: W,
    pub experts: usize,
    pub used: usize,
    pub act: Act,
    /// A factor per expert on its output (Gemma 4), `[experts]`.
    pub expert_scale: Option<W>,
    /// The router has the shared expert's gate as its last row.
    pub shared_gate: bool,
}

/// The small tensors of a Gated DeltaNet layer, beside its matrices.
pub struct DeltaNetWeights<W> {
    /// The depthwise causal convolution, `[conv_dim, kernel]`.
    pub conv: W,
    /// `-exp(A_log)` per value head.
    pub a_neg: W,
    /// Per value head.
    pub dt_bias: W,
    /// The gated RMSNorm's weight, `[v_dim]` (used as it is, without the `1 +`).
    pub norm: W,
    /// The gated RMSNorm gates with `sigmoid(z)` (Qwen4) rather than `silu(z)`.
    pub sigmoid_gate: bool,
}

/// What a store is to hold ([`QwenOps::new_store`]).
pub struct StoreSpec {
    /// The model's configuration, with a draft head's KV layer after its layers.
    pub cfg: Config,
    /// Pages of the KV arena, for each full-attention layer.
    pub kv_pages: usize,
    /// DeltaNet state slots.
    pub slots: usize,
    /// The runs (sequences) a pass with [`Pass::ckpt`] may have.
    pub ck_runs: usize,
    /// The RoPE of the draft head's KV layer, if it is not the model's.
    pub draft_rope: Option<DraftRope>,
}

impl StoreSpec {
    /// Without a draft head.
    pub fn new(cfg: Config, kv_pages: usize, slots: usize) -> Self {
        StoreSpec { cfg, kv_pages, slots, ck_runs: 1, draft_rope: None }
    }
}

/// The RoPE frequencies of one KV layer, a draft head's.
#[derive(Clone)]
pub struct DraftRope {
    pub layer: usize,
    pub inv_freq: Vec<f32>,
}

/// The operations of the qwen35 forward pass. Every op may be recorded and run later;
/// `to_host` reads a result back.
pub trait QwenOps {
    type Tensor;
    type Weight;
    /// The KV arena and the DeltaNet state slots.
    type Store;

    fn name(&self) -> String;

    /// Whether the backend wants the names of the weights it is given ([`Backend::name_weight`]), to
    /// attribute what it sees of each to its name (the importance matrix of a quantization).
    fn collects_imatrix(&self) -> bool {
        false
    }
    /// The checkpoint's names of the tensors a loaded weight is made of (more than one for a stacked
    /// weight, whose parts read the same input).
    fn name_weight(&mut self, _w: &Self::Weight, _names: Vec<String>) {}

    /// A matrix `[n, k]`.
    fn load_matrix(&mut self, t: &TensorRef) -> Result<Self::Weight>;
    /// A matrix made of the rows of `parts` in order (they share `k` and their format), so
    /// that one product computes them all: `[gate; up]` for [`QwenOps::matmul_glu`],
    /// `[b; a]` for [`QwenOps::deltanet`].
    fn load_stacked(&mut self, parts: &[&TensorRef]) -> Result<Self::Weight>;
    /// The output matrix `[vocab, hidden]` (a backend may keep it in a format of its own).
    fn load_output(&mut self, t: &TensorRef) -> Result<Self::Weight> {
        self.load_matrix(t)
    }
    /// The embedding table `[vocab, hidden]`, whose rows [`QwenOps::embed`] looks up.
    fn load_embedding(&mut self, t: &TensorRef) -> Result<Self::Weight>;
    /// Bytes a loaded weight takes on the backend (in the format it keeps it in).
    fn stored_bytes(&self, w: &Self::Weight) -> usize;
    /// A vector (norm weights and the like), already as the layers use it.
    fn load_vector(&mut self, v: &[f32]) -> Result<Self::Weight>;
    /// A mixture-of-experts layer's weights, once loaded (a GPU compiles its kernels ahead).
    fn loaded_moe(&mut self, _w: &MoeWeights<Self::Weight>) {}
    /// A router `[experts + 1, hidden]` (kept more precisely than the other matrices where
    /// the backend can: which experts a token takes turns on its logits).
    fn load_router(&mut self, t: &TensorRef) -> Result<Self::Weight> {
        self.load_matrix(t)
    }

    /// The KV arena and the DeltaNet state slots, zeroed.
    fn new_store(&mut self, spec: &StoreSpec) -> Result<Self::Store>;
    /// Whether the store keeps the sliding-window layers' K and V in an arena of their own
    /// ([`Config::kv_window`] of the same `kv_pages` and `slots`): the cache then gives the
    /// rows their slots and page tables there ([`opokay_core::PassMeta::wkv_slot`]).
    fn windowed_kv(&self) -> bool {
        false
    }
    /// Zeroes the DeltaNet state of `slot` (a new sequence).
    fn clear_slot(&mut self, store: &mut Self::Store, slot: u32);
    /// Copies the DeltaNet state of slot `src` to `dst` (a snapshot, or a sequence resumed
    /// from one).
    fn copy_slot(&mut self, store: &mut Self::Store, src: u32, dst: u32);
    /// Sets the DeltaNet state of `slot` to the one after row `row` of run `run` of the last
    /// pass with `Pass::ckpt` (the run of that slot's sequence).
    fn restore_checkpoint(&mut self, store: &mut Self::Store, slot: u32, run: usize, row: usize);
    /// Copies KV page `src` to `dst` (copy on write): of every layer of the arena the page is
    /// in (`window`: the sliding-window layers' own).
    fn copy_kv_page(&mut self, store: &mut Self::Store, src: u32, dst: u32, window: bool);

    fn begin_pass(&mut self, pass: &Pass);
    /// The embedding rows of the pass's tokens.
    fn embed(&mut self, table: &Self::Weight) -> Self::Tensor;
    /// `x` as rows of `cols` values, its values in the same order (`cols` divides their
    /// count).
    fn reshape(&mut self, x: Self::Tensor, cols: usize) -> Self::Tensor;
    /// `x / sqrt(mean(x²) + eps) * (1 + w)` per row.
    fn rmsnorm(&mut self, x: &Self::Tensor, w: &Self::Weight, eps: f32) -> Self::Tensor;
    /// `x += d`, then returns `rmsnorm(x, w)`.
    fn add_rmsnorm(&mut self, x: &mut Self::Tensor, d: &Self::Tensor, w: &Self::Weight, eps: f32) -> Self::Tensor;
    fn add_assign(&mut self, x: &mut Self::Tensor, d: &Self::Tensor);
    /// `(rmsnorm(x, w1), rmsnorm(x, w2))` (a GPU takes the sum once).
    fn rmsnorm2(
        &mut self,
        x: &Self::Tensor,
        w1: &Self::Weight,
        w2: &Self::Weight,
        eps: f32,
    ) -> (Self::Tensor, Self::Tensor) {
        (self.rmsnorm(x, w1, eps), self.rmsnorm(x, w2, eps))
    }
    /// `x · wᵀ`.
    fn matmul(&mut self, x: &Self::Tensor, w: &Self::Weight) -> Self::Tensor;
    /// `x · wᵀ` for each of `ws`, the same as one [`QwenOps::matmul`] each (a backend may share
    /// what the products do with `x`).
    fn matmul_many(&mut self, x: &Self::Tensor, ws: &[&Self::Weight]) -> Vec<Self::Tensor> {
        ws.iter().map(|w| self.matmul(x, w)).collect()
    }
    /// `silu(g) * u` where `[g | u] = x · wᵀ` for a matrix stacked as `[gate; up]`.
    fn matmul_glu(&mut self, x: &Self::Tensor, w: &Self::Weight) -> Self::Tensor;
    /// [`QwenOps::matmul_glu`] with the activation `act`.
    fn matmul_glu_act(&mut self, x: &Self::Tensor, w: &Self::Weight, act: Act) -> Self::Tensor;
    /// `x += b` on every row (`b`: a vector of `x`'s width).
    fn add_bias(&mut self, x: &mut Self::Tensor, b: &Self::Weight);
    /// `x *= s`.
    fn scale(&mut self, x: &mut Self::Tensor, s: f32);
    /// The given rows of `x`.
    fn select_rows(&mut self, x: &Self::Tensor, rows: &[usize]) -> Self::Tensor;
    /// The rows of `xs` one after another (tensors of the same width).
    fn concat_rows(&mut self, xs: &[&Self::Tensor]) -> Self::Tensor;
    /// A mixture-of-experts layer on `x` `[rows, hidden]`: with `l = router_x · routerᵀ`, the
    /// `used` experts of the largest `l[..experts]` (ties to the lower index), each
    /// `scale_e * down_e · act(gate_e · x) * (up_e · x)` weighted by the softmax of their
    /// logits, summed, plus `sigmoid(l[experts]) * shared` (the shared expert's output, with
    /// `shared_gate`).
    fn moe(
        &mut self,
        x: &Self::Tensor,
        router_x: &Self::Tensor,
        w: &MoeWeights<Self::Weight>,
        shared: Option<&Self::Tensor>,
    ) -> Self::Tensor;

    /// Gated DeltaNet layer `lin` (counting DeltaNet layers only) from its projections:
    /// `qkv` `[rows, conv_dim]`, `z` `[rows, v_heads * v_dim]` and `ba` `[rows, 2 * v_heads]`
    /// (`b` then `a`). Updates the rows' state slots and returns the gated RMSNorm's output
    /// `[rows, v_heads * v_dim]`, the input of the output projection.
    #[allow(clippy::too_many_arguments)]
    fn deltanet(
        &mut self,
        store: &mut Self::Store,
        lin: usize,
        qkv: &Self::Tensor,
        z: &Self::Tensor,
        ba: &Self::Tensor,
        w: &DeltaNetWeights<Self::Weight>,
    ) -> Self::Tensor;

    /// Attention layer `full` (counting full-attention layers only) from its projections. Normalises
    /// q and k, rotates them, writes the rows' K and V to the arena, attends causally to the keys
    /// at positions `first_key..`, and returns the output (times `sigmoid(gate)` with a gate)
    /// `[rows, heads * head_dim]`, the input of the output projection. (`first_key` is 0 but for
    /// the MTP head, which has no key at position 0.)
    fn gated_attention(
        &mut self,
        store: &mut Self::Store,
        full: usize,
        first_key: usize,
        qkv: &Qkv<Self::Tensor, Self::Weight>,
    ) -> Self::Tensor;

    /// Row `r` of `x` times the rows `ids[r c .. (r + 1) c]` of `w` (`c = ids.len() / rows`),
    /// read back: the exact logits of a two-stage head's candidates. `None` (the default) when
    /// the backend leaves them to the host's dot products over the file's rows.
    fn candidate_logits(&mut self, _x: &Self::Tensor, _w: &Self::Weight, _ids: &[u32]) -> Option<Vec<f32>> {
        None
    }

    /// Runs what is recorded and reads `x` back.
    fn to_host(&mut self, x: &Self::Tensor) -> Vec<f32>;
    /// [`QwenOps::to_host`] of two tensors (a GPU reads both after one wait).
    fn to_host2(&mut self, a: &Self::Tensor, b: &Self::Tensor) -> (Vec<f32>, Vec<f32>) {
        (self.to_host(a), self.to_host(b))
    }
}

/// The operations only Gemma 4 uses: its per-layer inputs, the norms around each part of a
/// layer (defaults composed of [`QwenOps`]'s, which a GPU fuses), its dense GELU MLP, and its
/// attention (q, k and v normalised, sliding-window and global layers, layers that read
/// another's K and V).
pub trait GemmaOps: QwenOps {
    /// A table `[n, k]` whose rows [`GemmaOps::lookup`] reads, kept as it is in the file (Gemma
    /// 4's per-layer inputs: 4 times the embedding table, which a backend that expands its
    /// embeddings could not hold).
    fn load_lookup(&mut self, t: &TensorRef) -> Result<Self::Weight> {
        self.load_embedding(t)
    }
    /// The rows of a [`GemmaOps::load_lookup`] table of the pass's tokens.
    fn lookup(&mut self, table: &Self::Weight) -> Self::Tensor {
        self.embed(table)
    }
    /// `a = gelu(a) * p[.., off..off + a.cols]` row by row (`p` has `a`'s rows: Gemma 4's
    /// per-layer inputs, every layer's side by side).
    fn gelu_mul_cols(&mut self, a: &mut Self::Tensor, p: &Self::Tensor, off: usize);
    /// `x += rmsnorm(d, wd)`, then returns `rmsnorm(x, w)` (Gemma 4's post-attention norm).
    fn add_normed_rmsnorm(
        &mut self,
        x: &mut Self::Tensor,
        d: &Self::Tensor,
        wd: &Self::Weight,
        w: &Self::Weight,
        eps: f32,
    ) -> Self::Tensor {
        let dn = self.rmsnorm(d, wd, eps);
        self.add_rmsnorm(x, &dn, w, eps)
    }
    /// `x = (x + rmsnorm(d, wd)) * scale`, and with `next` returns `rmsnorm(x, next)` (the
    /// ends of a Gemma 4 layer's MLP and per-layer input; a GPU takes it in one kernel).
    fn add_normed_scaled(
        &mut self,
        x: &mut Self::Tensor,
        d: &Self::Tensor,
        wd: &Self::Weight,
        scale: f32,
        next: Option<&Self::Weight>,
        eps: f32,
    ) -> Option<Self::Tensor> {
        let dn = self.rmsnorm(d, wd, eps);
        self.add_assign(x, &dn);
        if scale != 1.0 {
            self.scale(x, scale);
        }
        next.map(|w| self.rmsnorm(x, w, eps))
    }
    /// The end of a Gemma 4 layer: `x = (x + rmsnorm(rmsnorm(m, wm) + rmsnorm(e, we), wp)) *
    /// scale`, and with `next` returns `rmsnorm(x, next)` (the next layer's input).
    #[allow(clippy::too_many_arguments)]
    fn gemma_tail(
        &mut self,
        x: &mut Self::Tensor,
        m: &Self::Tensor,
        e: &Self::Tensor,
        (wm, we, wp): (&Self::Weight, &Self::Weight, &Self::Weight),
        scale: f32,
        next: Option<&Self::Weight>,
        eps: f32,
    ) -> Option<Self::Tensor> {
        let mut mn = self.rmsnorm(m, wm, eps);
        let en = self.rmsnorm(e, we, eps);
        self.add_assign(&mut mn, &en);
        let f = self.rmsnorm(&mn, wp, eps);
        self.add_assign(x, &f);
        if scale != 1.0 {
            self.scale(x, scale);
        }
        next.map(|w| self.rmsnorm(x, w, eps))
    }
    /// `down · (gelu(g) * u)` where `[g | u] = x · gate_upᵀ`: a dense MLP. A backend may fuse the
    /// GLU into the first product's end (the rounding for the second).
    fn mlp_gelu_glu(&mut self, x: &Self::Tensor, gate_up: &Self::Weight, down: &Self::Weight) -> Self::Tensor {
        let m = self.matmul_glu_act(x, gate_up, Act::Gelu);
        self.matmul(&m, down)
    }
    /// Attention layer `layer` (counting attention layers) of `spec` from its projections: `q`
    /// `[rows, heads * head_dim]`, `k` `[rows, kv_heads * head_dim]` and `v` likewise (`None`:
    /// the keys' projection, before their norm and RoPE). Normalises q and k (with their
    /// weights) and v (without), rotates q and k, writes the rows' K and V to the arena (a
    /// slot holds `Config::kv_dim` values), attends causally within `spec.window`, and returns
    /// `[rows, heads * head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        store: &mut Self::Store,
        layer: usize,
        spec: &AttnSpec,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: Option<&Self::Tensor>,
        q_norm: &Self::Weight,
        k_norm: &Self::Weight,
    ) -> Self::Tensor;
    /// The K and V writes of [`GemmaOps::attention`] alone: the rows' K and V of layer `layer`
    /// go to the arena (as `attention` writes them, to the bit) and nothing attends. A Gemma 4
    /// layer whose outputs only some rows need (the last with K and V of its own, HISTORY 8.99)
    /// writes all rows' with this and attends on those rows with [`GemmaOps::attention_shared`].
    fn store_kv(
        &mut self,
        store: &mut Self::Store,
        layer: usize,
        spec: &AttnSpec,
        k: &Self::Tensor,
        v: Option<&Self::Tensor>,
        k_norm: &Self::Weight,
    );
    /// [`GemmaOps::attention`] for a layer without K and V of its own (Gemma 4 E2B, E4B): `q`
    /// attends to the K and V that `layer` wrote in this pass and before, and nothing is
    /// written.
    fn attention_shared(
        &mut self,
        store: &mut Self::Store,
        layer: usize,
        spec: &AttnSpec,
        q: &Self::Tensor,
        q_norm: &Self::Weight,
    ) -> Self::Tensor;
}

/// One of Qwen4's hyper-connections (HF's `Qwen4MoeTextGatedResidual`): the layer's input is `hc`
/// residual streams of `hidden` values side by side. It norms the streams (each, with the
/// weight `norm`), weighs them by a gate that a low-rank product of all of them gives, and takes
/// their mean as the block's input; `inject` says how much of the block's output each stream
/// gets back.
pub struct HcWeights<W> {
    /// `[hc * hidden]`: the RMSNorm's weight, used as `1 + w` (each stream's `hidden` values).
    pub norm: W,
    /// `[lowrank, hc * hidden]`
    pub down: W,
    /// `[hc * hidden, lowrank]`
    pub up: W,
    /// `[hc, hc * hidden]`; not in the last one, which only mixes the streams for the output.
    pub inject: Option<W>,
    pub hc: usize,
}

/// A Qwen4 attention layer's indexer (HF's `Qwen4MoeTextQSAIndexer`).
pub struct IndexerWeights<W> {
    /// `[(heads + 1) * dim, hidden]`: the rows of the `heads` query heads, then of the key.
    pub qk: W,
    /// The query heads' and the key's norm weights, `[dim]` (used as `1 + w`).
    pub q_norm: W,
    pub k_norm: W,
}

/// Qwen4's PLE layer (HF's `Qwen4MoeTextPLELayer`): [`crate::config::Ple`] says its shape.
pub struct PleWeights<W> {
    /// The table of hashed n-gram embeddings `[rows, row_dim]`.
    pub table: W,
    /// `[hc * hidden, embed_dim]` and `[hidden, embed_dim]`
    pub key: W,
    pub value: W,
    /// `[hc * hidden]`, used as `1 + w`.
    pub norm_key: W,
    pub norm_query: W,
    pub norm_conv: W,
    /// The depthwise convolution's, `[hc * hidden, kernel]`.
    pub conv: W,
}

/// The operations only Qwen4 uses. A backend that cannot run it leaves the defaults, which
/// refuse (`qwen4` false).
pub trait Qwen4Ops: QwenOps {
    /// The backend runs Qwen4.
    fn qwen4(&self) -> bool {
        false
    }
    /// The PLE table `[rows, row_dim]`, whose rows [`Qwen4Ops::ple`] picks (a large one, read
    /// from the file as it is).
    fn load_table(&mut self, t: &TensorRef) -> Result<Self::Weight> {
        self.load_matrix(t)
    }
    /// Every row of `x` `n` times, one after another: `[rows, n * cols]`.
    fn repeat_cols(&mut self, _x: &Self::Tensor, _n: usize) -> Self::Tensor {
        unimplemented!("Qwen4 is not supported on this backend")
    }
    /// The mean of the streams of `x` `[rows, hc * hidden]` gated by `w`'s gate, `[rows, hidden]`,
    /// and with `w.inject` how much of the block's output each stream gets, `[rows, hc]`:
    /// `2 * sigmoid(inject · normed(x) / hc)`.
    fn hc_mix(
        &mut self,
        _x: &Self::Tensor,
        _w: &HcWeights<Self::Weight>,
        _eps: f32,
    ) -> (Self::Tensor, Option<Self::Tensor>) {
        unimplemented!("Qwen4 is not supported on this backend")
    }
    /// `res + y * inject` per stream: stream `s` of row `r` gets `y[r] * inject[r, s]` added
    /// (`res` `[rows, hc * hidden]`, `y` `[rows, hidden]`, `inject` `[rows, hc]`).
    fn hc_combine(&mut self, _res: &Self::Tensor, _y: &Self::Tensor, _inject: &Self::Tensor) -> Self::Tensor {
        unimplemented!("Qwen4 is not supported on this backend")
    }
    /// `res` plus what the PLE layer adds to it (the state of the rows' sequences is updated).
    fn ple(
        &mut self,
        _store: &mut Self::Store,
        _w: &PleWeights<Self::Weight>,
        _res: &Self::Tensor,
        _eps: f32,
    ) -> Self::Tensor {
        unimplemented!("Qwen4 is not supported on this backend")
    }
    /// [`QwenOps::gated_attention`] where each query attends only to the keys its indexer picks:
    /// `iqk` is `[rows, (heads + 1) * dim]` (the layer's input times the indexer's `qk`). The
    /// rows' raw indexer keys are kept with their K and V.
    fn indexed_attention(
        &mut self,
        _store: &mut Self::Store,
        _full: usize,
        _qkv: &Qkv<Self::Tensor, Self::Weight>,
        _idx: &IndexerWeights<Self::Weight>,
        _iqk: &Self::Tensor,
    ) -> Self::Tensor {
        unimplemented!("Qwen4 is not supported on this backend")
    }
}

/// What [`crate::Model`] runs on: [`QwenOps`], [`GemmaOps`] and [`Qwen4Ops`] (every backend implements all).
pub trait Backend: GemmaOps + Qwen4Ops {}

impl<T: GemmaOps + Qwen4Ops> Backend for T {}
