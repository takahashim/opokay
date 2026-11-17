//! What a backend does for the qwen35 forward pass ([`QwenOps`]), and the description of a
//! pass that it runs.
//!
//! Tensors are row-major `[rows, cols]` f32 activations. A pass holds the rows of one or
//! more sequences; the rows of a sequence are consecutive and at consecutive positions. What
//! a sequence carries between passes lives in the backend's [`QwenOps::Store`]: the KV
//! arena of the full-attention layers (paged, see `yaxen_model::kv`) and, per state slot,
//! the convolution window and recurrent matrices of every Gated DeltaNet layer.

use anyhow::Result;
use yaxen_model::{PassMeta, TensorRef};

use crate::config::Config;

/// The rows of one forward pass.
#[derive(Debug, Clone, Default)]
pub struct Pass {
    /// Token ids, positions and KV slots of the rows, with the page tables of their sequences.
    pub meta: PassMeta,
    /// The DeltaNet state slot of each row's sequence.
    pub slot: Vec<u32>,
    /// Keep the DeltaNet state after each of the first [`MAX_CHECKPOINTS`] rows (a pass of
    /// one sequence that verifies drafts), for [`QwenOps::restore_checkpoint`].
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

/// The routed experts of a mixture-of-experts layer (`crate::config::Moe`).
pub struct MoeWeights<W> {
    /// `[experts + 1, hidden]`: the router's rows, then the shared expert's gate.
    pub router: W,
    /// `[experts * 2 * expert_ff, hidden]`: per expert, its gate rows then its up rows.
    pub gate_up: W,
    /// `[experts * hidden, expert_ff]`: per expert, its down projection.
    pub down: W,
    pub experts: usize,
    pub used: usize,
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
}

/// The operations of the qwen35 forward pass. Every op may be recorded and run later;
/// `to_host` reads a result back.
pub trait QwenOps {
    type Tensor;
    type Weight;
    /// The KV arena and the DeltaNet state slots.
    type Store;

    fn name(&self) -> String;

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
    /// A router `[experts + 1, hidden]` (kept more precisely than the other matrices where
    /// the backend can: which experts a token takes turns on its logits).
    fn load_router(&mut self, t: &TensorRef) -> Result<Self::Weight> {
        self.load_matrix(t)
    }

    /// The KV arena (`kv_pages` pages for each full-attention layer) and `slots` DeltaNet
    /// state slots, zeroed.
    fn new_store(&mut self, cfg: &Config, kv_pages: usize, slots: usize) -> Result<Self::Store>;
    /// Zeroes the DeltaNet state of `slot` (a new sequence).
    fn clear_slot(&mut self, store: &mut Self::Store, slot: u32);
    /// Copies the DeltaNet state of slot `src` to `dst` (a snapshot, or a sequence resumed
    /// from one).
    fn copy_slot(&mut self, store: &mut Self::Store, src: u32, dst: u32);
    /// Sets the DeltaNet state of `slot` to the one after row `row` of the last pass with
    /// `Pass::ckpt` (which ran that slot's sequence alone).
    fn restore_checkpoint(&mut self, store: &mut Self::Store, slot: u32, row: usize);
    /// Copies KV page `src` of every layer to `dst` (copy on write).
    fn copy_kv_page(&mut self, store: &mut Self::Store, src: u32, dst: u32);

    fn begin_pass(&mut self, pass: &Pass);
    /// The embedding rows of the pass's tokens.
    fn embed(&mut self, table: &Self::Weight) -> Self::Tensor;
    /// `x / sqrt(mean(x²) + eps) * (1 + w)` per row.
    fn rmsnorm(&mut self, x: &Self::Tensor, w: &Self::Weight, eps: f32) -> Self::Tensor;
    /// `x += d`, then returns `rmsnorm(x, w)`.
    fn add_rmsnorm(&mut self, x: &mut Self::Tensor, d: &Self::Tensor, w: &Self::Weight, eps: f32) -> Self::Tensor;
    fn add_assign(&mut self, x: &mut Self::Tensor, d: &Self::Tensor);
    /// `x · wᵀ`.
    fn matmul(&mut self, x: &Self::Tensor, w: &Self::Weight) -> Self::Tensor;
    /// `silu(g) * u` where `[g | u] = x · wᵀ` for a matrix stacked as `[gate; up]`.
    fn matmul_glu(&mut self, x: &Self::Tensor, w: &Self::Weight) -> Self::Tensor;
    /// The given rows of `x`.
    fn select_rows(&mut self, x: &Self::Tensor, rows: &[usize]) -> Self::Tensor;
    /// A mixture-of-experts layer on `x` `[rows, hidden]`: with `l = x · routerᵀ`, the
    /// `used` experts of the largest `l[..experts]` (ties to the lower index), each
    /// `down_e · silu(gate_e · x) * (up_e · x)` weighted by the softmax of their logits,
    /// summed, plus `sigmoid(l[experts]) * shared` (the shared expert's output).
    fn moe(&mut self, x: &Self::Tensor, w: &MoeWeights<Self::Weight>, shared: &Self::Tensor) -> Self::Tensor;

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

    /// Gated attention layer `full` (counting full-attention layers only) from its
    /// projections: `q` `[rows, heads * 2 * head_dim]` (per head the query, then its gate),
    /// `k` and `v` `[rows, kv_heads * head_dim]`. Normalises and rotates q and k, writes the
    /// rows' K and V to the arena, attends causally to the keys at positions `first_key..`,
    /// and returns the gated output `[rows, heads * head_dim]`, the input of the output
    /// projection. (`first_key` is 0 but for the MTP head, which has no key at position 0.)
    #[allow(clippy::too_many_arguments)]
    fn gated_attention(
        &mut self,
        store: &mut Self::Store,
        full: usize,
        first_key: usize,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        q_norm: &Self::Weight,
        k_norm: &Self::Weight,
    ) -> Self::Tensor;

    /// Runs what is recorded and reads `x` back.
    fn to_host(&mut self, x: &Self::Tensor) -> Vec<f32>;
}
