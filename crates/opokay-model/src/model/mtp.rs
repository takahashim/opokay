//! The MTP head of Qwen3.5 (multi-token prediction).

use anyhow::{Result, ensure};
use opokay_core::{TensorRef, ggml::GgmlType};

use super::draft::load_matrix;
use super::products;
use super::source::Source;
use crate::backend::{Backend, Qkv};

/// One more decoder layer that predicts the token
/// after next from the main model's last hidden state (after its final norm) and the next
/// token. The row of the pair `(h_p, x_{p+1})` sits at position `p + 1`.
pub(super) struct Mtp<W> {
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

impl<W> Mtp<W> {
    /// From the checkpoint's `mtp.*` tensors, or a GGUF file's block `n` (`blk.N.*`, `blk.N.nextn.*`):
    /// `h` is the model's hidden size, `requant` the type its matrices are quantized again to.
    pub(super) fn load<B: Backend<Weight = W>>(
        b: &mut B,
        src: &Source,
        n: usize,
        h: usize,
        requant: Option<GgmlType>,
    ) -> Result<Self> {
        let top = src.at("mtp.", &format!("blk.{n}.nextn."));
        let layer = src.at("mtp.layers.0.", &format!("blk.{n}."));
        let fc = top.get("fc.weight", "eh_proj.weight")?;
        ensure!(fc.shape == [h, 2 * h], "the MTP head's fc has shape {:?}", fc.shape);
        let (fc_e, fc_h) = fc.split_cols(h)?;
        let gate_up = TensorRef::stack_rows(&[
            layer.get("mlp.gate_proj.weight", "ffn_gate.weight")?,
            layer.get("mlp.up_proj.weight", "ffn_up.weight")?,
        ])?;
        let mut mat = |t: &TensorRef| load_matrix(b, t, requant);
        let (fc_e, fc_h) = (mat(&fc_e)?, mat(&fc_h)?);
        let q = mat(layer.get("self_attn.q_proj.weight", "attn_q.weight")?)?;
        let k = mat(layer.get("self_attn.k_proj.weight", "attn_k.weight")?)?;
        let v = mat(layer.get("self_attn.v_proj.weight", "attn_v.weight")?)?;
        let o = mat(layer.get("self_attn.o_proj.weight", "attn_output.weight")?)?;
        let gate_up = mat(&gate_up)?;
        let down = mat(layer.get("mlp.down_proj.weight", "ffn_down.weight")?)?;
        Ok(Mtp {
            fc_e,
            fc_h,
            enorm: b.load_vector(&top.norm("pre_fc_norm_embedding.weight", "enorm.weight")?)?,
            hnorm: b.load_vector(&top.norm("pre_fc_norm_hidden.weight", "hnorm.weight")?)?,
            in_norm: b.load_vector(&layer.norm("input_layernorm.weight", "attn_norm.weight")?)?,
            post_norm: b.load_vector(&layer.norm("post_attention_layernorm.weight", "post_attention_norm.weight")?)?,
            q,
            k,
            v,
            o,
            q_norm: b.load_vector(&layer.norm("self_attn.q_norm.weight", "attn_q_norm.weight")?)?,
            k_norm: b.load_vector(&layer.norm("self_attn.k_norm.weight", "attn_k_norm.weight")?)?,
            gate_up,
            down,
            norm: b.load_vector(&top.norm("norm.weight", "shared_head_norm.weight")?)?,
        })
    }

    /// The layer over the pass's rows (their tokens' embeddings `e`, and the hidden states `h`), with
    /// its K and V in the store's layer `full`: its output, normed.
    pub(super) fn layer<B: Backend<Weight = W>>(
        &self,
        b: &mut B,
        store: &mut B::Store,
        full: usize,
        e: &B::Tensor,
        h: &B::Tensor,
        eps: f32,
    ) -> B::Tensor {
        let en = b.rmsnorm(e, &self.enorm, eps);
        let hn = b.rmsnorm(h, &self.hnorm, eps);
        let mut y = b.matmul(&en, &self.fc_e);
        let yh = b.matmul(&hn, &self.fc_h);
        b.add_assign(&mut y, &yh);
        let n1 = b.rmsnorm(&y, &self.in_norm, eps);
        let [q, k, v] = products(b, &n1, [&self.q, &self.k, &self.v]);
        let norms = Some((&self.q_norm, &self.k_norm));
        let att = b.gated_attention(store, full, 1, &Qkv { q: &q, k: &k, v: &v, norms });
        let a = b.matmul(&att, &self.o);
        let n2 = b.add_rmsnorm(&mut y, &a, &self.post_norm, eps);
        let act = b.matmul_glu(&n2, &self.gate_up);
        let d = b.matmul(&act, &self.down);
        b.add_rmsnorm(&mut y, &d, &self.norm, eps)
    }

    pub(super) fn matrices(&self) -> Vec<&W> {
        vec![&self.fc_e, &self.fc_h, &self.q, &self.k, &self.v, &self.o, &self.gate_up, &self.down]
    }
}
