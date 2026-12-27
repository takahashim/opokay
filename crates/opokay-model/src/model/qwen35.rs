//! The layers of Qwen3.5, and of Qwen2 and Llama, whose attention has no gate: a mixer and an MLP (or
//! experts), each added to the residual.

use super::eagle3::Eagle3;
use super::layer::{Ffn, Layer, Mixer};
use super::products;
use crate::backend::{Backend, Qkv};

/// Runs the layers on the embeddings `x`: the last one's output, and what the draft head `eagle3`
/// takes of the pass, if given. With `trace`, each layer's input is pushed.
pub(super) fn layers<B: Backend>(
    b: &mut B,
    store: &mut B::Store,
    layers: &[Layer<B::Weight>],
    mut x: B::Tensor,
    eps: f32,
    eagle3: Option<&Eagle3<B::Weight>>,
    mut trace: Option<&mut Vec<Vec<f32>>>,
) -> (B::Tensor, Option<B::Tensor>) {
    let mut mixed = None;
    let mut n = b.rmsnorm(&x, &layers[0].in_norm, eps);
    let (mut lin, mut full) = (0, 0);
    for (li, layer) in layers.iter().enumerate() {
        if let Some(t) = trace.as_deref_mut() {
            t.push(b.to_host(&x));
        }
        if let Some(e) = eagle3 {
            e.mix(b, li, &x, &mut mixed);
        }
        let y = match &layer.mixer {
            Mixer::Linear { qkv, z, ba, out, small } => {
                let [qkv, z, ba] = products(b, &n, [qkv, z, ba]);
                let core = b.deltanet(store, lin, &qkv, &z, &ba, small);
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
                let att = b.gated_attention(store, full, 0, &Qkv { q: &q, k: &k, v: &v, norms });
                full += 1;
                b.matmul(&att, o)
            }
            Mixer::Attn { .. } => unreachable!("Gemma 4's layers run in `gemma`"),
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
                unreachable!("Gemma 4's layers run in `gemma`")
            }
        };
        match layers.get(li + 1) {
            Some(next) => n = b.add_rmsnorm(&mut x, &d, &next.in_norm, eps),
            None => b.add_assign(&mut x, &d),
        }
    }
    (x, mixed)
}
