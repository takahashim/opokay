//! Gemma 4's layers, and the per-layer inputs of the E2B and the E4B.

use super::Rows;
use super::layer::{Ffn, Layer, Mixer, PerLayerInputs};
use crate::backend::{Backend, Pass};
use crate::config::Config;

/// The weights [`layers`] runs.
pub(super) struct Weights<'a, W> {
    pub(super) layers: &'a [Layer<W>],
    /// E2B, E4B.
    pub(super) per_layer: Option<&'a PerLayerInputs<W>>,
}

/// Runs the layers on the scaled embeddings `x` of `pass`. Of the output only the rows `out` are
/// read, unless `whole`; with `trace`, each layer's input is pushed (and `whole` is meant).
///
/// The layers without K and V of their own (E2B, E4B's last ones) write nothing a later pass
/// reads: only the rows asked go through them, and a pass with none skips them (as llama.cpp
/// prunes the rows before its first KV-shared layer). The last layer with K and V of its own
/// passes on only its K and V to them: it writes all rows' and goes on with the rows asked alone
/// (HISTORY 8.99).
#[allow(clippy::too_many_arguments)]
pub(super) fn layers<B: Backend>(
    b: &mut B,
    store: &mut B::Store,
    w: &Weights<'_, B::Weight>,
    cfg: &Config,
    pass: &Pass,
    mut x: B::Tensor,
    (out, whole): (&[usize], bool),
    trace: Option<&mut Vec<Vec<f32>>>,
) -> Rows<B::Tensor> {
    let (layers, eps) = (w.layers, cfg.rms_norm_eps);
    let per_layer = w.per_layer.map(|p| {
        let all = per_layer_inputs(b, p, &x, layers.len(), eps * cfg.hidden_size as f32);
        (all, p.dim)
    });
    let per_layer = per_layer.as_ref().map(|(all, dim)| (all, *dim));
    let own = cfg.gemma().map_or(layers.len(), |g| g.kv_layers);
    if whole || own == layers.len() || out.len() == pass.slot.len() {
        run(b, store, layers, 0, eps, &mut x, per_layer, false, trace);
        return Rows::All(x);
    }
    let last = own - 1;
    run(b, store, &layers[..last], 0, eps, &mut x, per_layer, false, None);
    let layer = &layers[last];
    let Mixer::Attn { spec, kv: Ok((k, k_norm)), v, .. } = &layer.mixer else {
        unreachable!("a Gemma 4 layer with K and V of its own")
    };
    let n = b.rmsnorm(&x, &layer.in_norm, eps);
    let ws: Vec<&B::Weight> = std::iter::once(k).chain(v).collect();
    let mut ys = b.matmul_many(&n, &ws).into_iter();
    let (kt, vt) = (ys.next().expect("k's product"), ys.next());
    b.store_kv(store, last, spec, &kt, vt.as_ref(), k_norm);
    if out.is_empty() {
        return Rows::Picked(None);
    }
    let mut x = b.select_rows(&x, out);
    let picked = per_layer.map(|(all, dim)| (b.select_rows(all, out), dim));
    let picked = picked.as_ref().map(|(all, dim)| (all, *dim));
    let slot = out.iter().map(|&r| pass.slot[r]).collect();
    b.begin_pass(&Pass { meta: pass.meta.select(out), slot, ckpt: false });
    run(b, store, &layers[last..], last, eps, &mut x, picked, true, None);
    Rows::Picked(Some(x))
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

/// Gemma 4's layers `layers` (the model's from its layer `first` on) on `x` (the scaled
/// embeddings, or the output of the layer before), which becomes the last one's output.
/// `per_layer`: the rows' per-layer inputs and their width (E2B, E4B). `stored`: the first
/// layer's K and V of these rows are in its arena already ([`GemmaOps::store_kv`](crate::GemmaOps::store_kv)).
#[allow(clippy::too_many_arguments)]
fn run<B: Backend>(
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
