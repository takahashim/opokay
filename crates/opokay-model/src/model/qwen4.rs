//! Qwen4's layers: each is a hyper-connection, a mixer (Gated DeltaNet, or attention that
//! attends to the keys its indexer picks), a hyper-connection and the experts, over a residual
//! stream that is `hc` streams wide.

use super::{Ffn, Mixer};
use crate::backend::{Backend, HcWeights, IndexerWeights, PleWeights, Qkv};

pub(super) struct Q4Layer<W> {
    pub mixer: Mixer<W>,
    pub ffn: Ffn<W>,
    pub hc_attn: HcWeights<W>,
    pub hc_ffn: HcWeights<W>,
    /// The attention layers'.
    pub idx: Option<IndexerWeights<W>>,
    pub ple: Option<PleWeights<W>>,
}

pub(super) struct Q4Weights<W> {
    pub layers: Vec<Q4Layer<W>>,
    /// The last hyper-connection, which takes the place of the final norm.
    pub head: HcWeights<W>,
}

/// The MTP block of Qwen4 (`blk.N.nextn.*` and the layer after the model's): a Qwen4 layer over
/// the streams `fc_e · enorm(token embedding) + fc_h · hnorm(h)` (`h`: the main model's streams
/// after its last layer, the flat `hc * hidden`, normed as a whole), and its own mixer into the
/// logits.
pub(super) struct Mtp4<W> {
    pub layer: Q4Layer<W>,
    /// `eh_proj` split by columns (`eh_proj · [e; h] = fc_e · e + fc_h · h`, each stream's `h`).
    pub fc_e: W,
    pub fc_h: W,
    pub enorm: W,
    pub hnorm: W,
    pub head: HcWeights<W>,
}

/// The `hc` streams that start a pass: the embeddings `x`, repeated.
pub(super) fn embed_streams<B: Backend>(b: &mut B, x: &B::Tensor, hc: usize) -> B::Tensor {
    b.repeat_cols(x, hc)
}

/// One layer on the streams `res` (`lin` and `full` count the DeltaNet and attention layers
/// before it, and move on).
pub(super) fn layer<B: Backend>(
    b: &mut B,
    store: &mut B::Store,
    layer: &Q4Layer<B::Weight>,
    (lin, full): (&mut usize, &mut usize),
    mut res: B::Tensor,
    eps: f32,
) -> B::Tensor {
    if let Some(ple) = &layer.ple {
        res = b.ple(store, ple, &res, eps);
    }
    let (mixed, inject) = b.hc_mix(&res, &layer.hc_attn, eps);
    let y = match (&layer.mixer, &layer.idx) {
        (Mixer::Linear { qkv, z, ba, out, small }, _) => {
            let [qkv, z, ba] = <[_; 3]>::try_from(b.matmul_many(&mixed, &[qkv, z, ba])).ok().expect("three products");
            let core = b.deltanet(store, *lin, &qkv, &z, &ba, small);
            *lin += 1;
            b.matmul(&core, out)
        }
        (Mixer::Full { q, k, v, o, q_norm: Some(qn), k_norm: Some(kn), .. }, Some(idx)) => {
            let [q, k, v, iqk] =
                <[_; 4]>::try_from(b.matmul_many(&mixed, &[q, k, v, &idx.qk])).ok().expect("four products");
            let att = b.indexed_attention(store, *full, &Qkv { q: &q, k: &k, v: &v, norms: Some((qn, kn)) }, idx, &iqk);
            *full += 1;
            b.matmul(&att, o)
        }
        _ => unreachable!("a Qwen4 layer is Gated DeltaNet or indexed attention"),
    };
    res = b.hc_combine(&res, &y, &inject.expect("a layer's hyper-connection has its injection"));
    let (mixed, inject) = b.hc_mix(&res, &layer.hc_ffn, eps);
    let d = match &layer.ffn {
        Ffn::Moe { experts, gate_up, down } => {
            let act = b.matmul_glu(&mixed, gate_up);
            let shared = b.matmul(&act, down);
            b.moe(&mixed, &mixed, experts, Some(&shared))
        }
        _ => unreachable!("a Qwen4 layer has experts"),
    };
    b.hc_combine(&res, &d, &inject.expect("a layer's hyper-connection has its injection"))
}

/// Runs the layers on the embeddings `x` and returns the streams `[rows, hc * hidden]` after
/// them (what the MTP block reads, and what [`head`] mixes into the output matrix's input). With
/// `trace`, each layer's output is pushed.
pub(super) fn layers<B: Backend>(
    b: &mut B,
    store: &mut B::Store,
    w: &Q4Weights<B::Weight>,
    hc: usize,
    x: B::Tensor,
    eps: f32,
    mut trace: Option<&mut Vec<Vec<f32>>>,
) -> B::Tensor {
    let mut res = embed_streams(b, &x, hc);
    let (mut lin, mut full) = (0, 0);
    for l in &w.layers {
        res = layer(b, store, l, (&mut lin, &mut full), res, eps);
        if let Some(t) = trace.as_deref_mut() {
            t.push(b.to_host(&res));
        }
    }
    res
}

/// The last hyper-connection, which mixes the streams `res` into the input of the output matrix.
pub(super) fn head<B: Backend>(b: &mut B, w: &HcWeights<B::Weight>, res: &B::Tensor, eps: f32) -> B::Tensor {
    b.hc_mix(res, w, eps).0
}
