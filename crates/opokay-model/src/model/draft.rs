//! The draft head of a model, whichever it has: the MTP head, Qwen4's MTP block or an EAGLE-3 head.
//! Each is a layer over the pairs of a hidden state and the token after it, with K and V of its
//! own, that drafts the token after that one.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, ensure};
use opokay_core::{TensorRef, Weights, ggml::GgmlType, gguf::Gguf};

use super::eagle3::{self, Eagle3};
use super::head::OutputHead;
use super::load;
use super::mtp::Mtp;
use super::qwen4::{self, Mtp4};
use super::source::Source;
use crate::backend::{Backend, DraftRope};
use crate::config::{Config, LayerKind};

enum Kind<W> {
    Mtp(Mtp<W>),
    Qwen4(Mtp4<W>),
    Eagle3(Eagle3<W>),
}

pub(super) struct DraftHead<W> {
    kind: Kind<W>,
    /// Its KV layer in the store (after those of the model's attention layers).
    full: usize,
}

/// What the head's layer gives: the state a chained draft starts from and, where the output matrix
/// does not read that one, what it reads.
pub(super) struct Drafted<T> {
    pub(super) state: T,
    normed: Option<T>,
}

impl<T> Drafted<T> {
    /// The rows `rows` alone.
    pub(super) fn select<B: Backend<Tensor = T>>(self, b: &mut B, rows: &[usize]) -> Self {
        let state = b.select_rows(&self.state, rows);
        Drafted { state, normed: self.normed.map(|n| b.select_rows(&n, rows)) }
    }
}

impl<W> DraftHead<W> {
    /// The head at `path` for the model `cfg` (see [`super::Model::load_mtp_as`]).
    pub(super) fn load<B: Backend<Weight = W>>(
        b: &mut B,
        cfg: &Config,
        path: &Path,
        requant: Option<GgmlType>,
    ) -> Result<Self> {
        let full = cfg.layers.iter().filter(|k| **k == LayerKind::Full).count();
        let gguf = !path.is_dir() && opokay_core::gguf::is_gguf(path);
        if cfg.qwen4().is_some() {
            ensure!(gguf && requant.is_none(), "Qwen4's MTP block is read from the model's GGUF file as it is");
            return Ok(DraftHead { kind: Kind::Qwen4(load::mtp_block(b, cfg, path)?), full });
        }
        ensure!(cfg.moe.is_none(), "an MTP head for a mixture-of-experts model is not supported");
        let map: HashMap<String, TensorRef> = if gguf {
            Gguf::open(path)?.tensors.into_iter().collect()
        } else {
            let w = if path.is_dir() { Weights::open(path)? } else { Weights::open_file(path)? };
            w.into_tensors()
        };
        let kind = if map.contains_key(eagle3::MARK) {
            let file = if path.is_dir() { path.join("model.safetensors") } else { path.to_path_buf() };
            Kind::Eagle3(Eagle3::load(b, cfg, &map, &file, requant)?)
        } else {
            let src = Source { map, gguf, plain_norm: false };
            Kind::Mtp(Mtp::load(b, &src, cfg.num_layers(), cfg.hidden_size, requant)?)
        };
        Ok(DraftHead { kind, full })
    }

    /// The RoPE of its KV layer, where it is not the model's.
    pub(super) fn rope(&self) -> Option<DraftRope> {
        match &self.kind {
            Kind::Eagle3(m) => Some(DraftRope { layer: self.full, inv_freq: m.inv_freq().to_vec() }),
            Kind::Mtp(_) | Kind::Qwen4(_) => None,
        }
    }

    /// The EAGLE-3 head, which reads the inputs of some of the model's layers ([`Eagle3::mix`]).
    pub(super) fn eagle3(&self) -> Option<&Eagle3<W>> {
        match &self.kind {
            Kind::Eagle3(m) => Some(m),
            Kind::Mtp(_) | Kind::Qwen4(_) => None,
        }
    }

    /// The head's layer over the `rows` rows of a pass: their tokens' embeddings `e`, and `h`, what
    /// the main model's pass (or the draft before) left for each.
    pub(super) fn layer<B: Backend<Weight = W>>(
        &self,
        b: &mut B,
        store: &mut B::Store,
        cfg: &Config,
        rows: usize,
        e: &B::Tensor,
        h: &B::Tensor,
    ) -> Drafted<B::Tensor> {
        let eps = cfg.rms_norm_eps;
        match &self.kind {
            Kind::Mtp(m) => Drafted { state: m.layer(b, store, self.full, e, h, eps), normed: None },
            Kind::Qwen4(m) => Drafted { state: m.layer(b, store, self.full, e, h, cfg), normed: None },
            Kind::Eagle3(m) => {
                let (state, normed) = m.layer(b, store, self.full, e, h, rows, eps);
                Drafted { state, normed: Some(normed) }
            }
        }
    }

    /// The logits of `d`'s rows. (A draft needs only the most likely token: the coarse copy of
    /// `head`'s matrix, if there is one.)
    pub(super) fn logits<B: Backend<Weight = W>>(
        &self,
        b: &mut B,
        cfg: &Config,
        head: &OutputHead<W>,
        d: &Drafted<B::Tensor>,
    ) -> Vec<f32> {
        let x = d.normed.as_ref().unwrap_or(&d.state);
        let logits = match &self.kind {
            Kind::Mtp(_) => b.matmul(x, head.for_drafts()),
            Kind::Qwen4(m) => {
                let x = qwen4::head(b, &m.head, x, cfg.rms_norm_eps);
                b.matmul(&x, head.for_drafts())
            }
            Kind::Eagle3(m) => return m.logits(b, x, cfg.vocab_size),
        };
        b.to_host(&logits)
    }

    /// Bytes a draft reads of the head's layer, and of the output matrix (`head`'s, or its own).
    pub(super) fn read(&self, head: &OutputHead<W>, size: &impl Fn(&W) -> usize) -> (usize, usize) {
        let sum = |ws: Vec<&W>| ws.into_iter().map(size).sum::<usize>();
        match &self.kind {
            Kind::Mtp(m) => (sum(m.matrices()), size(head.for_drafts())),
            Kind::Qwen4(m) => (m.bytes(size), size(head.for_drafts())),
            Kind::Eagle3(m) => (sum(m.matrices()), size(m.lm_head())),
        }
    }
}

/// A matrix of a draft head, quantized again to `requant` if given.
pub(super) fn load_matrix<B: Backend>(b: &mut B, t: &TensorRef, requant: Option<GgmlType>) -> Result<B::Weight> {
    match requant {
        Some(to) => b.load_matrix(&t.requantize(to)?),
        None => b.load_matrix(t),
    }
}
