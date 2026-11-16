//! Attention over the paged KV cache.

use crate::kernels::KernelId;
use crate::plan::{AttentionCase, AttentionPlan};
use crate::{Gpu, HEAD_DIM, Kv, MetaBuf, Tensor};

/// The rows and heads of an attention.
#[derive(Clone, Copy)]
struct Heads {
    t: usize,
    hq: usize,
    hkv: usize,
}

impl Gpu {
    /// Causal GQA attention of the pass's rows over layer `layer` of the KV arena: `q` is
    /// `[rows, hq * HEAD_DIM]`, normalised and rotated, and the rows' own keys and values
    /// are already in the arena. A query at `p` sees keys in `(p - window, p]`.
    // (P1: qwen35's attention writes K/V and calls this.)
    #[allow(dead_code)]
    pub(crate) fn attend(
        &mut self,
        q: &Tensor,
        kv: &Kv,
        layer: usize,
        hq: usize,
        hkv: usize,
        window: Option<usize>,
    ) -> Tensor {
        let t = q.rows;
        assert_eq!(t, self.pass.rows, "attention rows differ from the pass");
        assert!(!kv.f16, "the per-row attention reads an f32 KV");
        assert_eq!(
            (q.cols, kv.kv_dim),
            (hq * HEAD_DIM, hkv * HEAD_DIM),
            "the attention kernels are written for head_dim {HEAD_DIM}"
        );
        let (kc, vc) = (kv.k[layer].clone(), kv.v[layer].clone());
        let (rows, pages) = (self.meta_buf(MetaBuf::Rows), self.meta_buf(MetaBuf::Pages));
        let o = self.tensor(t, hq * HEAD_DIM);
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let win = window.unwrap_or(0) as u32;
        let case = AttentionCase { rows: t, hq, hkv, window, max_pos: self.pass.max_pos, tiles: self.pass.tiles };
        let heads = Heads { t, hq, hkv };
        match case.plan(&self.caps, &self.tuning) {
            AttentionPlan::Split { g, hg, ch, nch } => {
                let (part, ml) = self.partials(heads, nch);
                self.dispatch(
                    KernelId::AttnSplit { g, ch, hg },
                    &[part.buf(), ml.buf(), q.buf(), &kc, &vc, &rows, &pages],
                    &[hq as u32, hkv as u32, win, scale.to_bits(), nch as u32],
                    ((hkv * (g / hg) * nch) as u32, t as u32),
                );
                self.combine(heads, &o, &part, &ml, nch);
            }
            AttentionPlan::Tile { nch, ch } => {
                let tiles = self.meta_buf(MetaBuf::Tiles);
                // (one chunk writes the output directly: the partials are unused then)
                let (part, ml) =
                    if nch > 1 { self.partials(heads, nch) } else { (self.tensor(1, HEAD_DIM), self.tensor(1, 2)) };
                self.dispatch(
                    KernelId::AttnTile,
                    &[o.buf(), part.buf(), ml.buf(), q.buf(), &kc, &vc, &rows, &pages, &tiles],
                    &[hq as u32, hkv as u32, win, scale.to_bits(), nch as u32, ch as u32],
                    ((self.pass.tiles * nch) as u32, hq as u32),
                );
                if nch > 1 {
                    self.combine(heads, &o, &part, &ml, nch);
                }
            }
            AttentionPlan::PerRow => {
                self.dispatch(
                    KernelId::Attention,
                    &[o.buf(), q.buf(), &kc, &vc, &rows, &pages],
                    &[hq as u32, hkv as u32, win, scale.to_bits()],
                    (hq as u32, t as u32),
                );
            }
        }
        o
    }

    /// The partial outputs of `nch` chunks of keys, and their (max, sum) pairs.
    fn partials(&mut self, h: Heads, nch: usize) -> (Tensor, Tensor) {
        let n = h.t * h.hq * nch;
        (self.tensor(n, HEAD_DIM), self.tensor(n, 2))
    }

    /// Merges the partials of `nch` chunks into `o`.
    fn combine(&mut self, h: Heads, o: &Tensor, part: &Tensor, ml: &Tensor, nch: usize) {
        self.dispatch(
            KernelId::AttnCombine,
            &[o.buf(), part.buf(), ml.buf()],
            &[h.hq as u32, h.hkv as u32, nch as u32],
            (h.hq as u32, h.t as u32),
        );
    }
}
