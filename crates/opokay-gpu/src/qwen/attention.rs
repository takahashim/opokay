//! The prefill attention kernels' dispatches, shared by Qwen3.5's attention and Gemma 4's:
//! which one runs is [`crate::plan::AttentionCase::plan`]'s to say, how it is called is here.

use crate::msl;
use crate::plan::AttentionPlan;
use crate::qwen::kernels::ModelKernel;
use crate::{Buf, Gpu, MetaBuf, Tensor};

impl AttentionPlan {
    /// The prefill kernels it dispatches for heads of `hd` (none for `Split`, whose kernels the
    /// layers of every plan take in short passes).
    pub(super) fn prefill_kernels(self, hd: usize, f16: bool) -> Vec<ModelKernel> {
        match self {
            AttentionPlan::Coop => vec![ModelKernel::QwVTail, ModelKernel::QwAttnCoop { hd }],
            AttentionPlan::Msl(k) => vec![ModelKernel::QwVTail, ModelKernel::QwAttnMsl(k)],
            AttentionPlan::Tile => vec![ModelKernel::QwAttnTile { hd, f16 }],
            AttentionPlan::Split => vec![],
        }
    }
}

/// What the prefill kernels read of a layer's attention call.
pub(super) struct Prefill<'a> {
    /// The output, and the prepared queries (`QkPrep`'s) it is computed from.
    pub o: &'a Tensor,
    pub qo: &'a Tensor,
    /// The layer's K and V arenas, and the rows' slots and page tables in them
    /// (`MetaBuf::Rows` and `Pages`, or `WRows` and `WPages`).
    pub kc: &'a Buf,
    pub vc: &'a Buf,
    pub rows: &'a Buf,
    pub pages: &'a Buf,
    /// Where the gate is read (Qwen3.5's query projection), if the layer has one.
    pub gate: &'a Buf,
    pub gated: bool,
    pub heads: usize,
    pub kv_heads: usize,
    /// A row of the KV arena, `kv_heads * head_dim`.
    pub kv_dim: usize,
    /// Keys before the first row's own (Qwen3.5's `first_key`; 0 for Gemma).
    pub first_key: usize,
    /// The sliding window, or 0.
    pub window: usize,
    pub scale: f32,
    /// Runs in the pass (`MetaBuf::QwRuns`).
    pub runs: usize,
}

impl Prefill<'_> {
    fn params(&self) -> [u32; 7] {
        [
            self.heads as u32,
            self.kv_heads as u32,
            self.first_key as u32,
            self.scale.to_bits(),
            self.window as u32,
            self.kv_dim as u32,
            self.gated as u32,
        ]
    }

    /// V's past the sequences' ends is read with probability 0: zeroed, and K's too where
    /// the kernel does not select them away.
    fn zero_tails(&self, g: &mut Gpu, bufs: &[&Buf]) {
        let runs = g.meta_buf(MetaBuf::QwRuns);
        for c in bufs {
            g.dispatch(
                ModelKernel::QwVTail,
                &[c, self.rows, &runs, self.pages],
                &[(self.kv_dim / 2) as u32, self.first_key as u32],
                (self.runs as u32, 1),
            );
        }
    }
}

/// Tiles of 32 rows on cooperative matrices.
pub(super) fn coop(g: &mut Gpu, c: &Prefill, hd: usize) {
    let (tiles, n_tiles) = (g.meta_buf(MetaBuf::Tiles), g.pass.tiles as u32);
    // (the queries in f16, 32 rows per tile; the heads of a tile are dispatched side by side:
    // those of a KV head read the same keys at about the same time)
    let qh = g.tensor(n_tiles as usize * 32, c.heads * hd / 2);
    // (K's tail too: a block's slots past the sequence hold what an earlier sequence left,
    // which moved the scores' rounding, so that a reply depended on what ran before it)
    c.zero_tails(g, &[c.vc, c.kc]);
    g.dispatch(
        ModelKernel::QwAttnCoop { hd },
        &[c.o.buf(), c.qo.buf(), c.kc, c.vc, c.gate, c.rows, c.pages, &tiles, qh.buf()],
        &c.params(),
        (c.heads as u32, n_tiles),
    );
}

/// The same on Apple's 8x8 simdgroup matrices (the kernel gives the keys that do not count
/// probability 0 by a select, so only V's tail is zeroed).
pub(super) fn simdgroup(g: &mut Gpu, c: &Prefill, k: msl::Attn) {
    let (tiles, n_tiles) = (g.meta_buf(MetaBuf::Tiles), g.pass.tiles as u32);
    c.zero_tails(g, &[c.vc]);
    g.dispatch(
        ModelKernel::QwAttnMsl(k),
        &[c.o.buf(), c.qo.buf(), c.kc, c.vc, c.gate, c.rows, c.pages, &tiles],
        &c.params(),
        (k.head_groups(c.heads) as u32, n_tiles * k.parts() as u32),
    );
}

/// Qwen3.5's tiles of rows sharing the keys' loads, in f32.
pub(super) fn tile(g: &mut Gpu, c: &Prefill, hd: usize, f16: bool) {
    let (tiles, n_tiles) = (g.meta_buf(MetaBuf::Tiles), g.pass.tiles as u32);
    g.dispatch(
        ModelKernel::QwAttnTile { hd, f16 },
        &[c.o.buf(), c.qo.buf(), c.kc, c.vc, c.gate, c.rows, c.pages, &tiles],
        &c.params()[..4],
        (n_tiles, c.heads as u32),
    );
}
