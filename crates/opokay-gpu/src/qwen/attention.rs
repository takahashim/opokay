//! What Qwen3.5's attention and Gemma 4's share: the prefill kernels' dispatches (which one runs
//! is [`crate::plan::AttentionCase::plan`]'s to say, how it is called is here), and the split of
//! the keys over workgroups in the passes the prefill kernels do not take.

use crate::msl;
use crate::plan::{AttentionCase, AttentionFamily, AttentionPlan, TILE_MIN_ROWS};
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
    pub head_dim: usize,
    pub kv_f16: bool,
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
    /// Runs the pass's attention on the prefill kernel planned for it, or returns false: the
    /// caller then splits the keys. (`matrices`: the matrix units may be used.)
    pub(super) fn run(&self, g: &mut Gpu, family: AttentionFamily, matrices: bool) -> bool {
        let case = AttentionCase {
            family,
            rows: self.qo.rows,
            hd: self.head_dim,
            g: self.heads / self.kv_heads,
            kv_f16: self.kv_f16,
            matrices,
        };
        match case.plan(&g.caps, &g.tuning) {
            AttentionPlan::Coop => self.coop(g),
            AttentionPlan::Msl(k) => self.simdgroup(g, k),
            AttentionPlan::Tile => self.tile(g),
            AttentionPlan::Split => return false,
        }
        true
    }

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

    /// Tiles of 32 rows on cooperative matrices.
    fn coop(&self, g: &mut Gpu) {
        let (tiles, n_tiles) = (g.meta_buf(MetaBuf::Tiles), g.pass.tiles as u32);
        // (the queries in f16, 32 rows per tile; the heads of a tile are dispatched side by side:
        // those of a KV head read the same keys at about the same time)
        let qh = g.tensor(n_tiles as usize * 32, self.heads * self.head_dim / 2);
        // (K's tail too: a block's slots past the sequence hold what an earlier sequence left,
        // which moved the scores' rounding, so that a reply depended on what ran before it)
        self.zero_tails(g, &[self.vc, self.kc]);
        g.dispatch(
            ModelKernel::QwAttnCoop { hd: self.head_dim },
            &[self.o.buf(), self.qo.buf(), self.kc, self.vc, self.gate, self.rows, self.pages, &tiles, qh.buf()],
            &self.params(),
            (self.heads as u32, n_tiles),
        );
    }

    /// The same on Apple's 8x8 simdgroup matrices (the kernel gives the keys that do not count
    /// probability 0 by a select, so only V's tail is zeroed).
    fn simdgroup(&self, g: &mut Gpu, k: msl::Attn) {
        let (tiles, n_tiles) = (g.meta_buf(MetaBuf::Tiles), g.pass.tiles as u32);
        self.zero_tails(g, &[self.vc]);
        g.dispatch(
            ModelKernel::QwAttnMsl(k),
            &[self.o.buf(), self.qo.buf(), self.kc, self.vc, self.gate, self.rows, self.pages, &tiles],
            &self.params(),
            (k.head_groups(self.heads) as u32, n_tiles * k.parts() as u32),
        );
    }

    /// Qwen3.5's tiles of rows sharing the keys' loads, in f32.
    fn tile(&self, g: &mut Gpu) {
        let (tiles, n_tiles) = (g.meta_buf(MetaBuf::Tiles), g.pass.tiles as u32);
        g.dispatch(
            ModelKernel::QwAttnTile { hd: self.head_dim, f16: self.kv_f16 },
            &[self.o.buf(), self.qo.buf(), self.kc, self.vc, self.gate, self.rows, self.pages, &tiles],
            &self.params()[..4],
            (n_tiles, self.heads as u32),
        );
    }
}

/// The split of a pass's `keys` (its longest row's) for the split attention: `(splits, keys
/// per split)`. Passes of decode rows (up to `TILE_MIN_ROWS`) give 0 keys per split: each row
/// takes its own span in the kernel (`row_span`), the one it has alone, so that its splits and
/// its rounding do not depend on the other rows (HISTORY 8.54); `splits` is then the longest
/// row's. Longer passes take fewer splits as they have more rows.
fn split_keys(keys: usize, nkv: usize, t: usize, target_wgs: usize, min_span: usize) -> (usize, usize) {
    let nsplit = target_wgs.div_ceil(nkv * if t <= TILE_MIN_ROWS { 1 } else { t }).min(keys.div_ceil(min_span)).max(1);
    let span = keys.div_ceil(nsplit).next_multiple_of(32);
    let nsplit = keys.div_ceil(span);
    if t <= TILE_MIN_ROWS { (nsplit, 0) } else { (nsplit, span) }
}

/// A pass's keys split over workgroups ([`split_keys`]), and the partial results the splits write:
/// the outputs, and each head's (max, sum).
pub(super) struct KeySplit {
    pub splits: usize,
    pub span: usize,
    pub po: Tensor,
    pub pml: Tensor,
}

impl KeySplit {
    /// Of `keys` for `rows` rows of `heads` heads of `hd` (`kv_heads` of K and V), over about
    /// `target_wgs` workgroups in all.
    pub(super) fn new(
        g: &mut Gpu,
        keys: usize,
        rows: usize,
        (heads, kv_heads, hd): (usize, usize, usize),
        target_wgs: usize,
    ) -> Self {
        let (splits, span) = split_keys(keys, kv_heads, rows, target_wgs, g.tuning.attn_min_span);
        // (unsplit, the kernels write their output itself)
        let (n, po_cols, pml_cols) = if splits > 1 { (rows * heads * splits, hd, 2) } else { (1, 1, 1) };
        KeySplit { splits, span, po: g.tensor(n, po_cols), pml: g.tensor(n, pml_cols) }
    }

    /// Whether the partial results are to be merged.
    pub(super) fn is_split(&self) -> bool {
        self.splits > 1
    }
}
