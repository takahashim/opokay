//! [`QwenGpu`]: Qwen4's operations (`opokay_model::Qwen4Ops`): the hyper-connections, the PLE
//! layer and the indexed attention, with the kernels of `shaders_q4`.

use anyhow::Result;
use opokay_core::{PAGE, TensorRef};
use opokay_model::{Config, HcWeights, IndexerWeights, PleWeights, Qwen4, Qwen4Ops, QwenOps};

use super::gpu::{PassState, QwenGpu, Run, qk_prep, vector};
use super::store::{QwenStore, SlotScratch};
use crate::commands::grid;
use crate::dev::Dev;
use crate::plan::TILE_MIN_ROWS;
use crate::qwen::kernels::ModelKernel;
use crate::{Buf, Gpu, MetaBuf, Tensor, Weight};

/// Qwen4's sequence state beyond the DeltaNet's and the KV's.
pub(super) struct Q4Store {
    /// Per attention layer: the raw keys of the indexer by arena slot, `[slot][idx_dim]`, and
    /// the keys pooled from each group of `ratio` positions, `[slot / ratio][idx_dim]` (at the
    /// group's first position's slot).
    ik: Vec<Buf>,
    pk: Vec<Buf>,
    /// Bytes of a KV page's keys in a buffer of `ik` and of `pk`.
    ik_page: u64,
    pk_page: u64,
    ple: Option<PleState>,
}

/// The PLE layer's state.
struct PleState {
    /// The convolution's, `[slot][(kernel - 1) * ngram][hc * hidden]`, `bytes` a slot.
    conv: Buf,
    bytes: u64,
    /// The last `ngram - 1` token ids of each slot's sequence, kept on the host (the layer hashes
    /// them into table rows there), and those of an empty one (the segment end's id).
    ids: Vec<Vec<u32>>,
    no_ids: Vec<u32>,
    /// The convolution state (`[run * MAX_CHECKPOINTS + row]`, as a slot's) and the ids after the
    /// first rows of the runs of the last pass with checkpoints.
    ck: Buf,
    ids_ck: Vec<Vec<u32>>,
}

impl Q4Store {
    /// For an arena of `max_pos` positions, `slots` sequences and `checkpoints` rows kept.
    pub(super) fn new(
        dev: &mut Dev,
        cfg: &Config,
        q: &Qwen4,
        max_pos: usize,
        slots: usize,
        checkpoints: usize,
    ) -> Self {
        let (key, layers) = ((q.idx_dim * 4) as u64, cfg.kv_arenas());
        let ik = (0..layers).map(|_| dev.storage("indexer-keys", max_pos as u64 * key)).collect();
        let pk = (0..layers).map(|_| dev.storage("indexer-pooled", (max_pos / q.ratio + 1) as u64 * key)).collect();
        let ple = q.ple.as_ref().map(|p| {
            let bytes = ((p.conv_kernel - 1) * p.ngram * q.hc * cfg.hidden_size * 4) as u64;
            let no_ids = vec![p.eos; p.ngram - 1];
            PleState {
                conv: dev.storage("ple-conv-state", slots as u64 * bytes),
                bytes,
                ids: vec![no_ids.clone(); slots],
                no_ids,
                ck: dev.storage("ple-checkpoints", checkpoints as u64 * bytes),
                ids_ck: vec![Vec::new(); checkpoints],
            }
        });
        Q4Store { ik, pk, ik_page: PAGE as u64 * key, pk_page: (PAGE / q.ratio) as u64 * key, ple }
    }

    /// The largest piece `copy_slot` and `copy_page` move through the scratch.
    pub(super) fn copied_bytes(&self) -> u64 {
        self.ik_page.max(self.pk_page).max(self.ple.as_ref().map_or(0, |p| p.bytes))
    }

    pub(super) fn clear_slot(&mut self, dev: &mut Dev, slot: u32) {
        if let Some(p) = &mut self.ple {
            dev.write(&p.conv, slot as u64 * p.bytes, &vec![0u8; p.bytes as usize]);
            p.ids[slot as usize] = p.no_ids.clone();
        }
    }

    pub(super) fn copy_slot(&mut self, dev: &mut Dev, scratch: &SlotScratch, src: u32, dst: u32) {
        if let Some(p) = &mut self.ple {
            scratch.copy_within(dev, &p.conv, src, dst, p.bytes);
            p.ids[dst as usize] = p.ids[src as usize].clone();
        }
    }

    /// Slot `slot` as it was after row `row` (of all the runs') of the last pass with checkpoints.
    pub(super) fn restore_checkpoint(&mut self, dev: &mut Dev, slot: u32, row: usize) {
        if let Some(p) = &mut self.ple {
            dev.copy(&p.ck, row as u64 * p.bytes, &p.conv, slot as u64 * p.bytes, p.bytes);
            p.ids[slot as usize] = p.ids_ck[row].clone();
        }
    }

    /// The indexer's keys of a KV page, and the pooled keys of its groups.
    pub(super) fn copy_page(&self, dev: &mut Dev, scratch: &SlotScratch, src: u32, dst: u32) {
        for (bufs, n) in [(&self.ik, self.ik_page), (&self.pk, self.pk_page)] {
            for b in bufs {
                scratch.copy_within(dev, b, src, dst, n);
            }
        }
    }
}

/// Workgroups the keys of a (KV head, row) go to in short passes.
const IDX_SPLITS: usize = 8;

/// The kernels Qwen4's layers take besides those of `QwenGpu::layer_kernels` (none for another model).
pub(super) fn layer_kernels(cfg: &Config, f16: bool) -> Vec<ModelKernel> {
    use ModelKernel::*;
    let Some(q) = cfg.qwen4() else { return vec![] };
    let (hd, g) = (cfg.head_dim, cfg.num_heads / cfg.num_kv_heads);
    let mut out = vec![Q4RepeatCols, Q4GroupNorm, Q4HcAct, Q4HcMix, Q4HcCombine];
    if q.ple.is_some() {
        out.extend([Q4PleGate, Q4PleConv, Q4PleState, Q4PleCkpt]);
    }
    out.extend([Q4IdxPrep, Q4IdxPool, Q4IdxScore { ih: q.idx_heads }, Q4IdxSelect, Q4IdxMerge { g }]);
    out.extend([false, true].map(|split| Q4IdxAttn { hd, g, f16, split }));
    out
}

impl QwenGpu {
    /// `x = act(x)` in place (`Q4HcAct`: 0 `silu(v / hc)`, 1 `sigmoid(v)`, 2 `2 * sigmoid(v / hc)`).
    fn hc_act(&mut self, x: &Tensor, mode: u32, hc: usize) {
        let total = x.rows * x.cols;
        let mut g = self.gpu.g();
        let xb = x.buf().clone();
        g.dispatch(
            ModelKernel::Q4HcAct,
            &[&xb],
            &[total as u32, mode, (hc as f32).to_bits()],
            grid(total.div_ceil(256) as u32),
        );
    }
}

impl Qwen4Ops for QwenGpu {
    fn qwen4(&self) -> bool {
        true
    }

    /// The PLE table stays in the file (160 million rows; the pass's are read on the host).
    fn load_table(&mut self, t: &TensorRef) -> Result<Weight> {
        self.gpu.load_lookup(t)
    }

    fn repeat_cols(&mut self, x: &Tensor, n: usize) -> Tensor {
        let total = x.rows * n * x.cols;
        let mut g = self.gpu.g();
        let y = g.tensor(x.rows, n * x.cols);
        g.dispatch(
            ModelKernel::Q4RepeatCols,
            &[y.buf(), x.buf()],
            &[x.cols as u32, n as u32, total as u32],
            grid(total.div_ceil(256) as u32),
        );
        y
    }

    fn hc_mix(&mut self, x: &Tensor, w: &HcWeights<Weight>, eps: f32) -> (Tensor, Option<Tensor>) {
        let (hc, rows, wide) = (w.hc, x.rows, x.cols);
        let h = wide / hc;
        let normed = {
            let mut g = self.gpu.g();
            let y = g.tensor(rows, wide);
            g.dispatch(
                ModelKernel::Q4GroupNorm,
                &[y.buf(), x.buf(), vector(&w.norm)],
                &[h as u32, eps.to_bits(), wide as u32],
                (hc as u32, rows as u32),
            );
            y
        };
        // silu(down . normed / hc), then the gate sigmoid(up . that)
        // (`down` and `inject` read the same rows: rounded once)
        let (low, inject) = match &w.inject {
            Some(iw) => {
                let mut both = self.gpu.matmul_many(&normed, &[&w.down, iw]);
                let inject = both.pop();
                (both.pop().expect("down"), inject)
            }
            None => (self.matmul(&normed, &w.down), None),
        };
        self.hc_act(&low, 0, hc);
        let gate = self.matmul(&low, &w.up);
        self.hc_act(&gate, 1, hc);
        let mixed = {
            let total = rows * h;
            let mut g = self.gpu.g();
            let y = g.tensor(rows, h);
            g.dispatch(
                ModelKernel::Q4HcMix,
                &[y.buf(), gate.buf(), normed.buf()],
                &[h as u32, hc as u32, total as u32],
                grid(total.div_ceil(256) as u32),
            );
            y
        };
        if let Some(t) = &inject {
            self.hc_act(t, 2, hc);
        }
        (mixed, inject)
    }

    fn hc_combine(&mut self, res: &Tensor, y: &Tensor, inject: &Tensor) -> Tensor {
        let hc = inject.cols;
        let total = res.rows * res.cols;
        let mut g = self.gpu.g();
        let out = g.tensor(res.rows, res.cols);
        g.dispatch(
            ModelKernel::Q4HcCombine,
            &[out.buf(), res.buf(), y.buf(), inject.buf()],
            &[y.cols as u32, hc as u32, total as u32],
            grid(total.div_ceil(256) as u32),
        );
        out
    }

    fn ple(&mut self, store: &mut QwenStore, w: &PleWeights<Weight>, res: &Tensor, eps: f32) -> Tensor {
        let q = store.cfg.qwen4().expect("a Qwen4 model");
        let p = q.ple.clone().expect("a PLE layer");
        let (hc, h) = (q.hc, store.cfg.hidden_size);
        let (wide, row_dim, ctx) = (hc * h, p.row_dim(), p.ngram - 1);
        let rows = res.rows;
        let Weight::Lookup { t } = &w.table else { panic!("the PLE table is read from the file") };
        let st = store.q4.as_mut().and_then(|s| s.ple.as_mut()).expect("the PLE layer's state");
        // the table rows each token takes (hashed from it and the tokens before it), on the host
        let mut emb = vec![0f32; rows * p.embed_dim];
        for (ri, &Run { first: r0, rows: n, slot }) in self.pass.runs.iter().enumerate() {
            let ids = &mut st.ids[slot as usize];
            let mut hist = ids.clone();
            hist.extend_from_slice(&self.pass.ids[r0..r0 + n]);
            if self.pass.ckrows > 0 {
                // (the ids after each of the first rows, for a rollback to it)
                for j in 0..n.min(opokay_model::MAX_CHECKPOINTS) {
                    st.ids_ck[ri * opokay_model::MAX_CHECKPOINTS + j] = hist[j + 1..j + 1 + ctx].to_vec();
                }
            }
            for tt in 0..n {
                for (head, &row) in p.rows_of(&hist, ctx + tt).iter().enumerate() {
                    let at = (r0 + tt) * p.embed_dim + head * row_dim;
                    emb[at..at + row_dim].copy_from_slice(&t.row_f32(row)[..row_dim]);
                }
            }
            *ids = hist[n..].to_vec();
        }
        let emb = self.gpu.g().host_tensor(rows, p.embed_dim, &emb);
        let key = self.matmul(&emb, &w.key);
        let value = self.matmul(&emb, &w.value);
        let conv = &st.conv;
        let mut g = self.gpu.g();
        let (gated, normed) = (g.tensor(rows, wide), g.tensor(rows, wide));
        g.dispatch(
            ModelKernel::Q4PleGate,
            &[
                gated.buf(),
                normed.buf(),
                key.buf(),
                value.buf(),
                res.buf(),
                vector(&w.norm_key),
                vector(&w.norm_query),
                vector(&w.norm_conv),
            ],
            &[h as u32, eps.to_bits(), wide as u32],
            (hc as u32, rows as u32),
        );
        let out = g.tensor(rows, wide);
        let (qrows, runs) = (g.meta_buf(MetaBuf::QwRows), g.meta_buf(MetaBuf::QwRuns));
        let total = rows * wide;
        g.dispatch(
            ModelKernel::Q4PleConv,
            &[out.buf(), res.buf(), gated.buf(), normed.buf(), conv, vector(&w.conv), &qrows],
            &[wide as u32, p.conv_kernel as u32, p.ngram as u32, total as u32],
            grid(total.div_ceil(256) as u32),
        );
        if self.pass.ckrows > 0 {
            g.dispatch(
                ModelKernel::Q4PleCkpt,
                &[&st.ck, conv, normed.buf(), &runs],
                &[wide as u32, ((p.conv_kernel - 1) * p.ngram) as u32, opokay_model::MAX_CHECKPOINTS as u32],
                (wide.div_ceil(256) as u32, (self.pass.runs.len() * opokay_model::MAX_CHECKPOINTS) as u32),
            );
        }
        g.dispatch(
            ModelKernel::Q4PleState,
            &[conv, normed.buf(), &runs],
            &[wide as u32, ((p.conv_kernel - 1) * p.ngram) as u32],
            (wide.div_ceil(256) as u32, self.pass.runs.len() as u32),
        );
        out
    }

    fn indexed_attention(
        &mut self,
        store: &mut QwenStore,
        full: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_norm: &Weight,
        k_norm: &Weight,
        idx: &IndexerWeights<Weight>,
        iqk: &Tensor,
    ) -> Tensor {
        let q4 = store.cfg.qwen4().expect("a Qwen4 model");
        let max_len = self.pass.pos.iter().max().map_or(0, |&p| p as usize + 1);
        let mut g = self.gpu.g();
        let iq = index_keys(&mut g, store, &self.pass, full, idx, iqk);
        if max_len < q4.budget + q4.ratio {
            // (no row has more than the budget's complete groups to choose from: it attends to all its keys)
            drop(g);
            return self.gated_attention(store, full, 0, q, k, v, Some(q_norm), Some(k_norm));
        }
        let qo = qk_prep(&mut g, store, full, q, k, v, Some(q_norm), Some(k_norm));
        let sel = select_groups(&mut g, store, full, &iq, max_len);
        attend_selected(&mut g, store, full, q, &qo, &sel)
    }
}

/// The indexer's part of attention layer `full` that every pass has: its queries (normed,
/// rotated), which it returns, its raw keys, and the keys pooled from the groups the pass
/// completes.
fn index_keys(
    g: &mut Gpu,
    store: &QwenStore,
    pass: &PassState,
    full: usize,
    idx: &IndexerWeights<Weight>,
    iqk: &Tensor,
) -> Tensor {
    let q4 = store.cfg.qwen4().expect("a Qwen4 model");
    let st = store.q4.as_ref().expect("Qwen4's state");
    let (ih, id, ratio, eps) = (q4.idx_heads, q4.idx_dim, q4.ratio, store.cfg.rms_norm_eps);
    let (t, rope) = (iqk.rows, store.rope_for(full, false));
    let iq = g.tensor(t, ih * id);
    let (rows, pages, runs) = (g.meta_buf(MetaBuf::Rows), g.meta_buf(MetaBuf::Pages), g.meta_buf(MetaBuf::QwRuns));
    g.dispatch(
        ModelKernel::Q4IdxPrep,
        &[iq.buf(), &st.ik[full], iqk.buf(), vector(&idx.q_norm), &rope.buf, &rows],
        &[ih as u32, id as u32, eps.to_bits(), rope.half as u32, store.max_pos as u32],
        ((ih + 1) as u32, t as u32),
    );
    let completed =
        |r: &Run| (pass.pos[r.first + r.rows - 1] as usize + 1) / ratio - pass.pos[r.first] as usize / ratio;
    let groups = pass.runs.iter().map(completed).max().unwrap_or(0);
    if groups > 0 {
        g.dispatch(
            ModelKernel::Q4IdxPool,
            &[&st.pk[full], &st.ik[full], vector(&idx.k_norm), &rope.buf, &rows, &pages, &runs],
            &[id as u32, ratio as u32, eps.to_bits(), rope.half as u32, store.max_pos as u32, PAGE as u32],
            (groups as u32, pass.runs.len() as u32),
        );
    }
    iq
}

/// The groups of positions each row attends to, `[rows, budget / ratio]`: the best by the
/// indexer's queries `iq` against the pooled keys. (`max_len`: the keys of the longest row.)
fn select_groups(g: &mut Gpu, store: &QwenStore, full: usize, iq: &Tensor, max_len: usize) -> Tensor {
    let q4 = store.cfg.qwen4().expect("a Qwen4 model");
    let st = store.q4.as_ref().expect("Qwen4's state");
    let (ih, id, ratio, nb) = (q4.idx_heads, q4.idx_dim, q4.ratio, q4.budget / q4.ratio);
    let (t, stride) = (iq.rows, max_len / ratio + 1);
    let (rows, pages) = (g.meta_buf(MetaBuf::Rows), g.meta_buf(MetaBuf::Pages));
    let (sc, sel) = (g.tensor(t, stride), g.tensor(t, nb));
    g.dispatch(
        ModelKernel::Q4IdxScore { ih },
        &[sc.buf(), iq.buf(), &st.pk[full], &rows, &pages],
        &[ih as u32, id as u32, ratio as u32, nb as u32, stride as u32, PAGE as u32],
        (stride.div_ceil(128) as u32, t as u32),
    );
    g.dispatch(
        ModelKernel::Q4IdxSelect,
        &[sel.buf(), sc.buf(), &rows],
        &[nb as u32, ratio as u32, stride as u32],
        (1, t as u32),
    );
    sel
}

/// The attention of the prepared queries `qo` (`q`: the projection, for the gate) to the groups
/// `sel`.
fn attend_selected(g: &mut Gpu, store: &QwenStore, full: usize, q: &Tensor, qo: &Tensor, sel: &Tensor) -> Tensor {
    let c = &store.cfg;
    let (t, nh, nkv, hd, f16) = (q.rows, c.num_heads, c.num_kv_heads, c.head_dim, store.kv.f16);
    let (ratio, nb, gq) = (c.qwen4().expect("a Qwen4 model").ratio, sel.cols, nh / nkv);
    let scale: f32 = 1.0 / (hd as f32).sqrt();
    let (kc, vc) = (store.kv.k[full].clone(), store.kv.v[full].clone());
    let (rows, pages) = (g.meta_buf(MetaBuf::Rows), g.meta_buf(MetaBuf::Pages));
    let o = g.tensor(t, nh * hd);
    // (a few rows fill few workgroups, a (KV head, row) each: the keys go in ranges, one
    // workgroup each, and are merged)
    let splits = if t <= TILE_MIN_ROWS { IDX_SPLITS } else { 1 };
    let split = splits > 1;
    let part = split.then(|| g.tensor(t, nkv * splits * gq * (hd + 2)));
    g.dispatch(
        ModelKernel::Q4IdxAttn { hd, g: gq, f16, split },
        &[part.as_ref().unwrap_or(&o).buf(), qo.buf(), &kc, &vc, q.buf(), sel.buf(), &rows, &pages],
        &[nh as u32, nkv as u32, ratio as u32, nb as u32, scale.to_bits(), PAGE as u32, splits as u32],
        ((nkv * splits) as u32, t as u32),
    );
    if let Some(part) = part {
        g.dispatch(
            ModelKernel::Q4IdxMerge { g: gq },
            &[o.buf(), part.buf(), q.buf()],
            &[nh as u32, nkv as u32, splits as u32, hd as u32],
            (nkv as u32, t as u32),
        );
    }
    o
}
