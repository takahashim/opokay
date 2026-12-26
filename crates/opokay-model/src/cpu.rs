//! The f32 CPU reference: [`QwenOps`] in plain loops (the building blocks of `ops`). It
//! matches HF transformers (`tests/golden.rs`) and is what the GPU is checked against.

use anyhow::{Result, ensure};
use opokay_core::{PAGE, TensorRef, page};
use rayon::prelude::*;

use crate::backend::{Act, AttnSpec, DeltaNetWeights, DraftRope, GemmaOps, MoeWeights, Pass, Qkv, QwenOps, StoreSpec};
use crate::config::{Config, DeltaNet};
use crate::ops::{Mat, dot, gelu, l2norm, matmul, rmsnorm_row, route, sigmoid, silu, softplus};

/// A `[rows, cols]` activation.
#[derive(Clone)]
pub struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

pub enum Weight {
    Matrix(Mat),
    Vector(Vec<f32>),
}

impl Weight {
    pub(crate) fn mat(&self) -> &Mat {
        match self {
            Weight::Matrix(m) => m,
            Weight::Vector(_) => panic!("expected a matrix"),
        }
    }
    pub(crate) fn vec(&self) -> &[f32] {
        match self {
            Weight::Vector(v) => v,
            Weight::Matrix(_) => panic!("expected a vector"),
        }
    }
}

/// One Gated DeltaNet layer's state for one sequence.
#[derive(Clone)]
struct LinState {
    /// The last `kernel - 1` inputs of each channel, oldest first: `[conv_dim, kernel - 1]`.
    conv: Vec<f32>,
    /// `[v_heads, k_dim, v_dim]`
    rec: Vec<f32>,
}

/// Qwen4's PLE layer's state for one sequence.
#[derive(Clone, Default)]
pub(crate) struct PleState {
    /// The last `(kernel - 1) * ngram` rows of the convolution's input, oldest first: `[rows, hc * hidden]`.
    pub conv: Vec<f32>,
    /// The last `ngram - 1` tokens (the segment end's id before the first).
    pub ids: Vec<u32>,
}

impl PleState {
    pub(crate) fn new(cfg: &Config) -> Self {
        match cfg.qwen4().and_then(|q| q.ple.as_ref().map(|p| (q, p))) {
            Some((q, p)) => PleState {
                conv: vec![0.0; (p.conv_kernel - 1) * p.ngram * q.hc * cfg.hidden_size],
                ids: vec![p.eos; p.ngram - 1],
            },
            None => PleState::default(),
        }
    }
}

pub struct Store {
    pub(crate) cfg: Config,
    /// `1 / theta^(2i / rotary_dim)`, as torch computes it in f32.
    pub(crate) inv_freq: Vec<f32>,
    /// Gemma 4's global layers': `1 / (theta^(2i / head_dim) * factor_i)`.
    inv_freq_global: Vec<f32>,
    /// An EAGLE-3 draft head's.
    draft_rope: Option<DraftRope>,
    /// Per full-attention layer: K and V by arena slot (`kv_dim` floats each), grown as
    /// slots are written.
    pub(crate) k: Vec<Vec<f32>>,
    pub(crate) v: Vec<Vec<f32>>,
    /// Qwen4: per attention layer, the raw keys of its indexer by arena slot (`idx_dim` floats each).
    pub(crate) ik: Vec<Vec<f32>>,
    pub(crate) kv_pages: usize,
    /// `[slot][DeltaNet layer]`
    slots: Vec<Vec<LinState>>,
    /// Qwen4: `[slot]`
    pub(crate) ple: Vec<PleState>,
    /// Qwen4: `[row]` (as `ckpt`) the PLE states after the rows of the last pass with `Pass::ckpt`.
    pub(crate) ple_ck: Vec<PleState>,
    /// `[row][DeltaNet layer]`: the states after the rows of the last pass with `Pass::ckpt`.
    ckpt: Vec<Vec<LinState>>,
}

impl Store {
    fn kv_dim(&self) -> usize {
        self.cfg.kv_dim()
    }
}

#[derive(Default)]
pub struct Cpu {
    pub(crate) pass: Pass,
    /// How the rows of the embedding table are read.
    embedding: EmbeddingRows,
    /// The loaded table's rows are rounded to bf16 (by `embedding` and the table's format).
    round_embedding: bool,
    /// With [`Cpu::collecting_imatrix`]: what each named matrix has been multiplied with, by [`Mat::id`].
    imatrix: Option<std::collections::HashMap<usize, Collected>>,
}

/// The sum of the squares of the values each column of a matrix's input has had, over the rows run so far.
struct Collected {
    names: Vec<String>,
    sum2: Vec<f64>,
    rows: usize,
}

/// How [`Cpu`] reads the rows of the embedding table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EmbeddingRows {
    /// As the file has them.
    #[default]
    Exact,
    /// Rounded to bf16 where the GPU backend rounds them (it keeps a table that is not Q4_K as
    /// bf16: `TensorRef::embedding_kept_as_q4k`), for a comparison with it. Gemma 4 amplifies a
    /// difference in its input layer by layer: without this the CPU and the GPU differ by
    /// 1.6e-3 in the embeddings, and by 5.6e-2 in the logits after a few tokens of E4B against
    /// 1.6e-2 with it (HISTORY 8.108).
    LikeGpu,
}

impl Cpu {
    pub fn new() -> Self {
        Self::default()
    }

    /// A backend that, as the model runs, adds up the squares of what every matrix (one that was
    /// loaded with a name) is multiplied with, for an importance matrix ([`Cpu::take_imatrix`]).
    pub fn collecting_imatrix() -> Self {
        Cpu { imatrix: Some(Default::default()), ..Self::default() }
    }

    /// What was collected, under each name of the checkpoint's tensors; the collection starts over.
    pub fn take_imatrix(&mut self) -> Vec<(String, opokay_core::imatrix::Sums)> {
        let mut out = Vec::new();
        for c in self.imatrix.iter_mut().flat_map(|m| m.values_mut()) {
            for name in &c.names {
                out.push((name.clone(), opokay_core::imatrix::Sums { sum2: c.sum2.clone(), rows: c.rows }));
            }
            c.sum2.iter_mut().for_each(|v| *v = 0.0);
            c.rows = 0;
        }
        out
    }

    /// A CPU backend that reads the embedding's rows as `embedding` says.
    pub fn with_embedding(embedding: EmbeddingRows) -> Self {
        Cpu { embedding, ..Self::default() }
    }
}

pub(crate) fn tensor(rows: usize, cols: usize, data: Vec<f32>) -> Tensor {
    debug_assert_eq!(data.len(), rows * cols);
    Tensor { rows, cols, data }
}

impl QwenOps for Cpu {
    type Tensor = Tensor;
    type Weight = Weight;
    type Store = Store;

    fn name(&self) -> String {
        "CPU (f32)".into()
    }

    fn load_matrix(&mut self, t: &TensorRef) -> Result<Weight> {
        Ok(Weight::Matrix(Mat::from_tensor(t)?))
    }

    fn load_stacked(&mut self, parts: &[&TensorRef]) -> Result<Weight> {
        let mats = parts.iter().map(|t| Mat::from_tensor(t)).collect::<Result<Vec<_>>>()?;
        Ok(Weight::Matrix(Mat::stack(&mats)?))
    }

    fn load_embedding(&mut self, t: &TensorRef) -> Result<Weight> {
        self.round_embedding = self.embedding == EmbeddingRows::LikeGpu && !t.embedding_kept_as_q4k();
        self.load_matrix(t)
    }

    fn stored_bytes(&self, w: &Weight) -> usize {
        match w {
            Weight::Matrix(m) => m.bytes(),
            Weight::Vector(v) => v.len() * 4,
        }
    }

    fn load_vector(&mut self, v: &[f32]) -> Result<Weight> {
        Ok(Weight::Vector(v.to_vec()))
    }

    fn new_store(&mut self, spec: &StoreSpec) -> Result<Store> {
        let &StoreSpec { ref cfg, kv_pages, slots, ck_runs, .. } = spec;
        ensure!(slots > 0, "at least one state slot");
        let inv_freq = cfg.inv_freq();
        let full = cfg.layers.iter().filter(|k| **k == crate::LayerKind::Full).count();
        let lin = cfg.num_layers() - full;
        let full = cfg.kv_arenas();
        let (conv, rec) = cfg.state_sizes();
        let slot = || (0..lin).map(|_| LinState { conv: vec![0.0; conv], rec: vec![0.0; rec] }).collect();
        Ok(Store {
            cfg: cfg.clone(),
            inv_freq,
            draft_rope: spec.draft_rope.clone(),
            inv_freq_global: cfg.gemma().map_or(Vec::new(), |g| {
                let d = g.global_head_dim as f32;
                (0..g.global_head_dim / 2)
                    .map(|i| 1.0 / ((g.global_rope_theta as f32).powf(2.0 * i as f32 / d) * g.rope_factors[i]))
                    .collect()
            }),
            k: vec![Vec::new(); full],
            v: vec![Vec::new(); full],
            ik: vec![Vec::new(); if cfg.qwen4().is_some() { full } else { 0 }],
            kv_pages,
            slots: (0..slots).map(|_| slot()).collect(),
            ple: (0..slots).map(|_| PleState::new(cfg)).collect(),
            ple_ck: vec![
                PleState::default();
                if cfg.qwen4().is_some() { crate::backend::MAX_CHECKPOINTS * ck_runs.max(1) } else { 0 }
            ],
            ckpt: (0..crate::backend::MAX_CHECKPOINTS * ck_runs.max(1)).map(|_| slot()).collect(),
        })
    }

    fn clear_slot(&mut self, store: &mut Store, slot: u32) {
        for l in &mut store.slots[slot as usize] {
            l.conv.fill(0.0);
            l.rec.fill(0.0);
        }
        store.ple[slot as usize] = PleState::new(&store.cfg);
    }

    fn copy_slot(&mut self, store: &mut Store, src: u32, dst: u32) {
        let from = store.slots[src as usize].clone();
        store.slots[dst as usize].clone_from_slice(&from);
        store.ple[dst as usize] = store.ple[src as usize].clone();
    }

    fn restore_checkpoint(&mut self, store: &mut Store, slot: u32, run: usize, row: usize) {
        let i = run * crate::backend::MAX_CHECKPOINTS + row;
        store.slots[slot as usize].clone_from_slice(&store.ckpt[i]);
        if !store.ple_ck.is_empty() {
            store.ple[slot as usize] = store.ple_ck[i].clone();
        }
    }

    fn copy_kv_page(&mut self, store: &mut Store, src: u32, dst: u32, window: bool) {
        assert!(!window, "the CPU keeps every layer in one arena");
        let n = PAGE * store.kv_dim();
        let (s, d) = (src as usize * n, dst as usize * n);
        for buf in store.k.iter_mut().chain(store.v.iter_mut()) {
            if buf.len() < d + n {
                buf.resize(d + n, 0.0);
            }
            if buf.len() >= s + n {
                buf.copy_within(s..s + n, d);
            }
        }
        if let Some(q) = store.cfg.qwen4() {
            let n = PAGE * q.idx_dim;
            let (s, d) = (src as usize * n, dst as usize * n);
            for buf in store.ik.iter_mut() {
                if buf.len() < d + n {
                    buf.resize(d + n, 0.0);
                }
                if buf.len() >= s + n {
                    buf.copy_within(s..s + n, d);
                }
            }
        }
    }

    fn begin_pass(&mut self, pass: &Pass) {
        self.pass = pass.clone();
    }

    fn embed(&mut self, table: &Weight) -> Tensor {
        let m = table.mat();
        let mut x = vec![0f32; self.pass.rows() * m.k];
        for (row, &id) in x.chunks_mut(m.k).zip(&self.pass.meta.ids) {
            m.row_into(id as usize, row);
        }
        if self.round_embedding {
            for v in &mut x {
                *v = opokay_core::bf16_to_f32(opokay_core::bf16::f32_to_bf16(*v));
            }
        }
        tensor(self.pass.rows(), m.k, x)
    }

    fn rmsnorm(&mut self, x: &Tensor, w: &Weight, eps: f32) -> Tensor {
        let mut y = vec![0f32; x.data.len()];
        for (xr, yr) in x.data.chunks(x.cols).zip(y.chunks_mut(x.cols)) {
            rmsnorm_row(xr, w.vec(), 1.0, eps, yr);
        }
        tensor(x.rows, x.cols, y)
    }

    fn add_rmsnorm(&mut self, x: &mut Tensor, d: &Tensor, w: &Weight, eps: f32) -> Tensor {
        self.add_assign(x, d);
        self.rmsnorm(x, w, eps)
    }

    fn reshape(&mut self, x: Tensor, cols: usize) -> Tensor {
        assert!(x.data.len().is_multiple_of(cols), "{} values as rows of {cols}", x.data.len());
        tensor(x.data.len() / cols, cols, x.data)
    }

    fn add_assign(&mut self, x: &mut Tensor, d: &Tensor) {
        assert_eq!((x.rows, x.cols), (d.rows, d.cols));
        x.data.iter_mut().zip(&d.data).for_each(|(a, &b)| *a += b);
    }

    fn collects_imatrix(&self) -> bool {
        self.imatrix.is_some()
    }

    fn name_weight(&mut self, w: &Weight, names: Vec<String>) {
        if let (Some(map), Weight::Matrix(m)) = (&mut self.imatrix, w) {
            map.insert(m.id, Collected { names, sum2: vec![0.0; m.k], rows: 0 });
        }
    }

    fn matmul(&mut self, x: &Tensor, w: &Weight) -> Tensor {
        let m = w.mat();
        if let Some(c) = self.imatrix.as_mut().and_then(|map| map.get_mut(&m.id)) {
            for row in x.data.chunks(x.cols) {
                for (s, &v) in c.sum2.iter_mut().zip(row) {
                    *s += (v as f64) * (v as f64);
                }
            }
            c.rows += x.rows;
        }
        tensor(x.rows, m.n, matmul(&x.data, x.rows, m))
    }

    fn matmul_glu(&mut self, x: &Tensor, w: &Weight) -> Tensor {
        self.matmul_glu_act(x, w, Act::Silu)
    }

    fn matmul_glu_act(&mut self, x: &Tensor, w: &Weight, act: Act) -> Tensor {
        let gu = self.matmul(x, w);
        let inter = gu.cols / 2;
        let f = activation(act);
        let mut y = Vec::with_capacity(x.rows * inter);
        for row in gu.data.chunks(gu.cols) {
            let (g, u) = row.split_at(inter);
            y.extend(g.iter().zip(u).map(|(&g, &u)| f(g) * u));
        }
        tensor(x.rows, inter, y)
    }

    fn add_bias(&mut self, x: &mut Tensor, b: &Weight) {
        let b = b.vec();
        assert_eq!(x.cols, b.len());
        x.data.chunks_mut(x.cols).for_each(|row| row.iter_mut().zip(b).for_each(|(a, &b)| *a += b));
    }

    fn scale(&mut self, x: &mut Tensor, s: f32) {
        x.data.iter_mut().for_each(|v| *v *= s);
    }

    fn moe(&mut self, x: &Tensor, router_x: &Tensor, w: &MoeWeights<Weight>, shared: Option<&Tensor>) -> Tensor {
        let logits = self.matmul(router_x, &w.router);
        let (gu, down) = (w.gate_up.mat(), w.down.mat());
        let (h, ff) = (x.cols, down.k);
        let f = activation(w.act);
        let mut out = shared.map_or_else(|| vec![0f32; x.rows * h], |s| s.data.clone());
        for r in 0..x.rows {
            let l = &logits.data[r * logits.cols..(r + 1) * logits.cols];
            let xr = &x.data[r * h..(r + 1) * h];
            let o = &mut out[r * h..(r + 1) * h];
            if w.shared_gate {
                let gate = sigmoid(l[w.experts]);
                o.iter_mut().for_each(|v| *v *= gate);
            }
            for (e, p) in route(&l[..w.experts], w.used) {
                let p = p * w.expert_scale.as_ref().map_or(1.0, |s| s.vec()[e]);
                // (the rows of an expert's matrices are independent: spread over the threads, each
                // element summed in the same order as in one thread)
                let act: Vec<f32> = (0..ff)
                    .into_par_iter()
                    .map_init(
                        || vec![0f32; h],
                        |row, i| {
                            gu.row_into(e * 2 * ff + i, row);
                            let g = dot(xr, row);
                            gu.row_into(e * 2 * ff + ff + i, row);
                            f(g) * dot(xr, row)
                        },
                    )
                    .collect();
                o.par_iter_mut().enumerate().for_each_init(
                    || vec![0f32; ff],
                    |row, (c, v)| {
                        down.row_into(e * h + c, row);
                        *v += p * dot(&act, row);
                    },
                );
            }
        }
        tensor(x.rows, h, out)
    }

    fn select_rows(&mut self, x: &Tensor, rows: &[usize]) -> Tensor {
        let data = rows.iter().flat_map(|&r| x.data[r * x.cols..(r + 1) * x.cols].iter().copied()).collect();
        tensor(rows.len(), x.cols, data)
    }

    fn concat_rows(&mut self, xs: &[&Tensor]) -> Tensor {
        let cols = xs.first().map_or(0, |x| x.cols);
        assert!(xs.iter().all(|x| x.cols == cols), "rows of one width");
        tensor(xs.iter().map(|x| x.rows).sum(), cols, xs.iter().flat_map(|x| x.data.iter().copied()).collect())
    }

    fn deltanet(
        &mut self,
        store: &mut Store,
        lin: usize,
        qkv: &Tensor,
        z: &Tensor,
        ba: &Tensor,
        w: &DeltaNetWeights<Weight>,
    ) -> Tensor {
        let (c, eps) = (store.cfg.deltanet().expect("a model with DeltaNet layers"), store.cfg.rms_norm_eps);
        let (nv, dv) = (c.v_heads, c.v_dim);
        let mut core = vec![0f32; qkv.rows * nv * dv];
        let runs = self.pass.runs();
        assert!(
            !self.pass.ckpt || runs.len() * crate::backend::MAX_CHECKPOINTS <= store.ckpt.len(),
            "more runs than the store keeps checkpoints of"
        );
        for (ri, (r0, n)) in runs.into_iter().enumerate() {
            let st = &mut store.slots[self.pass.slot[r0] as usize][lin];
            fn rows(t: &Tensor, r0: usize, n: usize) -> &[f32] {
                &t.data[r0 * t.cols..(r0 + n) * t.cols]
            }
            let out = &mut core[r0 * nv * dv..(r0 + n) * nv * dv];
            let keep = if self.pass.ckpt { n.min(crate::backend::MAX_CHECKPOINTS) } else { 0 };
            let saved = linear_run(c, eps, st, rows(qkv, r0, n), rows(z, r0, n), rows(ba, r0, n), n, w, out, keep);
            for (row, s) in saved.into_iter().enumerate() {
                store.ckpt[ri * crate::backend::MAX_CHECKPOINTS + row][lin] = s;
            }
        }
        tensor(qkv.rows, nv * dv, core)
    }

    fn gated_attention(
        &mut self,
        store: &mut Store,
        full: usize,
        first_key: usize,
        &Qkv { q: q_all, k: k_all, v: v_all, norms }: &Qkv<Tensor, Weight>,
    ) -> Tensor {
        let c = &store.cfg;
        let (nh, nkv, hd, eps) = (c.num_heads, c.num_kv_heads, c.head_dim, c.rms_norm_eps);
        let (t, kv_dim, meta) = (q_all.rows, nkv * hd, &self.pass.meta);
        let (q_norm, k_norm) = norms.map(|(q, k)| (q.vec(), k.vec())).unzip();
        // (a gate after each head's query, or none)
        let gated = c.gated_attention();
        let qw = if gated { 2 * hd } else { hd };
        assert_eq!(q_all.cols, nh * qw, "the width of the queries");

        let half = c.rotary_dim / 2;
        let need = (meta.kv_slot.iter().copied().max().unwrap_or(0) as usize + 1) * kv_dim;
        ensure_len(&mut store.k[full], need, store.kv_pages * PAGE * kv_dim);
        ensure_len(&mut store.v[full], need, store.kv_pages * PAGE * kv_dim);
        let mut q = vec![0f32; t * nh * hd];
        let mut gate = vec![0f32; if gated { t * nh * hd } else { 0 }];
        for ti in 0..t {
            let own = store.draft_rope.as_ref().filter(|r| r.layer == full);
            let inv_freq = own.map_or(&store.inv_freq, |r| &r.inv_freq);
            let (cos, sin) = rope_table(inv_freq, half, meta.pos[ti]);
            for hh in 0..nh {
                let src = &q_all.data[(ti * nh + hh) * qw..(ti * nh + hh + 1) * qw];
                let dst = &mut q[(ti * nh + hh) * hd..(ti * nh + hh + 1) * hd];
                match q_norm {
                    Some(w) => rmsnorm_row(&src[..hd], w, 1.0, eps, dst),
                    None => dst.copy_from_slice(&src[..hd]),
                }
                rope_neox(dst, &cos, &sin);
                if gated {
                    gate[(ti * nh + hh) * hd..(ti * nh + hh + 1) * hd].copy_from_slice(&src[hd..]);
                }
            }
            let at = meta.kv_slot[ti] as usize * kv_dim;
            for hh in 0..nkv {
                let src = &k_all.data[(ti * nkv + hh) * hd..(ti * nkv + hh + 1) * hd];
                let dst = &mut store.k[full][at + hh * hd..at + (hh + 1) * hd];
                match k_norm {
                    Some(w) => rmsnorm_row(src, w, 1.0, eps, dst),
                    None => dst.copy_from_slice(src),
                }
                rope_neox(dst, &cos, &sin);
            }
            store.v[full][at..at + kv_dim].copy_from_slice(&v_all.data[ti * kv_dim..(ti + 1) * kv_dim]);
        }

        let (kc, vc) = (&store.k[full], &store.v[full]);
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let heads: Vec<Vec<f32>> = (0..t * nh)
            .into_par_iter()
            .map(|idx| {
                let (ti, hh) = (idx / nh, idx % nh);
                let kvh = hh / group;
                let qh = &q[idx * hd..(idx + 1) * hd];
                let pt = meta.page_table(ti);
                let len = meta.pos[ti] as usize + 1;
                let key = |j: usize| page::slot(pt, j) * kv_dim + kvh * hd;
                let mut o = attend_head(qh, kc, vc, first_key..len, key, scale);
                if gated {
                    let g = &gate[idx * hd..(idx + 1) * hd];
                    o.iter_mut().zip(g).for_each(|(ov, &gv)| *ov *= sigmoid(gv));
                }
                o
            })
            .collect();
        tensor(t, nh * hd, heads.concat())
    }

    fn to_host(&mut self, x: &Tensor) -> Vec<f32> {
        x.data.clone()
    }
}

impl GemmaOps for Cpu {
    fn gelu_mul_cols(&mut self, a: &mut Tensor, p: &Tensor, off: usize) {
        assert!(a.rows == p.rows && off + a.cols <= p.cols);
        for (ar, pr) in a.data.chunks_mut(a.cols).zip(p.data.chunks(p.cols)) {
            ar.iter_mut().zip(&pr[off..]).for_each(|(x, &y)| *x = gelu(*x) * y);
        }
    }
    fn attention(
        &mut self,
        store: &mut Store,
        layer: usize,
        spec: &AttnSpec,
        q_all: &Tensor,
        k_all: &Tensor,
        v_all: Option<&Tensor>,
        q_norm: &Weight,
        k_norm: &Weight,
    ) -> Tensor {
        self.attend(store, layer, spec, q_all, q_norm, Some((k_all, v_all, k_norm)))
    }
    fn store_kv(
        &mut self,
        store: &mut Store,
        layer: usize,
        spec: &AttnSpec,
        k: &Tensor,
        v: Option<&Tensor>,
        k_norm: &Weight,
    ) {
        self.write_kv(store, layer, spec, k, v, k_norm);
    }
    fn attention_shared(
        &mut self,
        store: &mut Store,
        layer: usize,
        spec: &AttnSpec,
        q: &Tensor,
        q_norm: &Weight,
    ) -> Tensor {
        self.attend(store, layer, spec, q, q_norm, None)
    }
}

impl Cpu {
    /// [`GemmaOps::attention`], or without `kv` [`GemmaOps::attention_shared`].
    fn attend(
        &mut self,
        store: &mut Store,
        layer: usize,
        spec: &AttnSpec,
        q_all: &Tensor,
        q_norm: &Weight,
        kv: Option<(&Tensor, Option<&Tensor>, &Weight)>,
    ) -> Tensor {
        if let Some((k_all, v_all, k_norm)) = kv {
            self.write_kv(store, layer, spec, k_all, v_all, k_norm);
        }
        let &AttnSpec { heads: nh, kv_heads: nkv, head_dim: hd, window, global_rope, scale } = spec;
        let eps = store.cfg.rms_norm_eps;
        let (t, kv_dim, meta) = (q_all.rows, store.kv_dim(), &self.pass.meta);
        let q_norm = q_norm.vec();
        let inv_freq = if global_rope { &store.inv_freq_global } else { &store.inv_freq };
        let half = inv_freq.len();
        let mut q = vec![0f32; t * nh * hd];
        for ti in 0..t {
            let (cos, sin) = rope_table(inv_freq, half, meta.pos[ti]);
            for hh in 0..nh {
                let src = &q_all.data[(ti * nh + hh) * hd..(ti * nh + hh + 1) * hd];
                let dst = &mut q[(ti * nh + hh) * hd..(ti * nh + hh + 1) * hd];
                rmsnorm_row(src, q_norm, 1.0, eps, dst);
                rope_neox(dst, &cos, &sin);
            }
        }
        let (kc, vc) = (&store.k[layer], &store.v[layer]);
        let group = nh / nkv;
        let heads: Vec<Vec<f32>> = (0..t * nh)
            .into_par_iter()
            .map(|idx| {
                let (ti, hh) = (idx / nh, idx % nh);
                let kvh = hh / group;
                let qh = &q[idx * hd..(idx + 1) * hd];
                let pt = meta.page_table(ti);
                let len = meta.pos[ti] as usize + 1;
                let first = window.map_or(0, |w| len.saturating_sub(w));
                let key = |j: usize| page::slot(pt, j) * kv_dim + kvh * hd;
                attend_head(qh, kc, vc, first..len, key, scale)
            })
            .collect();
        tensor(t, nh * hd, heads.concat())
    }

    /// The rows' K (normed with `k_norm`, rotated) and V (normed without weights; the keys'
    /// projection without `v`) of layer `layer` to its arena.
    fn write_kv(
        &mut self,
        store: &mut Store,
        layer: usize,
        spec: &AttnSpec,
        k_all: &Tensor,
        v_all: Option<&Tensor>,
        k_norm: &Weight,
    ) {
        let &AttnSpec { kv_heads: nkv, head_dim: hd, global_rope, .. } = spec;
        let eps = store.cfg.rms_norm_eps;
        let (t, kv_dim, meta) = (k_all.rows, store.kv_dim(), &self.pass.meta);
        // (no weight: `rmsnorm_row` scales by `1 + w`)
        let no_weight = vec![0f32; hd];
        let inv_freq = if global_rope { &store.inv_freq_global } else { &store.inv_freq };
        let half = inv_freq.len();
        let need = (meta.kv_slot.iter().copied().max().unwrap_or(0) as usize + 1) * kv_dim;
        ensure_len(&mut store.k[layer], need, store.kv_pages * PAGE * kv_dim);
        ensure_len(&mut store.v[layer], need, store.kv_pages * PAGE * kv_dim);
        for ti in 0..t {
            let (cos, sin) = rope_table(inv_freq, half, meta.pos[ti]);
            let at = meta.kv_slot[ti] as usize * kv_dim;
            for hh in 0..nkv {
                let src = &k_all.data[(ti * nkv + hh) * hd..(ti * nkv + hh + 1) * hd];
                let dst = &mut store.k[layer][at + hh * hd..at + (hh + 1) * hd];
                rmsnorm_row(src, k_norm.vec(), 1.0, eps, dst);
                rope_neox(dst, &cos, &sin);
                let vs = v_all.unwrap_or(k_all);
                let src = &vs.data[(ti * nkv + hh) * hd..(ti * nkv + hh + 1) * hd];
                rmsnorm_row(src, &no_weight, 1.0, eps, &mut store.v[layer][at + hh * hd..at + (hh + 1) * hd]);
            }
        }
    }
}

/// The rotation's `cos` and `sin` at position `pos` for the frequencies `inv_freq` (`half` of
/// them, the rest 0).
pub(crate) fn rope_table(inv_freq: &[f32], half: usize, pos: u32) -> (Vec<f32>, Vec<f32>) {
    let (mut cos, mut sin) = (vec![0f32; half], vec![0f32; half]);
    for (i, &f) in inv_freq.iter().enumerate() {
        let ang = pos as f32 * f;
        (cos[i], sin[i]) = ((ang as f64).cos() as f32, (ang as f64).sin() as f32);
    }
    (cos, sin)
}

/// One query head's attention over the keys `keys` (key `j` and its value at `at(j)` in `kc` and
/// `vc`, `q.len()` wide): softmax of the scaled dot products, then the weighted values.
pub(crate) fn attend_head(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    keys: std::ops::Range<usize>,
    at: impl Fn(usize) -> usize,
    scale: f32,
) -> Vec<f32> {
    let hd = q.len();
    let first = keys.start;
    let mut p: Vec<f32> = keys.map(|j| dot(q, &kc[at(j)..at(j) + hd]) * scale).collect();
    let mx = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in p.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    let mut o = vec![0f32; hd];
    for (j, &w) in (first..).zip(&p) {
        for (ov, &vv) in o.iter_mut().zip(&vc[at(j)..at(j) + hd]) {
            *ov += w / sum * vv;
        }
    }
    o
}

/// [`attend_head`] over the keys at the positions `keys` (in the order given).
pub(crate) fn attend_set(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    keys: &[usize],
    at: impl Fn(usize) -> usize,
    scale: f32,
) -> Vec<f32> {
    let hd = q.len();
    let mut p: Vec<f32> = keys.iter().map(|&j| dot(q, &kc[at(j)..at(j) + hd]) * scale).collect();
    let mx = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in p.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    let mut o = vec![0f32; hd];
    for (&j, &w) in keys.iter().zip(&p) {
        for (ov, &vv) in o.iter_mut().zip(&vc[at(j)..at(j) + hd]) {
            *ov += w / sum * vv;
        }
    }
    o
}

/// NeoX's rotation: pairs `i` and `i + half` (`half` the length of `cos`), half of the
/// rotated dimensions.
pub(crate) fn rope_neox(row: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let (x1, x2) = (row[i], row[i + half]);
        row[i] = x1 * cos[i] - x2 * sin[i];
        row[i + half] = x2 * cos[i] + x1 * sin[i];
    }
}

fn activation(act: Act) -> fn(f32) -> f32 {
    match act {
        Act::Silu => silu,
        Act::Gelu => gelu,
    }
}

/// Grows an arena buffer to hold `need` floats (within the arena's `cap`).
pub(crate) fn ensure_len(buf: &mut Vec<f32>, need: usize, cap: usize) {
    assert!(need <= cap, "KV slot beyond the arena");
    if buf.len() < need {
        buf.resize(need, 0.0);
    }
}

/// Gated DeltaNet over `t` consecutive tokens of one sequence, writing the gated RMSNorm's
/// output to `core` (`[t, v_heads * v_dim]`). Returns the states after each of the first
/// `keep` rows.
#[allow(clippy::too_many_arguments)]
fn linear_run(
    c: &DeltaNet,
    eps: f32,
    st: &mut LinState,
    qkv: &[f32],
    z: &[f32],
    ba: &[f32],
    t: usize,
    w: &DeltaNetWeights<Weight>,
    core: &mut [f32],
    keep: usize,
) -> Vec<LinState> {
    let (nv, dk, dv, kern, cd) = (c.v_heads, c.k_dim, c.v_dim, c.conv_kernel, c.conv_dim());
    let key_dim = c.k_heads * dk;
    let (conv_w, a_neg, dt_bias, norm) = (w.conv.vec(), w.a_neg.vec(), w.dt_bias.vec(), w.norm.vec());
    let conv_state = &mut st.conv;

    // Causal depthwise convolution over [previous kernel-1 inputs, the new ones], then SiLU.
    let hist = kern - 1;
    let per_channel: Vec<(Vec<f32>, Vec<f32>)> = (0..cd)
        .into_par_iter()
        .map(|ch| {
            let mut ext = vec![0f32; hist + t];
            ext[..hist].copy_from_slice(&conv_state[ch * hist..(ch + 1) * hist]);
            for ti in 0..t {
                ext[hist + ti] = qkv[ti * cd + ch];
            }
            let w = &conv_w[ch * kern..(ch + 1) * kern];
            let out = (0..t).map(|ti| silu((0..kern).map(|j| w[j] * ext[ti + j]).sum::<f32>())).collect();
            (out, ext)
        })
        .collect();
    // (the window after row i is ext[i + 1..i + 1 + hist])
    let mut saved: Vec<LinState> =
        (0..keep).map(|_| LinState { conv: vec![0.0; cd * hist], rec: Vec::new() }).collect();
    for (ch, (_, ext)) in per_channel.iter().enumerate() {
        for (i, s) in saved.iter_mut().enumerate() {
            s.conv[ch * hist..(ch + 1) * hist].copy_from_slice(&ext[i + 1..i + 1 + hist]);
        }
    }
    let mut conv_out = vec![0f32; t * cd];
    for (ch, (out, ext)) in per_channel.iter().enumerate() {
        for ti in 0..t {
            conv_out[ti * cd + ch] = out[ti];
        }
        conv_state[ch * hist..(ch + 1) * hist].copy_from_slice(&ext[t..]);
    }

    // The delta rule, one value head at a time (their states are independent):
    //   S = S * exp(g);  delta = (v - S^T k) * beta;  S += k delta^T;  o = S^T q
    let scale = 1.0 / (dk as f32).sqrt();
    let per_head: Vec<(Vec<f32>, Vec<Vec<f32>>)> = st
        .rec
        .par_chunks_mut(dk * dv)
        .enumerate()
        .map(|(h, s)| {
            let mut kept = Vec::with_capacity(keep);
            let kh = c.key_head(h);
            let (mut q, mut k) = (vec![0f32; dk], vec![0f32; dk]);
            let (mut kv_mem, mut delta) = (vec![0f32; dv], vec![0f32; dv]);
            let mut out = vec![0f32; t * dv];
            for ti in 0..t {
                let row = &conv_out[ti * cd..(ti + 1) * cd];
                q.copy_from_slice(&row[kh * dk..(kh + 1) * dk]);
                k.copy_from_slice(&row[key_dim + kh * dk..key_dim + (kh + 1) * dk]);
                l2norm(&mut q, 1e-6);
                q.iter_mut().for_each(|v| *v *= scale);
                l2norm(&mut k, 1e-6);
                let v = &row[2 * key_dim + h * dv..2 * key_dim + (h + 1) * dv];
                let g = a_neg[h] * softplus(ba[ti * 2 * nv + nv + h] + dt_bias[h]);
                let beta = sigmoid(ba[ti * 2 * nv + h]);
                let decay = g.exp();
                s.iter_mut().for_each(|x| *x *= decay);
                kv_mem.fill(0.0);
                for (i, &ki) in k.iter().enumerate() {
                    for (km, &sv) in kv_mem.iter_mut().zip(&s[i * dv..(i + 1) * dv]) {
                        *km += sv * ki;
                    }
                }
                for j in 0..dv {
                    delta[j] = (v[j] - kv_mem[j]) * beta;
                }
                let o = &mut out[ti * dv..(ti + 1) * dv];
                for (i, (&ki, &qi)) in k.iter().zip(&q).enumerate() {
                    for (j, sv) in s[i * dv..(i + 1) * dv].iter_mut().enumerate() {
                        *sv += ki * delta[j];
                        o[j] += *sv * qi;
                    }
                }
                if ti < keep {
                    kept.push(s.to_vec());
                }
            }
            (out, kept)
        })
        .collect();
    for (i, s) in saved.iter_mut().enumerate() {
        s.rec = per_head.iter().flat_map(|(_, kept)| kept[i].iter().copied()).collect();
    }

    // Gated RMSNorm per value head: norm(o) * w * silu(z) (Qwen4: sigmoid(z)).
    let val_dim = nv * dv;
    for ti in 0..t {
        for (h, (out, _)) in per_head.iter().enumerate() {
            let o = &out[ti * dv..(ti + 1) * dv];
            let r = 1.0 / (o.iter().map(|v| v * v).sum::<f32>() / dv as f32 + eps).sqrt();
            let at = ti * val_dim + h * dv;
            for j in 0..dv {
                let gate = if w.sigmoid_gate { sigmoid(z[at + j]) } else { silu(z[at + j]) };
                core[at + j] = o[j] * r * norm[j] * gate;
            }
        }
    }
    saved
}
