//! [`QwenGpu`]: `opokay_model::QwenOps` with the shared kernels (matrix products, norms,
//! embedding) and those of `shaders` (the Gated DeltaNet and the gated attention).

use anyhow::{Result, ensure};
use opokay_core::{PAGE, Quant, TensorRef};
use opokay_model::{Act, Config, DeltaNetWeights, LayerKind, MAX_CHECKPOINTS, MoeWeights, Pass, QwenOps, VOrder};

use super::attention::{KeySplit, Prefill};
use super::key_split::target_wgs;
use super::shaders::recurrence_cols;
use super::store::QwenStore;
use crate::kernels::KernelId;
use crate::plan::{AttentionCase, AttentionFamily, TILE_MIN_ROWS, decode_attention};
use crate::qwen::kernels::ModelKernel;
use crate::{Buf, GpuBackend, KvLayer, MetaBuf, Tensor, Weight};

/// A GPU context running qwen35 models, with the format its matrices are kept in.
pub struct QwenGpu {
    pub gpu: GpuBackend,
    /// How matrices are stored (`Quant::Bf16` keeps a checkpoint lossless, `Quant::Auto`
    /// keeps a GGUF file's own blocks).
    pub quant: Quant,
    /// How the output matrix is stored, if not as `quant` says (it is read at every step, and
    /// by every MTP draft: a lighter format makes both faster).
    pub output_quant: Option<Quant>,
    /// Keep the KV cache in f16 (the default: half the memory, and long prompts 6-8% faster;
    /// the logits move by about 5e-4 against f32, HISTORY 8.21). Set before loading.
    pub kv_f16: bool,
    /// Prefill attention on cooperative matrices, or Apple's simdgroup matrices, where the
    /// device has them (the default; `OPOKAY_ATTN_COOP=0` also turns it off): to compare with
    /// the other kernels.
    pub coop_attention: bool,
    /// Keep the K and V of layers that attend within a sliding window (Gemma 4's) in an arena
    /// of their own, sized by the sequences and not by the context, and each layer's slots as
    /// wide as its own heads (the default; `OPOKAY_KV_WINDOW=0` also turns it off: every
    /// layer then has the whole context at the widest layer's width). Set before loading.
    pub window_kv: bool,
    /// The pass being recorded.
    pub(super) pass: PassState,
}

/// Rows `first .. first + rows` of a pass: consecutive ones of the sequence in state slot `slot`.
pub(super) struct Run {
    pub first: usize,
    pub rows: usize,
    pub slot: u32,
}

/// What the layers read of the pass being recorded on the host ([`QwenOps::begin_pass`] sets it).
#[derive(Default)]
pub(super) struct PassState {
    /// The rows' token ids and positions (Qwen4's PLE layer and indexer read them).
    pub ids: Vec<u32>,
    pub pos: Vec<u32>,
    /// As in `MetaBuf::QwRuns`.
    pub runs: Vec<Run>,
    /// Rows of each run whose state is kept (`Pass::ckpt`).
    pub ckrows: usize,
}

impl PassState {
    fn longest_run(&self) -> usize {
        self.runs.iter().map(|r| r.rows).max().unwrap_or(0)
    }
}

impl QwenGpu {
    /// What [`QwenGpu::window_kv`] starts as: on, unless `OPOKAY_KV_WINDOW=0`.
    pub fn window_kv_default() -> bool {
        std::env::var("OPOKAY_KV_WINDOW").map_or(true, |v| v != "0")
    }

    pub fn new(gpu: GpuBackend, quant: Quant) -> Self {
        QwenGpu {
            gpu,
            quant,
            output_quant: None,
            kv_f16: true,
            coop_attention: true,
            window_kv: Self::window_kv_default(),
            pass: PassState::default(),
        }
    }
}

pub(super) fn vector(w: &Weight) -> &Buf {
    match w {
        Weight::Vector(b) => b,
        _ => panic!("expected a vector weight"),
    }
}

/// The queries' norm and RoPE, and the row's K and V (normed, rotated) into the KV arena of
/// attention layer `full`: returns the queries `[rows, heads * head_dim]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn qk_prep(
    g: &mut crate::Gpu,
    store: &QwenStore,
    full: usize,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_norm: Option<&Weight>,
    k_norm: Option<&Weight>,
) -> Tensor {
    let c = &store.cfg;
    let (t, nh, nkv, hd) = (q.rows, c.num_heads, c.num_kv_heads, c.head_dim);
    // (each head's query and gate, or the query alone: Qwen2's, with no q / k norms)
    let gated = q.cols == nh * 2 * hd;
    let plain = q_norm.is_none();
    let rows = g.meta_buf(MetaBuf::Rows);
    let (kc, vc) = (store.kv.k[full].clone(), store.kv.v[full].clone());
    let rope = store.rope_for(full, false);
    let qo = g.tensor(t, nh * hd);
    g.dispatch(
        ModelKernel::QwQkPrep { f16: store.kv.f16 },
        &[
            qo.buf(),
            &kc,
            &vc,
            q.buf(),
            k.buf(),
            v.buf(),
            q_norm.map_or(q.buf(), vector),
            k_norm.map_or(q.buf(), vector),
            &rope.buf,
            &rows,
        ],
        &[
            nh as u32,
            nkv as u32,
            hd as u32,
            c.rms_norm_eps.to_bits(),
            rope.half as u32,
            store.max_pos as u32,
            plain as u32,
            if gated { 2 } else { 1 },
        ],
        ((nh + nkv) as u32, t as u32),
    );
    qo
}

impl QwenGpu {
    /// The kernels the layers of `cfg` take besides the matrix products, in passes of any size
    /// (as the attentions choose them).
    fn layer_kernels(&self, cfg: &Config) -> Vec<KernelId> {
        let f16 = self.kv_f16;
        let (caps, tuning) = {
            let g = self.gpu.g();
            (g.caps.clone(), g.tuning.clone())
        };
        let apple = tuning.apple;
        // (the kernels of a long pass, for a layer of head size `hd`, `g` query heads per KV head)
        let prefill = |family, hd, g| {
            AttentionCase { family, rows: TILE_MIN_ROWS + 1, hd, g, kv_f16: f16, matrices: self.coop_attention }
                .plan(&caps, &tuning)
                .prefill_kernels(hd, f16)
        };
        let mut ids = Vec::new();
        let mut add = |id: KernelId| {
            if !ids.contains(&id) {
                ids.push(id);
            }
        };
        if cfg.gemma().is_some() {
            add(KernelId::Scale);
            add(KernelId::GeluGlu);
            if cfg.gemma().is_some_and(|g| g.per_layer_dim > 0) {
                add(KernelId::GeluMulCols);
            }
            for i in 0..cfg.num_layers() {
                let (nkv, hd, _) = cfg.attention_of(i);
                add(ModelKernel::GmPrep { f16 }.into());
                add(ModelKernel::GmAttention { g: cfg.num_heads / nkv, hd, f16 }.into());
                add(ModelKernel::GmAttnCombine.into());
                let g = cfg.num_heads / nkv;
                prefill(AttentionFamily::Gemma, hd, g).into_iter().for_each(|k| add(k.into()));
                if let Some(k) = decode_attention(&caps, &apple, hd, g, f16) {
                    add(ModelKernel::GmAttnDec(k).into());
                }
            }
        } else {
            let (nkv, hd) = (cfg.num_kv_heads, cfg.head_dim);
            add(ModelKernel::QwQkPrep { f16 }.into());
            let (g, sg) = (cfg.num_heads / nkv, caps.subgroups);
            for r in 1..=super::shaders::attention_rows(g, hd, sg, caps.max_workgroup_storage) {
                add(ModelKernel::QwAttention { g, hd, f16, r, sg }.into());
            }
            add(ModelKernel::QwAttnCombine.into());
            let family = AttentionFamily::Qwen35 { gated: !cfg.is_plain_stack() };
            prefill(family, hd, g).into_iter().for_each(|k| add(k.into()));
            if cfg.layers.contains(&LayerKind::Linear) {
                for id in [
                    ModelKernel::QwConv,
                    ModelKernel::QwConvState,
                    ModelKernel::QwL2Norm,
                    ModelKernel::QwGates,
                    ModelKernel::QwRecurrence { cols: recurrence_cols(&caps) },
                    ModelKernel::QwGatedNorm,
                ] {
                    add(id.into());
                }
            }
            super::qwen4::layer_kernels(cfg, f16).into_iter().for_each(|k| add(k.into()));
        }
        ids
    }
}

impl QwenOps for QwenGpu {
    type Tensor = Tensor;
    type Weight = Weight;
    type Store = QwenStore;

    fn name(&self) -> String {
        self.gpu.name()
    }

    fn load_matrix(&mut self, t: &TensorRef) -> Result<Weight> {
        ensure!(t.shape.len() == 2, "expected a matrix, got shape {:?}", t.shape);
        self.gpu.load_weight(t, self.quant)
    }

    fn loaded_moe(&mut self, w: &MoeWeights<Weight>) {
        self.gpu.note_moe(&w.router, &w.gate_up, &w.down, w.act == Act::Gelu);
    }

    fn load_router(&mut self, t: &TensorRef) -> Result<Weight> {
        ensure!(t.shape.len() == 2, "expected a matrix, got shape {:?}", t.shape);
        self.gpu.load_weight(t, Quant::Bf16)
    }

    fn load_output(&mut self, t: &TensorRef) -> Result<Weight> {
        let quant = self.output_quant.unwrap_or(self.quant);
        self.gpu.load_weight(t, quant)
    }

    fn load_stacked(&mut self, parts: &[&TensorRef]) -> Result<Weight> {
        self.load_matrix(&TensorRef::stack_rows(parts)?)
    }

    fn load_embedding(&mut self, t: &TensorRef) -> Result<Weight> {
        self.gpu.load_embedding(t)
    }

    fn stored_bytes(&self, w: &Weight) -> usize {
        match w {
            Weight::Matrix(m) => m.stored_bytes(),
            Weight::Vector(b) | Weight::Embedding { table: b, .. } => b.size() as usize,
            // (in the file, not on the GPU)
            Weight::Lookup { .. } | Weight::EmbeddingHost { .. } => 0,
        }
    }

    fn load_vector(&mut self, v: &[f32]) -> Result<Weight> {
        self.gpu.load(|g| Ok(Weight::Vector(g.upload_weight("vector", bytemuck::cast_slice(v)))))
    }

    fn new_store(&mut self, cfg: &Config, kv_pages: usize, slots: usize, ck_runs: usize) -> Result<QwenStore> {
        // (the attention and DeltaNet kernels are compiled here, not on first use: Gemma 4's
        // took 38 ms of its first prefill of 4,096 rows, HISTORY 8.45)
        ensure!(
            cfg.head_dim <= 256 && cfg.head_dim.is_multiple_of(32),
            "head_dim {} (at most 256, a multiple of 32: the f16 subgroup kernel reads 32 dimensions a step)",
            cfg.head_dim
        );
        if let Some(d) = cfg.deltanet() {
            ensure!(d.k_dim == 128 && d.v_dim == 128, "the recurrence is written for 128x128 states");
        }
        if let Some(q) = cfg.qwen4() {
            ensure!(
                q.idx_heads <= 4 && q.idx_dim <= 256,
                "the indexer's kernels are for at most 4 heads of at most 256, not {} of {}",
                q.idx_heads,
                q.idx_dim
            );
        }
        let ids = self.layer_kernels(cfg);
        self.gpu.compile_ahead(&ids, "attention and DeltaNet kernels");
        // (the sliding-window layers in an arena of their own, each layer as wide as its heads)
        let window = if self.window_kv { cfg.kv_window(kv_pages, slots) } else { None };
        let layers: Vec<KvLayer> = (0..cfg.kv_arenas())
            .map(|i| match (cfg.kv_arena(i), &window) {
                _ if !self.window_kv => KvLayer { dim: cfg.kv_dim(), pages: kv_pages, window: false },
                ((dim, true), Some(w)) => KvLayer { dim, pages: w.pages, window: true },
                ((dim, _), _) => KvLayer { dim, pages: kv_pages, window: false },
            })
            .collect();
        let kv = self.gpu.new_kv_layers(&layers, self.kv_f16)?;
        let max_pos = kv_pages * PAGE;
        self.gpu.g().checked("allocating the sequence state", |g| {
            Ok(QwenStore::new(&mut g.rec.dev, cfg, kv, max_pos, slots, ck_runs))
        })
    }

    fn clear_slot(&mut self, store: &mut QwenStore, slot: u32) {
        store.clear_slot(&mut self.gpu.g().rec.dev, slot);
    }

    fn copy_slot(&mut self, store: &mut QwenStore, src: u32, dst: u32) {
        store.copy_slot(&mut self.gpu.g().rec.dev, src, dst);
    }

    fn restore_checkpoint(&mut self, store: &mut QwenStore, slot: u32, run: usize, row: usize) {
        store.restore_checkpoint(&mut self.gpu.g().rec.dev, slot, run, row);
    }

    fn windowed_kv(&self) -> bool {
        self.window_kv
    }

    fn copy_kv_page(&mut self, store: &mut QwenStore, src: u32, dst: u32, window: bool) {
        self.gpu.copy_page(&mut store.kv, src, dst, window);
        if window {
            return;
        }
        if let Some(q4) = &store.q4 {
            q4.copy_page(&mut self.gpu.g().rec.dev, &store.scratch, src, dst);
        }
    }

    fn begin_pass(&mut self, pass: &Pass) {
        self.gpu.begin_pass(&pass.meta);
        let runs = pass.runs();
        let mut rows = vec![[0u32; 4]; pass.rows()];
        for (ri, &(r0, n)) in runs.iter().enumerate() {
            for row in &mut rows[r0..r0 + n] {
                *row = [pass.slot[r0], r0 as u32, ri as u32, 0];
            }
        }
        let runs: Vec<[u32; 4]> = runs.iter().map(|&(r0, n)| [r0 as u32, n as u32, pass.slot[r0], 0]).collect();
        let mut g = self.gpu.g();
        g.upload_ordered(MetaBuf::QwRows, bytemuck::cast_slice(&rows));
        g.upload_ordered(MetaBuf::QwRuns, bytemuck::cast_slice(&runs));
        // (with checkpoints, each run's first `MAX_CHECKPOINTS` rows; the store's room is
        // checked by `deltanet`, which has it)
        self.pass = PassState {
            ids: pass.meta.ids.clone(),
            pos: pass.meta.pos.clone(),
            runs: runs
                .iter()
                .map(|&[first, rows, slot, _]| Run { first: first as usize, rows: rows as usize, slot })
                .collect(),
            ckrows: if pass.ckpt { MAX_CHECKPOINTS } else { 0 },
        };
    }

    fn embed(&mut self, table: &Weight) -> Tensor {
        self.gpu.embed(table)
    }

    fn reshape(&mut self, x: Tensor, cols: usize) -> Tensor {
        self.gpu.reshape(x, cols)
    }

    fn rmsnorm(&mut self, x: &Tensor, w: &Weight, eps: f32) -> Tensor {
        self.gpu.rmsnorm(x, w, 1.0, eps)
    }

    fn add_rmsnorm(&mut self, x: &mut Tensor, d: &Tensor, w: &Weight, eps: f32) -> Tensor {
        self.gpu.add_then_norm(x, d, w, eps)
    }

    fn rmsnorm2(&mut self, x: &Tensor, w1: &Weight, w2: &Weight, eps: f32) -> (Tensor, Tensor) {
        self.gpu.norm2(x, w1, w2, eps)
    }

    fn add_assign(&mut self, x: &mut Tensor, d: &Tensor) {
        self.gpu.add_assign(x, d)
    }

    fn matmul(&mut self, x: &Tensor, w: &Weight) -> Tensor {
        self.gpu.matmul(x, w)
    }

    fn matmul_many(&mut self, x: &Tensor, ws: &[&Weight]) -> Vec<Tensor> {
        self.gpu.matmul_many(x, ws)
    }

    fn matmul_glu(&mut self, x: &Tensor, w: &Weight) -> Tensor {
        self.gpu.matmul_glu(x, w)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn candidate_logits(&mut self, x: &Tensor, w: &Weight, ids: &[u32]) -> Option<Vec<f32>> {
        self.gpu.gathered_logits(x, w, ids)
    }

    fn select_rows(&mut self, x: &Tensor, rows: &[usize]) -> Tensor {
        self.gpu.select_rows(x, rows)
    }

    fn concat_rows(&mut self, xs: &[&Tensor]) -> Tensor {
        self.gpu.concat_rows(xs)
    }

    fn moe(&mut self, x: &Tensor, router_x: &Tensor, w: &MoeWeights<Weight>, shared: Option<&Tensor>) -> Tensor {
        let args = crate::MoeArgs {
            router: &w.router,
            gate_up: &w.gate_up,
            down: &w.down,
            experts: w.experts,
            used: w.used,
            gelu: w.act == Act::Gelu,
            expert_scale: w.expert_scale.as_ref().map(vector),
            shared_gate: w.shared_gate,
        };
        self.gpu.moe(x, router_x, &args, shared)
    }

    fn matmul_glu_act(&mut self, x: &Tensor, w: &Weight, act: Act) -> Tensor {
        match act {
            Act::Silu => self.gpu.matmul_glu(x, w),
            Act::Gelu => self.gpu.matmul_gelu_glu(x, w),
        }
    }

    fn add_bias(&mut self, x: &mut Tensor, b: &Weight) {
        self.gpu.add_bias(x, b)
    }

    fn scale(&mut self, x: &mut Tensor, s: f32) {
        self.gpu.scale(x, s)
    }

    fn deltanet(
        &mut self,
        store: &mut QwenStore,
        lin: usize,
        qkv: &Tensor,
        z: &Tensor,
        ba: &Tensor,
        w: &DeltaNetWeights<Weight>,
    ) -> Tensor {
        let c = store.cfg.deltanet().expect("a model with DeltaNet layers");
        let (t, cd, kern) = (qkv.rows, c.conv_dim(), c.conv_kernel);
        let (nk, nv, dk, dv) = (c.k_heads, c.v_heads, c.k_dim, c.v_dim);
        let (runs, ckrows) = (self.pass.runs.len(), self.pass.ckrows);
        assert!(ckrows == 0 || runs <= store.ck_runs, "more runs than the store keeps checkpoints of");
        let mut g = self.gpu.g();
        let (rows_meta, runs_meta) = (g.meta_buf(MetaBuf::QwRows), g.meta_buf(MetaBuf::QwRuns));
        let (conv_st, rec_st) = (&store.conv[lin], &store.rec[lin]);
        let cgroups = cd.div_ceil(256) as u32;

        let x = g.tensor(t, cd);
        g.dispatch(
            ModelKernel::QwConv,
            &[x.buf(), qkv.buf(), conv_st, vector(&w.conv), &rows_meta, &store.ck_conv[lin]],
            &[cd as u32, kern as u32, ckrows as u32, MAX_CHECKPOINTS as u32],
            (cgroups, t as u32),
        );
        g.dispatch(
            ModelKernel::QwConvState,
            &[conv_st, qkv.buf(), &runs_meta],
            &[cd as u32, kern as u32],
            (cgroups, runs as u32),
        );
        let qk = g.tensor(t, 2 * nk * dk);
        let scale = 1.0 / (dk as f32).sqrt();
        g.dispatch(
            ModelKernel::QwL2Norm,
            &[qk.buf(), x.buf()],
            &[cd as u32, nk as u32, dk as u32, scale.to_bits()],
            ((2 * nk) as u32, t as u32),
        );
        let gb = g.tensor(t, 2 * nv);
        g.dispatch(
            ModelKernel::QwGates,
            &[gb.buf(), ba.buf(), vector(&w.a_neg), vector(&w.dt_bias)],
            &[nv as u32],
            (nv.div_ceil(64) as u32, t as u32),
        );
        let o = g.tensor(t, nv * dv);
        let tiled = (c.v_order == VOrder::Tiled) as u32;
        let cols = recurrence_cols(&g.caps);
        g.dispatch(
            ModelKernel::QwRecurrence { cols },
            &[o.buf(), rec_st, qk.buf(), x.buf(), gb.buf(), &runs_meta, &store.ck_rec[lin]],
            &[nv as u32, nk as u32, tiled, cd as u32, (2 * nk * dk) as u32, ckrows as u32, MAX_CHECKPOINTS as u32],
            ((nv * (128 / cols)) as u32, runs as u32),
        );
        let core = g.tensor(t, nv * dv);
        g.dispatch(
            ModelKernel::QwGatedNorm,
            &[core.buf(), o.buf(), z.buf(), vector(&w.norm)],
            &[nv as u32, dv as u32, store.cfg.rms_norm_eps.to_bits(), w.sigmoid_gate as u32],
            (nv as u32, t as u32),
        );
        core
    }

    fn gated_attention(
        &mut self,
        store: &mut QwenStore,
        full: usize,
        first_key: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_norm: Option<&Weight>,
        k_norm: Option<&Weight>,
    ) -> Tensor {
        let c = &store.cfg;
        let (t, nh, nkv, hd) = (q.rows, c.num_heads, c.num_kv_heads, c.head_dim);
        // (each head's query and gate, or the query alone: Qwen2's, with no q / k norms)
        let gated = q.cols == nh * 2 * hd;
        assert_eq!(q_norm.is_some(), k_norm.is_some(), "q and k are normed both or neither");
        let mut g = self.gpu.g();
        assert!(g.pass.max_pos < store.max_pos, "position beyond the RoPE table");
        let (rows, pages) = (g.meta_buf(MetaBuf::Rows), g.meta_buf(MetaBuf::Pages));
        let (kc, vc) = (store.kv.k[full].clone(), store.kv.v[full].clone());
        let qo = qk_prep(&mut g, store, full, q, k, v, q_norm, k_norm);
        let o = g.tensor(t, nh * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        // Prefill passes: tiles of rows share the keys' loads, on matrix units where the device
        // has them and the KV is f16 (`OPOKAY_ATTN_COOP=0`: the f32 tile kernel).
        let call = Prefill {
            o: &o,
            qo: &qo,
            kc: &kc,
            vc: &vc,
            rows: &rows,
            pages: &pages,
            gate: q.buf(),
            gated,
            heads: nh,
            kv_heads: nkv,
            head_dim: hd,
            kv_f16: store.kv.f16,
            kv_dim: nkv * hd,
            first_key,
            window: 0,
            scale,
            runs: self.pass.runs.len(),
        };
        if call.run(&mut g, AttentionFamily::Qwen35 { gated }, self.coop_attention) {
            return o;
        }
        // Split the keys when the rows alone give few workgroups (decode), into spans of at
        // least `Tuning::attn_min_span` keys.
        let sg = g.caps.subgroups;
        let keys = g.pass.max_pos + 1;
        let ks = KeySplit::new(&mut g, keys, t, (nh, nkv, hd), target_wgs(sg));
        // (a run's rows in groups of up to `rmax`, as even as they go, which read the keys and
        // values once)
        let gh = nh / nkv;
        let rmax = super::shaders::attention_rows(gh, hd, sg, g.caps.max_workgroup_storage);
        let n = self.pass.longest_run().max(1);
        let r = n.div_ceil(n.div_ceil(rmax));
        let cpr = n.div_ceil(r);
        let runs = g.meta_buf(MetaBuf::QwRuns);
        g.dispatch(
            ModelKernel::QwAttention { g: gh, hd, f16: store.kv.f16, r, sg },
            &[o.buf(), qo.buf(), &kc, &vc, q.buf(), &rows, &pages, ks.po.buf(), ks.pml.buf(), &runs],
            &[
                nh as u32,
                nkv as u32,
                ks.splits as u32,
                scale.to_bits(),
                ks.span as u32,
                first_key as u32,
                cpr as u32,
                gated as u32,
            ],
            ((nkv * ks.splits) as u32, (self.pass.runs.len() * cpr) as u32),
        );
        if ks.is_split() {
            g.dispatch(
                ModelKernel::QwAttnCombine,
                &[o.buf(), ks.po.buf(), ks.pml.buf(), q.buf()],
                &[nh as u32, nkv as u32, ks.splits as u32, hd as u32, gated as u32],
                (nh as u32, t as u32),
            );
        }
        o
    }

    fn to_host(&mut self, x: &Tensor) -> Vec<f32> {
        self.gpu.to_host(x)
    }

    fn to_host2(&mut self, a: &Tensor, b: &Tensor) -> (Vec<f32>, Vec<f32>) {
        self.gpu.to_host2(a, b)
    }
}
