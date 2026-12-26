//! [`QwenGpu`]: `opokay_model::QwenOps` with the shared kernels (matrix products, norms,
//! embedding) and those of `shaders` (the Gated DeltaNet and the gated attention).

use anyhow::{Result, ensure};
use opokay_core::{PAGE, Quant, TensorRef};
use opokay_model::{
    Act, AttnSpec, Config, DeltaNetWeights, GemmaOps, LayerKind, MAX_CHECKPOINTS, MoeWeights, Pass, QwenOps, VOrder,
};

use super::attention::{self, Prefill};
use super::shaders::recurrence_cols;
use crate::kernels::KernelId;
use crate::plan::{AttentionCase, AttentionFamily, AttentionPlan, TILE_MIN_ROWS, decode_attention};
use crate::qwen::kernels::ModelKernel;
use crate::{Buf, GpuBackend, Kv, KvLayer, MetaBuf, Tensor, Weight};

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
    /// Runs in the pass being recorded (`MetaBuf::QwRuns`), and the rows of the longest.
    runs: usize,
    longest_run: usize,
    /// Rows of the pass whose state is kept (`Pass::ckpt`).
    pub(super) ckrows: usize,
    /// The pass being recorded: its token ids and positions, and its runs `(first row, rows,
    /// state slot)` (Qwen4's PLE layer and indexer read them on the host).
    pub(super) pass_ids: Vec<u32>,
    pub(super) pass_pos: Vec<u32>,
    pub(super) run_list: Vec<(usize, usize, u32)>,
}

/// A model's sequence state on the GPU.
pub struct QwenStore {
    pub(super) cfg: Config,
    pub(super) kv: Kv,
    /// Per DeltaNet layer: `[slot][conv_dim][kernel - 1]` and `[slot][v_heads][k_dim][v_dim]`.
    conv: Vec<Buf>,
    rec: Vec<Buf>,
    /// `[cos | sin][max_pos][rotary_dim / 2]`
    pub(super) rope: Buf,
    /// Gemma 4's global layers': `[cos | sin][max_pos][global_head_dim / 2]`.
    rope_global: Option<Buf>,
    /// An EAGLE-3 draft head's, shaped as `rope`.
    rope_draft: Option<Buf>,
    /// One slot's recurrent state: slots move through it (wgpu rejects a copy within one
    /// buffer).
    scratch: Buf,
    /// Per DeltaNet layer: the states after the first `MAX_CHECKPOINTS` rows of the last
    /// pass with `Pass::ckpt`, `[row][conv_dim][kernel - 1]` and `[row][v_heads][k][v]`.
    ck_conv: Vec<Buf>,
    ck_rec: Vec<Buf>,
    /// The runs a pass with checkpoints may have (`MAX_CHECKPOINTS` rows each).
    ck_runs: usize,
    pub(super) max_pos: usize,
    /// Qwen4's state beyond the DeltaNet's and the KV's.
    pub(super) q4: Option<Q4Store>,
}

/// Qwen4's sequence state on the GPU.
pub(super) struct Q4Store {
    /// Per attention layer: the raw keys of the indexer by arena slot, `[slot][idx_dim]`, and
    /// the keys pooled from each group of `ratio` positions, `[slot / ratio][idx_dim]` (at the
    /// group's first position's slot).
    pub ik: Vec<Buf>,
    pub pk: Vec<Buf>,
    /// The PLE layer's convolution state, `[slot][(kernel - 1) * ngram][hc * hidden]`.
    pub ple_conv: Option<Buf>,
    /// The last `ngram - 1` token ids of each slot's sequence (the segment end's id before the
    /// first), kept on the host: the PLE layer hashes them into table rows there.
    pub ple_ids: Vec<Vec<u32>>,
    /// `[run * MAX_CHECKPOINTS + row][(kernel - 1) * ngram][hc * hidden]`: the convolution state
    /// after the first rows of the runs of the last pass with checkpoints, and (on the host)
    /// the ids.
    pub ple_ck: Option<Buf>,
    pub ple_ids_ck: Vec<Vec<u32>>,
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
            runs: 0,
            longest_run: 0,
            ckrows: 0,
            pass_ids: Vec::new(),
            pass_pos: Vec::new(),
            run_list: Vec::new(),
        }
    }
}

/// The RoPE table of `cfg` for positions `< max_pos`, computed as the CPU reference does.
fn rope_table(cfg: &Config, max_pos: usize) -> Vec<f32> {
    rope_table_of(&cfg.inv_freq(), max_pos)
}

/// `[cos | sin][max_pos][frequencies]` of `inv_freq`.
fn rope_table_of(inv_freq: &[f32], max_pos: usize) -> Vec<f32> {
    let half = inv_freq.len();
    let mut tab = vec![0f32; 2 * max_pos * half];
    let (cos, sin) = tab.split_at_mut(max_pos * half);
    for pos in 0..max_pos {
        for (i, &f) in inv_freq.iter().enumerate() {
            let ang = pos as f32 * f;
            cos[pos * half + i] = (ang as f64).cos() as f32;
            sin[pos * half + i] = (ang as f64).sin() as f32;
        }
    }
    tab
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
    let rope = store.rope_draft.as_ref().filter(|_| c.is_draft_layer(full)).unwrap_or(&store.rope);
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
            rope,
            &rows,
        ],
        &[
            nh as u32,
            nkv as u32,
            hd as u32,
            c.rms_norm_eps.to_bits(),
            (c.rotary_dim / 2) as u32,
            store.max_pos as u32,
            plain as u32,
            if gated { 2 } else { 1 },
        ],
        ((nh + nkv) as u32, t as u32),
    );
    qo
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

impl QwenGpu {
    /// The kernels the layers of `cfg` take besides the matrix products, in passes of any size
    /// (as `attention` and `gated_attention` choose them).
    fn layer_kernels(&self, cfg: &Config) -> Vec<KernelId> {
        let f16 = self.kv_f16;
        let (caps, tuning) = {
            let g = self.gpu.g();
            (g.caps.clone(), g.tuning.clone())
        };
        let apple = tuning.apple;
        // (the kernel a long pass takes, for a layer of head size `hd`, `g` query heads per KV head)
        let prefill = |family, hd, g| {
            AttentionCase { family, rows: TILE_MIN_ROWS + 1, hd, g, kv_f16: f16, matrices: self.coop_attention }
                .plan(&caps, &tuning)
        };
        let add_prefill = |plan: AttentionPlan, hd: usize, add: &mut dyn FnMut(KernelId)| match plan {
            AttentionPlan::Coop => {
                add(ModelKernel::QwVTail.into());
                add(ModelKernel::QwAttnCoop { hd }.into());
            }
            AttentionPlan::Msl(k) => {
                add(ModelKernel::QwVTail.into());
                add(ModelKernel::QwAttnMsl(k).into());
            }
            AttentionPlan::Tile => add(ModelKernel::QwAttnTile { hd, f16 }.into()),
            AttentionPlan::Split => {}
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
                add_prefill(prefill(AttentionFamily::Gemma, hd, g), hd, &mut add);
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
            add_prefill(prefill(AttentionFamily::Qwen35 { gated: true }, hd, g), hd, &mut add);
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
        }
        ids
    }
}

/// The rows' slots and the page tables in `layer`'s arena: the pass's, or those of the
/// sliding-window layers' arena.
fn kv_meta(g: &crate::Gpu, kv: &Kv, layer: usize) -> (Buf, Buf) {
    match kv.windowed(layer) {
        true => (g.meta_buf(MetaBuf::WRows), g.meta_buf(MetaBuf::WPages)),
        false => (g.meta_buf(MetaBuf::Rows), g.meta_buf(MetaBuf::Pages)),
    }
}

impl QwenGpu {
    /// [`GemmaOps::attention`], or without `kv` (the layer's K projection, V projection and K
    /// norm) [`GemmaOps::attention_shared`]: the queries attend to what is in `layer`'s arena.
    fn attend(
        &mut self,
        store: &mut QwenStore,
        layer: usize,
        spec: &AttnSpec,
        q: &Tensor,
        q_norm: &Weight,
        kv: Option<(&Tensor, Option<&Tensor>, &Weight)>,
    ) -> Tensor {
        let c = &store.cfg;
        let &AttnSpec { heads: nh, kv_heads: nkv, head_dim: hd, window, global_rope, scale } = spec;
        let (t, kvd) = (q.rows, store.kv.dim(layer));
        let (rope, half) = match (&store.rope_global, global_rope) {
            (Some(tab), true) => (tab, c.gemma().map_or(0, |g| g.global_head_dim / 2)),
            _ => (&store.rope, c.rotary_dim / 2),
        };
        let mut g = self.gpu.g();
        assert!(g.pass.max_pos < store.max_pos, "position beyond the RoPE table");
        let (rows, pages) = kv_meta(&g, &store.kv, layer);
        let (kc, vc) = (store.kv.k[layer].clone(), store.kv.v[layer].clone());
        let qo = g.tensor(t, nh * hd);
        // (without K and V of its own, the query heads' workgroups alone: `q` and its norm stand
        // in at the bindings of the K and V the kernel then does not read)
        let (k, v, k_norm) = kv.map_or((q, None, q_norm), |(k, v, k_norm)| (k, v, k_norm));
        g.dispatch(
            ModelKernel::GmPrep { f16: store.kv.f16 },
            &[qo.buf(), &kc, &vc, q.buf(), k.buf(), v.unwrap_or(k).buf(), vector(q_norm), vector(k_norm), rope, &rows],
            &[
                nh as u32,
                nkv as u32,
                hd as u32,
                c.rms_norm_eps.to_bits(),
                half as u32,
                store.max_pos as u32,
                kvd as u32,
                v.is_some() as u32,
            ],
            ((nh + if kv.is_some() { nkv } else { 0 }) as u32, t as u32),
        );
        let o = g.tensor(t, nh * hd);
        // Prefill passes on matrix units (Qwen's kernels without the gate, within the window);
        // the rest split the keys.
        let case = AttentionCase {
            family: AttentionFamily::Gemma,
            rows: t,
            hd,
            g: nh / nkv,
            kv_f16: store.kv.f16,
            matrices: self.coop_attention,
        };
        let call = Prefill {
            o: &o,
            qo: &qo,
            kc: &kc,
            vc: &vc,
            rows: &rows,
            pages: &pages,
            gate: qo.buf(),
            gated: false,
            heads: nh,
            kv_heads: nkv,
            kv_dim: kvd,
            first_key: 0,
            window: window.unwrap_or(0),
            scale,
            runs: self.runs,
        };
        match case.plan(&g.caps, &g.tuning) {
            AttentionPlan::Coop => {
                attention::coop(&mut g, &call, hd);
                return o;
            }
            AttentionPlan::Msl(k) => {
                attention::simdgroup(&mut g, &call, k);
                return o;
            }
            AttentionPlan::Tile | AttentionPlan::Split => {}
        }
        // Apple GPUs: the rows that see few keys on `msl::decode`, the others (if any) on the
        // split kernel, dispatched first (HISTORY 8.103).
        let keys = (g.pass.max_pos + 1).min(window.unwrap_or(usize::MAX));
        let a = g.tuning.apple;
        let dec = decode_attention(&g.caps, &a, hd, nh / nkv, store.kv.f16);
        if dec.is_none() || keys > a.attn_dec_keys {
            Self::split_attention(&mut g, &o, &qo, (&kc, &vc, &rows, &pages), spec, keys, store.kv.f16, kvd);
        }
        if let Some(k) = dec {
            g.dispatch(
                ModelKernel::GmAttnDec(k),
                &[o.buf(), qo.buf(), &kc, &vc, &rows, &pages],
                &[
                    nh as u32,
                    nkv as u32,
                    a.attn_dec_keys as u32,
                    scale.to_bits(),
                    0,
                    0,
                    window.unwrap_or(0) as u32,
                    kvd as u32,
                ],
                ((nh / k.gt) as u32, t as u32),
            );
        }
        o
    }

    /// Gemma 4's split attention (`GmAttention`, then `GmAttnCombine` when the keys are split)
    /// of the pass's rows into `o`, over the arena `kv`: its K and V, and the rows' slots and
    /// page tables in it.
    #[allow(clippy::too_many_arguments)]
    fn split_attention(
        g: &mut crate::Gpu,
        o: &Tensor,
        qo: &Tensor,
        (kc, vc, rows, pages): (&Buf, &Buf, &Buf, &Buf),
        spec: &AttnSpec,
        keys: usize,
        f16: bool,
        kvd: usize,
    ) {
        let &AttnSpec { heads: nh, kv_heads: nkv, head_dim: hd, window, scale, .. } = spec;
        let t = qo.rows;
        // Split the keys when the rows alone give few workgroups (decode).
        const TARGET_WGS: usize = 256;
        let (nsplit, span) = split_keys(keys, nkv, t, TARGET_WGS, g.tuning.attn_min_span);
        let (po, pml) = if nsplit > 1 {
            (g.tensor(t * nh * nsplit, hd), g.tensor(t * nh * nsplit, 2))
        } else {
            (g.tensor(1, 1), g.tensor(1, 1))
        };
        g.dispatch(
            ModelKernel::GmAttention { g: nh / nkv, hd, f16 },
            &[o.buf(), qo.buf(), kc, vc, rows, pages, po.buf(), pml.buf()],
            &[
                nh as u32,
                nkv as u32,
                nsplit as u32,
                scale.to_bits(),
                span as u32,
                0,
                window.unwrap_or(0) as u32,
                kvd as u32,
            ],
            ((nkv * nsplit) as u32, t as u32),
        );
        if nsplit > 1 {
            g.dispatch(
                ModelKernel::GmAttnCombine,
                &[o.buf(), po.buf(), pml.buf()],
                &[nh as u32, nkv as u32, nsplit as u32, hd as u32],
                (nh as u32, t as u32),
            );
        }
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
        let full = cfg.layers.iter().filter(|k| **k == LayerKind::Full).count();
        let lin = cfg.num_layers() - full;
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
        let (conv, rec) = cfg.state_sizes();
        let (conv_bytes, rec_bytes) = ((slots * conv * 4) as u64, (slots * rec * 4) as u64);
        let tab = rope_table(cfg, max_pos);
        let tab_global = cfg.gemma().map(|gm| {
            let d = gm.global_head_dim as f32;
            let inv: Vec<f32> = (0..gm.global_head_dim / 2)
                .map(|i| 1.0 / ((gm.global_rope_theta as f32).powf(2.0 * i as f32 / d) * gm.rope_factors[i]))
                .collect();
            rope_table_of(&inv, max_pos)
        });
        self.gpu.g().checked("allocating the sequence state", |g| {
            let conv = (0..lin).map(|_| g.rec.dev.storage("conv-state", conv_bytes)).collect();
            let rec = (0..lin).map(|_| g.rec.dev.storage("deltanet-state", rec_bytes)).collect();
            let rope = g.rec.dev.upload("rope", bytemuck::cast_slice(&tab));
            let rope_global = tab_global.as_ref().map(|t| g.rec.dev.upload("rope-global", bytemuck::cast_slice(t)));
            let rope_draft = cfg
                .draft_inv_freq()
                .map(|f| g.rec.dev.upload("rope-draft", bytemuck::cast_slice(&rope_table_of(f, max_pos))));
            // (a buffer of a few bytes without DeltaNet layers)
            let scratch = g.rec.dev.storage("slot-scratch", (rec_bytes / slots as u64).max(16));
            let n = (MAX_CHECKPOINTS * ck_runs.max(1)) as u64;
            let ck_conv =
                (0..lin).map(|_| g.rec.dev.storage("conv-checkpoints", conv_bytes / slots as u64 * n)).collect();
            let ck_rec =
                (0..lin).map(|_| g.rec.dev.storage("deltanet-checkpoints", rec_bytes / slots as u64 * n)).collect();
            let ck_runs = ck_runs.max(1);
            let q4 = cfg.qwen4().map(|q| {
                let (arena, nfull) = (max_pos as u64, cfg.kv_arenas());
                let ik = (0..nfull).map(|_| g.rec.dev.storage("indexer-keys", arena * q.idx_dim as u64 * 4)).collect();
                let pk = (0..nfull)
                    .map(|_| g.rec.dev.storage("indexer-pooled", (arena / q.ratio as u64 + 1) * q.idx_dim as u64 * 4))
                    .collect();
                let ple_conv = q.ple.as_ref().map(|p| {
                    let rows = ((p.conv_kernel - 1) * p.ngram) as u64;
                    g.rec.dev.storage("ple-conv-state", slots as u64 * rows * (q.hc * cfg.hidden_size) as u64 * 4)
                });
                let ple_ids =
                    (0..slots).map(|_| q.ple.as_ref().map_or(Vec::new(), |p| vec![p.eos; p.ngram - 1])).collect();
                let ple_ck = q.ple.as_ref().map(|p| {
                    let rows = ((p.conv_kernel - 1) * p.ngram) as u64;
                    g.rec.dev.storage("ple-checkpoints", n * rows * (q.hc * cfg.hidden_size) as u64 * 4)
                });
                let ple_ids_ck = vec![Vec::new(); n as usize];
                Q4Store { ik, pk, ple_conv, ple_ids, ple_ck, ple_ids_ck }
            });
            Ok(QwenStore {
                cfg: cfg.clone(),
                kv,
                conv,
                rec,
                rope,
                rope_global,
                rope_draft,
                scratch,
                ck_conv,
                ck_rec,
                ck_runs,
                max_pos,
                q4,
            })
        })
    }

    fn clear_slot(&mut self, store: &mut QwenStore, slot: u32) {
        let (conv, rec) = store.cfg.state_sizes();
        let (conv, rec) = (conv * 4, rec * 4);
        let mut g = self.gpu.g();
        for (bufs, n) in [(&store.conv, conv), (&store.rec, rec)] {
            let zeros = vec![0u8; n];
            for b in bufs {
                g.rec.dev.write(b, slot as u64 * n as u64, &zeros);
            }
        }
        if let (Some(q4), Some(q)) = (&mut store.q4, store.cfg.qwen4())
            && let (Some(buf), Some(p)) = (&q4.ple_conv, q.ple.as_ref())
        {
            let n = (p.conv_kernel - 1) * p.ngram * q.hc * store.cfg.hidden_size * 4;
            g.rec.dev.write(buf, slot as u64 * n as u64, &vec![0u8; n]);
            q4.ple_ids[slot as usize] = vec![p.eos; p.ngram - 1];
        }
    }

    fn copy_slot(&mut self, store: &mut QwenStore, src: u32, dst: u32) {
        let (conv, rec) = store.cfg.state_sizes();
        let (conv, rec) = ((conv * 4) as u64, (rec * 4) as u64);
        let mut g = self.gpu.g();
        for (bufs, n) in [(&store.conv, conv), (&store.rec, rec)] {
            for b in bufs {
                g.rec.dev.copy(b, src as u64 * n, &store.scratch, 0, n);
                g.rec.dev.copy(&store.scratch, 0, b, dst as u64 * n, n);
            }
        }
        if let (Some(q4), Some(q)) = (&mut store.q4, store.cfg.qwen4())
            && let (Some(buf), Some(p)) = (&q4.ple_conv, q.ple.as_ref())
        {
            let n = ((p.conv_kernel - 1) * p.ngram * q.hc * store.cfg.hidden_size * 4) as u64;
            g.rec.dev.copy(buf, src as u64 * n, &store.scratch, 0, n);
            g.rec.dev.copy(&store.scratch, 0, buf, dst as u64 * n, n);
            q4.ple_ids[dst as usize] = q4.ple_ids[src as usize].clone();
        }
    }

    fn restore_checkpoint(&mut self, store: &mut QwenStore, slot: u32, run: usize, row: usize) {
        assert!(run < store.ck_runs && row < MAX_CHECKPOINTS, "a checkpoint the store keeps");
        let row = run * MAX_CHECKPOINTS + row;
        if let (Some(q4), Some(q)) = (&mut store.q4, store.cfg.qwen4())
            && let (Some(buf), Some(ck), Some(p)) = (&q4.ple_conv, &q4.ple_ck, q.ple.as_ref())
        {
            let n = ((p.conv_kernel - 1) * p.ngram * q.hc * store.cfg.hidden_size * 4) as u64;
            self.gpu.g().rec.dev.copy(ck, row as u64 * n, buf, slot as u64 * n, n);
            q4.ple_ids[slot as usize] = q4.ple_ids_ck[row].clone();
        }
        let (conv, rec) = store.cfg.state_sizes();
        let (conv, rec) = ((conv * 4) as u64, (rec * 4) as u64);
        let mut g = self.gpu.g();
        for (cks, bufs, n) in [(&store.ck_conv, &store.conv, conv), (&store.ck_rec, &store.rec, rec)] {
            for (ck, b) in cks.iter().zip(bufs) {
                g.rec.dev.copy(ck, row as u64 * n, b, slot as u64 * n, n);
            }
        }
    }

    fn windowed_kv(&self) -> bool {
        self.window_kv
    }

    fn copy_kv_page(&mut self, store: &mut QwenStore, src: u32, dst: u32, window: bool) {
        self.gpu.copy_page(&mut store.kv, src, dst, window);
        if window {
            return;
        }
        if let (Some(q4), Some(q)) = (&store.q4, store.cfg.qwen4()) {
            // (the indexer's keys of the page, and the pooled keys of its groups, through the KV's scratch page)
            let mut g = self.gpu.g();
            for (bufs, n) in
                [(&q4.ik, (PAGE * q.idx_dim * 4) as u64), (&q4.pk, (PAGE / q.ratio * q.idx_dim * 4) as u64)]
            {
                for b in bufs {
                    g.rec.dev.copy(b, src as u64 * n, &store.scratch, 0, n);
                    g.rec.dev.copy(&store.scratch, 0, b, dst as u64 * n, n);
                }
            }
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
        self.run_list = runs.iter().map(|r| (r[0] as usize, r[1] as usize, r[2])).collect();
        self.pass_ids = pass.meta.ids.clone();
        self.pass_pos = pass.meta.pos.clone();
        self.ckrows = if pass.ckpt { MAX_CHECKPOINTS } else { 0 };
        self.runs = runs.len();
        self.longest_run = runs.iter().map(|r| r[1] as usize).max().unwrap_or(0);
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
        let runs = self.runs as u32;
        assert!(self.ckrows == 0 || self.runs <= store.ck_runs, "more runs than the store keeps checkpoints of");
        let mut g = self.gpu.g();
        let (rows_meta, runs_meta) = (g.meta_buf(MetaBuf::QwRows), g.meta_buf(MetaBuf::QwRuns));
        let (conv_st, rec_st) = (&store.conv[lin], &store.rec[lin]);
        let cgroups = cd.div_ceil(256) as u32;

        let x = g.tensor(t, cd);
        g.dispatch(
            ModelKernel::QwConv,
            &[x.buf(), qkv.buf(), conv_st, vector(&w.conv), &rows_meta, &store.ck_conv[lin]],
            &[cd as u32, kern as u32, self.ckrows as u32, MAX_CHECKPOINTS as u32],
            (cgroups, t as u32),
        );
        g.dispatch(
            ModelKernel::QwConvState,
            &[conv_st, qkv.buf(), &runs_meta],
            &[cd as u32, kern as u32],
            (cgroups, runs),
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
            &[nv as u32, nk as u32, tiled, cd as u32, (2 * nk * dk) as u32, self.ckrows as u32, MAX_CHECKPOINTS as u32],
            ((nv * (128 / cols)) as u32, runs),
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
        let case = AttentionCase {
            family: AttentionFamily::Qwen35 { gated },
            rows: t,
            hd,
            g: nh / nkv,
            kv_f16: store.kv.f16,
            matrices: self.coop_attention,
        };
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
            kv_dim: nkv * hd,
            first_key,
            window: 0,
            scale,
            runs: self.runs,
        };
        match case.plan(&g.caps, &g.tuning) {
            AttentionPlan::Coop => {
                attention::coop(&mut g, &call, hd);
                return o;
            }
            AttentionPlan::Msl(k) => {
                attention::simdgroup(&mut g, &call, k);
                return o;
            }
            AttentionPlan::Tile => {
                attention::tile(&mut g, &call, hd, store.kv.f16);
                return o;
            }
            AttentionPlan::Split => {}
        }
        // Split the keys when the rows alone give few workgroups (decode), into spans of at
        // least `Tuning::attn_min_span` keys.
        let sg = g.caps.subgroups;
        let target_wgs = if sg { super::shaders::SG_WGS } else { 256 };
        let keys = g.pass.max_pos + 1;
        let (nsplit, span) = split_keys(keys, nkv, t, target_wgs, g.tuning.attn_min_span);
        let (po, pml) = if nsplit > 1 {
            (g.tensor(t * nh * nsplit, hd), g.tensor(t * nh * nsplit, 2))
        } else {
            (g.tensor(1, 1), g.tensor(1, 1))
        };
        // (a run's rows in groups of up to `rmax`, as even as they go, which read the keys and
        // values once)
        let gh = nh / nkv;
        let rmax = super::shaders::attention_rows(gh, hd, sg, g.caps.max_workgroup_storage);
        let n = self.longest_run.max(1);
        let r = n.div_ceil(n.div_ceil(rmax));
        let cpr = n.div_ceil(r);
        let runs = g.meta_buf(MetaBuf::QwRuns);
        g.dispatch(
            ModelKernel::QwAttention { g: gh, hd, f16: store.kv.f16, r, sg },
            &[o.buf(), qo.buf(), &kc, &vc, q.buf(), &rows, &pages, po.buf(), pml.buf(), &runs],
            &[
                nh as u32,
                nkv as u32,
                nsplit as u32,
                scale.to_bits(),
                span as u32,
                first_key as u32,
                cpr as u32,
                gated as u32,
            ],
            ((nkv * nsplit) as u32, (self.runs * cpr) as u32),
        );
        if nsplit > 1 {
            g.dispatch(
                ModelKernel::QwAttnCombine,
                &[o.buf(), po.buf(), pml.buf(), q.buf()],
                &[nh as u32, nkv as u32, nsplit as u32, hd as u32, gated as u32],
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

impl GemmaOps for QwenGpu {
    fn load_lookup(&mut self, t: &TensorRef) -> Result<Weight> {
        self.gpu.load_lookup(t)
    }
    fn lookup(&mut self, table: &Weight) -> Tensor {
        self.gpu.lookup(table)
    }
    fn gelu_mul_cols(&mut self, a: &mut Tensor, p: &Tensor, off: usize) {
        self.gpu.gelu_mul_cols(a, p, off)
    }
    fn add_normed_rmsnorm(&mut self, x: &mut Tensor, d: &Tensor, wd: &Weight, w: &Weight, eps: f32) -> Tensor {
        self.gpu.add_norm(x, d, wd, 1.0, w, 1.0, eps)
    }
    fn gemma_tail(
        &mut self,
        x: &mut Tensor,
        m: &Tensor,
        e: &Tensor,
        ws: (&Weight, &Weight, &Weight),
        scale: f32,
        next: Option<&Weight>,
        eps: f32,
    ) -> Option<Tensor> {
        self.gpu.gemma_tail(x, m, e, ws, scale, next, eps)
    }
    fn add_normed_scaled(
        &mut self,
        x: &mut Tensor,
        d: &Tensor,
        wd: &Weight,
        scale: f32,
        next: Option<&Weight>,
        eps: f32,
    ) -> Option<Tensor> {
        self.gpu.add_norm_scale(x, d, wd, scale, next, eps)
    }
    fn mlp_gelu_glu(&mut self, x: &Tensor, gate_up: &Weight, down: &Weight) -> Tensor {
        self.gpu.mlp_gelu_glu(x, gate_up, down)
    }
    fn attention(
        &mut self,
        store: &mut QwenStore,
        layer: usize,
        spec: &AttnSpec,
        q: &Tensor,
        k: &Tensor,
        v: Option<&Tensor>,
        q_norm: &Weight,
        k_norm: &Weight,
    ) -> Tensor {
        self.attend(store, layer, spec, q, q_norm, Some((k, v, k_norm)))
    }
    fn store_kv(
        &mut self,
        store: &mut QwenStore,
        layer: usize,
        spec: &AttnSpec,
        k: &Tensor,
        v: Option<&Tensor>,
        k_norm: &Weight,
    ) {
        // (`attend`'s preparation without query heads: its K and V workgroups alone, the
        // queries' bindings filled by what they do not read)
        let c = &store.cfg;
        let &AttnSpec { kv_heads: nkv, head_dim: hd, global_rope, .. } = spec;
        let rope = match (&store.rope_global, global_rope) {
            (Some(tab), true) => (tab, c.gemma().map_or(0, |g| g.global_head_dim / 2)),
            _ => (&store.rope, c.rotary_dim / 2),
        };
        let mut g = self.gpu.g();
        assert!(g.pass.max_pos < store.max_pos, "position beyond the RoPE table");
        let (rows, _) = kv_meta(&g, &store.kv, layer);
        let (kc, vc) = (store.kv.k[layer].clone(), store.kv.v[layer].clone());
        let none = g.tensor(1, 1);
        g.dispatch(
            ModelKernel::GmPrep { f16: store.kv.f16 },
            &[
                none.buf(),
                &kc,
                &vc,
                k.buf(),
                k.buf(),
                v.unwrap_or(k).buf(),
                vector(k_norm),
                vector(k_norm),
                rope.0,
                &rows,
            ],
            &[
                0,
                nkv as u32,
                hd as u32,
                c.rms_norm_eps.to_bits(),
                rope.1 as u32,
                store.max_pos as u32,
                store.kv.dim(layer) as u32,
                v.is_some() as u32,
            ],
            (nkv as u32, k.rows as u32),
        );
    }
    fn attention_shared(
        &mut self,
        store: &mut QwenStore,
        layer: usize,
        spec: &AttnSpec,
        q: &Tensor,
        q_norm: &Weight,
    ) -> Tensor {
        self.attend(store, layer, spec, q, q_norm, None)
    }
}
