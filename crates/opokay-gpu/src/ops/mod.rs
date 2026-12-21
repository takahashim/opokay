//! The model's operations on the GPU (`GpuBackend`'s methods forward here).

mod matmul;
mod moe;

pub use moe::MoeArgs;

use anyhow::Result;
use opokay_core::{PAGE, PassMeta, TensorRef};

use crate::commands::grid;
use crate::kernels::{AddNormKind, KernelId};
use crate::{Buf, Format, Gpu, Kv, KvLayer, MetaBuf, Tensor, Weight, plan};

/// Workgroups per row in the first argmax stage (stage 2 is one 64-wide workgroup).
pub(crate) const ARGMAX_SLICES: usize = 64;

/// Rows of logits one argmax dispatch handles (one per stream of a pass, or the rows of
/// a speculative verification); more are done in batches.
pub(crate) const ARGMAX_ROWS: usize = 512;

/// Columns `add_norm_sg` keeps in registers (16 per lane of its 256); wider rows take the
/// plain `add_norm`.
pub(crate) const ADD_NORM_SG_MAX_COLS: usize = 16 * 256;

impl Gpu {
    /// The API, the device and what the kernels could use of it (a report of a slow run
    /// then says which paths it took).
    pub(crate) fn name(&self) -> String {
        let c = &self.caps;
        let mut features = Vec::new();
        if c.f16 {
            features.push("f16".to_string());
        }
        if c.subgroups {
            features.push("subgroups".to_string());
        }
        if c.coop {
            features.push(format!("matrix cores {0}x{0}", c.coop_size));
        }
        let features =
            if features.is_empty() { "none of f16, subgroups, matrix cores".to_string() } else { features.join(", ") };
        format!("{}: {} ({features})", c.api, c.name)
    }

    pub(crate) fn new_kv(&mut self, layers: &[KvLayer], f16: bool) -> Result<Kv> {
        let elem = if f16 { 2 } else { 4 };
        let size = |l: &KvLayer| (l.pages * PAGE * l.dim * elem) as u64;
        for l in layers {
            anyhow::ensure!(!f16 || l.dim.is_multiple_of(2), "an f16 KV needs an even kv_dim");
            anyhow::ensure!(size(l) <= self.rec.dev.max_binding(), "KV arena too large per layer");
        }
        let k = layers.iter().map(|l| self.rec.dev.storage("k", size(l))).collect();
        let v = layers.iter().map(|l| self.rec.dev.storage("v", size(l))).collect();
        let widest = layers.iter().map(|l| l.dim).max().unwrap_or(0);
        let scratch = self.rec.dev.storage("kv-page-scratch", (PAGE * widest.max(1) * elem) as u64);
        Ok(Kv { k, v, layers: layers.to_vec(), f16, scratch })
    }

    pub(crate) fn copy_page(&mut self, kv: &mut Kv, src: u32, dst: u32, window: bool) {
        let elem = if kv.f16 { 2 } else { 4 };
        for (l, (k, v)) in kv.layers.iter().zip(kv.k.iter().zip(&kv.v)) {
            if l.window != window {
                continue;
            }
            let bytes = (PAGE * l.dim * elem) as u64;
            for b in [k, v] {
                self.rec.dev.copy(b, src as u64 * bytes, &kv.scratch, 0, bytes);
                self.rec.dev.copy(&kv.scratch, 0, b, dst as u64 * bytes, bytes);
            }
        }
    }

    pub(crate) fn begin_pass(&mut self, pass: &PassMeta) {
        let rows = pass.ids.len();
        self.pass.ids.clone_from(&pass.ids);
        let meta: Vec<[u32; 4]> = (0..rows).map(|i| [pass.pos[i], pass.kv_slot[i], pass.pt_off[i], 0]).collect();
        self.upload_ordered(MetaBuf::Ids, bytemuck::cast_slice(&pass.ids));
        self.upload_ordered(MetaBuf::Rows, bytemuck::cast_slice(&meta));
        self.upload_ordered(MetaBuf::Pages, bytemuck::cast_slice(&pass.pages));
        if pass.wpages.is_empty() {
            // (none from an earlier pass either: a layer that asks for them is then told so)
            self.pass.meta[MetaBuf::WRows as usize] = None;
            self.pass.meta[MetaBuf::WPages as usize] = None;
        } else {
            let meta: Vec<[u32; 4]> = (0..rows).map(|i| [pass.pos[i], pass.wkv_slot[i], pass.pt_off[i], 0]).collect();
            self.upload_ordered(MetaBuf::WRows, bytemuck::cast_slice(&meta));
            self.upload_ordered(MetaBuf::WPages, bytemuck::cast_slice(&pass.wpages));
        }
        // Tiles: runs of consecutive positions of one sequence, at most 32 rows each.
        let mut tiles: Vec<[u32; 4]> = Vec::new();
        for i in 0..rows {
            let joins = tiles.last().is_some_and(|t: &[u32; 4]| {
                let (r0, n) = (t[0] as usize, t[1] as usize);
                n < plan::ATTN_TILE_ROWS && pass.pt_off[r0] == pass.pt_off[i] && pass.pos[r0] + n as u32 == pass.pos[i]
            });
            match tiles.last_mut() {
                Some(t) if joins => t[1] += 1,
                _ => tiles.push([i as u32, 1, 0, 0]),
            }
        }
        self.upload_ordered(MetaBuf::Tiles, bytemuck::cast_slice(&tiles));
        self.pass.tiles = tiles.len();
        self.pass.rows = rows;
        self.rec.begin_pass(rows);
        self.pass.max_pos = pass.pos.iter().copied().max().unwrap_or(0) as usize;
    }

    pub(crate) fn embed(&mut self, table: &Weight) -> Tensor {
        if let Weight::EmbeddingHost { t } = table {
            return self.host_rows(t, true);
        }
        let Weight::Embedding { table, h, fmt } = table else { panic!("embed needs the embedding table") };
        let y = self.tensor(self.pass.rows, *h);
        let ids = self.meta_buf(MetaBuf::Ids);
        match fmt {
            // The Q4_K table is bound twice (nibbles and headers), as the matrix kernels do.
            Format::Q4K => {
                self.dispatch(
                    KernelId::EmbedQ4k,
                    &[y.buf(), &ids, table, table],
                    &[*h as u32, *h as u32],
                    (self.pass.rows as u32, 1),
                );
            }
            _ => {
                self.dispatch(KernelId::Embed, &[y.buf(), table, &ids], &[*h as u32], (self.pass.rows as u32, 1));
            }
        }
        y
    }

    /// The pass's rows of a table left in the file: decoded here and uploaded (a 512-row pass
    /// of Gemma 4 E4B's per-layer inputs is 22 MB).
    pub(crate) fn lookup(&mut self, table: &Weight) -> Tensor {
        let Weight::Lookup { t } = table else { panic!("lookup needs a lookup table") };
        self.host_rows(t, false)
    }

    /// The pass's rows of a table in the file, decoded on the host (and `bf16`: rounded to
    /// bf16) and copied to a tensor.
    fn host_rows(&mut self, t: &TensorRef, bf16: bool) -> Tensor {
        let h = t.shape[1];
        let mut rows = Vec::with_capacity(self.pass.rows * h);
        for &id in &self.pass.ids {
            rows.extend_from_slice(&t.row_f32(id as usize));
        }
        if bf16 {
            for v in &mut rows {
                *v = opokay_core::bf16::bf16_to_f32(opokay_core::bf16::f32_to_bf16(*v));
            }
        }
        self.host_tensor(self.pass.rows, h, &rows)
    }

    /// `data` (`rows` rows of `cols` values) copied to a new tensor, in order with the commands
    /// recorded so far.
    pub(crate) fn host_tensor(&mut self, rows: usize, cols: usize, data: &[f32]) -> Tensor {
        assert_eq!(data.len(), rows * cols);
        let y = self.tensor(rows, cols);
        self.upload_ordered(MetaBuf::Lookup, bytemuck::cast_slice(data));
        let src = self.meta_buf(MetaBuf::Lookup);
        self.rec.dev.copy(&src, 0, y.buf(), 0, (data.len() * 4) as u64);
        y
    }

    pub(crate) fn gelu_mul_cols(&mut self, a: &mut Tensor, p: &Tensor, off: usize) {
        assert!(a.rows == p.rows && off + a.cols <= p.cols, "per-layer inputs of another shape");
        let total = a.rows * a.cols;
        let ab = a.buf().clone();
        self.dispatch(
            KernelId::GeluMulCols,
            &[&ab, p.buf()],
            &[a.cols as u32, total as u32, p.cols as u32, off as u32],
            grid(total.div_ceil(256) as u32),
        );
    }

    pub(crate) fn rmsnorm(&mut self, x: &Tensor, w: &Weight, offset: f32, eps: f32) -> Tensor {
        let Weight::Vector(wb) = w else { panic!("rmsnorm weight must be a vector") };
        let y = self.tensor(x.rows, x.cols);
        let msl = plan::msl_small(&self.caps, &self.tuning) && x.cols.is_multiple_of(4);
        self.dispatch(
            KernelId::RmsNorm { msl },
            &[y.buf(), x.buf(), wb],
            &[x.cols as u32, offset.to_bits(), eps.to_bits()],
            (x.rows as u32, 1),
        );
        y
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_norm(
        &mut self,
        x: &mut Tensor,
        delta: &Tensor,
        post_w: &Weight,
        post_offset: f32,
        pre_w: &Weight,
        pre_offset: f32,
        eps: f32,
    ) -> Tensor {
        let (Weight::Vector(w1), Weight::Vector(w2)) = (post_w, pre_w) else { panic!("norm weights") };
        assert_eq!((x.rows, x.cols), (delta.rows, delta.cols));
        let h = self.tensor(x.rows, x.cols);
        let xb = x.buf().clone();
        // (the subgroup kernel holds a row in registers, which bounds its width)
        let kind = if plan::msl_small(&self.caps, &self.tuning) && x.cols.is_multiple_of(4) {
            AddNormKind::Msl
        } else if self.caps.subgroups && x.cols <= ADD_NORM_SG_MAX_COLS {
            AddNormKind::Subgroup
        } else {
            AddNormKind::Plain
        };
        self.dispatch(
            KernelId::AddNorm(kind),
            &[h.buf(), &xb, delta.buf(), w1, w2],
            &[x.cols as u32, post_offset.to_bits(), pre_offset.to_bits(), eps.to_bits()],
            (x.rows as u32, 1),
        );
        h
    }

    /// `x = (x + rmsnorm(d, w)) * scale` and with `next` returns `rmsnorm(x, next)` (weights
    /// `1 + w`): one kernel on Apple GPUs (`msl_small`), else rmsnorm, add, scale and rmsnorm.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_norm_scale(
        &mut self,
        x: &mut Tensor,
        d: &Tensor,
        w: &Weight,
        scale: f32,
        next: Option<&Weight>,
        eps: f32,
    ) -> Option<Tensor> {
        if !(plan::msl_small(&self.caps, &self.tuning) && x.cols.is_multiple_of(4)) {
            let dn = self.rmsnorm(d, w, 1.0, eps);
            self.add_assign(x, &dn);
            if scale != 1.0 {
                self.scale(x, scale);
            }
            return next.map(|nw| self.rmsnorm(x, nw, 1.0, eps));
        }
        let Weight::Vector(w1) = w else { panic!("norm weights") };
        assert_eq!((x.rows, x.cols), (d.rows, d.cols));
        let (h, w2) = match next {
            Some(Weight::Vector(nw)) => (self.tensor(x.rows, x.cols), nw.clone()),
            Some(_) => panic!("norm weights"),
            // (bound but not used)
            None => (self.tensor(1, 4), w1.clone()),
        };
        let xb = x.buf().clone();
        self.dispatch(
            KernelId::AddNormScale,
            &[h.buf(), &xb, d.buf(), w1, &w2],
            &[x.cols as u32, 1f32.to_bits(), 1f32.to_bits(), eps.to_bits(), scale.to_bits(), u32::from(next.is_some())],
            (x.rows as u32, 1),
        );
        next.map(|_| h)
    }

    /// Whether rows of `cols` take the row-in-registers norms (`Norm2`, `AddThenNorm`,
    /// `GemmaTail`): subgroups, at most `ADD_NORM_SG_MAX_COLS`, not the MSL path.
    pub(crate) fn fused_norms(&self, cols: usize) -> bool {
        self.caps.subgroups && cols <= ADD_NORM_SG_MAX_COLS && !plan::msl_small(&self.caps, &self.tuning)
    }

    /// `(rmsnorm(x, w1), rmsnorm(x, w2))` with weights `1 + w`.
    pub(crate) fn norm2(&mut self, x: &Tensor, w1: &Weight, w2: &Weight, eps: f32) -> (Tensor, Tensor) {
        if !self.fused_norms(x.cols) {
            return (self.rmsnorm(x, w1, 1.0, eps), self.rmsnorm(x, w2, 1.0, eps));
        }
        let (Weight::Vector(a), Weight::Vector(b)) = (w1, w2) else { panic!("norm weights") };
        let (y1, y2) = (self.tensor(x.rows, x.cols), self.tensor(x.rows, x.cols));
        self.dispatch(
            KernelId::Norm2,
            &[y1.buf(), y2.buf(), x.buf(), a, b],
            &[x.cols as u32, eps.to_bits()],
            (x.rows as u32, 1),
        );
        (y1, y2)
    }

    /// `x += d`, then `rmsnorm(x, w)` (weight `1 + w`).
    pub(crate) fn add_then_norm(&mut self, x: &mut Tensor, d: &Tensor, w: &Weight, eps: f32) -> Tensor {
        if !self.fused_norms(x.cols) {
            self.add_assign(x, d);
            return self.rmsnorm(x, w, 1.0, eps);
        }
        let Weight::Vector(wb) = w else { panic!("norm weights") };
        assert_eq!((x.rows, x.cols), (d.rows, d.cols));
        let h = self.tensor(x.rows, x.cols);
        let xb = x.buf().clone();
        self.dispatch(
            KernelId::AddThenNorm,
            &[h.buf(), &xb, d.buf(), wb],
            &[x.cols as u32, eps.to_bits()],
            (x.rows as u32, 1),
        );
        h
    }

    /// The end of a Gemma 4 layer (`shaders::gemma_tail`): `x = (x + rmsnorm(rmsnorm(m, wm) +
    /// rmsnorm(e, we), wp)) * scale`, and with `next` its rmsnorm for the next layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemma_tail(
        &mut self,
        x: &mut Tensor,
        m: &Tensor,
        e: &Tensor,
        (wm, we, wp): (&Weight, &Weight, &Weight),
        scale: f32,
        next: Option<&Weight>,
        eps: f32,
    ) -> Option<Tensor> {
        if !self.fused_norms(x.cols) {
            let mut mn = self.rmsnorm(m, wm, 1.0, eps);
            let en = self.rmsnorm(e, we, 1.0, eps);
            self.add_assign(&mut mn, &en);
            let f = self.rmsnorm(&mn, wp, 1.0, eps);
            self.add_assign(x, &f);
            if scale != 1.0 {
                self.scale(x, scale);
            }
            return next.map(|w| self.rmsnorm(x, w, 1.0, eps));
        }
        let vecs = [wm, we, wp].map(|w| match w {
            Weight::Vector(b) => b.clone(),
            _ => panic!("norm weights"),
        });
        let wn = match next {
            Some(Weight::Vector(b)) => b.clone(),
            Some(_) => panic!("norm weights"),
            None => vecs[0].clone(),
        };
        let n = self.tensor(if next.is_some() { x.rows } else { 1 }, x.cols);
        let xb = x.buf().clone();
        self.dispatch(
            KernelId::GemmaTail,
            &[n.buf(), &xb, m.buf(), e.buf(), &vecs[0], &vecs[1], &vecs[2], &wn],
            &[x.cols as u32, eps.to_bits(), scale.to_bits(), next.is_some() as u32],
            (x.rows as u32, 1),
        );
        next.map(|_| n)
    }

    pub(crate) fn add_assign(&mut self, a: &mut Tensor, b: &Tensor) {
        let total = a.rows * a.cols;
        assert_eq!(total, b.rows * b.cols);
        let (ab, bb) = (a.buf().clone(), b.buf().clone());
        self.dispatch(KernelId::Add, &[&ab, &bb], &[total as u32], grid(total.div_ceil(256) as u32));
    }

    /// `x += b` on every row (`b`: a vector of `x`'s width).
    pub(crate) fn add_bias(&mut self, x: &mut Tensor, b: &Weight) {
        let total = x.rows * x.cols;
        let (xb, bb) = (
            x.buf().clone(),
            match b {
                Weight::Vector(v) => v.clone(),
                _ => panic!("expected a vector weight"),
            },
        );
        assert_eq!(bb.size() as usize, x.cols * 4, "a bias of the tensor's width");
        self.dispatch(KernelId::Add, &[&xb, &bb], &[total as u32, x.cols as u32], grid(total.div_ceil(256) as u32));
    }

    /// `x *= s`.
    pub(crate) fn scale(&mut self, x: &mut Tensor, s: f32) {
        let total = x.rows * x.cols;
        let xb = x.buf().clone();
        self.dispatch(KernelId::Scale, &[&xb], &[total as u32, s.to_bits()], grid(total.div_ceil(256) as u32));
    }

    pub(crate) fn select_rows(&mut self, x: &Tensor, rows: &[usize]) -> Tensor {
        let y = self.tensor(rows.len(), x.cols);
        let bytes = (x.cols * 4) as u64;
        let (src, dst) = (x.buf().clone(), y.buf().clone());
        // Copy runs of consecutive rows at once.
        let mut i = 0;
        while i < rows.len() {
            let mut j = i + 1;
            while j < rows.len() && rows[j] == rows[j - 1] + 1 {
                j += 1;
            }
            self.rec.dev.copy(&src, rows[i] as u64 * bytes, &dst, i as u64 * bytes, (j - i) as u64 * bytes);
            i = j;
        }
        y
    }

    pub(crate) fn concat_rows(&mut self, xs: &[&Tensor]) -> Tensor {
        let cols = xs.first().map_or(0, |x| x.cols);
        assert!(xs.iter().all(|x| x.cols == cols), "rows of one width");
        let y = self.tensor(xs.iter().map(|x| x.rows).sum(), cols);
        let bytes = (cols * 4) as u64;
        let mut at = 0u64;
        for x in xs {
            self.rec.dev.copy(x.buf(), 0, y.buf(), at * bytes, x.rows as u64 * bytes);
            at += x.rows as u64;
        }
        y
    }

    // The synchronous read-backs (native; the browser awaits `read_async` instead).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn argmax_rows(&mut self, logits: &Tensor) -> Vec<u32> {
        self.argmax_prob_rows(logits).into_iter().map(|(i, _)| i).collect()
    }

    // (`&mut`: reading back submits the recorded work)
    #[allow(clippy::wrong_self_convention)]
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn to_host(&mut self, x: &Tensor) -> Vec<f32> {
        let size = (x.rows * x.cols * 4) as u64;
        let b = self.rec.read(x.buf(), 0, size);
        bytemuck::cast_slice(&b).to_vec()
    }

    /// `to_host` of two tensors after one wait (copied side by side first).
    #[allow(clippy::wrong_self_convention)]
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn to_host2(&mut self, a: &Tensor, b: &Tensor) -> (Vec<f32>, Vec<f32>) {
        let (na, nb) = (a.rows * a.cols, b.rows * b.cols);
        let c = self.tensor(1, na + nb);
        let (ab, bb, cb) = (a.buf().clone(), b.buf().clone(), c.buf().clone());
        self.rec.dev.copy(&ab, 0, &cb, 0, (na * 4) as u64);
        self.rec.dev.copy(&bb, 0, &cb, (na * 4) as u64, (nb * 4) as u64);
        let v = self.to_host(&c);
        (v[..na].to_vec(), v[na..].to_vec())
    }

    /// Greedy token and its softmax probability for every row (two-stage reduction).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn argmax_prob_rows(&mut self, logits: &Tensor) -> Vec<(u32, f32)> {
        if logits.rows > ARGMAX_ROWS {
            // More streams than one dispatch covers (--max-streams has no upper bound).
            let mut out = Vec::with_capacity(logits.rows);
            for start in (0..logits.rows).step_by(ARGMAX_ROWS) {
                let rows: Vec<usize> = (start..(start + ARGMAX_ROWS).min(logits.rows)).collect();
                let part = self.select_rows(logits, &rows);
                out.extend(self.argmax_prob_rows(&part));
            }
            return out;
        }
        let (out, size) = self.argmax_prob_pending(logits);
        let b = self.rec.read(&out, 0, size);
        parse_argmax(&b, logits.cols as u32)
    }

    /// Records the two argmax dispatches and returns the buffer to read (for the async
    /// read of the browser).
    pub(crate) fn argmax_prob_pending(&mut self, logits: &Tensor) -> (Buf, u64) {
        let (out, part) = (self.argmax_out.clone(), self.argmax_part.clone());
        let slice = logits.cols.div_ceil(ARGMAX_SLICES);
        self.dispatch(
            KernelId::Argmax1,
            &[&part, logits.buf()],
            &[logits.cols as u32, slice as u32],
            (ARGMAX_SLICES as u32, logits.rows as u32),
        );
        self.dispatch(KernelId::Argmax2, &[&out, &part], &[ARGMAX_SLICES as u32], (logits.rows as u32, 1));
        (out, (logits.rows * 8) as u64)
    }
}

/// The `(index, probability)` pairs of an argmax read-back.
pub(crate) fn parse_argmax(bytes: &[u8], cols: u32) -> Vec<(u32, f32)> {
    let v: &[u32] = bytemuck::cast_slice(bytes);
    // A row of only -inf or NaN keeps the kernel's "none" index; the CPU picks the
    // first element then, and an id beyond the vocabulary must not escape.
    v.as_chunks::<2>().0.iter().map(|&[i, x]| (if i < cols { i } else { 0 }, f32::from_bits(x))).collect()
}
