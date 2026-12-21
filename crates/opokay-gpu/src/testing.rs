//! Hooks for the integration tests (feature `test-hooks`): single ops on given data,
//! through the kernels the model uses.

use anyhow::Result;
use opokay_core::ggml::GgmlType;
use opokay_core::{PassMeta, Quant};

use crate::{Format, GemmKind, Gpu, GpuBackend, Tensor, Weight};

impl Gpu {
    /// A tensor of `rows` rows holding `data`.
    fn tensor_of(&mut self, rows: usize, data: &[f32]) -> Tensor {
        let t = self.tensor(rows, data.len() / rows);
        self.rec.dev.write(t.buf(), 0, bytemuck::cast_slice(data));
        t
    }
}

/// A kernel number of its own for each kernel the test hooks compile (bind groups are cached
/// by it), out of the way of the cache's.
#[cfg(not(target_arch = "wasm32"))]
fn debug_kernel_id() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX / 2);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl GpuBackend {
    /// Test hook: the GPU time of `reps` dispatches of the WGSL `src` (bindings: zeroed
    /// buffers of `sizes` bytes, read-only as `read_only` says), in seconds per dispatch.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn debug_time_wgsl(
        &mut self,
        src: &str,
        read_only: &[bool],
        sizes: &[u64],
        imm: &[u32],
        groups: (u32, u32),
        reps: usize,
    ) -> f64 {
        let mut g = self.g();
        let settings = g.kernels.settings();
        let mut k = g.rec.dev.compiler(settings).compile("debug", src, read_only);
        k.id = debug_kernel_id();
        let bufs: Vec<crate::Buf> = sizes.iter().map(|&n| g.rec.dev.storage("debug", n)).collect();
        let refs: Vec<&crate::Buf> = bufs.iter().collect();
        let mut im = [0u32; 8];
        im[..imm.len()].copy_from_slice(imm);
        g.rec.dev.dispatch(&k, &refs, &im, groups, None);
        g.rec.dev.read(refs[0], 0, 4);
        let t = web_time::Instant::now();
        for _ in 0..reps {
            g.rec.dev.dispatch(&k, &refs, &im, groups, None);
        }
        g.rec.dev.read(refs[0], 0, 4);
        t.elapsed().as_secs_f64() / reps as f64
    }

    /// Test hook: as [`Self::debug_time_wgsl`], on buffers holding `data`.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn debug_time_wgsl_data(
        &mut self,
        src: &str,
        read_only: &[bool],
        data: &[Vec<u8>],
        imm: &[u32],
        groups: (u32, u32),
        reps: usize,
    ) -> f64 {
        let mut g = self.g();
        let settings = g.kernels.settings();
        let mut k = g.rec.dev.compiler(settings).compile("debug", src, read_only);
        k.id = debug_kernel_id();
        let bufs: Vec<crate::Buf> = data.iter().map(|d| g.rec.dev.upload("debug", d)).collect();
        let refs: Vec<&crate::Buf> = bufs.iter().collect();
        let mut im = [0u32; 8];
        im[..imm.len()].copy_from_slice(imm);
        g.rec.dev.dispatch(&k, &refs, &im, groups, None);
        g.rec.dev.read(refs[0], 0, 4);
        let t = web_time::Instant::now();
        for _ in 0..reps {
            g.rec.dev.dispatch(&k, &refs, &im, groups, None);
        }
        g.rec.dev.read(refs[0], 0, 4);
        t.elapsed().as_secs_f64() / reps as f64
    }

    /// Test hook: one dispatch of the WGSL `src` on buffers holding `data` (read-only as
    /// `read_only` says); returns buffer 0 afterwards.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn debug_run_wgsl(&mut self, src: &str, read_only: &[bool], data: &[Vec<u8>], groups: (u32, u32)) -> Vec<u8> {
        let mut g = self.g();
        let settings = g.kernels.settings();
        let mut k = g.rec.dev.compiler(settings).compile("debug", src, read_only);
        k.id = debug_kernel_id();
        let bufs: Vec<crate::Buf> = data.iter().map(|d| g.rec.dev.upload("debug", d)).collect();
        let refs: Vec<&crate::Buf> = bufs.iter().collect();
        g.rec.dev.dispatch(&k, &refs, &[0; 8], groups, None);
        g.rec.dev.read(refs[0], 0, data[0].len() as u64)
    }

    /// Test hook: as [`Self::debug_run_wgsl`], with the immediates `imm`; returns every buffer
    /// afterwards, in the order given.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn debug_run_wgsl_imm(
        &mut self,
        src: &str,
        read_only: &[bool],
        data: &[Vec<u8>],
        imm: &[u32],
        groups: (u32, u32),
    ) -> Vec<Vec<u8>> {
        let mut g = self.g();
        let settings = g.kernels.settings();
        let mut k = g.rec.dev.compiler(settings).compile("debug", src, read_only);
        k.id = debug_kernel_id();
        let bufs: Vec<crate::Buf> = data.iter().map(|d| g.rec.dev.upload("debug", d)).collect();
        let refs: Vec<&crate::Buf> = bufs.iter().collect();
        let mut im = [0u32; 8];
        im[..imm.len()].copy_from_slice(imm);
        g.rec.dev.dispatch(&k, &refs, &im, groups, None);
        refs.iter().zip(data).map(|(b, d)| g.rec.dev.read(b, 0, d.len() as u64)).collect()
    }

    /// Whether the small per-row kernels run in MSL (`AppleTuning::msl_small`).
    pub fn set_msl_small(&self, on: bool) {
        self.g().tuning.apple.msl_small = on;
    }

    /// Whether the prefill GEMM rounds its operands (to f16 or to integers).
    #[doc(hidden)]
    pub fn gemm_uses_f16(&self) -> bool {
        self.g().gemm != GemmKind::F32
    }

    /// Test hook: `add_norm` of `x` and `delta` (`[rows, cols]` each) with the norm weights
    /// `w1` (post, offset `o1`) and `w2` (pre, offset `o2`). Returns `(x, h)` afterwards.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn debug_add_norm(
        &mut self,
        x: &[f32],
        delta: &[f32],
        rows: usize,
        cols: usize,
        (w1, o1): (&[f32], f32),
        (w2, o2): (&[f32], f32),
        eps: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut g = self.g();
        assert_eq!((x.len(), delta.len()), (rows * cols, rows * cols));
        let mut xt = g.tensor_of(rows, x);
        let dt = g.tensor_of(rows, delta);
        let w1 = Weight::Vector(g.rec.dev.upload("vector", bytemuck::cast_slice(w1)));
        let w2 = Weight::Vector(g.rec.dev.upload("vector", bytemuck::cast_slice(w2)));
        let h = g.add_norm(&mut xt, &dt, &w1, o1, &w2, o2, eps);
        (g.to_host(&xt), g.to_host(&h))
    }

    /// Test hook: `x = (x + rmsnorm(d, w)) * scale` and with `next` `rmsnorm(x, next)` (weights
    /// `1 + w`), by `add_norm_scale` and by its steps one by one (rmsnorm, add, scale, rmsnorm).
    /// Returns `(x, h)` of each.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn debug_add_norm_scale(
        &mut self,
        x: &[f32],
        d: &[f32],
        rows: usize,
        w: &[f32],
        scale: f32,
        next: Option<&[f32]>,
        eps: f32,
    ) -> ((Vec<f32>, Option<Vec<f32>>), (Vec<f32>, Option<Vec<f32>>)) {
        let mut g = self.g();
        let dt = g.tensor_of(rows, d);
        let w = Weight::Vector(g.rec.dev.upload("vector", bytemuck::cast_slice(w)));
        let nw = next.map(|n| Weight::Vector(g.rec.dev.upload("vector", bytemuck::cast_slice(n))));
        let mut xf = g.tensor_of(rows, x);
        let hf = g.add_norm_scale(&mut xf, &dt, &w, scale, nw.as_ref(), eps);
        let fused = (g.to_host(&xf), hf.map(|h| g.to_host(&h)));
        let mut xs = g.tensor_of(rows, x);
        let dn = g.rmsnorm(&dt, &w, 1.0, eps);
        g.add_assign(&mut xs, &dn);
        if scale != 1.0 {
            g.scale(&mut xs, scale);
        }
        let hs = nw.as_ref().map(|nw| g.rmsnorm(&xs, nw, 1.0, eps));
        let steps = (g.to_host(&xs), hs.map(|h| g.to_host(&h)));
        (fused, steps)
    }

    /// Test hook: `gelu(gate) * up` of `x · W^T` for `W` (rows `[gate | up]`) given as raw
    /// GGML blocks, as Gemma 4's MLP takes it.
    #[doc(hidden)]
    pub fn debug_matmul_ggml_gelu(
        &mut self,
        x: &[f32],
        t: usize,
        dtype: GgmlType,
        bytes: &[u8],
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        let gemv = self.gemv;
        let mut g = self.g();
        let w = Weight::Matrix(g.load_ggml(dtype, bytes, n, k).expect("a type with a GPU layout"));
        let xt = g.tensor_of(t, x);
        let y = g.matmul_glu(&xt, &w, gemv, crate::msl::GluAct::Gelu);
        g.to_host(&y)
    }

    /// Test hook: like `debug_matmul` for a matrix given as raw GGML blocks, kept in its
    /// GPU layout (Q8_0, Q4_0, Q2_K, Q3_K, Q4_K, Q6_K).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn debug_matmul_ggml(
        &mut self,
        x: &[f32],
        t: usize,
        dtype: GgmlType,
        bytes: &[u8],
        n: usize,
        k: usize,
        glu: bool,
    ) -> Vec<f32> {
        let gemv = self.gemv;
        let mut g = self.g();
        let w = Weight::Matrix(g.load_ggml(dtype, bytes, n, k).expect("a type with a GPU layout"));
        let xt = g.tensor_of(t, x);
        let y = if glu { g.matmul_glu(&xt, &w, gemv, crate::msl::GluAct::Silu) } else { g.matmul(&xt, &w, gemv) };
        g.to_host(&y)
    }

    /// Test hook: the seconds of `x [t, k] · W^T` for `W` in GGUF blocks of `dtype` (after one
    /// to warm up, the mean of `reps`, the input quantized in each).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn debug_matmul_ggml_timing(
        &mut self,
        x: &[f32],
        t: usize,
        dtype: GgmlType,
        bytes: &[u8],
        n: usize,
        k: usize,
        reps: usize,
    ) -> f64 {
        let gemv = self.gemv;
        let mut g = self.g();
        let w = Weight::Matrix(g.load_ggml(dtype, bytes, n, k).expect("a type with a GPU layout"));
        let xt = g.tensor_of(t, x);
        let y = g.matmul(&xt, &w, gemv);
        g.to_host(&y);
        let t0 = std::time::Instant::now();
        let mut y = y;
        for _ in 0..reps {
            y = g.matmul(&xt, &w, gemv);
        }
        g.to_host(&y);
        t0.elapsed().as_secs_f64() / reps as f64
    }

    /// Test hook: a mixture-of-experts layer (`ops::moe`) on `x [t, h]` with an f32 router
    /// `[experts + 1, h]` and expert matrices in GGUF blocks of `dtype`: `gate_up`
    /// `[experts * 2 ff, h]`, `down` `[experts * h, ff]`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn debug_moe(
        &mut self,
        x: &[f32],
        t: usize,
        router: &[f32],
        (gu_type, gate_up): (GgmlType, &[u8]),
        (down_type, down): (GgmlType, &[u8]),
        (experts, used, ff): (usize, usize, usize),
        shared: &[f32],
    ) -> Vec<f32> {
        let h = x.len() / t;
        let r = opokay_core::TensorRef::from_bytes(
            vec![experts + 1, h],
            GgmlType::F32,
            bytemuck::cast_slice(router).to_vec(),
        );
        let router = self.load_weight(&r, Quant::Bf16).unwrap();
        let gemv = self.gemv;
        let mut g = self.g();
        let gu = Weight::Matrix(g.load_ggml(gu_type, gate_up, experts * 2 * ff, h).expect("a GPU layout"));
        let dn = Weight::Matrix(g.load_ggml(down_type, down, experts * h, ff).expect("a GPU layout"));
        let (xt, st) = (g.tensor_of(t, x), g.tensor_of(t, shared));
        let w = crate::MoeArgs {
            router: &router,
            gate_up: &gu,
            down: &dn,
            experts,
            used,
            gelu: false,
            expert_scale: None,
            shared_gate: true,
        };
        let y = g.moe(&xt, &xt, &w, Some(&st), gemv);
        g.to_host(&y)
    }

    /// Test hook: Gemma 4's experts ([`GpuBackend::debug_moe`] with GELU, the router on
    /// `router_x` `[t, h]` and `[experts, h]`, a factor per expert, no shared expert).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn debug_moe_gemma(
        &mut self,
        x: &[f32],
        router_x: &[f32],
        t: usize,
        router: &[f32],
        (gu_type, gate_up): (GgmlType, &[u8]),
        (down_type, down): (GgmlType, &[u8]),
        (experts, used, ff): (usize, usize, usize),
        expert_scale: &[f32],
        reps: usize,
    ) -> Vec<f32> {
        let h = x.len() / t;
        let r =
            opokay_core::TensorRef::from_bytes(vec![experts, h], GgmlType::F32, bytemuck::cast_slice(router).to_vec());
        let router = self.load_weight(&r, Quant::Bf16).unwrap();
        let gemv = self.gemv;
        let mut g = self.g();
        let gu = Weight::Matrix(g.load_ggml(gu_type, gate_up, experts * 2 * ff, h).expect("a GPU layout"));
        let dn = Weight::Matrix(g.load_ggml(down_type, down, experts * h, ff).expect("a GPU layout"));
        let (xt, rt) = (g.tensor_of(t, x), g.tensor_of(t, router_x));
        let esc = g.rec.dev.upload("expert-scale", bytemuck::cast_slice(expert_scale));
        let w = crate::MoeArgs {
            router: &router,
            gate_up: &gu,
            down: &dn,
            experts,
            used,
            gelu: true,
            expert_scale: Some(&esc),
            shared_gate: false,
        };
        if reps == 0 {
            let y = g.moe(&xt, &rt, &w, None, gemv);
            return g.to_host(&y);
        }
        // (`reps` > 0: the seconds per layer, after one to warm up, as the only value)
        let y = g.moe(&xt, &rt, &w, None, gemv);
        g.to_host(&y);
        let t0 = std::time::Instant::now();
        let mut y = y;
        for _ in 0..reps {
            y = g.moe(&xt, &rt, &w, None, gemv);
        }
        g.to_host(&y);
        vec![(t0.elapsed().as_secs_f64() / reps as f64) as f32]
    }

    /// Test hook: `x [t, k] · W^T` (or `swiglu` of it with `glu`) for a bf16 matrix `W [n, k]`
    /// stored as `quant`, through the same kernels the model uses.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn debug_matmul(
        &mut self,
        x: &[f32],
        t: usize,
        w: &[u16],
        n: usize,
        k: usize,
        quant: Quant,
        glu: bool,
    ) -> Vec<f32> {
        let gemv = self.gemv;
        let mut g = self.g();
        let w = Weight::Matrix(g.load_matrix(w, n, k, quant).unwrap());
        let xt = g.tensor_of(t, x);
        let y = if glu { g.matmul_glu(&xt, &w, gemv, crate::msl::GluAct::Silu) } else { g.matmul(&xt, &w, gemv) };
        g.to_host(&y)
    }

    #[doc(hidden)]
    pub fn debug_argmax(&mut self, logits: &[f32], rows: usize) -> Vec<u32> {
        let mut g = self.g();
        let x = g.tensor_of(rows, logits);
        g.argmax_rows(&x)
    }

    #[doc(hidden)]
    pub fn debug_alloc(&mut self, size: u64) -> Result<()> {
        self.g().checked("allocating a test buffer", |g| {
            let _buf = g.rec.dev.storage("test", size);
            Ok(())
        })
    }

    /// Test hook: embedding rows `ids` from a `[V, h]` table stored as Q4_K (raw GGUF
    /// blocks) or bf16.
    #[doc(hidden)]
    pub fn debug_embed(&mut self, bytes: &[u8], dtype: GgmlType, h: usize, ids: &[u32]) -> Vec<f32> {
        let mut g = self.g();
        let table = match dtype {
            GgmlType::Q4K => {
                let q = opokay_core::layout::q4k_from_q4_k(bytes);
                Weight::Embedding { table: g.rec.dev.upload("embedding-q4k", &q.data), h, fmt: Format::Q4K }
            }
            GgmlType::Bf16 => Weight::Embedding { table: g.rec.dev.upload("embedding", bytes), h, fmt: Format::Bf16 },
            _ => panic!("debug_embed: Q4K or bf16 tables only"),
        };
        let pass = PassMeta {
            ids: ids.to_vec(),
            pos: vec![0; ids.len()],
            kv_slot: vec![0; ids.len()],
            pt_off: vec![0; ids.len()],
            ..PassMeta::default()
        };
        g.begin_pass(&pass);
        let y = g.embed(&table);
        g.to_host(&y)
    }

    /// Test hook: the rows `ids` of a `[V, h]` table of any type, taken from the file as an
    /// oversized embedding table is (`Weight::EmbeddingHost`).
    #[doc(hidden)]
    pub fn debug_embed_host(&mut self, bytes: &[u8], dtype: GgmlType, h: usize, ids: &[u32]) -> Vec<f32> {
        let rows = bytes.len() / dtype.bytes_for(h);
        let t = opokay_core::TensorRef::from_bytes(vec![rows, h], dtype, bytes.to_vec());
        let mut g = self.g();
        let table = Weight::EmbeddingHost { t };
        let pass = PassMeta {
            ids: ids.to_vec(),
            pos: vec![0; ids.len()],
            kv_slot: vec![0; ids.len()],
            pt_off: vec![0; ids.len()],
            ..PassMeta::default()
        };
        g.begin_pass(&pass);
        let y = g.embed(&table);
        g.to_host(&y)
    }

    #[doc(hidden)]
    pub fn max_buffer_size(&self) -> u64 {
        self.g().rec.dev.max_buffer()
    }
}
