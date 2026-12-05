//! What the GPU can do ([`DeviceCaps`], detected by the device layer, `dev`), how the
//! kernels are compiled for it ([`CompileSettings`]) and the measured choices they are run
//! with on it ([`Tuning`]). Nothing here depends on wgpu.

use crate::kinds::{GEMVM_MAX_T, GemmKind, Gemv};

/// GPU vendors the tuning distinguishes (PCI vendor ids; Apple's on Metal).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vendor {
    Amd,
    Apple,
    Intel,
    Nvidia,
    Other,
}

/// How the GPU is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Api {
    /// Vulkan through wgpu.
    Vulkan,
    /// Metal through wgpu.
    Metal,
    /// Metal without wgpu (`dev::metal`, `OPOKAY_DEVICE=metal`).
    MetalDirect,
    /// WebGPU in a browser (wasm32).
    WebGpu,
    /// Another wgpu backend.
    Other,
}

impl Api {
    pub fn is_metal(self) -> bool {
        matches!(self, Api::Metal | Api::MetalDirect)
    }

    pub fn is_webgpu(self) -> bool {
        matches!(self, Api::WebGpu)
    }
}

impl std::fmt::Display for Api {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Api::Vulkan => "vulkan",
            Api::Metal => "metal",
            Api::MetalDirect => "metal (direct)",
            Api::WebGpu => "webgpu",
            Api::Other => "other",
        })
    }
}

/// What kind of device the GPU is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Integrated,
    Discrete,
    /// A software rasterizer (lavapipe, llvmpipe).
    Software,
    Other,
}

/// Features of the device the kernels depend on.
#[derive(Debug, Clone)]
pub struct DeviceCaps {
    /// The adapter's name, e.g. `AMD Radeon 780M Graphics (RADV PHOENIX)`.
    pub name: String,
    /// How the device is reached.
    pub api: Api,
    pub vendor: Vendor,
    /// Integrated (sharing the host's memory), discrete or software.
    pub kind: DeviceKind,
    /// `shader-f16`.
    pub f16: bool,
    /// Subgroups of at least 32 lanes: the multi-row and integer GEMVs, the split
    /// attention and `add_norm_sg` reduce within 32 lanes with shuffles.
    pub subgroups: bool,
    /// Cooperative matrices for the `Coop` GEMM (see `coop_size`).
    pub coop: bool,
    /// The shader compiler may reassociate float arithmetic and contract it into FMAs
    /// (Metal through wgpu: it leaves `MTLCompileOptions` at their defaults and offers no
    /// way to turn it off). Kernels that must agree to the bit then may not.
    pub fast_math: bool,
    /// Kernels in Metal Shading Language (`msl`): through wgpu's passthrough, or compiled
    /// directly.
    pub msl: bool,
    /// Their size: 16 (16x16x16, f16 operands and f32 accumulators: matrix cores on
    /// Vulkan) or 8 (8x8x8 in f32: Metal's simdgroup matrices); 0 without.
    pub coop_size: u32,
    /// Timestamp queries (`OPOKAY_PROFILE=2`).
    pub timestamps: bool,
    pub max_workgroup_storage: u32,
}

/// Choices that depend on the device's speeds rather than its features: when to submit,
/// which kernel a pass size takes, how attention is split. The values are measured on a
/// Radeon 780M (the comments at their uses give the figures); [`Tuning::for_device`] is
/// where other devices get their own once measured.
#[derive(Debug, Clone)]
pub struct Tuning {
    /// Matmul FLOPs recorded before the commands are submitted. On APUs compute jobs run
    /// on the graphics ring, where the kernel resets the GPU if one job runs for ~2 s
    /// (observed with a 448-token prefill in one submission) and long jobs also stall the
    /// desktop. A 2B decode step is ~5 GFLOP. Smaller intervals measured on the 780M
    /// (HISTORY 8.106): prefill of 512 rows +1.6-2% on Gemma 4 E4B and +0.7% on 26B-A4B
    /// from 8 GFLOP down to 2, none on Qwen3.5 9B or at 4,096 rows, decode the same. Apple
    /// keeps 32 GFLOP (not measured).
    pub submit_flops: f64,
    /// A dense MLP's gate/up GEMM ends with the GLU and the rounding for the down GEMM
    /// (`ops::mlp_glu`; `OPOKAY_GLU_FUSE=0` turns it off).
    pub glu_fuse: bool,
    /// Prefill attention on cooperative matrices, or Apple's simdgroup matrices, where the
    /// device has them (`OPOKAY_ATTN_COOP=0` turns it off, to compare with the other kernels).
    pub matrix_attention: bool,
    /// Dispatches of a small pass recorded before it is first submitted (about one layer):
    /// the GPU then runs while the host records the rest. 2B GGUF decode 44.0 -> 44.8 tok/s.
    pub early_submit_dispatches: usize,
    /// Rows up to which a pass is small enough to be submitted early: decode and
    /// verification passes, whose recording would otherwise wait for the GPU.
    pub early_submit_max_rows: usize,
    /// Rows up to which a pass runs as integer GEMVs (when the handle's `Gemv` has them)
    /// rather than the prefill GEMM, with the int16 (or f16) and the int8 GEMM: reading the
    /// weights two or three times costs less than a GEMM tile. Measured on a 780M, ms per
    /// pass, GEMVs against the int16 / int8 GEMM: 2B Q4_K_M 17 rows 50 / 79 / 59, 32 rows
    /// 73 / 82 / 61, 48 rows 108 / 119 / 83, 64 rows 142 / 122 / 83; 8B 17 rows
    /// 147 / 290 / 260, 32 rows 212 / 295 / 263, 48 rows 318 / 396 / 292, 64 rows
    /// 423 / 402 / 292. (With the f32 GEMM, asked for as the reference, only up to 16.)
    pub gemv_int_max_rows: usize,
    pub gemv_int8_max_rows: usize,
    /// Passes of 17 rows up to this many run as two multi-row f32 GEMVs rather than the
    /// 64-row-tile GEMM: measured on the 2B, two GEMVs win up to about 20 rows (17 rows:
    /// 101 vs 140 ms; 24 rows: 149 vs 142 ms).
    pub multi_split_max_rows: usize,
    /// Weight rows per 32-lane group in the multi-row f32 GEMV.
    pub gemvm_rows: usize,
    /// f32 passes of up to 16 rows take `gemv_f32` (one kernel family for every row
    /// count, a row's result the same whatever the pass) rather than `gemv1`, `gemvm`
    /// and the single-row GLU kernel.
    pub gemv_f32: bool,
    /// Weight rows per 32-lane group in `gemv_f32`.
    pub gemv_f32_rows: usize,
    /// The MSL kernels of Apple GPUs and their sizes (used where `DeviceCaps::msl`).
    pub apple: AppleTuning,
    /// Weight rows per 32-lane group in the integer GEMV: the loads of the activations are
    /// shared by more dot products, and a single row's rounding (done per workgroup) by
    /// more weights. Measured on a 780M with 1 / 2 / 4 / 8 weight rows, ms per pass: 2B
    /// Q4_K_M 8 rows 33.3 / 26.0 / 26.0 / 28.9, 8B 8 rows 107.9 / 76.6 / 74.4 / 81.3,
    /// 16 rows 185 / 116 / 109 / 180; single-row decode in tok/s with 1 / 4 / 8: 2B Q4_K_M
    /// 44.1 / 44.6 / 43.6, 0.8B Q2_K 166 / 188 / 184.
    pub gemvi_rows: usize,
    /// The fewest keys of a span of the decode attention of qwen35 and Gemma 4 (`row_span`), a
    /// multiple of 32: a row's keys go to one workgroup per KV head and span. 256 on the 780M;
    /// on an M2 that left 4 workgroups a layer at 512 keys, and 64 takes 4.7 ms off a token of
    /// Gemma 4 E4B there (HISTORY 8.96).
    pub attn_min_span: usize,
    /// The prefill GEMM and the kernels of passes of up to 16 rows when the caller does
    /// not choose.
    pub gemm: GemmKind,
    pub gemv: Gemv,
}

/// The MSL kernels of Apple GPUs (`msl`), and their sizes. They run where the device
/// takes MSL (`DeviceCaps::msl`) and the switch is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppleTuning {
    /// `rmsnorm` and `add_norm` in MSL (`msl::small`).
    pub msl_small: bool,
    /// Passes of up to 16 rows on `msl::gemv2` (for the formats it reads), in place of
    /// `gemv_f32`.
    pub gemv2: bool,
    /// The most rows gemv2 takes in its scalar kernel; more go to simdgroup matrices (M2,
    /// 2B Q4_K_M, 2 rows: scalar 26.2 ms, matrices 34.7). Q4_0's kernels have their own
    /// (`msl::gemv2`).
    pub gemv2_scalar_max: usize,
    /// Weight tiles of 8 rows a simdgroup of gemv2's matrix kernel takes, for passes of
    /// up to 8 and up to 16 rows (16 rows with 4: 1470 ms, registers spill). Even and at
    /// least 2: with `glu` half are gate rows, half up rows.
    pub gemv2_tiles: [usize; 2],
    /// Rows a gemv2 dispatch takes at most; more go to further dispatches.
    pub gemv2_max_rows: usize,
    /// On the WGSL matrix GEMM (`gemm_coop8`), a rest of at most this many rows past the
    /// last whole 64-row tile goes to gemv2 (M2, 2B Q4_K_M, ms: a tile 166, gemv2 16 rows
    /// 56, 8 rows 35).
    pub gemv2_tail_rows: usize,
    /// The matrix GEMM (`GemmKind::Coop`, `CoopF16`) on `msl::gemm` in place of
    /// `gemm_coop8`.
    pub gemm_msl: bool,
    /// GLUs on `msl::gemm` store `act(gate) * up` themselves, in place of the product and
    /// `swiglu` / `gelu_glu` (HISTORY 8.99).
    pub gemm_glu: bool,
    /// A two-stage head's exact logits of its candidates on gemv2's gather kernel, in place
    /// of the host's dot products (HISTORY 8.100).
    pub gather_head: bool,
    /// Gemma 4's attention of rows that see at most `attn_dec_keys` keys on `msl::decode`
    /// (`attn_dec_heads` query heads and `attn_dec_sgs` simdgroups a threadgroup), in place of
    /// the split kernel (M2, E4B, decode at 480 keys: 4 / 8 / 16 simdgroups 4.7-7.8 / 3.6-5.6 /
    /// 4.0-5.2 ms a token, the split kernel 4.6-6.2; more heads a threadgroup were slower;
    /// HISTORY 8.103).
    pub attn_dec: bool,
    pub attn_dec_keys: usize,
    pub attn_dec_heads: usize,
    pub attn_dec_sgs: usize,
    /// The prefill attention of qwen35 (head size 256, f16 KV) on `msl::attn` in place of
    /// the per-row kernel.
    pub attn_msl: bool,
    /// Rows of a tile an `msl::attn` threadgroup takes (8, 16 or 32), and at most how many
    /// query heads (M2, 0.8B, 16,384 tokens: 1 head and 16 rows 3.70 s, 2 and 16 3.81, 4 and 8
    /// 3.71, 1 and 32 3.71; HISTORY 8.93).
    pub attn_msl_rows: usize,
    pub attn_msl_heads: usize,
}

impl Default for AppleTuning {
    fn default() -> Self {
        AppleTuning {
            msl_small: false,
            gemv2: false,
            gemv2_scalar_max: 2,
            gemv2_tiles: [4, 2],
            gemv2_max_rows: 16,
            gemv2_tail_rows: 40,
            gemm_msl: false,
            gemm_glu: false,
            gather_head: false,
            attn_dec: false,
            attn_dec_keys: 1024,
            attn_dec_heads: 1,
            attn_dec_sgs: 8,
            attn_msl: false,
            attn_msl_rows: 16,
            attn_msl_heads: 1,
        }
    }
}

impl Tuning {
    /// The values measured on a Radeon 780M.
    fn radeon_780m() -> Self {
        Tuning {
            submit_flops: 4e9,
            glu_fuse: true,
            matrix_attention: true,
            early_submit_dispatches: 12,
            early_submit_max_rows: 16,
            gemv_int_max_rows: 48,
            gemv_int8_max_rows: 24,
            multi_split_max_rows: 20,
            gemvm_rows: 2,
            gemv_f32: false,
            gemv_f32_rows: 2,
            apple: AppleTuning::default(),
            gemvi_rows: 4,
            attn_min_span: 256,
            // (Qwen3.8-27B Q4_K_M, 512 rows: int8 92.0 tok/s, int16 59.6, coop 39.7; PPL on the
            // corpus 5.5182 against 5.5142, llama.cpp 5.5196. HISTORY 8.12)
            gemm: GemmKind::Int8,
            gemv: Gemv::INT16,
        }
    }

    /// The tuning for `caps`. Only the 780M is measured: every device starts from its
    /// values, which other devices (Apple GPUs on Metal, discrete AMD GPUs) replace here
    /// as they are measured.
    pub fn for_device(caps: &DeviceCaps) -> Self {
        let mut t = Tuning::radeon_780m();
        // WebGPU has no push constants (they are passed as a uniform buffer), no
        // integer dot product and, in practice, no subgroup size we can rely on:
        // every matrix product is f32. There is no APU watchdog either, so one
        // submission per token is both safe and cheaper than splitting it.
        if caps.api.is_webgpu() {
            t.gemm = GemmKind::F32;
            t.gemv = Gemv::F32;
            t.gemv_f32 = false;
            t.submit_flops = f64::INFINITY;
            t.early_submit_dispatches = usize::MAX;
            return t;
        }
        // (by vendor, not backend: an AMD GPU in an Intel Mac would keep the integer
        // kernels on Metal, unmeasured)
        if caps.vendor == Vendor::Apple {
            t.submit_flops = 32e9;
            // Apple GPUs have no integer dot product: `dot4I8Packed` is four multiplies
            // and the byte extractions, and the integer kernels lose to the f32 ones
            // (M2, 2B Q4_K_M, ms per pass of 1 / 4 / 16 / 256 rows: integer 48 / 382 /
            // 3450 / 39900, f32 30 / 56 / 305 / 1681).
            t.gemm = GemmKind::F32;
            t.gemv = Gemv::F32;
            t.gemv_f32 = true;
            // (M2, 2B Q4_K_M, ms per pass of 1 / 2 / 4 / 8 / 16 rows: gemv_f32 22.5 / 28.2 /
            // 40.9 / 59.4 / 140, gemv2 21.1 / 26.4 / 34.0 / 34.9 / 55.8; gemv2 is checked
            // at start, `Gpu::gemv2_rows_agree`. 32 / 64 / 256 rows: `gemm_coop8` 161 / 166
            // / 648, MSL f32 tiles about 78 / 136 / 536; llama.cpp, f16 tiles, 71 / 140 / 515)
            t.apple = AppleTuning {
                msl_small: true,
                gemv2: true,
                gemm_msl: true,
                gemm_glu: true,
                gather_head: true,
                attn_dec: true,
                attn_msl: true,
                ..t.apple
            };
            t.attn_min_span = 64;
            if caps.coop_size == 8 {
                // The 8x8 matrix GEMM in f32: 2.1x the f32 GEMM (256 rows 1744 -> 809 ms),
                // and a whole 64-row tile (32 rows: 197 ms) costs less than two 16-row
                // f32 GEMVs (17 rows: 246 ms), so passes of more than 16 rows take it.
                // With `msl::gemm` the tiles are f16 (the weights and the activations
                // rounded to half, the sums f32), as llama.cpp's: the time is the matrix
                // multiplies', and half operands take 11% less (M2, 512 rows, Q4_0
                // 20480x2560: 21.9 -> 19.5 ms, 1.23 -> 1.37 T MAC/s; without the multiplies
                // 5.3 ms. HISTORY 8.97). `--gemm coop` keeps f32 tiles.
                t.gemm = GemmKind::CoopF16;
                t.multi_split_max_rows = GEMVM_MAX_T;
            }
        }
        t
    }

    /// Rows up to which a pass runs as GEMVs of up to 16 rows each with `gemm` as the
    /// prefill GEMM.
    pub(crate) fn gemv_max_rows(&self, gemm: GemmKind) -> usize {
        match gemm {
            GemmKind::F32 => GEMVM_MAX_T,
            GemmKind::Int8 => self.gemv_int8_max_rows,
            GemmKind::Coop | GemmKind::CoopF16 | GemmKind::Int16 => self.gemv_int_max_rows,
        }
    }
}

/// The safety code naga and wgpu add to every kernel, where the kernels do without it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompileSettings {
    /// naga's counter on every loop against infinite loops. It keeps the compilers from
    /// unrolling loops: on Metal private arrays indexed by the loop (the f32 GEMM's
    /// accumulators) then live in memory, and the 256-row f32 pass of the 2B took 15.4 s
    /// instead of 1.7 s on an M2. On a 780M without it, ms per pass of the 2B: int16 256
    /// rows 477 -> 465, f32 9 / 16 rows 57.4 / 111.7 -> 46.7 / 101.4; the document
    /// bench 47.9 -> 49.2 tok/s. The kernels' loops all end (their bounds are shapes).
    pub loop_bounding: bool,
    /// Zeroing workgroup memory on entry. Every kernel writes its workgroup memory before
    /// reading it; on Metal naga zeroes it from one lane per workgroup (32 KiB in
    /// `gemvm16`, an 8-row f32 pass of the 2B 1.8 s instead of 0.17 s on an M2). (No
    /// difference measured on a 780M, so Vulkan keeps it.)
    pub zero_workgroup_memory: bool,
}

impl CompileSettings {
    /// No loop counters anywhere; workgroup memory zeroed except on Metal.
    pub(crate) fn for_device(caps: &DeviceCaps) -> Self {
        CompileSettings { loop_bounding: false, zero_workgroup_memory: !caps.api.is_metal() }
    }
}

/// What the environment asks of the backend, read once: the device, and diagnostics.
/// Their reports (`OPOKAY_PROFILE`, `OPOKAY_COMPILE_LOG`) go to stderr directly: they were
/// asked for by name, and a log filter set for warnings must not hide them. Warnings go
/// through `tracing`.
#[derive(Debug, Clone, Default)]
pub(crate) struct Environment {
    /// `OPOKAY_PROFILE=1`: time recording vs. waiting; `=2`: per-kernel GPU time too.
    pub profile: Option<u8>,
    /// `OPOKAY_COMPILE_LOG`: kernel compilations and their times.
    pub compile_log: bool,
    /// `OPOKAY_SOFTWARE_GPU=1`: accept a software adapter (lavapipe in CI).
    pub software: bool,
    /// `OPOKAY_DEVICE=metal` (macOS): Metal directly, without wgpu.
    #[cfg(target_os = "macos")]
    pub metal_direct: bool,
    /// `OPOKAY_GLU_FUSE=0`: the gate/up GEMM does not end with the GLU.
    pub glu_fuse_off: bool,
    /// `OPOKAY_ATTN_COOP=0`: no prefill attention on matrix units.
    pub matrix_attention_off: bool,
    /// `OPOKAY_SUBMIT_FLOPS=4e9`: the submission interval, to measure it.
    pub submit_flops: Option<f64>,
    pub ablation: Ablation,
}

impl Environment {
    pub(crate) fn read() -> Self {
        let var = |name: &str| std::env::var(name).ok();
        let ablate = var("OPOKAY_ABLATE").unwrap_or_default();
        Environment {
            profile: var("OPOKAY_PROFILE").map(|v| if v == "2" { 2 } else { 1 }),
            compile_log: std::env::var_os("OPOKAY_COMPILE_LOG").is_some(),
            software: std::env::var_os("OPOKAY_SOFTWARE_GPU").is_some_and(|v| v == "1"),
            #[cfg(target_os = "macos")]
            metal_direct: var("OPOKAY_DEVICE").is_some_and(|v| v == "metal"),
            glu_fuse_off: var("OPOKAY_GLU_FUSE").is_some_and(|v| v == "0"),
            matrix_attention_off: var("OPOKAY_ATTN_COOP").is_some_and(|v| v == "0"),
            submit_flops: var("OPOKAY_SUBMIT_FLOPS").and_then(|v| v.parse().ok()),
            ablation: Ablation::parse(&ablate),
        }
    }

    /// `tuning` with what the environment sets over it.
    pub(crate) fn tune(&self, mut tuning: Tuning) -> Tuning {
        if self.glu_fuse_off {
            tuning.glu_fuse = false;
        }
        if self.matrix_attention_off {
            tuning.matrix_attention = false;
        }
        if let Some(flops) = self.submit_flops {
            tuning.submit_flops = flops;
        }
        tuning
    }
}

/// `OPOKAY_ABLATE=a,b,...` (measurement only): dispatches whose label (kernel name, and
/// `NxK` for a matrix product) start with one of these are not recorded, so that the
/// wall-clock time without them can be measured; `OPOKAY_ABLATE=only:a,b,...` keeps only
/// those. The results are wrong.
#[derive(Debug, Clone, Default)]
pub(crate) struct Ablation {
    only: bool,
    prefixes: Vec<String>,
}

impl Ablation {
    fn parse(spec: &str) -> Self {
        let (only, list) = spec.strip_prefix("only:").map_or((false, spec), |rest| (true, rest));
        Ablation { only, prefixes: list.split(',').filter(|s| !s.is_empty()).map(str::to_owned).collect() }
    }

    /// Whether the dispatch labelled `label` is left out (the label is built only if some
    /// prefix is set).
    pub(crate) fn skips(&self, label: impl FnOnce() -> String) -> bool {
        if self.prefixes.is_empty() {
            return false;
        }
        let label = label();
        self.prefixes.iter().any(|p| label.starts_with(p.as_str())) != self.only
    }
}
