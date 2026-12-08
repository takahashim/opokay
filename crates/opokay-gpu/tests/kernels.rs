//! Matmul kernels (every path: gemv1, gemvm2..8, gemm, glu) against a host reference
//! computed from the same quantized weights. Needs a GPU (Vulkan, or Metal on macOS):
//! `cargo test --release -p opokay-gpu --test kernels -- --ignored`
//! or a software one (lavapipe, as in CI; without 32-lane subgroups only the f32 decode
//! kernels and the prefill GEMMs run): `OPOKAY_SOFTWARE_GPU=1
//! VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json` in front.

use opokay_core::Quant;
use opokay_core::ggml::GgmlType;
use opokay_core::quant::{Q8_BLOCK, quantize_q4, quantize_q8};
use opokay_gpu::{GemmKind, Gemv, GpuBackend};

fn f32_to_bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

/// Deterministic pseudo-random values in [-1, 1).
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// The weights each format actually stores, dequantized.
fn dequant(w: &[u16], k: usize, quant: Quant) -> Vec<f32> {
    let bf = |x: u16| f32::from_bits((x as u32) << 16);
    match quant {
        Quant::Bf16 => w.iter().map(|&x| bf(x)).collect(),
        Quant::Q8 | Quant::Auto => {
            let q = quantize_q8(w, k);
            q.qs.iter().enumerate().map(|(i, &v)| v as f32 * q.scales[i / Q8_BLOCK].to_f32()).collect()
        }
        Quant::Q4 | Quant::Auto4 => {
            let q = quantize_q4(w, k);
            (0..w.len())
                .map(|i| {
                    let byte = q.qs[i / 2];
                    let nib = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
                    (nib as f32 - 8.0) * q.scales[i / Q8_BLOCK].to_f32()
                })
                .collect()
        }
        Quant::Q4K => {
            let x: Vec<f32> = w.iter().map(|&x| bf(x)).collect();
            opokay_core::ggml::dequantize(GgmlType::Q4K, &opokay_core::quantize::quantize_q4_k(&x), x.len())
        }
    }
}

fn reference(x: &[f32], t: usize, w: &[f32], n: usize, k: usize, glu: bool) -> Vec<f32> {
    let mut y = vec![0f32; t * n];
    for i in 0..t {
        for j in 0..n {
            y[i * n + j] = (0..k).map(|c| x[i * k + c] * w[j * k + c]).sum();
        }
    }
    if !glu {
        return y;
    }
    let h = n / 2;
    (0..t)
        .flat_map(|i| {
            let y = &y;
            (0..h).map(move |j| {
                let g = y[i * n + j];
                g / (1.0 + (-g).exp()) * y[i * n + h + j]
            })
        })
        .collect()
}

/// The prefill GEMM kinds this device has, and the error each may add to a product
/// relative to the largest output (operands rounded to f16, to 15 bits, to 7 bits).
fn gemm_kinds(gpu: &GpuBackend) -> Vec<(GemmKind, f32)> {
    let mut kinds = vec![(GemmKind::F32, 0.0), (GemmKind::Int16, 3e-3), (GemmKind::Int8, 3e-2)];
    if gpu.caps().coop {
        kinds.push((GemmKind::Coop, 3e-3)); // (the default where matrix cores exist)
        // (on Metal f16 tiles, rounding weights and activations; on Vulkan as `Coop`)
        kinds.push((GemmKind::CoopF16, 3e-3));
    }
    kinds
}

/// The kernels for up to 16 rows (`set_gemv`) and the error each may add.
const GEMV_KINDS: [(Option<usize>, f32); 3] = [(None, 0.0), (Some(2), 3e-3), (Some(1), 3e-2)];

/// The device for the experts' kernels, which are integer GEMVs on subgroup operations with no
/// other kernel to fall back on (none on lavapipe, whose subgroups are too narrow): `None`
/// (the test is skipped) where the device has no subgroups.
fn moe_gpu() -> Option<GpuBackend> {
    let gpu = GpuBackend::new().unwrap();
    if !gpu.caps().subgroups {
        eprintln!("skipped: {} has no subgroup operations, which the experts' GEMVs need", gpu.caps().name);
        return None;
    }
    Some(gpu)
}

/// The device the tests run on and what it supports (CI prints it with `--nocapture`).
/// The other tests skip what the device lacks; `OPOKAY_EXPECT_SUBGROUPS=1` makes their
/// absence an error instead, so a runner whose device lost them does not pass silently.
#[test]
#[ignore]
fn reports_the_device() {
    let gpu = GpuBackend::new().unwrap();
    let caps = gpu.caps();
    eprintln!("{caps:#?}\n{:#?}", gpu.tuning());
    if std::env::var_os("OPOKAY_EXPECT_SUBGROUPS").is_some_and(|v| v == "1") {
        assert!(caps.subgroups, "{}: no 32-lane subgroups, so the integer decode kernels went untested", caps.name);
    }
}

#[test]
#[ignore]
fn matmul_kernels_match_host() {
    let mut gpu = GpuBackend::new().unwrap();
    // K multiple of 512 (gemvm) and not (fallback); N a multiple of 64 (matrix-core GEMM)
    // and not (tile tails).
    for (n, k) in [(256, 1536), (200, 1536), (130, 320)] {
        let w: Vec<u16> = values(n * k, 7).iter().map(|&v| f32_to_bf16(v * 0.05)).collect();
        // (Q4_K, quantized at load, takes rows of whole blocks of 256)
        let quants = [Quant::Bf16, Quant::Q8, Quant::Q4, Quant::Q4K];
        for quant in quants.into_iter().filter(|&q| q != Quant::Q4K || k % 256 == 0) {
            let wd = dequant(&w, k, quant);
            // Up to 16 rows: the f32 GEMVs whatever the GEMM kind. Above: the GEMM, in
            // tiles of 32, 64 and 128 tokens.
            for t in [1, 2, 3, 5, 8, 12, 16, 20, 24, 40, 70, 150, 200] {
                for glu in [false, true] {
                    let x = values(t * k, 11 + t as u64);
                    let want = reference(&x, t, &wd, n, k, glu);
                    let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
                    // (GEMM kind, GEMV planes, tolerance): the pass uses one of the two.
                    let mut cases: Vec<(GemmKind, Option<usize>, f32)> = if t <= 16 {
                        GEMV_KINDS.iter().map(|&(v, tol)| (GemmKind::F32, v, tol)).collect()
                    } else {
                        gemm_kinds(&gpu).into_iter().map(|(g, tol)| (g, None, tol)).collect()
                    };
                    if t > 16 && t <= 48 {
                        // Several integer GEMVs in place of the GEMM.
                        cases.push((GemmKind::Int16, Some(2), 3e-3));
                    }
                    for (kind, gemv, tol) in cases {
                        gpu.set_gemm(kind);
                        gpu.set_gemv(Gemv { planes: gemv, single_f32: false });
                        let got = gpu.debug_matmul(&x, t, &w, n, k, quant, glu);
                        assert_eq!(got.len(), want.len());
                        let err = opokay_core::testing::max_abs_diff(&got, &want);
                        // bf16 weights have no integer form: the f16 or f32 kernels take them.
                        let tol = if t > 16 && quant == Quant::Bf16 && kind != GemmKind::F32 { 3e-3 } else { tol };
                        let tol = if quant == Quant::Bf16 && t <= 16 { 0.0 } else { tol };
                        let tol = tol.max(1e-4);
                        assert!(
                            err <= tol * scale.max(1.0),
                            "{quant:?} {kind:?} {gemv:?} n={n} k={k} t={t} glu={glu}: err {err} (scale {scale})"
                        );
                    }
                }
            }
        }
    }
}

/// `add_norm` against the host: `x += norm(delta) * (o1 + w1)`, then
/// `h = norm(x) * (o2 + w2)`. Widths up to 4096 take the subgroup kernel where there is
/// one, wider rows (and every width without subgroups) the plain one.
#[test]
#[ignore]
fn add_norm_matches_host() {
    let mut gpu = GpuBackend::new().unwrap();
    let (o1, o2, eps) = (1.0f32, 1.0f32, 1e-6f32);
    let norm = |v: &[f32]| 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32 + eps).sqrt();
    for cols in [64, 1000, 2560, 4096, 4352, 6000] {
        for rows in [1, 3] {
            let x = values(rows * cols, cols as u64);
            let d = values(rows * cols, cols as u64 + 1);
            let (w1, w2) = (values(cols, 3), values(cols, 4));
            let (gx, gh) = gpu.debug_add_norm(&x, &d, rows, cols, (&w1, o1), (&w2, o2), eps);
            for r in 0..rows {
                let row = r * cols..(r + 1) * cols;
                let r1 = norm(&d[row.clone()]);
                let wx: Vec<f32> = (0..cols).map(|i| x[r * cols + i] + (o1 + w1[i]) * (d[r * cols + i] * r1)).collect();
                let r2 = norm(&wx);
                for i in 0..cols {
                    let wh = (o2 + w2[i]) * (wx[i] * r2);
                    let (ex, eh) = ((gx[r * cols + i] - wx[i]).abs(), (gh[r * cols + i] - wh).abs());
                    assert!(ex <= 1e-4 * wx[i].abs().max(1.0), "x cols={cols} row {r} [{i}]");
                    assert!(eh <= 1e-4 * wh.abs().max(1.0), "h cols={cols} row {r} [{i}]");
                }
            }
        }
    }
}

/// `add_norm_scale` (the ends of a Gemma 4 layer: `x = (x + rmsnorm(d, w)) * scale`, then the
/// next layer's norm) against the host, and the same bits as its steps one by one.
#[test]
#[ignore]
fn add_norm_scale_matches_its_steps() {
    let mut gpu = GpuBackend::new().unwrap();
    let eps = 1e-6f32;
    let norm = |v: &[f32]| 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32 + eps).sqrt();
    for cols in [64, 2560, 4352] {
        for (scale, next) in [(1.0f32, false), (0.37, true), (1.0, true), (0.5, false)] {
            let rows = 3;
            let x = values(rows * cols, cols as u64 + 7);
            let d = values(rows * cols, cols as u64 + 8);
            let (w, nw) = (values(cols, 5), values(cols, 6));
            let ((fx, fh), (sx, sh)) = gpu.debug_add_norm_scale(&x, &d, rows, &w, scale, next.then_some(&nw[..]), eps);
            assert_eq!(fh.is_some(), next);
            let what = format!("cols={cols} scale={scale} next={next}");
            let same = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
            assert_eq!(same(&fx, &sx), fx.len(), "x {what}: not the steps' bits");
            if let (Some(fh), Some(sh)) = (&fh, &sh) {
                assert_eq!(same(fh, sh), fh.len(), "h {what}: not the steps' bits");
            }
            for r in 0..rows {
                let row = r * cols..(r + 1) * cols;
                let r1 = norm(&d[row.clone()]);
                let wx: Vec<f32> =
                    (0..cols).map(|i| (x[r * cols + i] + (1.0 + w[i]) * (d[r * cols + i] * r1)) * scale).collect();
                let r2 = norm(&wx);
                for i in 0..cols {
                    let ex = (fx[r * cols + i] - wx[i]).abs();
                    assert!(ex <= 1e-4 * wx[i].abs().max(1.0), "x {what} row {r} [{i}]");
                    if let Some(fh) = &fh {
                        let wh = (1.0 + nw[i]) * (wx[i] * r2);
                        assert!((fh[r * cols + i] - wh).abs() <= 1e-4 * wh.abs().max(1.0), "h {what} row {r} [{i}]");
                    }
                }
            }
        }
    }
}

/// Random but valid GGML blocks for an `[n, k]` matrix of type `t` (scales kept small so
/// the products stay in a sane range).
fn ggml_blocks(t: GgmlType, n: usize, k: usize, seed: u64) -> Vec<u8> {
    let (e, b) = t.block();
    let blocks = n * k / e;
    let mut out: Vec<u8> = values(blocks * b, seed).iter().map(|v| ((v + 1.0) * 127.5) as u8).collect();
    let f16b = |v: f32| half::f16::from_f32(v).to_le_bytes();
    for i in 0..blocks {
        let blk = &mut out[i * b..(i + 1) * b];
        match t {
            GgmlType::Q4K | GgmlType::Q5K => {
                blk[0..2].copy_from_slice(&f16b(0.002));
                blk[2..4].copy_from_slice(&f16b(0.001));
            }
            GgmlType::Q6K => blk[208..210].copy_from_slice(&f16b(0.0005)),
            GgmlType::Iq4Xs => blk[0..2].copy_from_slice(&f16b(0.0002)),
            GgmlType::Iq3Xxs => blk[0..2].copy_from_slice(&f16b(0.0004)),
            GgmlType::Iq3S => blk[0..2].copy_from_slice(&f16b(0.0004)),
            GgmlType::Iq2S => blk[0..2].copy_from_slice(&f16b(0.0006)),
            GgmlType::Q3K => blk[108..110].copy_from_slice(&f16b(0.0015)),
            GgmlType::Q2K => {
                blk[80..82].copy_from_slice(&f16b(0.003));
                blk[82..84].copy_from_slice(&f16b(0.002));
            }
            GgmlType::Q8_0 => blk[0..2].copy_from_slice(&f16b(0.0004)),
            GgmlType::Q4_0 => blk[0..2].copy_from_slice(&f16b(0.006)),
            _ => unreachable!(),
        }
    }
    out
}

#[test]
#[ignore]
fn ggml_matmul_kernels_match_host() {
    let mut gpu = GpuBackend::new().unwrap();
    let mut not_finite: Vec<String> = Vec::new();
    // K a multiple of 256 (K-quant super-blocks); K = 4096 and 8192 pad the per-16 scale
    // rows, K = 8192 and 16384 the Q4_K header rows.
    // (K = 1120: 35 blocks of 32, not whole steps of the integer GEMM's 4 blocks)
    for (n, k) in [(256, 1536), (200, 1536), (128, 8192), (64, 4096), (64, 16384), (96, 1120)] {
        let types = [
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Iq4Xs,
            GgmlType::Iq3Xxs,
            GgmlType::Iq3S,
            GgmlType::Iq2S,
            GgmlType::Q6K,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
        ];
        for dtype in types {
            if k % dtype.block().0 != 0 {
                continue;
            }
            let bytes = ggml_blocks(dtype, n, k, 3);
            let wd = opokay_core::ggml::dequantize(dtype, &bytes, n * k);
            for t in [1, 2, 3, 5, 8, 16, 20, 40, 70, 150] {
                for glu in [false, true] {
                    let x = values(t * k, 21 + t as u64);
                    let want = reference(&x, t, &wd, n, k, glu);
                    let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
                    let mut cases: Vec<(GemmKind, Option<usize>, f32)> = if t <= 16 {
                        GEMV_KINDS.iter().map(|&(v, tol)| (GemmKind::F32, v, tol)).collect()
                    } else {
                        gemm_kinds(&gpu).into_iter().map(|(g, tol)| (g, None, tol)).collect()
                    };
                    if t > 16 && t <= 48 {
                        // Several integer GEMVs in place of the GEMM.
                        cases.push((GemmKind::Int16, Some(2), 3e-3));
                    }
                    for (kind, gemv, tol) in cases {
                        gpu.set_gemm(kind);
                        gpu.set_gemv(Gemv { planes: gemv, single_f32: false });
                        let got = gpu.debug_matmul_ggml(&x, t, dtype, &bytes, n, k, glu);
                        // (`f32::max` below drops a NaN)
                        let nans = got.iter().filter(|v| !v.is_finite()).count();
                        if nans > 0 {
                            not_finite.push(format!("{dtype:?} {kind:?} {gemv:?} n={n} k={k} t={t} glu={glu}: {nans}"));
                            continue;
                        }
                        let err = opokay_core::testing::max_abs_diff(&got, &want);
                        // Q4_K/Q6_K scales are rounded to f16 on the GPU (~5e-4 relative).
                        let tol = tol.max(1e-3);
                        assert!(
                            err <= tol * scale.max(1.0),
                            "{dtype:?} {kind:?} {gemv:?} n={n} k={k} t={t} glu={glu}: err {err} (scale {scale})"
                        );
                    }
                }
            }
        }
    }
    assert!(not_finite.is_empty(), "values not finite:\n{}", not_finite.join("\n"));
}

/// `gelu(gate) * up` of a fused gate/up matrix (Gemma 4's MLP: on Apple GPUs stored by the
/// GEMM itself for passes of more than 16 rows) against the host.
#[test]
#[ignore]
fn gelu_glu_matches_host() {
    let mut gpu = GpuBackend::new().unwrap();
    let (n, k) = (256, 1536);
    for dtype in [GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::Q4K] {
        let bytes = ggml_blocks(dtype, n, k, 5);
        let wd = opokay_core::ggml::dequantize(dtype, &bytes, n * k);
        for t in [1, 3, 5, 16, 20, 70, 150] {
            let x = values(t * k, 41 + t as u64);
            let y = reference(&x, t, &wd, n, k, false);
            let h = n / 2;
            let want: Vec<f32> = (0..t * h)
                .map(|idx| {
                    let (i, j) = (idx / h, idx % h);
                    let g = y[i * n + j];
                    let z = (0.797_884_6 * (g + 0.044715 * g * g * g)).clamp(-10.0, 10.0);
                    0.5 * g * (1.0 + z.tanh()) * y[i * n + h + j]
                })
                .collect();
            let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
            let kinds: Vec<(GemmKind, f32)> = if t <= 16 { vec![(GemmKind::F32, 0.0)] } else { gemm_kinds(&gpu) };
            for (kind, tol) in kinds {
                gpu.set_gemm(kind);
                gpu.set_gemv(Gemv { planes: None, single_f32: false });
                let got = gpu.debug_matmul_ggml_gelu(&x, t, dtype, &bytes, n, k);
                let err = opokay_core::testing::max_abs_diff(&got, &want);
                let tol = tol.max(1e-3);
                assert!(err <= tol * scale.max(1.0), "{dtype:?} {kind:?} t={t}: err {err} (scale {scale})");
            }
        }
    }
}

/// On `msl::gemm`, a GLU's row (more than 16 rows a pass) is the same bits whatever the
/// pass's other rows, and its gate and up are those of the plain product.
#[test]
#[ignore]
fn gemm_glu_rows_do_not_depend_on_the_pass() {
    let mut gpu = GpuBackend::new().unwrap();
    if !gpu.caps().msl {
        eprintln!("not an Apple GPU; skipping");
        return;
    }
    let (n, k) = (512, 2560);
    for dtype in [GgmlType::Q4_0, GgmlType::Q8_0] {
        let bytes = ggml_blocks(dtype, n, k, 7);
        let x = values(300 * k, 77);
        for kind in [GemmKind::Coop, GemmKind::CoopF16] {
            gpu.set_gemm(kind);
            gpu.set_gemv(Gemv { planes: None, single_f32: false });
            let all = gpu.debug_matmul_ggml_gelu(&x, 300, dtype, &bytes, n, k);
            let part = gpu.debug_matmul_ggml_gelu(&x[100 * k..200 * k], 100, dtype, &bytes, n, k);
            let h = n / 2;
            let same = part.iter().zip(&all[100 * h..200 * h]).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            assert_eq!(same, 100 * h, "{dtype:?} {kind:?}: {same} of {} the same bits", 100 * h);
            // (the product's gate and up of those rows, then GELU on the host)
            let gu = gpu.debug_matmul_ggml(&x[100 * k..200 * k], 100, dtype, &bytes, n, k, false);
            let want: Vec<f32> = (0..100 * h)
                .map(|idx| {
                    let (i, j) = (idx / h, idx % h);
                    let g = gu[i * n + j];
                    let z = (0.797_884_6 * (g + 0.044715 * g * g * g)).clamp(-10.0, 10.0);
                    0.5 * g * (1.0 + z.tanh()) * gu[i * n + h + j]
                })
                .collect();
            let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
            let err = opokay_core::testing::max_abs_diff(&part, &want) / scale;
            // (Metal's tanh against the host's)
            assert!(err < 1e-6, "{dtype:?} {kind:?}: err {err:e} of the largest from the product's gate and up");
        }
    }
}

/// On gemv2 (16 rows a pass at most), a GELU GLU's row is the same bits whatever the pass's
/// other rows (the scalar kernel and the simdgroup matrices alike), and its gate and up are
/// those of the plain product.
#[test]
#[ignore]
fn gemv2_gelu_glu_rows_do_not_depend_on_the_pass() {
    let mut gpu = GpuBackend::new().unwrap();
    if !gpu.caps().msl {
        eprintln!("not an Apple GPU; skipping");
        return;
    }
    let (n, k) = (512, 2560);
    let h = n / 2;
    gpu.set_gemm(GemmKind::F32);
    gpu.set_gemv(Gemv { planes: None, single_f32: false });
    for dtype in [GgmlType::Q4_0, GgmlType::Q8_0] {
        let bytes = ggml_blocks(dtype, n, k, 9);
        let x = values(16 * k, 79);
        let all = gpu.debug_matmul_ggml_gelu(&x, 16, dtype, &bytes, n, k);
        for (r0, t) in [(0, 1), (5, 1), (2, 3), (4, 5), (8, 8)] {
            let part = gpu.debug_matmul_ggml_gelu(&x[r0 * k..(r0 + t) * k], t, dtype, &bytes, n, k);
            let same = part.iter().zip(&all[r0 * h..(r0 + t) * h]).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            assert_eq!(same, t * h, "{dtype:?} rows {r0}..{}: {same} of {} the same bits", r0 + t, t * h);
        }
        let gu = gpu.debug_matmul_ggml(&x, 16, dtype, &bytes, n, k, false);
        let want: Vec<f32> = (0..16 * h)
            .map(|idx| {
                let (i, j) = (idx / h, idx % h);
                let g = gu[i * n + j];
                let z = (0.797_884_6 * (g + 0.044715 * g * g * g)).clamp(-10.0, 10.0);
                0.5 * g * (1.0 + z.tanh()) * gu[i * n + h + j]
            })
            .collect();
        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let err = opokay_core::testing::max_abs_diff(&all, &want) / scale;
        // (Metal's tanh against the host's)
        assert!(err < 1e-6, "{dtype:?}: err {err:e} of the largest from the product's gate and up");
    }
}

/// With the integer kernels, a row's result is the same bits whether it runs alone or
/// among the rows of a larger pass (so concurrency and speculation cannot change it).
#[test]
#[ignore]
fn integer_rows_do_not_depend_on_the_pass() {
    let mut gpu = GpuBackend::new().unwrap();
    if !gpu.caps().subgroups {
        eprintln!("no 32-lane subgroups (the integer decode kernels need them); skipping");
        return;
    }
    let (n, k, t) = (200, 1536, 7);
    for dtype in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Q4_0] {
        let bytes = ggml_blocks(dtype, n, k, 5);
        let x = values(t * k, 31);
        for planes in [2, 1] {
            gpu.set_gemv(Gemv { planes: Some(planes), single_f32: false });
            for glu in [false, true] {
                let cols = if glu { n / 2 } else { n };
                let all = gpu.debug_matmul_ggml(&x, t, dtype, &bytes, n, k, glu);
                // Alone, and as the second of three rows.
                for j in 0..t {
                    let one = gpu.debug_matmul_ggml(&x[j * k..(j + 1) * k], 1, dtype, &bytes, n, k, glu);
                    assert!(
                        one.iter().zip(&all[j * cols..(j + 1) * cols]).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{dtype:?} planes={planes} glu={glu}: row {j} alone differs from the 7-row pass"
                    );
                }
                let three = gpu.debug_matmul_ggml(&x[2 * k..5 * k], 3, dtype, &bytes, n, k, glu);
                assert!(
                    three.iter().zip(&all[2 * cols..5 * cols]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{dtype:?} planes={planes} glu={glu}: a 3-row pass differs from the 7-row pass"
                );
            }
        }
    }
}

/// With the f32 kernels of `gemv_f32` (Apple GPUs), a row's result is the same bits
/// whether it runs alone or among the rows of a larger pass, as with the integer kernels.
/// Elsewhere the f32 GEMVs make no such promise: the test only reports how many differ.
#[test]
#[ignore]
fn f32_rows_do_not_depend_on_the_pass() {
    let mut gpu = GpuBackend::new().unwrap();
    let strict = gpu.tuning().gemv_f32;
    gpu.set_gemm(GemmKind::F32);
    gpu.set_gemv(Gemv::F32);
    let (n, k) = (200, 1536);
    for dtype in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Q4_0] {
        let bytes = ggml_blocks(dtype, n, k, 5);
        let x = values(16 * k, 31);
        for glu in [false, true] {
            let cols = if glu { n / 2 } else { n };
            let all = gpu.debug_matmul_ggml(&x, 16, dtype, &bytes, n, k, glu);
            let mut differ = 0;
            // Alone, and as rows of passes of 3 and 7.
            for (start, t) in [(0, 1), (5, 1), (15, 1), (2, 3), (8, 7)] {
                let part = gpu.debug_matmul_ggml(&x[start * k..(start + t) * k], t, dtype, &bytes, n, k, glu);
                let want = &all[start * cols..(start + t) * cols];
                differ += part.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
            if strict {
                assert_eq!(differ, 0, "{dtype:?} glu={glu}: rows differ from the 16-row pass");
            } else if differ > 0 {
                eprintln!("{dtype:?} glu={glu}: {differ} outputs differ from the 16-row pass (no gemv_f32 here)");
            }
        }
    }
}

/// Argmax over a whole pass of rows (more than one workgroup's worth of partials), with
/// the CPU's choice on degenerate rows.
#[test]
#[ignore]
fn argmax_handles_a_whole_pass() {
    let mut gpu = GpuBackend::new().unwrap();
    let cols = 1000;
    // 1100: more than one dispatch's 512 rows, done in batches.
    for rows in [1, 64, 65, 300, 512, 1100] {
        let mut x = values(rows * cols, rows as u64);
        let want: Vec<u32> = (0..rows).map(|r| ((r * 37) % cols) as u32).collect();
        for (r, &w) in want.iter().enumerate() {
            x[r * cols + w as usize] = 5.0;
        }
        assert_eq!(gpu.debug_argmax(&x, rows), want, "{rows} rows");
    }
    // A row of only -inf (or NaN) gives token 0, like the CPU, not an id beyond it.
    let mut x = vec![f32::NEG_INFINITY; 2 * cols];
    x[cols..].fill(f32::NAN);
    assert_eq!(gpu.debug_argmax(&x, 2), [0, 0]);
}

/// A buffer the device cannot create is an error, not a panic in wgpu's handler.
#[test]
#[ignore]
fn failed_allocations_are_errors() {
    let mut gpu = GpuBackend::new().unwrap();
    let too_big = gpu.max_buffer_size() + 4;
    assert!(gpu.debug_alloc(too_big).is_err());
    // The device is still usable afterwards.
    assert!(gpu.debug_alloc(1 << 20).is_ok());
    assert_eq!(gpu.debug_argmax(&[0.0, 1.0, 0.5], 1), [1]);
}

/// The embedding kernels read a Q4_K table (the 0.8B GGUF's, kept 4-bit) and a bf16 table
/// row for row.
#[test]
#[ignore]
fn embedding_rows_match_the_table() {
    let mut gpu = GpuBackend::new().unwrap();
    let (rows, h) = (3, 512);
    let ids = [2u32, 0, 1];

    let bytes = ggml_blocks(GgmlType::Q4K, rows, h, 7);
    let all = opokay_core::ggml::dequantize(GgmlType::Q4K, &bytes, rows * h);
    let want: Vec<f32> = ids.iter().flat_map(|&i| all[i as usize * h..][..h].to_vec()).collect();
    let got = gpu.debug_embed(&bytes, GgmlType::Q4K, h, &ids);
    let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1.0);
    let err = opokay_core::testing::max_abs_diff(&got, &want);
    assert!(err <= 1e-4 * scale, "Q4_K embedding: err {err} (scale {scale})");

    let bf: Vec<u16> = values(rows * h, 11).iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    let bytes: Vec<u8> = bf.iter().flat_map(|u| u.to_le_bytes()).collect();
    let want: Vec<f32> =
        ids.iter().flat_map(|&i| bf[i as usize * h..][..h].iter().map(|&u| f32::from_bits((u as u32) << 16))).collect();
    let got = gpu.debug_embed(&bytes, GgmlType::Bf16, h, &ids);
    assert_eq!(got, want);
}

/// An embedding table too large for a buffer stays in the file, and its rows come out as an
/// uploaded bf16 table's would: the file's values rounded to bf16.
#[test]
#[ignore]
fn oversized_embedding_rows_match_a_bf16_table() {
    let mut gpu = GpuBackend::new().unwrap();
    let (rows, h) = (4, 512);
    let ids = [3u32, 0, 2, 2];
    for ty in [GgmlType::Q6K, GgmlType::Q4_0, GgmlType::Q8_0] {
        let bytes = ggml_blocks(ty, rows, h, 13);
        let all = opokay_core::ggml::dequantize(ty, &bytes, rows * h);
        let bf: Vec<u8> = all.iter().flat_map(|&v| opokay_core::bf16::f32_to_bf16(v).to_le_bytes()).collect();
        let want = gpu.debug_embed(&bf, GgmlType::Bf16, h, &ids);
        let got = gpu.debug_embed_host(&bytes, ty, h, &ids);
        assert_eq!(got, want, "{ty:?}: host rows differ from the bf16 table's");
    }
}

/// A mixture-of-experts layer against the host: the router's top experts, their products,
/// the softmax weights and the shared expert's gate.
#[test]
#[ignore]
fn moe_matches_host() {
    let Some(mut gpu) = moe_gpu() else { return };
    let (experts, used, h, ff) = (16, 4, 512, 256);
    let silu = |v: f32| v / (1.0 + (-v).exp());
    for (gu_type, down_type) in [(GgmlType::Q4K, GgmlType::Q5K), (GgmlType::Q8_0, GgmlType::Q6K)] {
        let gu = ggml_blocks(gu_type, experts * 2 * ff, h, 5);
        let dn = ggml_blocks(down_type, experts * h, ff, 6);
        let (gud, dnd) = (
            opokay_core::ggml::dequantize(gu_type, &gu, experts * 2 * ff * h),
            opokay_core::ggml::dequantize(down_type, &dn, experts * h * ff),
        );
        // (bf16 values: the GPU keeps the router in bf16)
        let router: Vec<f32> =
            values((experts + 1) * h, 9).iter().map(|&v| f32::from_bits((f32_to_bf16(v * 0.1) as u32) << 16)).collect();
        // (2100 rows: more than 8192 pairs)
        for t in [1, 2, 5, 16, 40, 200, 2100] {
            let x = values(t * h, 30 + t as u64);
            let shared = values(t * h, 40 + t as u64);
            let mut want = vec![0f32; t * h];
            for r in 0..t {
                let xr = &x[r * h..(r + 1) * h];
                let l: Vec<f32> = (0..=experts)
                    .map(|e| router[e * h..(e + 1) * h].iter().zip(xr).map(|(a, b)| a * b).sum())
                    .collect();
                let mut idx: Vec<usize> = (0..experts).collect();
                idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
                let top = &idx[..used];
                let z: f32 = top.iter().map(|&e| (l[e] - l[top[0]]).exp()).sum();
                let gate = 1.0 / (1.0 + (-l[experts]).exp());
                for c in 0..h {
                    want[r * h + c] = gate * shared[r * h + c];
                }
                for &e in top {
                    let p = (l[e] - l[top[0]]).exp() / z;
                    let row = |m: &[f32], i: usize, k: usize| -> f32 {
                        m[i * k..(i + 1) * k].iter().zip(if k == h { xr } else { &[][..] }).map(|(a, b)| a * b).sum()
                    };
                    let act: Vec<f32> = (0..ff)
                        .map(|i| silu(row(&gud, e * 2 * ff + i, h)) * row(&gud, e * 2 * ff + ff + i, h))
                        .collect();
                    for c in 0..h {
                        let d: f32 =
                            dnd[(e * h + c) * ff..(e * h + c + 1) * ff].iter().zip(&act).map(|(a, b)| a * b).sum();
                        want[r * h + c] += p * d;
                    }
                }
            }
            let got = gpu.debug_moe(&x, t, &router, (gu_type, &gu), (down_type, &dn), (experts, used, ff), &shared);
            assert_eq!(got.len(), want.len());
            let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
            let err = opokay_core::testing::max_abs_diff(&got, &want);
            // (from 6 pairs per expert, the expert GEMM rounds the activations to int8)
            let tol = if t >= 16 && t * used >= 6 * experts { 1.5e-2 } else { 3e-3 };
            assert!(err <= tol * scale.max(1.0), "{gu_type:?}/{down_type:?} t={t}: err {err} (scale {scale})");
        }
    }
}

/// Gemma 4's experts against the host: GELU, a factor per expert, the router on its own
/// input, no shared expert; Q4_0 blocks and an intermediate size of 704 (22 blocks).
#[test]
#[ignore]
fn gemma_moe_matches_host() {
    let Some(mut gpu) = moe_gpu() else { return };
    // (with 64 experts, 16 to 47 rows are on the tiled GEMV: the GEMM starts at 6 pairs an
    // expert on average; 128 experts and 2816 are Gemma 4's own)
    for (experts, h, ts) in [
        (16, 512, vec![1, 3, 16, 40, 64, 100, 300]),
        (64, 512, vec![16, 29, 40, 47, 48]),
        (128, 2816, vec![16, 29, 47, 95]),
    ] {
        gemma_moe_case(&mut gpu, experts, h, &ts);
    }
}

fn gemma_moe_case(gpu: &mut GpuBackend, experts: usize, h: usize, ts: &[usize]) {
    let (used, ff) = (8, 704);
    let gelu = |x: f32| 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh());
    let gu = ggml_blocks(GgmlType::Q4_0, experts * 2 * ff, h, 7);
    let dn = ggml_blocks(GgmlType::Q4_0, experts * h, ff, 8);
    let gud = opokay_core::ggml::dequantize(GgmlType::Q4_0, &gu, experts * 2 * ff * h);
    let dnd = opokay_core::ggml::dequantize(GgmlType::Q4_0, &dn, experts * h * ff);
    let router: Vec<f32> =
        values(experts * h, 11).iter().map(|&v| f32::from_bits((f32_to_bf16(v * 0.1) as u32) << 16)).collect();
    let esc: Vec<f32> = (0..experts).map(|e| 0.9 + 0.01 * e as f32).collect();
    // (64 and 100 rows: 512 and 800 pairs, 32 and 50 per expert, on the expert GEMM; 300:
    // 150 per expert, tiles of 128 and the rest in tiles of 32)
    for &t in ts {
        let x = values(t * h, 50 + t as u64);
        let rx = values(t * h, 60 + t as u64);
        let mut want = vec![0f32; t * h];
        for r in 0..t {
            let (xr, rr) = (&x[r * h..(r + 1) * h], &rx[r * h..(r + 1) * h]);
            let l: Vec<f32> =
                (0..experts).map(|e| router[e * h..(e + 1) * h].iter().zip(rr).map(|(a, b)| a * b).sum()).collect();
            let mut idx: Vec<usize> = (0..experts).collect();
            idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
            let top = &idx[..used];
            let z: f32 = top.iter().map(|&e| (l[e] - l[top[0]]).exp()).sum();
            for &e in top {
                let p = (l[e] - l[top[0]]).exp() / z * esc[e];
                let dot = |row: usize| -> f32 { gud[row * h..(row + 1) * h].iter().zip(xr).map(|(a, b)| a * b).sum() };
                let act: Vec<f32> = (0..ff).map(|i| gelu(dot(e * 2 * ff + i)) * dot(e * 2 * ff + ff + i)).collect();
                for c in 0..h {
                    let d: f32 = dnd[(e * h + c) * ff..(e * h + c + 1) * ff].iter().zip(&act).map(|(a, b)| a * b).sum();
                    want[r * h + c] += p * d;
                }
            }
        }
        let got = gpu.debug_moe_gemma(
            &x,
            &rx,
            t,
            &router,
            (GgmlType::Q4_0, &gu),
            (GgmlType::Q4_0, &dn),
            (experts, used, ff),
            &esc,
            0,
        );
        assert_eq!(got.len(), want.len());
        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
        // (`f32::max` drops a NaN: count them apart)
        let nans = got.iter().filter(|v| !v.is_finite()).count();
        let err = opokay_core::testing::max_abs_diff(&got, &want);
        eprintln!("experts={experts} h={h} t={t}: err {err} (scale {scale}), {nans} not finite");
        assert_eq!(nans, 0, "experts={experts} h={h} t={t}: {nans} values not finite");
        let tol = if t >= 16 && t * used >= 6 * experts { 1.5e-2 } else { 3e-3 };
        // (a row whose 8th and 9th router logits are nearly equal may take the other: with
        // random rows, one in 32 at most)
        let bad: Vec<usize> =
            (0..t).filter(|&r| (0..h).any(|c| (got[r * h + c] - want[r * h + c]).abs() > tol * scale)).collect();
        assert!(bad.len() <= t / 32, "t={t}: rows {bad:?} off by more than {tol} of {scale} (worst {err})");
    }
}

/// The time of Gemma 4's experts in a pass of 512 rows (128 experts, 2816 -> 704, Q4_0) with
/// the routing skewed as text routes it (HISTORY 8.42): per layer, `hot` experts take every
/// row and the rows' other choices are spread over the rest.
#[test]
#[ignore]
fn gemma_moe_timing() {
    let Some(mut gpu) = moe_gpu() else { return };
    let (experts, used, h, ff, t) = (128, 8, 2816, 704, 512);
    let gu = ggml_blocks(GgmlType::Q4_0, experts * 2 * ff, h, 7);
    let dn = ggml_blocks(GgmlType::Q4_0, experts * h, ff, 8);
    // (the router reads dimension `e` for expert `e`: a row picks the experts it gives the 8
    // largest values)
    let mut router = vec![0f32; experts * h];
    for e in 0..experts {
        router[e * h + e] = 1.0;
    }
    let x = values(t * h, 50);
    let esc = vec![1f32; experts];
    let spread = std::env::var("MOE_SPREAD").map(|v| v.parse().unwrap()).unwrap_or(1.0f64);
    for hot in [0usize, 3] {
        let mut rx = vec![0f32; t * h];
        let mut seed = 12345u64;
        for r in 0..t {
            let mut chosen: Vec<usize> = (0..hot).collect();
            while chosen.len() < used {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (seed >> 11) as f64 / (1u64 << 53) as f64;
                // (a skew: expert `hot + (rest) u^spread`)
                let e = hot + ((experts - hot) as f64 * u.powf(spread)) as usize;
                if !chosen.contains(&e) {
                    chosen.push(e);
                }
            }
            for (i, &e) in chosen.iter().enumerate() {
                rx[r * h + e] = 10.0 - i as f32 * 0.1;
            }
        }
        let s = gpu.debug_moe_gemma(
            &x,
            &rx,
            t,
            &router,
            (GgmlType::Q4_0, &gu),
            (GgmlType::Q4_0, &dn),
            (experts, used, ff),
            &esc,
            20,
        )[0];
        eprintln!("{hot} hot experts, spread {spread}: {:.2} ms per layer", s * 1e3);
    }
}

/// The prefill GEMM's speed on 27B's and E4B's matrices (512 rows): TOPS per shape.
#[test]
#[ignore]
fn gemm_int_timing() {
    let mut gpu = GpuBackend::new().unwrap();
    gpu.set_gemm(GemmKind::Int8);
    let t = 512;
    for (dtype, n, k) in [
        (GgmlType::Q4K, 34816, 5120),
        (GgmlType::Q4K, 5120, 17408),
        (GgmlType::Q6K, 5120, 17408),
        (GgmlType::Q4K, 10240, 5120),
        (GgmlType::Q6K, 10240, 5120),
        (GgmlType::Q4_0, 10240, 5120),
        (GgmlType::Q8_0, 10240, 5120),
        (GgmlType::Q5K, 10240, 5120),
        // (Gemma 4 E4B's gate/up and down)
        (GgmlType::Q4_0, 20480, 2560),
        (GgmlType::Q4_0, 2560, 10240),
    ] {
        let bytes = ggml_blocks(dtype, n, k, 9);
        let x = values(t * k, 31);
        let s = gpu.debug_matmul_ggml_timing(&x, t, dtype, &bytes, n, k, 40);
        eprintln!("{dtype:?} {n}x{k}, {t} rows: {:.2} ms, {:.2} TOPS", s * 1e3, 2.0 * (n * k * t) as f64 / s / 1e12);
    }
}

/// The matrix GEMM's speed on Gemma 4 E4B's and Qwen3.5-9B's matrices (512 rows), f32 and
/// f16 tiles in turns: T MAC/s per shape. `GEMM_ROUNDS` turns (2).
#[test]
#[ignore]
fn gemm_coop_timing() {
    let mut gpu = GpuBackend::new().unwrap();
    let t = 512;
    let rounds: usize = std::env::var("GEMM_ROUNDS").ok().map_or(2, |v| v.parse().unwrap());
    for (dtype, n, k) in [
        (GgmlType::Q4_0, 20480, 2560),
        (GgmlType::Q4_0, 2560, 10240),
        (GgmlType::Q4_0, 2048, 2560),
        (GgmlType::Q4K, 24576, 4096),
        (GgmlType::Q8_0, 2048, 2560),
    ] {
        let bytes = ggml_blocks(dtype, n, k, 9);
        let x = values(t * k, 31);
        for _ in 0..rounds {
            for kind in [GemmKind::Coop, GemmKind::CoopF16] {
                gpu.set_gemm(kind);
                let s = gpu.debug_matmul_ggml_timing(&x, t, dtype, &bytes, n, k, 20);
                eprintln!(
                    "{dtype:?} {n}x{k}, {t} rows, {kind:?}: {:.2} ms, {:.2} T MAC/s",
                    s * 1e3,
                    (n * k * t) as f64 / s / 1e12
                );
            }
        }
    }
}

/// A decode step's matrices of Gemma 4 E4B and Qwen3.5-9B (1 row, and `GEMV_ROWS` more
/// row counts): µs a pass and the bytes of weights read a second.
#[test]
#[ignore]
fn gemv_single_timing() {
    let mut gpu = GpuBackend::new().unwrap();
    let rows: Vec<usize> =
        std::env::var("GEMV_ROWS").map_or(vec![1], |v| v.split(',').map(|r| r.parse().unwrap()).collect());
    for (dtype, n, k) in [
        (GgmlType::Q4_0, 20480, 2560),
        (GgmlType::Q4_0, 2560, 10240),
        (GgmlType::Q4_0, 2048, 2560),
        (GgmlType::Q4_0, 512, 2560),
        (GgmlType::Q4K, 24576, 4096),
        (GgmlType::Q6K, 65536, 2560),
        (GgmlType::Q8_0, 20480, 2560),
    ] {
        let bytes = ggml_blocks(dtype, n, k, 9);
        for &t in &rows {
            let x = values(t * k, 31);
            let s = gpu.debug_matmul_ggml_timing(&x, t, dtype, &bytes, n, k, 300);
            eprintln!(
                "{dtype:?} {n}x{k}, {t} rows: {:.0} us, {:.1} GB/s, {:.0} G MAC/s",
                s * 1e6,
                bytes.len() as f64 / s / 1e9,
                (n * k * t) as f64 / s / 1e9
            );
        }
    }
}
