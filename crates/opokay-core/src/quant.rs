//! Q8 quantization shared by all backends (so they see bit-identical weights).

use half::f16;
use rayon::prelude::*;

use anyhow::Result;

use crate::bf16_to_f32;

/// How matrix weights are stored on the backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quant {
    /// As in the checkpoint (bf16), lossless.
    #[default]
    Bf16,
    /// The file's own format where the backend can keep it (GGUF Q8_0, Q4_0, Q2_K, Q3_K,
    /// Q4_K, Q6_K on Vulkan), otherwise Q8.
    Auto,
    /// For draft models: like `Auto` for tensors of at most 4 bits per weight, `Q4` for
    /// the others (a Q2_K file keeps its Q2_K/Q3_K/Q4_K tensors and gets its Q6_K output
    /// matrix at 4 bits; a checkpoint becomes Q4 throughout).
    Auto4,
    /// Blocks of 32 int8 values sharing one f16 scale (`max|w| / 127`).
    Q8,
    /// Blocks of 32 4-bit values sharing one f16 scale (`max|w| / 7`). Lossy enough to
    /// change outputs; meant for the speculative draft model (Vulkan only).
    Q4,
    /// GGUF Q4_K (4.5 bits per value, with mins and 6-bit sub-block scales), quantized at load
    /// from what the file has (`quant::quantize_q4_k`); a Q4_K tensor stays as it is.
    Q4K,
}

impl std::str::FromStr for Quant {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "bf16" => Ok(Quant::Bf16),
            "auto" => Ok(Quant::Auto),
            "auto4" => Ok(Quant::Auto4),
            "q8" => Ok(Quant::Q8),
            "q4" => Ok(Quant::Q4),
            "q4k" => Ok(Quant::Q4K),
            _ => anyhow::bail!("unknown quantization {s:?} (expected auto, auto4, bf16, q8, q4 or q4k)"),
        }
    }
}

/// Weights per scale.
pub const Q8_BLOCK: usize = 32;

/// `[N, K]` matrix; row `n`, block `b` is `qs[n*K + b*32 ..][..32] * scales[n*K/32 + b]`.
pub struct Q8Data {
    pub qs: Vec<i8>,
    pub scales: Vec<f16>,
}

/// Symmetric per-block int8: `scale = f16(max|w| / 127)`, `q = round(w / scale)`.
pub fn quantize_q8(w: &[u16], k: usize) -> Q8Data {
    assert_eq!(k % Q8_BLOCK, 0, "Q8 needs K divisible by {Q8_BLOCK}");
    let nb = w.len() / Q8_BLOCK;
    let mut qs = vec![0i8; w.len()];
    let mut scales = vec![f16::ZERO; nb];
    qs.par_chunks_mut(Q8_BLOCK).zip(scales.par_iter_mut()).zip(w.par_chunks(Q8_BLOCK)).with_min_len(1024).for_each(
        |((q, sc), src)| {
            let amax = src.iter().map(|&x| bf16_to_f32(x).abs()).fold(0f32, f32::max);
            let d = f16::from_f32(amax / 127.0);
            *sc = d;
            let d = d.to_f32();
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            for (o, &x) in q.iter_mut().zip(src) {
                *o = (bf16_to_f32(x) * id).round().clamp(-127.0, 127.0) as i8;
            }
        },
    );
    Q8Data { qs, scales }
}

/// `[N, K]` matrix of 4-bit values: weight `e` of a 32-block lives in byte `b*16 + e/2`
/// (low nibble for even `e`), stored as `q + 8` for `q` in -8..=7.
pub struct Q4Data {
    pub qs: Vec<u8>,
    pub scales: Vec<f16>,
}

/// Symmetric per-block 4-bit: `scale = f16(max|w| / 7)`, `q = clamp(round(w / scale), -8, 7)`.
pub fn quantize_q4(w: &[u16], k: usize) -> Q4Data {
    assert_eq!(k % Q8_BLOCK, 0, "Q4 needs K divisible by {Q8_BLOCK}");
    let nb = w.len() / Q8_BLOCK;
    let mut qs = vec![0u8; w.len() / 2];
    let mut scales = vec![f16::ZERO; nb];
    qs.par_chunks_mut(Q8_BLOCK / 2).zip(scales.par_iter_mut()).zip(w.par_chunks(Q8_BLOCK)).with_min_len(1024).for_each(
        |((q, sc), src)| {
            let amax = src.iter().map(|&x| bf16_to_f32(x).abs()).fold(0f32, f32::max);
            let d = f16::from_f32(amax / 7.0);
            *sc = d;
            let d = d.to_f32();
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            let nib = |x: u16| ((bf16_to_f32(x) * id).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            for (e, o) in q.iter_mut().enumerate() {
                *o = nib(src[2 * e]) | (nib(src[2 * e + 1]) << 4);
            }
        },
    );
    Q4Data { qs, scales }
}

/// `[N, K]` matrix of 6-bit values (from GGUF Q6_K) in 24-byte groups of 32: 16 bytes
/// of low nibbles (element `e` of the group in byte `e / 2`, low nibble for even `e`),
/// then 8 bytes of high 2-bit fields (element `e` at bits `2 * (e % 4)` of byte
/// `16 + e / 4`). Weight = `(q - 32) * d * sc` as in Q6_K: per row, `meta` holds the
/// `K / 256` f16 `d` values, then the `K / 16` int8 `sc` values, padded as
/// [`q6_meta_stride`] says. `scales16` holds `d * sc` as one f16 per 16 values, for
/// kernels that look a scale up per 4 values (the prefill GEMMs).
pub struct Q6Data {
    pub qs: Vec<u8>,
    pub meta: Vec<u8>,
    pub scales16: Vec<f16>,
}

/// `round(x)`, ties to even (llama.cpp's `nearest_int`).
fn nearest(x: f32) -> i32 {
    x.round_ties_even() as i32
}

/// llama.cpp's `make_qkx2_quants`: levels `0..=nmax` with a scale and a min (`x ≈ scale * l -
/// min`) for the values `x`, chosen to minimise the weighted error (squared, or absolute with
/// `mad`) over `nstep + 1` scales around the plain one. Returns `(scale, min)` and the levels in
/// `l`.
#[allow(clippy::too_many_arguments)]
fn qkx2(x: &[f32], w: &[f32], nmax: i32, l: &mut [u8], rmin: f32, rdelta: f32, nstep: i32, mad: bool) -> (f32, f32) {
    let err = |d: f32| if mad { d.abs() } else { d * d };
    let (mut min, mut max) = (x[0], x[0]);
    let (mut sum_w, mut sum_x) = (w[0], w[0] * x[0]);
    for i in 1..x.len() {
        min = min.min(x[i]);
        max = max.max(x[i]);
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l.fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best = 0.0;
    for i in 0..x.len() {
        l[i] = nearest(iscale * (x[i] - min)).clamp(0, nmax) as u8;
        best += w[i] * err(scale * l[i] as f32 + min - x[i]);
    }
    let mut aux = [0u8; 32];
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sl, mut sl2, mut sxl) = (0f32, 0f32, 0f32);
        for i in 0..x.len() {
            let li = nearest(iscale * (x[i] - min)).clamp(0, nmax);
            aux[i] = li as u8;
            let lf = li as f32;
            sl += w[i] * lf;
            sl2 += w[i] * lf * lf;
            sxl += w[i] * lf * x[i];
        }
        let den = sum_w * sl2 - sl * sl;
        if den > 0.0 {
            let mut this_scale = (sum_w * sxl - sum_x * sl) / den;
            let mut this_min = (sl2 * sum_x - sl * sxl) / den;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sxl / sl2;
            }
            let mut cur = 0.0;
            for i in 0..x.len() {
                cur += w[i] * err(this_scale * aux[i] as f32 + this_min - x[i]);
            }
            if cur < best {
                l.copy_from_slice(&aux[..x.len()]);
                best = cur;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// GGUF Q4_K blocks (144 bytes per 256 values: f16 `d` and `dmin`, 12 bytes of 6-bit scales and
/// mins per 32 values, 128 bytes of nibbles) for rows of `x`, as llama.cpp's
/// `quantize_row_q4_K_ref` makes them. `x.len()` must be a multiple of 256.
pub fn quantize_q4_k(x: &[f32]) -> Vec<u8> {
    assert!(x.len().is_multiple_of(256), "Q4_K needs blocks of 256 values");
    let mut out = vec![0u8; x.len() / 256 * 144];
    out.par_chunks_mut(144).zip(x.par_chunks(256)).for_each(|(y, x)| {
        let mut l = [0u8; 256];
        let (mut scales, mut mins) = ([0f32; 8], [0f32; 8]);
        let (mut max_scale, mut max_min) = (0f32, 0f32);
        for j in 0..8 {
            let xs = &x[32 * j..32 * j + 32];
            let av = (xs.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
            let w: Vec<f32> = xs.iter().map(|v| av + v.abs()).collect();
            (scales[j], mins[j]) = qkx2(xs, &w, 15, &mut l[32 * j..32 * j + 32], -1.0, 0.1, 20, false);
            max_scale = max_scale.max(scales[j]);
            max_min = max_min.max(mins[j]);
        }
        let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let mut sc = [0u8; 12];
        for j in 0..8 {
            let ls = (nearest(inv_scale * scales[j]) as u8).min(63);
            let lm = (nearest(inv_min * mins[j]) as u8).min(63);
            if j < 4 {
                sc[j] = ls;
                sc[j + 4] = lm;
            } else {
                sc[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                sc[j - 4] |= (ls >> 4) << 6;
                sc[j] |= (lm >> 4) << 6;
            }
        }
        let d = f16::from_f32(max_scale / 63.0);
        let dmin = f16::from_f32(max_min / 63.0);
        for j in 0..8 {
            let (s, m) = if j < 4 {
                (sc[j] & 63, sc[j + 4] & 63)
            } else {
                ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
            };
            let dj = d.to_f32() * s as f32;
            if dj == 0.0 {
                continue;
            }
            let dm = dmin.to_f32() * m as f32;
            for ii in 0..32 {
                l[32 * j + ii] = nearest((x[32 * j + ii] + dm) / dj).clamp(0, 15) as u8;
            }
        }
        y[0..2].copy_from_slice(&d.to_le_bytes());
        y[2..4].copy_from_slice(&dmin.to_le_bytes());
        y[4..16].copy_from_slice(&sc);
        for (c, j) in (0..256).step_by(64).enumerate() {
            for i in 0..32 {
                y[16 + 32 * c + i] = l[j + i] | (l[j + i + 32] << 4);
            }
        }
    });
    out
}

/// Bytes per row of [`Q6Data::meta`]: `18 * K / 256` rounded up to 4, plus 16 when that
/// is a multiple of 512 (power-of-two strides slow the GPU GEMMs; `q6row` in the shaders).
pub fn q6_meta_stride(k: usize) -> usize {
    let s = (18 * (k / 256)).div_ceil(4) * 4;
    if s.is_multiple_of(512) { s + 16 } else { s }
}

/// `[N, K]` matrix as GGUF Q4_K blocks of 144 bytes per 256 elements: the 16 header
/// bytes (`d`, `dmin` as f16, then the 12 bytes of packed 6-bit scales and mins), then
/// the nibbles laid out as in [`Q4Data`] (ggml interleaves them by 32-byte chunk).
pub struct Q4KData {
    pub data: Vec<u8>,
}

/// `[N, K]` matrix with GGUF Q2_K's values: 2-bit values in element order (element `e`
/// of a row at bits `2 * (e % 4)` of byte `e / 4`). Per row, `meta` holds `K / 256`
/// pairs of f16 (`d`, `dmin`), then `K / 16` bytes with a 4-bit scale (low) and a 4-bit
/// min (high): weight = `q * d * sc - dmin * mn`. `pairs16` holds (`d * sc`,
/// `dmin * mn`) as f16 per 16 values for the prefill GEMMs.
pub struct Q2Data {
    pub qs: Vec<u8>,
    pub meta: Vec<u8>,
    pub pairs16: Vec<f16>,
}

/// `[N, K]` matrix with GGUF Q3_K's values in 12-byte groups of 32: 8 bytes of low
/// 2-bit fields in element order, then 4 bytes with the high bit of each element.
/// Weight = `(q - 4) * d * sc` with `meta` as in [`Q6Data`] (`sc` already offset by
/// -32) and `scales16` its f16 products per 16 values.
pub struct Q3Data {
    pub qs: Vec<u8>,
    pub meta: Vec<u8>,
    pub scales16: Vec<f16>,
}

/// GGUF Q2_K blocks (84 bytes per 256 values: 16 bytes of 4-bit scales and mins per 16
/// values, 64 bytes of 2-bit values, then f16 `d` and `dmin`) for rows of `x`, as llama.cpp's
/// `quantize_row_q2_K_ref` makes them. `x.len()` must be a multiple of 256.
pub fn quantize_q2_k(x: &[f32]) -> Vec<u8> {
    assert!(x.len().is_multiple_of(256), "Q2_K needs blocks of 256 values");
    let mut out = vec![0u8; x.len() / 256 * 84];
    out.par_chunks_mut(84).zip(x.par_chunks(256)).for_each(|(y, x)| {
        let mut l = [0u8; 256];
        let (mut scales, mut mins) = ([0f32; 16], [0f32; 16]);
        let (mut max_scale, mut max_min) = (0f32, 0f32);
        for j in 0..16 {
            let xs = &x[16 * j..16 * j + 16];
            let w: Vec<f32> = xs.iter().map(|v| v.abs()).collect();
            (scales[j], mins[j]) = qkx2(xs, &w, 3, &mut l[16 * j..16 * j + 16], -0.5, 0.1, 15, true);
            max_scale = max_scale.max(scales[j]);
            max_min = max_min.max(mins[j]);
        }
        let mut sc = [0u8; 16];
        let d = if max_scale > 0.0 {
            let is = 15.0 / max_scale;
            for j in 0..16 {
                sc[j] = nearest(is * scales[j]) as u8;
            }
            f16::from_f32(max_scale / 15.0)
        } else {
            f16::ZERO
        };
        let dmin = if max_min > 0.0 {
            let is = 15.0 / max_min;
            for j in 0..16 {
                sc[j] |= (nearest(is * mins[j]) as u8) << 4;
            }
            f16::from_f32(max_min / 15.0)
        } else {
            f16::ZERO
        };
        for j in 0..16 {
            let dj = d.to_f32() * (sc[j] & 0xF) as f32;
            if dj == 0.0 {
                continue;
            }
            let dm = dmin.to_f32() * (sc[j] >> 4) as f32;
            for ii in 0..16 {
                l[16 * j + ii] = nearest((x[16 * j + ii] + dm) / dj).clamp(0, 3) as u8;
            }
        }
        y[0..16].copy_from_slice(&sc);
        for (c, j) in (0..256).step_by(128).enumerate() {
            for i in 0..32 {
                y[16 + 32 * c + i] = l[j + i] | (l[j + i + 32] << 2) | (l[j + i + 64] << 4) | (l[j + i + 96] << 6);
            }
        }
        y[80..82].copy_from_slice(&d.to_le_bytes());
        y[82..84].copy_from_slice(&dmin.to_le_bytes());
    });
    out
}

#[cfg(test)]
mod q4k_tests {
    use super::quantize_q4_k;
    use crate::ggml::{GgmlType, dequantize};

    #[test]
    fn q4_k_round_trips_within_its_error() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let x: Vec<f32> = (0..256 * 64)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                // (roughly normal, with a few large values)
                let u = (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                u * u * u * 8.0 + u * 0.1
            })
            .collect();
        let q = quantize_q4_k(&x);
        assert_eq!(q.len(), x.len() / 256 * 144);
        let y = dequantize(GgmlType::Q4K, &q, x.len());
        let num: f64 = x.iter().zip(&y).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = x.iter().map(|a| (*a as f64).powi(2)).sum();
        let rel = (num / den).sqrt();
        // (4.5 bits per value: a few percent)
        assert!(rel < 0.08, "relative error {rel}");
        // Quantizing what Q4_K gives back gives it back.
        let again = dequantize(GgmlType::Q4K, &quantize_q4_k(&y), y.len());
        let drift: f32 = y.iter().zip(&again).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let scale = y.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(drift <= 0.02 * scale, "drift {drift} of {scale}");
    }

    #[test]
    fn q2_k_round_trips_within_its_error() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let x: Vec<f32> = (0..256 * 64)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        let q = super::quantize_q2_k(&x);
        assert_eq!(q.len(), x.len() / 256 * 84);
        let y = dequantize(GgmlType::Q2K, &q, x.len());
        let num: f64 = x.iter().zip(&y).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = x.iter().map(|a| (*a as f64).powi(2)).sum();
        let rel = (num / den).sqrt();
        // (2.6 bits per value, uniform values: about a quarter)
        assert!(rel < 0.35, "relative error {rel}");
    }
}
