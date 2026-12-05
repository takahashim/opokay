//! Quantizing to GGUF's K-quant blocks as llama.cpp's reference does (`quantize_row_*_ref`), for
//! what is made from f32 values here: a lighter draft head, a coarse copy of the output matrix.

use half::f16;
use rayon::prelude::*;

/// `round(x)`, ties to even (llama.cpp's `nearest_int`).
fn nearest(x: f32) -> i32 {
    x.round_ties_even() as i32
}

/// How `qkx2` searches for a block's scale and min: levels `0..=nmax`, and `nstep + 1` scales
/// from `rmin` in steps of `rdelta` around the plain one, compared by squared error or, with
/// `mad`, by absolute error.
#[derive(Clone, Copy)]
struct Search {
    nmax: i32,
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    mad: bool,
}

/// What llama.cpp's `quantize_row_q4_K_ref` passes `make_qkx2_quants` for its 32-value sub-blocks.
const Q4K_SEARCH: Search = Search { nmax: 15, rmin: -1.0, rdelta: 0.1, nstep: 20, mad: false };
/// ... and `quantize_row_q2_K_ref` for its 16-value ones.
const Q2K_SEARCH: Search = Search { nmax: 3, rmin: -0.5, rdelta: 0.1, nstep: 15, mad: true };

/// llama.cpp's `make_qkx2_quants`: a scale and a min (`x ≈ scale * l - min`) for the values `x`,
/// chosen as `search` says to minimise the weighted error. Returns `(scale, min)` and the levels
/// in `l`.
fn qkx2(x: &[f32], w: &[f32], l: &mut [u8], search: &Search) -> (f32, f32) {
    let Search { nmax, rmin, rdelta, nstep, mad } = *search;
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
            (scales[j], mins[j]) = qkx2(xs, &w, &mut l[32 * j..32 * j + 32], &Q4K_SEARCH);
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
            (scales[j], mins[j]) = qkx2(xs, &w, &mut l[16 * j..16 * j + 16], &Q2K_SEARCH);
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
mod tests {
    use super::{quantize_q2_k, quantize_q4_k};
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
        let q = quantize_q2_k(&x);
        assert_eq!(q.len(), x.len() / 256 * 84);
        let y = dequantize(GgmlType::Q2K, &q, x.len());
        let num: f64 = x.iter().zip(&y).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = x.iter().map(|a| (*a as f64).powi(2)).sum();
        let rel = (num / den).sqrt();
        // (2.6 bits per value, uniform values: about a quarter)
        assert!(rel < 0.35, "relative error {rel}");
    }
}
