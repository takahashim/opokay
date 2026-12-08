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
            // (not `max`: of 0 and -0 it may return either, and llama.cpp keeps the 0)
            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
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
            // (not `max`: of 0 and -0 it may return either, and llama.cpp keeps the 0)
            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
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

/// llama.cpp's `GROUP_MAX_EPS`: a group whose largest value is below it is all zero.
const GROUP_MAX_EPS: f32 = 1e-15;

/// What `quantize_row_q5_K_ref` passes `make_qkx2_quants` for its 32-value sub-blocks.
const Q5K_SEARCH: Search = Search { nmax: 31, rmin: -0.5, rdelta: 0.1, nstep: 15, mad: false };

/// llama.cpp's `make_qkx3_quants` (the importance-weighted search of the `_impl` quantizers): a scale
/// and a min (`x ≈ scale * l - min`) for `x` under the weights `w`, with the levels `0..=nmax` in `l`.
fn qkx3(x: &[f32], w: &[f32], l: &mut [u8], nmax: i32, rmin: f32, rdelta: f32, nstep: i32) -> (f32, f32) {
    let n = x.len();
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = w[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        min = min.min(x[i]);
        max = max.max(x[i]);
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max <= min {
        l.fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best = 0f32;
    for i in 0..n {
        l[i] = nearest(iscale * (x[i] - min)).clamp(0, nmax) as u8;
        let diff = scale * l[i] as f32 + min - x[i];
        best += w[i] * (diff * diff);
    }
    if nstep < 1 {
        return (scale, -min);
    }
    let mut aux = [0u8; 32];
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sl, mut sl2, mut sxl) = (0f32, 0f32, 0f32);
        for i in 0..n {
            let v = iscale * (x[i] - min);
            let li = if v > 0.0 { nearest(v.min(nmax as f32)) } else { 0 };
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
            let mut mad = 0f32;
            for i in 0..n {
                let diff = this_scale * aux[i] as f32 + this_min - x[i];
                mad += w[i] * (diff * diff);
            }
            if mad < best {
                l.copy_from_slice(&aux[..n]);
                best = mad;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// llama.cpp's `make_qp_quants`: the levels `0..=nmax` of the non-negative values `x` (the scales or
/// mins of a block's sub-blocks) under weights `qw`, and the scale that goes with them.
fn qp(x: &[f32], nmax: i32, l: &mut [u8], qw: &[f32]) -> f32 {
    let n = x.len();
    let max = x.iter().fold(0f32, |m, &v| m.max(v));
    if max < GROUP_MAX_EPS {
        l.fill(0);
        return 0.0;
    }
    let mut iscale = nmax as f32 / max;
    for i in 0..n {
        l[i] = nearest(iscale * x[i]) as u8;
    }
    let scale = 1.0 / iscale;
    let mut best = 0f32;
    for i in 0..n {
        let diff = x[i] - scale * l[i] as f32;
        best += qw[i] * diff * diff;
    }
    for is in -4..=4 {
        if is == 0 {
            continue;
        }
        let iscale_is = (0.1 * is as f32 + nmax as f32) / max;
        let scale_is = 1.0 / iscale_is;
        let mut mse = 0f32;
        for i in 0..n {
            let li = nearest(iscale_is * x[i]).min(nmax);
            let diff = x[i] - scale_is * li as f32;
            mse += qw[i] * diff * diff;
        }
        if mse < best {
            best = mse;
            iscale = iscale_is;
        }
    }
    let (mut sumlx, mut suml2) = (0f32, 0f32);
    for i in 0..n {
        let li = nearest(iscale * x[i]).min(nmax);
        l[i] = li as u8;
        let lf = li as f32;
        sumlx += qw[i] * x[i] * lf;
        suml2 += qw[i] * lf * lf;
    }
    for _ in 0..5 {
        let mut changed = 0;
        for i in 0..n {
            let w = qw[i];
            let mut slx = sumlx - w * x[i] * l[i] as f32;
            let mut sl2 = suml2 - w * l[i] as f32 * l[i] as f32;
            if slx > 0.0 && sl2 > 0.0 {
                let new_l = nearest(x[i] * sl2 / slx).min(nmax);
                if new_l != l[i] as i32 {
                    slx += w * x[i] * new_l as f32;
                    sl2 += w * new_l as f32 * new_l as f32;
                    if slx * slx * suml2 > sumlx * sumlx * sl2 {
                        l[i] = new_l as u8;
                        sumlx = slx;
                        suml2 = sl2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    if suml2 > 0.0 { sumlx / suml2 } else { 0.0 }
}

/// llama.cpp's `make_qx_quants` for `nmax = 32` and `rmse_type = 1` (Q6_K's 16-value groups): the
/// scale of `x` with levels `l + 32` in `0..64`, the error weighted by `qw` (by `x²` without).
fn qx32(x: &[f32], l: &mut [i8], qw: Option<&[f32]>) -> f32 {
    const NMAX: i32 = 32;
    let (mut max, mut amax) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        l.fill(0);
        return 0.0;
    }
    let weight = |i: usize| qw.map_or(x[i] * x[i], |q| q[i]);
    let mut iscale = -(NMAX as f32) / max;
    let level = |iscale: f32, v: f32| nearest(iscale * v).clamp(-NMAX, NMAX - 1);
    let (mut sumlx, mut suml2) = (0f32, 0f32);
    for i in 0..x.len() {
        let li = level(iscale, x[i]);
        l[i] = (li + NMAX) as i8;
        let w = weight(i);
        sumlx += w * x[i] * li as f32;
        suml2 += w * li as f32 * li as f32;
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(NMAX as f32 + 0.1 * is as f32) / max;
        let (mut sumlx, mut suml2) = (0f32, 0f32);
        for (i, &v) in x.iter().enumerate() {
            let li = level(iscale, v);
            let w = weight(i);
            sumlx += w * v * li as f32;
            suml2 += w * li as f32 * li as f32;
        }
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for (li, &v) in l.iter_mut().zip(x) {
                *li = (NMAX + level(iscale, v)) as i8;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

/// The 12 bytes of 6-bit scales and mins of a Q4_K / Q5_K block (ggml's `get_scale_min_k4` unpacks them).
fn pack_scales_mins(ls: &[u8; 8], lm: &[u8; 8]) -> [u8; 12] {
    let mut sc = [0u8; 12];
    for j in 0..8 {
        if j < 4 {
            sc[j] = ls[j];
            sc[j + 4] = lm[j];
        } else {
            sc[j + 4] = (ls[j] & 0xF) | ((lm[j] & 0xF) << 4);
            sc[j - 4] |= (ls[j] >> 4) << 6;
            sc[j] |= (lm[j] >> 4) << 6;
        }
    }
    sc
}

/// Scale and min of sub-block `j` out of the 12 bytes (as `crate::ggml::scale_min_k4`).
fn unpack_scale_min(j: usize, sc: &[u8; 12]) -> (u8, u8) {
    crate::ggml::scale_min_k4(j, sc)
}

/// The levels of a Q4_K / Q5_K block's 256 values once its scales are settled: each against the
/// half-precision `d` and `dmin` as they will be read back.
fn levels_k(x: &[f32], sc: &[u8; 12], d: f16, dmin: f16, nmax: i32, l: &mut [u8; 256]) {
    for j in 0..8 {
        let (s, m) = unpack_scale_min(j, sc);
        let dj = d.to_f32() * s as f32;
        if dj == 0.0 {
            continue;
        }
        let dm = dmin.to_f32() * m as f32;
        for ii in 0..32 {
            l[32 * j + ii] = nearest((x[32 * j + ii] + dm) / dj).clamp(0, nmax) as u8;
        }
    }
}

/// A Q4_K block (`y`: 144 bytes) from the 256 levels.
fn write_q4k(y: &mut [u8], d: f16, dmin: f16, sc: &[u8; 12], l: &[u8; 256]) {
    y[0..2].copy_from_slice(&d.to_le_bytes());
    y[2..4].copy_from_slice(&dmin.to_le_bytes());
    y[4..16].copy_from_slice(sc);
    for (c, j) in (0..256).step_by(64).enumerate() {
        for i in 0..32 {
            y[16 + 32 * c + i] = l[j + i] | (l[j + i + 32] << 4);
        }
    }
}

/// A Q5_K block (`y`: 176 bytes: `d`, `dmin`, the scales, 32 bytes of high bits, 128 of low nibbles).
fn write_q5k(y: &mut [u8], d: f16, dmin: f16, sc: &[u8; 12], l: &[u8; 256]) {
    y[0..2].copy_from_slice(&d.to_le_bytes());
    y[2..4].copy_from_slice(&dmin.to_le_bytes());
    y[4..16].copy_from_slice(sc);
    let (qh, ql) = y[16..].split_at_mut(32);
    qh.fill(0);
    let (mut m1, mut m2) = (1u8, 2u8);
    for (c, n) in (0..256).step_by(64).enumerate() {
        for j in 0..32 {
            let (mut l1, mut l2) = (l[n + j], l[n + j + 32]);
            if l1 > 15 {
                l1 -= 16;
                qh[j] |= m1;
            }
            if l2 > 15 {
                l2 -= 16;
                qh[j] |= m2;
            }
            ql[32 * c + j] = l1 | (l2 << 4);
        }
        m1 <<= 2;
        m2 <<= 2;
    }
}

/// One Q4_K (`nmax` 15) or Q5_K (`nmax` 31) block as llama.cpp's `_impl` quantizer makes it: the
/// sub-blocks' error weighted by `qw` (the importance of each of the 256 columns) and the scales and
/// mins themselves quantized under the weights `sw`.
fn kmin_block_weighted(x: &[f32], qw: &[f32], nmax: i32, y: &mut [u8]) {
    let sum_x2: f32 = x.iter().map(|v| v * v).sum();
    let sigma2 = 2.0 * sum_x2 / 256.0;
    let (mut l, mut ls, mut lm) = ([0u8; 256], [0u8; 8], [0u8; 8]);
    let (mut scales, mut mins, mut sw) = ([0f32; 8], [0f32; 8], [0f32; 8]);
    let mut weights = [0f32; 32];
    for j in 0..8 {
        for k in 0..32 {
            weights[k] = qw[32 * j + k] * (sigma2 + x[32 * j + k] * x[32 * j + k]).sqrt();
        }
        sw[j] = weights.iter().sum();
        (scales[j], mins[j]) =
            qkx3(&x[32 * j..32 * j + 32], &weights, &mut l[32 * j..32 * j + 32], nmax, -0.9, 0.05, 36);
    }
    let d_block = qp(&scales, 63, &mut ls, &sw);
    let m_block = qp(&mins, 63, &mut lm, &sw);
    for j in 0..8 {
        ls[j] = ls[j].min(63);
        lm[j] = lm[j].min(63);
    }
    let sc = pack_scales_mins(&ls, &lm);
    let (d, dmin) = (f16::from_f32(d_block), f16::from_f32(m_block));
    levels_k(x, &sc, d, dmin, nmax, &mut l);
    if nmax == 15 { write_q4k(y, d, dmin, &sc, &l) } else { write_q5k(y, d, dmin, &sc, &l) }
}

/// GGUF Q5_K blocks (176 bytes per 256 values) as llama.cpp's `quantize_row_q5_K_ref` makes them.
pub fn quantize_q5_k(x: &[f32]) -> Vec<u8> {
    assert!(x.len().is_multiple_of(256), "Q5_K needs blocks of 256 values");
    let mut out = vec![0u8; x.len() / 256 * 176];
    out.par_chunks_mut(176).zip(x.par_chunks(256)).for_each(|(y, x)| {
        let mut l = [0u8; 256];
        let (mut scales, mut mins) = ([0f32; 8], [0f32; 8]);
        let (mut max_scale, mut max_min) = (0f32, 0f32);
        for j in 0..8 {
            let xs = &x[32 * j..32 * j + 32];
            let av = (xs.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
            let w: Vec<f32> = xs.iter().map(|v| av + v.abs()).collect();
            (scales[j], mins[j]) = qkx2(xs, &w, &mut l[32 * j..32 * j + 32], &Q5K_SEARCH);
            // (not `max`: of 0 and -0 it may return either, and llama.cpp keeps the 0)
            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
        }
        let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let (mut ls, mut lm) = ([0u8; 8], [0u8; 8]);
        for j in 0..8 {
            ls[j] = (nearest(inv_scale * scales[j]) as u8).min(63);
            lm[j] = (nearest(inv_min * mins[j]) as u8).min(63);
        }
        let sc = pack_scales_mins(&ls, &lm);
        let (d, dmin) = (f16::from_f32(max_scale / 63.0), f16::from_f32(max_min / 63.0));
        levels_k(x, &sc, d, dmin, 31, &mut l);
        write_q5k(y, d, dmin, &sc, &l);
    });
    out
}

/// One Q6_K block (`y`: 210 bytes: 128 of low nibbles, 64 of high pairs, 16 int8 scales, `d`) of 256 values,
/// the error of each group of 16 weighted by `qw` (by the values squared without it).
fn q6k_block(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    let mut l = [0i8; 256];
    let mut scales = [0f32; 16];
    let (mut max_scale, mut max_abs) = (0f32, 0f32);
    for ib in 0..16 {
        let s = qx32(&x[16 * ib..16 * ib + 16], &mut l[16 * ib..16 * ib + 16], qw.map(|q| &q[16 * ib..16 * ib + 16]));
        scales[ib] = s;
        if s.abs() > max_abs {
            max_abs = s.abs();
            max_scale = s;
        }
    }
    if max_abs < GROUP_MAX_EPS {
        y.fill(0);
        return;
    }
    let iscale = -128.0 / max_scale;
    let d = f16::from_f32(1.0 / iscale);
    let mut sc = [0i8; 16];
    for ib in 0..16 {
        sc[ib] = nearest(iscale * scales[ib]).min(127) as i8;
    }
    let mut lv = [0u8; 256];
    for j in 0..16 {
        let dj = d.to_f32() * sc[j] as f32;
        if dj == 0.0 {
            // (as llama.cpp leaves the levels there: whatever the scale search put in `l`)
            for ii in 0..16 {
                lv[16 * j + ii] = l[16 * j + ii] as u8;
            }
            continue;
        }
        for ii in 0..16 {
            lv[16 * j + ii] = (nearest(x[16 * j + ii] / dj).clamp(-32, 31) + 32) as u8;
        }
    }
    let (ql, rest) = y.split_at_mut(128);
    let (qh, rest) = rest.split_at_mut(64);
    for (h, j) in (0..256).step_by(128).enumerate() {
        for k in 0..32 {
            let (q1, q2, q3, q4) = (lv[j + k], lv[j + k + 32], lv[j + k + 64], lv[j + k + 96]);
            ql[64 * h + k] = (q1 & 0xF) | ((q3 & 0xF) << 4);
            ql[64 * h + k + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4);
            qh[32 * h + k] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
        }
    }
    for (o, s) in rest[..16].iter_mut().zip(sc) {
        *o = s as u8;
    }
    rest[16..18].copy_from_slice(&d.to_le_bytes());
}

/// GGUF Q6_K blocks (210 bytes per 256 values) as llama.cpp's `quantize_row_q6_K_ref` makes them.
pub fn quantize_q6_k(x: &[f32]) -> Vec<u8> {
    assert!(x.len().is_multiple_of(256), "Q6_K needs blocks of 256 values");
    let mut out = vec![0u8; x.len() / 256 * 210];
    out.par_chunks_mut(210).zip(x.par_chunks(256)).for_each(|(y, x)| q6k_block(x, None, y));
    out
}

/// Q4_K, Q5_K or Q6_K of the rows of `x` (`n_per_row` values each) as llama.cpp's `ggml_quantize_chunk`
/// makes them: with an importance matrix `qw` (one weight per column, shared by every row) the
/// `quantize_row_*_impl` way, the reference quantizer without one.
pub fn quantize_k(ty: crate::ggml::GgmlType, x: &[f32], n_per_row: usize, qw: Option<&[f32]>) -> Vec<u8> {
    use crate::ggml::GgmlType;
    assert!(n_per_row.is_multiple_of(256) && x.len().is_multiple_of(n_per_row), "rows of whole blocks");
    let Some(qw) = qw else {
        return match ty {
            GgmlType::Q4K => quantize_q4_k(x),
            GgmlType::Q5K => quantize_q5_k(x),
            GgmlType::Q6K => quantize_q6_k(x),
            other => panic!("{other:?} is not a K-quant this makes"),
        };
    };
    assert_eq!(qw.len(), n_per_row, "an importance for each column");
    let bytes = ty.block().1;
    let blocks_per_row = n_per_row / 256;
    let mut out = vec![0u8; x.len() / 256 * bytes];
    out.par_chunks_mut(bytes).zip(x.par_chunks(256)).enumerate().for_each(|(b, (y, x))| {
        let w = &qw[256 * (b % blocks_per_row)..][..256];
        match ty {
            GgmlType::Q4K => kmin_block_weighted(x, w, 15, y),
            GgmlType::Q5K => kmin_block_weighted(x, w, 31, y),
            GgmlType::Q6K => q6k_block(x, Some(w), y),
            other => panic!("{other:?} is not a K-quant this makes"),
        }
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

    fn floats(b: &[u8]) -> Vec<f32> {
        b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// The bytes llama.cpp's `ggml_quantize_chunk` makes of 12 rows of 768 values, with and without an
    /// importance matrix (`tests/golden/gen_quant.py`), for blocks that include outliers, zeros and a
    /// constant.
    #[test]
    fn k_quants_are_llama_cpps_bytes() {
        let x = floats(include_bytes!("../../../tests/golden/quant/x.f32"));
        let qw = floats(include_bytes!("../../../tests/golden/quant/qw.f32"));
        let cases: [(GgmlType, &[u8], &[u8]); 3] = [
            (
                GgmlType::Q4K,
                include_bytes!("../../../tests/golden/quant/q4_k_ref.bin"),
                include_bytes!("../../../tests/golden/quant/q4_k_imatrix.bin"),
            ),
            (
                GgmlType::Q5K,
                include_bytes!("../../../tests/golden/quant/q5_k_ref.bin"),
                include_bytes!("../../../tests/golden/quant/q5_k_imatrix.bin"),
            ),
            (
                GgmlType::Q6K,
                include_bytes!("../../../tests/golden/quant/q6_k_ref.bin"),
                include_bytes!("../../../tests/golden/quant/q6_k_imatrix.bin"),
            ),
        ];
        for (ty, plain, weighted) in cases {
            for (tag, want, w) in [("reference", plain, None), ("importance matrix", weighted, Some(&qw[..]))] {
                let got = super::quantize_k(ty, &x, 768, w);
                let bs = ty.block().1;
                assert_eq!(got.len(), want.len());
                let bad: Vec<usize> =
                    (0..got.len() / bs).filter(|&b| got[b * bs..(b + 1) * bs] != want[b * bs..(b + 1) * bs]).collect();
                for &b in bad.iter().take(2) {
                    let (g, w) = (&got[b * bs..(b + 1) * bs], &want[b * bs..(b + 1) * bs]);
                    let at: Vec<usize> = (0..bs).filter(|&i| g[i] != w[i]).collect();
                    eprintln!(
                        "{ty:?} {tag} block {b}: bytes {at:?} got {:?} want {:?}",
                        at.iter().map(|&i| g[i]).collect::<Vec<_>>(),
                        at.iter().map(|&i| w[i]).collect::<Vec<_>>()
                    );
                }
                assert!(
                    bad.is_empty(),
                    "{ty:?} {tag}: {} of {} blocks differ, first {:?}",
                    bad.len(),
                    got.len() / bs,
                    &bad[..bad.len().min(6)]
                );
            }
        }
    }
}
