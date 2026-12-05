//! GGUF weights in the layouts the GPU kernels read: the values of a ggml block (as
//! [`crate::ggml::dequantize`] decodes them) reordered so that a kernel reads them in order.
//! `Q8Data` and `Q4Data` (opokay's own formats, in [`crate::quant`]) are what Q8_0 and Q4_0
//! become; the rest are defined here.

use half::f16;
use rayon::prelude::*;

use crate::ggml::{h, q2k_values, q3k_values, q6k_values};
use crate::quant::{Q4Data, Q8Data};

/// `[N, K]` matrix of 6-bit values (from GGUF Q6_K) in 24-byte groups of 32: 16 bytes
/// of low nibbles (element `e` of the group in byte `e / 2`, low nibble for even `e`),
/// then 8 bytes of high 2-bit fields (element `e` at bits `2 * (e % 4)` of byte
/// `16 + e / 4`). Weight = `(q - 32) * d * sc` as in Q6_K: per row, `meta` holds the
/// `K / 256` f16 `d` values, then the `K / 16` int8 `sc` values, padded as
/// [`meta_stride`] says. `scales16` holds `d * sc` as one f16 per 16 values, for
/// kernels that look a scale up per 4 values (the prefill GEMMs).
pub struct Q6Data {
    pub qs: Vec<u8>,
    pub meta: Vec<u8>,
    pub scales16: Vec<f16>,
}

/// How many whole blocks of `bsz` bytes `bytes` holds. These functions repack what a GGUF file
/// holds, whose tensors `gguf.rs` has already checked to be whole blocks: a length that is not
/// is a caller's mistake, which would otherwise lose the last bytes without a word.
fn whole_blocks(bytes: &[u8], bsz: usize) -> usize {
    assert!(bytes.len().is_multiple_of(bsz), "{} bytes are not whole blocks of {bsz}", bytes.len());
    bytes.len() / bsz
}

/// As [`whole_blocks`], for an `[n, k]` matrix of blocks of 256 values: `bytes` is all of it.
fn whole_rows(bytes: &[u8], n: usize, k: usize, bsz: usize) {
    assert_eq!(bytes.len(), n * (k / 256) * bsz, "{} bytes for {n} rows of {k} values in blocks of {bsz}", bytes.len());
}

/// Bytes per row of the `meta` of [`Q6Data`] and [`Q3Data`]: `18 * K / 256` rounded up to 4, plus 16 when that
/// is a multiple of 512 (power-of-two strides slow the GPU GEMMs; `q6row` in the shaders).
pub fn meta_stride(k: usize) -> usize {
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

/// IQ3_XXS in the GPU's layout: per block of 256 values the 96 bytes after `d` as in the file
/// (64 grid indices, then 8 u32 of four 7-bit sign indices and a 4-bit scale), and the `d`
/// (f16) apart, padded to whole u32.
pub fn iq3x_from_iq3_xxs(bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
    split_d(bytes, 98)
}

/// Blocks of `bsz` bytes that start with an f16 `d` (IQ3_XXS, IQ3_S, IQ2_S): the rest of each
/// block as in the file, and the `d` apart, padded to whole u32.
pub fn split_d(bytes: &[u8], bsz: usize) -> (Vec<u8>, Vec<u8>) {
    let blocks = whole_blocks(bytes, bsz);
    let mut q = Vec::with_capacity(blocks * (bsz - 2));
    let mut d = Vec::with_capacity(blocks * 2 + 2);
    for b in bytes.chunks(bsz) {
        d.extend_from_slice(&b[0..2]);
        q.extend_from_slice(&b[2..bsz]);
    }
    d.resize(d.len().div_ceil(4) * 4, 0);
    (q, d)
}

/// IQ4_XS in the GPU's layout: the indices (128 bytes per block of 256 values, element `e`
/// in nibble `e % 2` of byte `e / 2`, as [`q4k_from_q4_k`] orders Q4_K's), and the scales
/// apart (8 bytes per block: `d` as f16, the high scale bits `scales_h` as u16, then the
/// four bytes of low bits `scales_l`, as in the file).
pub fn iq4_from_iq4_xs(bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let blocks = whole_blocks(bytes, 136);
    let (mut q, mut s) = (vec![0u8; blocks * 128], vec![0u8; blocks * 8]);
    q.par_chunks_mut(128).zip(s.par_chunks_mut(8)).zip(bytes.par_chunks(136)).for_each(|((q, s), b)| {
        s.copy_from_slice(&b[0..8]);
        let qs = &b[8..136];
        for e in 0..256 {
            let (ib, l) = (e / 32, e % 32);
            let byte = qs[16 * ib + l % 16];
            let nib = if l < 16 { byte & 0xF } else { byte >> 4 };
            q[e / 2] |= nib << (4 * (e % 2));
        }
    });
    (q, s)
}

/// Q8_0 as [`Q8Data`] (identical values: 32 int8 and one f16 scale per block).
pub fn q8_from_q8_0(bytes: &[u8]) -> Q8Data {
    let nb = whole_blocks(bytes, 34);
    let mut qs = vec![0i8; nb * 32];
    let mut scales = vec![f16::ZERO; nb];
    qs.par_chunks_mut(32).zip(scales.par_iter_mut()).zip(bytes.par_chunks(34)).for_each(|((q, s), b)| {
        *s = f16::from_le_bytes([b[0], b[1]]);
        for (o, &x) in q.iter_mut().zip(&b[2..34]) {
            *o = x as i8;
        }
    });
    Q8Data { qs, scales }
}

/// Q4_0 as [`Q4Data`] (identical values; ggml keeps elements `j` and `j + 16` in one
/// byte, `Q4Data` keeps `2i` and `2i + 1`).
pub fn q4_from_q4_0(bytes: &[u8]) -> Q4Data {
    let nb = whole_blocks(bytes, 18);
    let mut qs = vec![0u8; nb * 16];
    let mut scales = vec![f16::ZERO; nb];
    qs.par_chunks_mut(16).zip(scales.par_iter_mut()).zip(bytes.par_chunks(18)).for_each(|((q, s), b)| {
        *s = f16::from_le_bytes([b[0], b[1]]);
        let nib = |e: usize| if e < 16 { b[2 + e] & 0xF } else { b[2 + e - 16] >> 4 };
        for (i, o) in q.iter_mut().enumerate() {
            *o = nib(2 * i) | (nib(2 * i + 1) << 4);
        }
    });
    Q4Data { qs, scales }
}

/// Q4_K as [`Q4KData`]: the same bytes with the nibbles of each block reordered.
pub fn q4k_from_q4_k(bytes: &[u8]) -> Q4KData {
    whole_blocks(bytes, 144);
    let mut data = vec![0u8; bytes.len()];
    data.par_chunks_mut(144).zip(bytes.par_chunks(144)).for_each(|(o, b)| {
        o[0..16].copy_from_slice(&b[0..16]);
        let (q, ql) = (&mut o[16..144], &b[16..144]);
        for sub in 0..8 {
            let (c, hi) = (sub / 2, sub % 2 == 1);
            let nib = |l: usize| {
                let x = ql[32 * c + l];
                if hi { x >> 4 } else { x & 0xF }
            };
            for i in 0..16 {
                q[16 * sub + i] = nib(2 * i) | (nib(2 * i + 1) << 4);
            }
        }
    });
    Q4KData { data }
}

/// Q5_K in the GPU's layout: 176 bytes per block of 256 values, the 16 bytes of the header
/// (`d`, `dmin` and the packed 6-bit scales and mins, as in Q4_K), the low nibbles in element
/// order as [`q4k_from_q4_k`] puts them, then the fifth bits in element order (bit `e % 32`
/// of u32 `e / 32`).
pub fn q5k_from_q5_k(bytes: &[u8]) -> Vec<u8> {
    whole_blocks(bytes, 176);
    let mut data = vec![0u8; bytes.len()];
    data.par_chunks_mut(176).zip(bytes.par_chunks(176)).for_each(|(o, b)| {
        o[0..16].copy_from_slice(&b[0..16]);
        let (qh, ql) = (&b[16..48], &b[48..176]);
        for e in 0..256 {
            let (sub, l) = (e / 32, e % 32);
            let (c, hi) = (sub / 2, sub % 2);
            let nib = if hi == 1 { ql[32 * c + l] >> 4 } else { ql[32 * c + l] & 0xF };
            o[16 + e / 2] |= nib << (4 * (e % 2));
            let bit = (qh[l] >> (2 * c + hi)) & 1;
            o[144 + e / 8] |= bit << (e % 8);
        }
    });
    data
}

/// Q6_K as [`Q6Data`] for an `[n, k]` matrix: the same values, scales and `d`.
pub fn q6_from_q6_k(bytes: &[u8], n: usize, k: usize) -> Q6Data {
    whole_rows(bytes, n, k, 210);
    let bpr = k / 256;
    let row_bytes = 3 * k / 4;
    let ms = meta_stride(k);
    let mut qs = vec![0u8; n * row_bytes];
    let mut meta = vec![0u8; n * ms];
    let mut scales16 = vec![f16::ZERO; n * k / 16];
    let rows = qs.par_chunks_mut(row_bytes).zip(meta.par_chunks_mut(ms)).zip(scales16.par_chunks_mut(k / 16));
    rows.enumerate().for_each(|(r, ((q, m), s16))| {
        for blk in 0..bpr {
            let b = &bytes[(r * bpr + blk) * 210..][..210];
            m[2 * blk..2 * blk + 2].copy_from_slice(&b[208..210]);
            m[2 * bpr + 16 * blk..2 * bpr + 16 * blk + 16].copy_from_slice(&b[192..208]);
            for (i, (v, sc)) in q6k_values(b).into_iter().enumerate() {
                s16[(blk * 256 + i) / 16] = f16::from_f32(sc);
                let e = blk * 256 + i;
                let (g, o) = (e / 32, e % 32);
                let u = (v + 32) as u8;
                q[24 * g + o / 2] |= (u & 0xF) << (4 * (o % 2));
                q[24 * g + 16 + o / 4] |= (u >> 4) << (2 * (o % 4));
            }
        }
    });
    Q6Data { qs, meta, scales16 }
}

/// Q2_K as [`Q2Data`] for an `[n, k]` matrix: the same values.
pub fn q2_from_q2_k(bytes: &[u8], n: usize, k: usize) -> Q2Data {
    whole_rows(bytes, n, k, 84);
    let bpr = k / 256;
    let (row_bytes, ms) = (k / 4, 20 * bpr);
    let mut qs = vec![0u8; n * row_bytes];
    let mut meta = vec![0u8; n * ms];
    let mut pairs16 = vec![f16::ZERO; n * k / 8];
    let rows = qs.par_chunks_mut(row_bytes).zip(meta.par_chunks_mut(ms)).zip(pairs16.par_chunks_mut(k / 8));
    rows.enumerate().for_each(|(r, ((q, m), p16))| {
        for blk in 0..bpr {
            let b = &bytes[(r * bpr + blk) * 84..][..84];
            m[4 * blk..4 * blk + 4].copy_from_slice(&b[80..84]);
            m[4 * bpr + 16 * blk..4 * bpr + 16 * blk + 16].copy_from_slice(&b[0..16]);
            let (d, dmin) = (h(b, 80), h(b, 82));
            for g in 0..16 {
                let sc = b[g];
                p16[2 * (16 * blk + g)] = f16::from_f32(d * (sc & 0xF) as f32);
                p16[2 * (16 * blk + g) + 1] = f16::from_f32(dmin * (sc >> 4) as f32);
            }
            for (i, v) in q2k_values(b).into_iter().enumerate() {
                let e = blk * 256 + i;
                q[e / 4] |= v << (2 * (e % 4));
            }
        }
    });
    Q2Data { qs, meta, pairs16 }
}

/// Q3_K as [`Q3Data`] for an `[n, k]` matrix: the same values.
pub fn q3_from_q3_k(bytes: &[u8], n: usize, k: usize) -> Q3Data {
    whole_rows(bytes, n, k, 110);
    let bpr = k / 256;
    let row_bytes = 3 * k / 8;
    let ms = meta_stride(k);
    let mut qs = vec![0u8; n * row_bytes];
    let mut meta = vec![0u8; n * ms];
    let mut scales16 = vec![f16::ZERO; n * k / 16];
    let rows = qs.par_chunks_mut(row_bytes).zip(meta.par_chunks_mut(ms)).zip(scales16.par_chunks_mut(k / 16));
    rows.enumerate().for_each(|(r, ((q, m), s16))| {
        for blk in 0..bpr {
            let b = &bytes[(r * bpr + blk) * 110..][..110];
            m[2 * blk..2 * blk + 2].copy_from_slice(&b[108..110]);
            let d = h(b, 108);
            for (i, (v, sc)) in q3k_values(b).into_iter().enumerate() {
                let e = blk * 256 + i;
                let (g, o) = (e / 32, e % 32);
                let u = (v + 4) as u8;
                q[12 * g + o / 4] |= (u & 3) << (2 * (o % 4));
                q[12 * g + 8 + o / 8] |= (u >> 2) << (o % 8);
                m[2 * bpr + e / 16] = sc as u8;
                s16[e / 16] = f16::from_f32(d * sc as f32);
            }
        }
    });
    Q3Data { qs, meta, scales16 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::{GgmlType, dequantize};
    use crate::ggml::{IQ4_VALUES, scale_min_k4};

    fn q4k_block(seed: u32) -> Vec<u8> {
        let mut b: Vec<u8> = (0..144u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 13) as u8).collect();
        b[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
        b[2..4].copy_from_slice(&f16::from_f32(0.003).to_le_bytes());
        b
    }

    #[test]
    fn iq4_layout_matches_dequant() {
        let b: Vec<u8> = (0..4u32)
            .flat_map(|blk| {
                let mut b: Vec<u8> =
                    (0..136u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(blk * 977) >> 13) as u8).collect();
                b[0..2].copy_from_slice(&f16::from_f32(0.0007).to_le_bytes());
                b
            })
            .collect();
        let want = dequantize(GgmlType::Iq4Xs, &b, 1024);
        let (q, s) = iq4_from_iq4_xs(&b);
        for (e, &w) in want.iter().enumerate() {
            let (blk, i) = (e / 256, e % 256);
            let n = (q[blk * 128 + i / 2] >> (4 * (i % 2))) & 0xF;
            let sc = &s[blk * 8..][..8];
            let (sh, sl) = (u16::from_le_bytes([sc[2], sc[3]]) as i32, sc[4 + i / 64] as i32);
            let ib = i / 32;
            let ls = ((sl >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            assert_eq!(h(sc, 0) * (ls - 32) as f32 * IQ4_VALUES[n as usize] as f32, w, "{e}");
        }
    }

    #[test]
    fn q5k_layout_matches_dequant() {
        let b: Vec<u8> = (0..4u32)
            .flat_map(|blk| {
                let mut b: Vec<u8> =
                    (0..176u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(blk * 977) >> 13) as u8).collect();
                b[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                b[2..4].copy_from_slice(&f16::from_f32(0.003).to_le_bytes());
                b
            })
            .collect();
        let want = dequantize(GgmlType::Q5K, &b, 1024);
        let p = q5k_from_q5_k(&b);
        for (e, &w) in want.iter().enumerate() {
            let blk = &p[(e / 256) * 176..][..176];
            let i = e % 256;
            let lo = (blk[16 + i / 2] >> (4 * (i % 2))) & 0xF;
            let q = (lo | (((blk[144 + i / 8] >> (i % 8)) & 1) << 4)) as f32;
            let (d, dmin) = (h(blk, 0), h(blk, 2));
            let (sc, mn) = scale_min_k4(i / 32, &blk[4..16]);
            assert_eq!(q * (d * sc as f32) - dmin * mn as f32, w, "{e}");
        }
    }

    #[test]
    fn q4k_and_q6_layouts_match_dequant() {
        // Two rows of two blocks each.
        let b: Vec<u8> = (0..4).flat_map(q4k_block).collect();
        let want = dequantize(GgmlType::Q4K, &b, 1024);
        let p = q4k_from_q4_k(&b);
        for (e, &w) in want.iter().enumerate() {
            let blk = &p.data[(e / 256) * 144..][..144];
            let byte = blk[16 + (e % 256) / 2];
            let q = if e % 2 == 0 { byte & 0xF } else { byte >> 4 } as f32;
            let m = &blk[..16];
            let (d, dmin) = (h(m, 0), h(m, 2));
            let (sc, mn) = scale_min_k4((e % 256) / 32, &m[4..16]);
            assert_eq!(q * (d * sc as f32) - dmin * mn as f32, w, "{e}");
        }
        let mut b: Vec<u8> = (0..840u32).map(|i| (i.wrapping_mul(2246822519) >> 11) as u8).collect();
        for blk in 0..4 {
            b[210 * blk + 208..210 * blk + 210].copy_from_slice(&f16::from_f32(0.002).to_le_bytes());
        }
        let want = dequantize(GgmlType::Q6K, &b, 1024);
        let (n, k) = (2, 512);
        let p = q6_from_q6_k(&b, n, k);
        for (e, &w) in want.iter().enumerate() {
            let (r, c) = (e / k, e % k);
            let grp = &p.qs[r * 3 * k / 4 + 24 * (c / 32)..];
            let o = c % 32;
            let lo = (grp[o / 2] >> (4 * (o % 2))) & 0xF;
            let hi = (grp[16 + o / 4] >> (2 * (o % 4))) & 3;
            let m = &p.meta[r * meta_stride(k)..];
            let d = h(m, 2 * (c / 256));
            let sc = m[2 * (k / 256) + c / 16] as i8 as f32;
            let got = ((lo | (hi << 4)) as f32 - 32.0) * (d * sc);
            assert_eq!(got, w, "{e}");
        }
    }

    #[test]
    fn q2_and_q3_layouts_match_dequant() {
        let (n, k) = (2usize, 512usize);
        // Q2_K: two rows of two blocks.
        let mut b: Vec<u8> = (0..4 * 84u32).map(|i| (i.wrapping_mul(2654435761) >> 9) as u8).collect();
        for blk in 0..4 {
            b[84 * blk + 80..84 * blk + 82].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
            b[84 * blk + 82..84 * blk + 84].copy_from_slice(&f16::from_f32(0.004).to_le_bytes());
        }
        let want = dequantize(GgmlType::Q2K, &b, n * k);
        let p = q2_from_q2_k(&b, n, k);
        for (e, &w) in want.iter().enumerate() {
            let (r, c) = (e / k, e % k);
            let q = ((p.qs[r * k / 4 + c / 4] >> (2 * (c % 4))) & 3) as f32;
            let m = &p.meta[r * 20 * (k / 256)..];
            let (d, dmin) = (h(m, 4 * (c / 256)), h(m, 4 * (c / 256) + 2));
            let sc = m[4 * (k / 256) + c / 16];
            assert_eq!(d * (sc & 0xF) as f32 * q - dmin * (sc >> 4) as f32, w, "q2 {e}");
            let (s16, m16) = (p.pairs16[2 * (e / 16)].to_f32(), p.pairs16[2 * (e / 16) + 1].to_f32());
            // Each f16 product is within 2^-11 of its value.
            assert!((q * s16 - m16 - w).abs() <= 1e-3 * (q * s16 + m16), "q2 pairs {e}");
        }
        // Q3_K.
        let mut b: Vec<u8> = (0..4 * 110u32).map(|i| (i.wrapping_mul(2246822519) >> 10) as u8).collect();
        for blk in 0..4 {
            b[110 * blk + 108..110 * blk + 110].copy_from_slice(&f16::from_f32(0.003).to_le_bytes());
        }
        let want = dequantize(GgmlType::Q3K, &b, n * k);
        let p = q3_from_q3_k(&b, n, k);
        for (e, &w) in want.iter().enumerate() {
            let (r, c) = (e / k, e % k);
            let grp = &p.qs[r * 3 * k / 8 + 12 * (c / 32)..];
            let o = c % 32;
            let q = ((grp[o / 4] >> (2 * (o % 4))) & 3) | (((grp[8 + o / 8] >> (o % 8)) & 1) << 2);
            let m = &p.meta[r * meta_stride(k)..];
            let d = h(m, 2 * (c / 256));
            let sc = m[2 * (k / 256) + c / 16] as i8 as f32;
            assert_eq!(d * sc * (q as f32 - 4.0), w, "q3 {e}");
            assert!(
                ((q as f32 - 4.0) * p.scales16[e / 16].to_f32() - w).abs() <= 2e-3 * w.abs().max(1e-2),
                "q3 s16 {e}"
            );
        }
    }

    #[test]
    fn q8_0_and_q4_0_repack_exactly() {
        let mut b: Vec<u8> = (0..68u32).map(|i| (i * 37 + 5) as u8).collect();
        b[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        b[34..36].copy_from_slice(&f16::from_f32(-0.25).to_le_bytes());
        let want = dequantize(GgmlType::Q8_0, &b, 64);
        let p = q8_from_q8_0(&b);
        for (e, &w) in want.iter().enumerate() {
            assert_eq!(p.qs[e] as f32 * p.scales[e / 32].to_f32(), w);
        }
        let mut b: Vec<u8> = (0..36u32).map(|i| (i * 53 + 7) as u8).collect();
        b[0..2].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
        b[18..20].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        let want = dequantize(GgmlType::Q4_0, &b, 64);
        let p = q4_from_q4_0(&b);
        for (e, &w) in want.iter().enumerate() {
            let byte = p.qs[e / 2];
            let q = if e % 2 == 0 { byte & 0xF } else { byte >> 4 } as f32 - 8.0;
            assert_eq!(q * p.scales[e / 32].to_f32(), w);
        }
    }

    #[test]
    #[should_panic(expected = "not whole blocks")]
    fn bytes_that_are_not_whole_blocks_are_refused() {
        q4k_from_q4_k(&[0; 145]);
    }

    #[test]
    #[should_panic(expected = "rows of 256 values")]
    fn a_matrix_of_the_wrong_size_is_refused() {
        q6_from_q6_k(&[0; 210], 2, 256);
    }
}
