//! GGML tensor types (as stored in GGUF files) and their dequantization to f32 on the CPU.
//! The GPU's layouts of these blocks are in [`crate::layout`], the quantizers in
//! [`crate::quantize`].
//!
//! Block layouts follow ggml's `ggml-common.h` / `dequantize_row_*` (QK_K = 256).

use anyhow::{Result, bail};
use half::f16;
use rayon::prelude::*;

use crate::iq_tables::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq4Nl,
    Iq4Xs,
    Iq3Xxs,
    Iq3S,
    Iq2S,
}

/// Every type with its `ggml_type` number in a file's tensor info: [`GgmlType::id`] and
/// [`GgmlType::from_id`] are the two directions of this one table.
const IDS: [(GgmlType, u32); 18] = [
    (GgmlType::F32, 0),
    (GgmlType::F16, 1),
    (GgmlType::Q4_0, 2),
    (GgmlType::Q4_1, 3),
    (GgmlType::Q5_0, 6),
    (GgmlType::Q5_1, 7),
    (GgmlType::Q8_0, 8),
    (GgmlType::Q2K, 10),
    (GgmlType::Q3K, 11),
    (GgmlType::Q4K, 12),
    (GgmlType::Q5K, 13),
    (GgmlType::Q6K, 14),
    (GgmlType::Iq4Nl, 20),
    (GgmlType::Iq3Xxs, 18),
    (GgmlType::Iq3S, 21),
    (GgmlType::Iq2S, 22),
    (GgmlType::Iq4Xs, 23),
    (GgmlType::Bf16, 30),
];

impl GgmlType {
    pub fn from_id(id: u32) -> Result<Self> {
        match IDS.iter().find(|&&(_, i)| i == id) {
            Some(&(t, _)) => Ok(t),
            None => bail!("GGML tensor type {id} is not supported"),
        }
    }

    /// The number a file's tensor info gives this type.
    pub fn id(self) -> u32 {
        IDS.iter().find(|&&(t, _)| t == self).map(|&(_, i)| i).expect("every type is in IDS")
    }

    /// The ggml name (`Q4_K`, `BF16`, ...).
    pub fn name(self) -> &'static str {
        match self {
            GgmlType::F32 => "F32",
            GgmlType::F16 => "F16",
            GgmlType::Bf16 => "BF16",
            GgmlType::Q4_0 => "Q4_0",
            GgmlType::Q4_1 => "Q4_1",
            GgmlType::Q5_0 => "Q5_0",
            GgmlType::Q5_1 => "Q5_1",
            GgmlType::Q8_0 => "Q8_0",
            GgmlType::Q2K => "Q2_K",
            GgmlType::Q3K => "Q3_K",
            GgmlType::Q4K => "Q4_K",
            GgmlType::Q5K => "Q5_K",
            GgmlType::Q6K => "Q6_K",
            GgmlType::Iq4Nl => "IQ4_NL",
            GgmlType::Iq4Xs => "IQ4_XS",
            GgmlType::Iq3Xxs => "IQ3_XXS",
            GgmlType::Iq3S => "IQ3_S",
            GgmlType::Iq2S => "IQ2_S",
        }
    }

    /// (elements, bytes) per block.
    pub fn block(self) -> (usize, usize) {
        match self {
            GgmlType::F32 => (1, 4),
            GgmlType::F16 | GgmlType::Bf16 => (1, 2),
            GgmlType::Q4_0 => (32, 18),
            GgmlType::Q4_1 => (32, 20),
            GgmlType::Q5_0 => (32, 22),
            GgmlType::Q5_1 => (32, 24),
            GgmlType::Q8_0 => (32, 34),
            GgmlType::Q2K => (256, 84),
            GgmlType::Q3K => (256, 110),
            GgmlType::Q4K => (256, 144),
            GgmlType::Q5K => (256, 176),
            GgmlType::Q6K => (256, 210),
            GgmlType::Iq4Nl => (32, 18),
            GgmlType::Iq4Xs => (256, 136),
            GgmlType::Iq3Xxs => (256, 98),
            GgmlType::Iq3S => (256, 110),
            GgmlType::Iq2S => (256, 82),
        }
    }

    pub fn bytes_for(self, n: usize) -> usize {
        let (e, b) = self.block();
        n / e * b
    }
}

pub(crate) fn h(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

/// Scale and min of sub-block `j` (0..8) from the 12 packed bytes of Q4_K/Q5_K.
pub(crate) fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn dequant_block(t: GgmlType, b: &[u8], y: &mut [f32]) {
    match t {
        GgmlType::F32 => y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        GgmlType::F16 => y[0] = h(b, 0),
        GgmlType::Bf16 => y[0] = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16),
        GgmlType::Q4_0 => {
            let d = h(b, 0);
            for j in 0..16 {
                y[j] = ((b[2 + j] & 0xF) as f32 - 8.0) * d;
                y[j + 16] = ((b[2 + j] >> 4) as f32 - 8.0) * d;
            }
        }
        GgmlType::Q4_1 => {
            let (d, m) = (h(b, 0), h(b, 2));
            for j in 0..16 {
                y[j] = (b[4 + j] & 0xF) as f32 * d + m;
                y[j + 16] = (b[4 + j] >> 4) as f32 * d + m;
            }
        }
        GgmlType::Q5_0 | GgmlType::Q5_1 => {
            let one = t == GgmlType::Q5_1;
            let d = h(b, 0);
            let m = if one { h(b, 2) } else { 0.0 };
            let o = if one { 4 } else { 2 };
            let qh = u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
            let qs = &b[o + 4..];
            let off = if one { 0 } else { 16 };
            for j in 0..16 {
                let h0 = ((qh >> j) << 4) & 0x10;
                let h1 = (qh >> (j + 12)) & 0x10;
                let x0 = ((qs[j] & 0x0F) as u32 | h0) as i32 - off;
                let x1 = ((qs[j] >> 4) as u32 | h1) as i32 - off;
                y[j] = x0 as f32 * d + m;
                y[j + 16] = x1 as f32 * d + m;
            }
        }
        GgmlType::Q8_0 => {
            let d = h(b, 0);
            for j in 0..32 {
                y[j] = b[2 + j] as i8 as f32 * d;
            }
        }
        GgmlType::Q2K => {
            let (sc, d, dmin) = (&b[0..16], h(b, 80), h(b, 82));
            for (e, q) in q2k_values(b).into_iter().enumerate() {
                let s = sc[e / 16];
                y[e] = d * (s & 0xF) as f32 * q as f32 - dmin * (s >> 4) as f32;
            }
        }
        GgmlType::Q3K => {
            let d = h(b, 108);
            for (e, (q, sc)) in q3k_values(b).into_iter().enumerate() {
                y[e] = d * sc as f32 * q as f32;
            }
        }
        GgmlType::Q4K | GgmlType::Q5K => {
            let five = t == GgmlType::Q5K;
            let (d, dmin) = (h(b, 0), h(b, 2));
            let sc = &b[4..16];
            let (qh, ql) = if five { (&b[16..48], &b[48..176]) } else { (&b[0..0], &b[16..144]) };
            for c in 0..4 {
                let (s1, m1) = scale_min_k4(2 * c, sc);
                let (s2, m2) = scale_min_k4(2 * c + 1, sc);
                let (d1, d2) = (d * s1 as f32, d * s2 as f32);
                let (n1, n2) = (dmin * m1 as f32, dmin * m2 as f32);
                for l in 0..32 {
                    let q = ql[32 * c + l];
                    let (mut lo, mut hi) = ((q & 0xF) as u32, (q >> 4) as u32);
                    if five {
                        lo |= (((qh[l] >> (2 * c)) & 1) as u32) << 4;
                        hi |= (((qh[l] >> (2 * c + 1)) & 1) as u32) << 4;
                    }
                    y[64 * c + l] = d1 * lo as f32 - n1;
                    y[64 * c + 32 + l] = d2 * hi as f32 - n2;
                }
            }
        }
        GgmlType::Q6K => {
            for (i, v) in q6k_values(b).into_iter().enumerate() {
                let (q, s) = v;
                y[i] = s * q as f32;
            }
        }
        GgmlType::Iq3Xxs => {
            // (as ggml's dequantize_row_iq3_xxs)
            let d = h(b, 0);
            let (qs, ss) = (&b[2..66], &b[66..98]);
            for ib in 0..8 {
                let aux = u32::from_le_bytes(ss[4 * ib..4 * ib + 4].try_into().unwrap());
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize].to_le_bytes();
                    let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
                    let o = 32 * ib + 8 * l;
                    for j in 0..4 {
                        y[o + j] = db * signed(g1[j], j, signs);
                        y[o + j + 4] = db * signed(g2[j], j + 4, signs);
                    }
                }
            }
        }
        GgmlType::Iq3S => {
            // (as ggml's dequantize_row_iq3_s)
            let d = h(b, 0);
            let (qs, qh, sg, sc) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
            for ib in 0..8 {
                let db = d * (1 + 2 * ((sc[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32) as f32;
                for l in 0..4 {
                    let (q0, q1) = (qs[8 * ib + 2 * l] as usize, qs[8 * ib + 2 * l + 1] as usize);
                    let h = qh[ib] as usize;
                    let g1 = IQ3S_GRID[q0 | ((h << (8 - 2 * l)) & 256)].to_le_bytes();
                    let g2 = IQ3S_GRID[q1 | ((h << (7 - 2 * l)) & 256)].to_le_bytes();
                    let s = sg[4 * ib + l];
                    let o = 32 * ib + 8 * l;
                    for j in 0..4 {
                        y[o + j] = db * signed(g1[j], j, s);
                        y[o + j + 4] = db * signed(g2[j], j + 4, s);
                    }
                }
            }
        }
        GgmlType::Iq2S => {
            // (as ggml's dequantize_row_iq2_s)
            let d = h(b, 0);
            let (qs, sg, qh, sc) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
            for ib in 0..8 {
                let db = [d * (0.5 + (sc[ib] & 0xF) as f32) * 0.25, d * (0.5 + (sc[ib] >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let g =
                        IQ2S_GRID[qs[4 * ib + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300)].to_le_bytes();
                    let s = sg[4 * ib + l];
                    for j in 0..8 {
                        y[32 * ib + 8 * l + j] = db[l / 2] * signed(g[j], j, s);
                    }
                }
            }
        }
        GgmlType::Iq4Nl => {
            // (as ggml's dequantize_row_iq4_nl: a block of 32 with one scale)
            let d = h(b, 0);
            for j in 0..16 {
                y[j] = d * IQ4_VALUES[(b[2 + j] & 0xF) as usize] as f32;
                y[j + 16] = d * IQ4_VALUES[(b[2 + j] >> 4) as usize] as f32;
            }
        }
        GgmlType::Iq4Xs => {
            // (as ggml's dequantize_row_iq4_xs)
            let d = h(b, 0);
            let sh = u16::from_le_bytes([b[2], b[3]]) as i32;
            let (sl, qs) = (&b[4..8], &b[8..136]);
            for ib in 0..8 {
                let ls = ((sl[ib / 2] as i32 >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                let dl = d * (ls - 32) as f32;
                for j in 0..16 {
                    let q = qs[16 * ib + j];
                    y[32 * ib + j] = dl * IQ4_VALUES[(q & 0xF) as usize] as f32;
                    y[32 * ib + j + 16] = dl * IQ4_VALUES[(q >> 4) as usize] as f32;
                }
            }
        }
    }
}

/// `v`, negated when bit `j` of `signs` is set.
fn signed(v: u8, j: usize, signs: u8) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 { -(v as f32) } else { v as f32 }
}

/// The 16 values of IQ4_NL and IQ4_XS (ggml's `kvalues_iq4nl`).
pub const IQ4_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// The 256 `(q - 32, d * scale)` pairs of a Q6_K block, in element order. Element `i`
/// uses scale `i / 16`.
pub(crate) fn q6k_values(b: &[u8]) -> Vec<(i32, f32)> {
    let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
    let d = h(b, 208);
    let mut out = vec![(0, 0.0); 256];
    for half in 0..2 {
        let (l_, hh) = (&ql[64 * half..], &qh[32 * half..]);
        for l in 0..32 {
            let q = [
                (l_[l] & 0xF) | ((hh[l] & 3) << 4),
                (l_[l + 32] & 0xF) | (((hh[l] >> 2) & 3) << 4),
                (l_[l] >> 4) | (((hh[l] >> 4) & 3) << 4),
                (l_[l + 32] >> 4) | (((hh[l] >> 6) & 3) << 4),
            ];
            for (k, &qk) in q.iter().enumerate() {
                let i = 128 * half + 32 * k + l;
                out[i] = (qk as i32 - 32, d * sc[i / 16] as i8 as f32);
            }
        }
    }
    out
}

/// Dequantizes `n` elements of type `t`.
pub fn dequantize(t: GgmlType, bytes: &[u8], n: usize) -> Vec<f32> {
    let (e, bsz) = t.block();
    let mut y = vec![0f32; n];
    y.par_chunks_mut(e).zip(bytes.par_chunks(bsz)).with_min_len(256).for_each(|(out, blk)| dequant_block(t, blk, out));
    y
}

/// The 256 2-bit values of a Q2_K block in element order.
pub(crate) fn q2k_values(b: &[u8]) -> [u8; 256] {
    let qs = &b[16..80];
    let mut out = [0u8; 256];
    for (e, o) in out.iter_mut().enumerate() {
        let (n, r) = (e / 128, e % 128);
        *o = (qs[32 * n + r % 32] >> (2 * (r / 32))) & 3;
    }
    out
}

/// The 16 signed 6-bit scales of a Q3_K block (before the offset of 32), from the 12 packed bytes.
fn q3k_scales(raw: &[u8]) -> [i8; 16] {
    let mut aux = [0u32; 4];
    for (i, a) in aux.iter_mut().enumerate().take(3) {
        *a = u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
    }
    let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    aux[0] = (aux[0] & k2) | ((tmp & k1) << 4);
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
    let mut scales = [0i8; 16];
    for (o, x) in scales.iter_mut().zip(aux.iter().flat_map(|a| a.to_le_bytes())) {
        *o = x as i8;
    }
    scales
}

/// The 256 `(q - 4, scale - 32)` pairs of a Q3_K block in element order.
pub(crate) fn q3k_values(b: &[u8]) -> [(i8, i8); 256] {
    let (hm, qs) = (&b[0..32], &b[32..96]);
    let scales = q3k_scales(&b[96..108]);
    std::array::from_fn(|e| {
        let (n, r) = (e / 128, e % 128);
        let (j, idx) = (r / 32, r % 32);
        let lo = (qs[32 * n + idx] >> (2 * j)) & 3;
        let hi = (hm[idx] >> (4 * n + j)) & 1;
        ((lo | (hi << 2)) as i8 - 4, scales[e / 16] - 32)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_type_and_its_number_go_both_ways() {
        for &(t, id) in &IDS {
            assert_eq!((t.id(), GgmlType::from_id(id).unwrap()), (id, t));
        }
        let mut ids: Vec<u32> = IDS.iter().map(|&(_, i)| i).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), IDS.len(), "a number is given to two types");
        assert!(GgmlType::from_id(4).is_err());
    }

    #[test]
    fn iq4_nl_is_a_block_of_32_with_one_scale() {
        // (ggml's dequantize_row_iq4_nl: the low nibbles are the first 16 values, the high ones the last 16)
        let mut b = vec![0u8; 18];
        b[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for j in 0..16 {
            b[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let y = dequantize(GgmlType::Iq4Nl, &b, 32);
        for j in 0..16 {
            assert_eq!(y[j], 0.5 * IQ4_VALUES[j] as f32);
            assert_eq!(y[j + 16], 0.5 * IQ4_VALUES[15 - j] as f32);
        }
        assert_eq!(GgmlType::Iq4Nl.bytes_for(64), 36);
    }
}
