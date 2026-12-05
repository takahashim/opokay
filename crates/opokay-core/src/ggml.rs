//! GGML tensor types (as stored in GGUF files): dequantization to f32 on the CPU and
//! repacking of the common types into the layouts of [`crate::quant`] that the GPU
//! kernels read.
//!
//! Block layouts follow ggml's `ggml-common.h` / `dequantize_row_*` (QK_K = 256).

use anyhow::{Result, bail};
use half::f16;
use rayon::prelude::*;

use crate::iq_tables::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};

use crate::quant::{Q2Data, Q3Data, Q4Data, Q4KData, Q6Data, Q8Data};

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
    Iq4Xs,
    Iq3Xxs,
    Iq3S,
    Iq2S,
}

/// Every type with its `ggml_type` number in a file's tensor info: [`GgmlType::id`] and
/// [`GgmlType::from_id`] are the two directions of this one table.
const IDS: [(GgmlType, u32); 17] = [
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

fn h(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

/// Scale and min of sub-block `j` (0..8) from the 12 packed bytes of Q4_K/Q5_K.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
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
            let (sc, qs) = (&b[0..16], &b[16..80]);
            let (d, dmin) = (h(b, 80), h(b, 82));
            let (mut is, mut o) = (0, 0);
            for n in 0..2 {
                let q = &qs[32 * n..];
                for shift in [0, 2, 4, 6] {
                    for half in 0..2 {
                        let s = sc[is];
                        is += 1;
                        let (dl, ml) = (d * (s & 0xF) as f32, dmin * (s >> 4) as f32);
                        for l in 0..16 {
                            y[o] = dl * ((q[l + 16 * half] >> shift) & 3) as f32 - ml;
                            o += 1;
                        }
                    }
                }
            }
        }
        GgmlType::Q3K => {
            let (hm, qs, raw) = (&b[0..32], &b[32..96], &b[96..108]);
            let d = h(b, 108);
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
            let scales: Vec<i8> = aux.iter().flat_map(|a| a.to_le_bytes()).map(|x| x as i8).collect();
            let (mut is, mut o, mut m) = (0, 0, 1u8);
            for n in 0..2 {
                let q = &qs[32 * n..];
                for shift in [0, 2, 4, 6] {
                    for half in 0..2 {
                        let dl = d * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let i = l + 16 * half;
                            let v = ((q[i] >> shift) & 3) as i32 - if hm[i] & m != 0 { 0 } else { 4 };
                            y[o] = dl * v as f32;
                            o += 1;
                        }
                    }
                    m <<= 1;
                }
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

/// IQ3_XXS in the GPU's layout: per block of 256 values the 96 bytes after `d` as in the file
/// (64 grid indices, then 8 u32 of four 7-bit sign indices and a 4-bit scale), and the `d`
/// (f16) apart, padded to whole u32.
pub fn iq3x_from_iq3_xxs(bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
    split_d(bytes, 98)
}

/// Blocks of `bsz` bytes that start with an f16 `d` (IQ3_XXS, IQ3_S, IQ2_S): the rest of each
/// block as in the file, and the `d` apart, padded to whole u32.
pub fn split_d(bytes: &[u8], bsz: usize) -> (Vec<u8>, Vec<u8>) {
    let blocks = bytes.len() / bsz;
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
    let blocks = bytes.len() / 136;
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

/// The 256 `(q - 32, d * scale)` pairs of a Q6_K block, in element order. Element `i`
/// uses scale `i / 16`.
fn q6k_values(b: &[u8]) -> Vec<(i32, f32)> {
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

/// Q8_0 as [`Q8Data`] (identical values: 32 int8 and one f16 scale per block).
pub fn q8_from_q8_0(bytes: &[u8]) -> Q8Data {
    let nb = bytes.len() / 34;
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
    let nb = bytes.len() / 18;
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
    let bpr = k / 256;
    let row_bytes = 3 * k / 4;
    let ms = crate::quant::q6_meta_stride(k);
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

/// The 256 2-bit values of a Q2_K block in element order.
fn q2k_values(b: &[u8]) -> [u8; 256] {
    let qs = &b[16..80];
    let mut out = [0u8; 256];
    for (e, o) in out.iter_mut().enumerate() {
        let (n, r) = (e / 128, e % 128);
        *o = (qs[32 * n + r % 32] >> (2 * (r / 32))) & 3;
    }
    out
}

/// Q2_K as [`Q2Data`] for an `[n, k]` matrix: the same values.
pub fn q2_from_q2_k(bytes: &[u8], n: usize, k: usize) -> Q2Data {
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

/// The 256 `(q - 4, scale - 32)` pairs of a Q3_K block in element order.
fn q3k_values(b: &[u8]) -> Vec<(i8, i8)> {
    let (hm, qs, raw) = (&b[0..32], &b[32..96], &b[96..108]);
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
    let scales: Vec<i8> = aux.iter().flat_map(|a| a.to_le_bytes()).map(|x| x as i8 - 32).collect();
    (0..256)
        .map(|e| {
            let (n, r) = (e / 128, e % 128);
            let (j, idx) = (r / 32, r % 32);
            let lo = (qs[32 * n + idx] >> (2 * j)) & 3;
            let hi = (hm[idx] >> (4 * n + j)) & 1;
            ((lo | (hi << 2)) as i8 - 4, scales[e / 16])
        })
        .collect()
}

/// Q3_K as [`Q3Data`] for an `[n, k]` matrix: the same values.
pub fn q3_from_q3_k(bytes: &[u8], n: usize, k: usize) -> Q3Data {
    let bpr = k / 256;
    let row_bytes = 3 * k / 8;
    let ms = crate::quant::q6_meta_stride(k);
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
            let m = &p.meta[r * crate::quant::q6_meta_stride(k)..];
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
            let m = &p.meta[r * crate::quant::q6_meta_stride(k)..];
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
}
