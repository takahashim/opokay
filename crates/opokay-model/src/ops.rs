//! f32 building blocks shared by the layers. Plain loops, written so that the compiler can
//! vectorize them; the order of every sum is fixed (it does not depend on the thread count).

use opokay_core::TensorRef;
use rayon::prelude::*;

/// A `[n, k]` weight matrix.
pub struct Mat {
    pub n: usize,
    pub k: usize,
    /// Tells this matrix from the others of the model (to attribute what runs through it).
    pub id: usize,
    data: Data,
}

fn next_id() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

enum Data {
    /// The checkpoint's bf16 bytes, read in place from the memory map.
    Borrowed(TensorRef),
    Bf16(Vec<u16>),
    F32(Vec<f32>),
    /// A GGUF file's blocks, dequantized a row at a time when read (a large quantized model
    /// as f32 would not fit in memory).
    Quant(TensorRef),
}

impl Mat {
    /// A matrix from a tensor: bf16 is kept as it is, anything else is dequantized to f32.
    pub fn from_tensor(t: &TensorRef) -> anyhow::Result<Self> {
        anyhow::ensure!(t.shape.len() == 2, "expected a matrix, got shape {:?}", t.shape);
        let (n, k) = (t.shape[0], t.shape[1]);
        use opokay_core::ggml::GgmlType;
        let data = if t.as_bf16().is_some() {
            Data::Borrowed(t.clone())
        } else if t.dtype == GgmlType::Bf16 {
            Data::Bf16(t.to_bf16_vec())
        } else if matches!(t.dtype, GgmlType::F32 | GgmlType::F16) {
            Data::F32(t.to_f32_vec())
        } else {
            Data::Quant(t.clone())
        };
        Ok(Mat { n, k, id: next_id(), data })
    }

    /// The rows of `parts` in order, in one matrix (bf16 if they all are, f32 otherwise).
    pub fn stack(parts: &[Mat]) -> anyhow::Result<Self> {
        let k = parts.first().map_or(0, |m| m.k);
        anyhow::ensure!(parts.iter().all(|m| m.k == k), "stacked matrices must have the same width");
        let n = parts.iter().map(|m| m.n).sum();
        let bf16 = |m: &Mat| match &m.data {
            Data::Borrowed(t) => Some(t.as_bf16().unwrap().to_vec()),
            Data::Bf16(v) => Some(v.clone()),
            Data::F32(_) | Data::Quant(_) => None,
        };
        let data = match parts.iter().map(bf16).collect::<Option<Vec<_>>>() {
            Some(rows) => Data::Bf16(rows.concat()),
            None => {
                let mut v = vec![0f32; n * k];
                for (i, row) in v.chunks_mut(k.max(1)).enumerate().take(n) {
                    let (mut i, mut m) = (i, 0);
                    while i >= parts[m].n {
                        i -= parts[m].n;
                        m += 1;
                    }
                    parts[m].row_into(i, row);
                }
                Data::F32(v)
            }
        };
        Ok(Mat { n, k, id: next_id(), data })
    }

    pub fn bytes(&self) -> usize {
        match &self.data {
            Data::Borrowed(t) => t.bytes().len(),
            Data::Bf16(v) => v.len() * 2,
            Data::F32(v) => v.len() * 4,
            Data::Quant(t) => t.bytes().len(),
        }
    }

    /// Row `i` as f32 into `out` (`k` long).
    pub fn row_into(&self, i: usize, out: &mut [f32]) {
        let k = self.k;
        match &self.data {
            Data::Borrowed(t) => bf16_row(&t.as_bf16().unwrap()[i * k..(i + 1) * k], out),
            Data::Bf16(v) => bf16_row(&v[i * k..(i + 1) * k], out),
            Data::F32(v) => out.copy_from_slice(&v[i * k..(i + 1) * k]),
            Data::Quant(t) => out.copy_from_slice(&t.row_f32(i)),
        }
    }
}

fn bf16_row(src: &[u16], out: &mut [f32]) {
    for (o, &b) in out.iter_mut().zip(src) {
        *o = f32::from_bits((b as u32) << 16);
    }
}

const LANES: usize = 16;

/// `sum(a[i] * b[i])` in 16 interleaved partial sums.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; LANES];
    let ((ac, ar), (bc, br)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (x, y) in ac.iter().zip(bc) {
        for j in 0..LANES {
            acc[j] += x[j] * y[j];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

/// `x [t, k] · w[n, k]^T -> [t, n]`.
pub fn matmul(x: &[f32], t: usize, w: &Mat) -> Vec<f32> {
    let (n, k) = (w.n, w.k);
    assert_eq!(x.len(), t * k);
    const ROWS: usize = 8;
    // Computed as [n, t] (each weight row is converted once and used by every input row),
    // then transposed.
    let mut by_row = vec![0f32; n * t];
    by_row.par_chunks_mut(t * ROWS).enumerate().for_each_init(
        || vec![0f32; k],
        |row, (blk, out)| {
            for (r, col) in out.chunks_mut(t).enumerate() {
                w.row_into(blk * ROWS + r, row);
                for (ti, o) in col.iter_mut().enumerate() {
                    *o = dot(&x[ti * k..(ti + 1) * k], row);
                }
            }
        },
    );
    if t == 1 {
        return by_row;
    }
    let mut y = vec![0f32; t * n];
    y.par_chunks_mut(n).enumerate().for_each(|(ti, out)| {
        for (i, o) in out.iter_mut().enumerate() {
            *o = by_row[i * t + ti];
        }
    });
    y
}

/// RMSNorm of every `h`-long row: `x / sqrt(mean(x^2) + eps) * (offset + w)`.
pub fn rmsnorm(x: &[f32], h: usize, w: &[f32], offset: f32, eps: f32) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    for (xr, yr) in x.chunks(h).zip(y.chunks_mut(h)) {
        rmsnorm_row(xr, w, offset, eps, yr);
    }
    y
}

pub fn rmsnorm_row(x: &[f32], w: &[f32], offset: f32, eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for ((o, &v), &wv) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * (offset + wv);
    }
}

/// The experts a token takes from its router logits: the `used` largest (ties to the lower
/// index), largest first, with the softmax of their logits as weights.
pub fn route(logits: &[f32], used: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    idx.truncate(used);
    let top = logits[idx[0]];
    let e: Vec<f32> = idx.iter().map(|&i| (logits[i] - top).exp()).collect();
    let sum: f32 = e.iter().sum();
    idx.into_iter().zip(e).map(|(i, v)| (i, v / sum)).collect()
}

/// GELU with tanh's approximation.
pub fn gelu(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `log(1 + exp(x))`, linear above 20 like torch.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// `x / sqrt(sum(x^2) + eps)` in place.
pub fn l2norm(x: &mut [f32], eps: f32) {
    let s: f32 = x.iter().map(|v| v * v).sum();
    let r = 1.0 / (s + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= r);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_a_plain_sum() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.25 - 3.0).collect();
        let b: Vec<f32> = (0..37).map(|i| 1.0 / (i as f32 + 1.0)).collect();
        let want: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
        assert!((dot(&a, &b) as f64 - want).abs() < 1e-4);
    }

    #[test]
    fn activations() {
        assert_eq!(softplus(30.0), 30.0);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
        let mut v = [3.0f32, 4.0];
        l2norm(&mut v, 0.0);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
    }
}
