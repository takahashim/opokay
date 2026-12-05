//! Cutting and joining matrices held as [`TensorRef`]s, in whatever format they are in: the first
//! rows, the two sides of a column, the parts stacked, a type quantized again. What they
//! make is a view of the same bytes where rows are contiguous, else a copy in memory.

use anyhow::{Context, Result, bail, ensure};

use crate::ggml::GgmlType;
use crate::weights::TensorRef;

impl TensorRef {
    /// The first `rows` rows of a matrix, without copying (rows are contiguous). `None`
    /// when this is not a matrix of at least `rows` rows whose rows are whole blocks.
    pub fn first_rows(&self, rows: usize) -> Option<TensorRef> {
        let &[n, k] = &self.shape[..] else { return None };
        if rows > n || !k.is_multiple_of(self.dtype.block().0) {
            return None;
        }
        Some(TensorRef { len: rows * self.dtype.bytes_for(k), shape: vec![rows, k], ..self.clone() })
    }

    /// The columns `[0, at)` and `[at, k)` of a matrix, as two matrices in its format (copied
    /// into memory); `at` must fall on a block boundary.
    pub fn split_cols(&self, at: usize) -> Result<(TensorRef, TensorRef)> {
        let &[n, k] = &self.shape[..] else { bail!("splitting needs a matrix") };
        let block = self.dtype.block().0;
        ensure!(at <= k && at.is_multiple_of(block) && k.is_multiple_of(block), "split at {at} of {k} columns");
        let (row, left) = (self.dtype.bytes_for(k), self.dtype.bytes_for(at));
        let b = self.bytes();
        let part = |range: std::ops::Range<usize>, cols: usize| {
            let mut bytes = Vec::with_capacity(n * (range.end - range.start));
            for r in 0..n {
                bytes.extend_from_slice(&b[r * row + range.start..r * row + range.end]);
            }
            Self::from_bytes(vec![n, cols], self.dtype, bytes)
        };
        Ok((part(0..left, at), part(left..row, k - at)))
    }

    /// The matrix quantized again to `to` (Q2_K or Q4_K), a few thousand rows at a time (the
    /// whole of a large one as f32 would take gigabytes).
    pub fn requantize(&self, to: GgmlType) -> Result<TensorRef> {
        let &[n, k] = &self.shape[..] else { bail!("requantizing needs a matrix") };
        ensure!(k.is_multiple_of(256), "{to:?} needs rows of whole blocks of 256 ({k} columns)");
        let quantize: fn(&[f32]) -> Vec<u8> = match to {
            GgmlType::Q2K => crate::quantize::quantize_q2_k,
            GgmlType::Q4K => crate::quantize::quantize_q4_k,
            _ => bail!("requantizing to {to:?} is not supported"),
        };
        let mut out = Vec::with_capacity(n * to.bytes_for(k));
        for r0 in (0..n).step_by(4096) {
            let r1 = (r0 + 4096).min(n);
            out.extend(quantize(&self.dequantized_rows(r0..r1)));
        }
        Ok(Self::from_bytes(vec![n, k], to, out))
    }

    /// The same bytes with another shape of as many values.
    pub fn reshaped(&self, shape: Vec<usize>) -> Result<TensorRef> {
        ensure!(shape.iter().product::<usize>() == self.numel(), "reshaping {:?} to {shape:?}", self.shape);
        Ok(TensorRef { shape, ..self.clone() })
    }

    /// Expert tensors `[experts, n_i, k]` (a GGUF file's `*_exps`) as one matrix
    /// `[experts * sum(n_i), k]` whose rows are, per expert, its rows of each part in order:
    /// expert `e`'s `[gate; up]` for `parts = [gate, up]`.
    pub fn stack_experts(parts: &[&TensorRef]) -> Result<TensorRef> {
        let first = parts.first().context("nothing to stack")?;
        let &[e, _, k] = &first.shape[..] else { bail!("expert tensors are [experts, n, k]") };
        for t in parts {
            ensure!(t.shape.len() == 3 && t.shape[0] == e && t.shape[2] == k, "expert tensors of other shapes");
            ensure!(t.dtype == first.dtype, "stacked expert tensors must share a type");
        }
        let per: Vec<usize> = parts.iter().map(|t| t.len / e).collect();
        let mut bytes = Vec::with_capacity(parts.iter().map(|t| t.len).sum());
        for x in 0..e {
            for (t, &n) in parts.iter().zip(&per) {
                bytes.extend_from_slice(&t.bytes()[x * n..(x + 1) * n]);
            }
        }
        let rows = e * parts.iter().map(|t| t.shape[1]).sum::<usize>();
        Ok(Self::from_bytes(vec![rows, k], first.dtype, bytes))
    }

    /// The rows of `parts` in order, as one matrix in their common format (copied into
    /// memory). The parts must be matrices of the same type and width.
    pub fn stack_rows(parts: &[&TensorRef]) -> Result<TensorRef> {
        let first = parts.first().context("nothing to stack")?;
        let &[_, k] = &first.shape[..] else { bail!("stacking needs matrices") };
        let mut n = 0;
        for t in parts {
            ensure!(t.shape.len() == 2 && t.shape[1] == k, "stacked matrices must have the same width");
            ensure!(t.dtype == first.dtype, "stacked matrices must share a type ({:?}, {:?})", first.dtype, t.dtype);
            n += t.shape[0];
        }
        let mut bytes = Vec::with_capacity(parts.iter().map(|t| t.len).sum());
        for t in parts {
            bytes.extend_from_slice(t.bytes());
        }
        Ok(Self::from_bytes(vec![n, k], first.dtype, bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experts_stack_per_expert() {
        let t = |base: u16| {
            let v: Vec<u16> = (0..2 * 2 * 3).map(|i| base + i).collect();
            TensorRef::from_bf16(vec![2, 2, 3], v)
        };
        let (g, u) = (t(0), t(100));
        let s = TensorRef::stack_experts(&[&g, &u]).unwrap();
        assert_eq!(s.shape, [8, 3]);
        let rows: Vec<u16> = s.to_bf16_vec().chunks(3).map(|r| r[0]).collect();
        // expert 0: its two gate rows, its two up rows; then expert 1's
        assert_eq!(rows, [0, 3, 100, 103, 6, 9, 106, 109]);
    }
}
