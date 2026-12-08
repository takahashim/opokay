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

    /// Rows `from..to` of a matrix, without copying (rows are contiguous). Fails when this is not a
    /// matrix with those rows, or its rows are not whole blocks.
    pub fn rows(&self, from: usize, to: usize) -> Result<TensorRef> {
        let &[n, k] = &self.shape[..] else { bail!("cutting rows needs a matrix, not shape {:?}", self.shape) };
        ensure!(from <= to && to <= n, "rows {from}..{to} of a matrix of {n} rows");
        ensure!(k.is_multiple_of(self.dtype.block().0), "rows of {k} values are not whole {:?} blocks", self.dtype);
        let row = self.dtype.bytes_for(k);
        Ok(TensorRef {
            start: self.start + from * row,
            len: (to - from) * row,
            shape: vec![to - from, k],
            ..self.clone()
        })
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

    /// A q or k projection of a llama GGUF file with its rows put back in the checkpoint's
    /// order. llama.cpp's converter permutes those rows (its `LlamaModel.permute`: a head's
    /// rows reshaped as `(2, head_dim / 2)` and transposed) for GGML's interleaved rope;
    /// opokay's rope is NeoX (rotate-half), which pairs a head's first half with its second,
    /// so a file's rows are un-permuted as they are read. A row is whole blocks in every
    /// format, so the permutation moves row bytes as they are. `heads` is the projection's
    /// own head count (the KV heads for k).
    pub fn llama_unpermute(&self, heads: usize) -> Result<TensorRef> {
        let &[n, k] = &self.shape[..] else { bail!("un-permuting needs a matrix") };
        ensure!(heads >= 1 && n.is_multiple_of(heads), "rows {n} are not a whole number of heads {heads}");
        let hd = n / heads;
        ensure!(hd >= 2 && hd.is_multiple_of(2), "a head of {hd} rows does not split in two halves");
        let row = self.dtype.bytes_for(k);
        let b = self.bytes();
        let mut bytes = vec![0u8; b.len()];
        for h in 0..heads {
            for r in 0..hd {
                // (the file's row r of a head is the checkpoint's row (r % 2) * hd / 2 + r / 2)
                let src = (h * hd + r) * row;
                let dst = (h * hd + (r % 2) * (hd / 2) + r / 2) * row;
                bytes[dst..dst + row].copy_from_slice(&b[src..src + row]);
            }
        }
        Ok(Self::from_bytes(self.shape.clone(), self.dtype, bytes))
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
    fn rows_are_a_view_of_the_same_bytes() {
        let t = TensorRef::from_f32(vec![4, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        assert_eq!(t.rows(1, 3).unwrap().to_f32_vec(), [2.0, 3.0, 4.0, 5.0]);
        assert_eq!(t.rows(1, 3).unwrap().shape, [2, 2]);
        assert_eq!(t.rows(4, 4).unwrap().shape, [0, 2]);
        assert!(t.rows(3, 5).is_err() && t.rows(2, 1).is_err());
    }

    #[test]
    fn llama_unpermute_restores_the_checkpoint_rows() {
        // (one head of 4 rows: the file's order is the checkpoint's (2, 2) transposed)
        let t = TensorRef::from_f32(vec![4, 1], &[10.0, 11.0, 12.0, 13.0]);
        let back = t.llama_unpermute(1).unwrap();
        assert_eq!(back.to_f32_vec(), [10.0, 12.0, 11.0, 13.0]);
        // (two heads of 4: each head is un-permuted within itself)
        let t = TensorRef::from_f32(vec![8, 1], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let back = t.llama_unpermute(2).unwrap();
        assert_eq!(back.to_f32_vec(), [0.0, 2.0, 1.0, 3.0, 4.0, 6.0, 5.0, 7.0]);
        assert!(t.llama_unpermute(3).is_err());
    }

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
