//! Memory-mapped safetensors (possibly sharded) access.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use crate::ggml::GgmlType;

/// Where the bytes of a tensor live: a memory-mapped file, or a buffer assembled in
/// memory (the browser reads the GGUF file the user chose into wasm memory).
#[derive(Clone)]
pub(crate) enum Backing {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    Mmap(Arc<Mmap>),
    Bytes(Arc<Vec<u8>>),
}

impl Backing {
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Backing::Mmap(m) => &m[..],
            Backing::Bytes(b) => &b[..],
        }
    }
}

/// A tensor living inside a memory-mapped file or an in-memory buffer: bf16 from
/// safetensors, or any [`GgmlType`] from a GGUF file. `shape` is row-major (`[N, K]`
/// for matrices).
#[derive(Clone)]
pub struct TensorRef {
    pub(crate) backing: Backing,
    pub(crate) start: usize,
    pub(crate) len: usize,
    pub shape: Vec<usize>,
    pub dtype: GgmlType,
}

impl TensorRef {
    /// Raw bytes in the file's encoding.
    pub fn bytes(&self) -> &[u8] {
        &self.backing.as_slice()[self.start..self.start + self.len]
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Reads the tensor's pages of a memory-mapped file in a thread of its own, so that they
    /// are in memory when its rows are asked for (it does not wait for them). For a table whose
    /// rows are read from the file as they are needed: a row first touched from the disk takes
    /// 0.1 to 0.2 ms, and the hint alone (`madvise`) did not always bring the pages in (M2,
    /// 512 rows of Gemma 4 E4B's per-layer table: 63 to 93 ms after another program had used
    /// the memory, 3 to 7 ms with the pages there).
    pub fn prefetch(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Backing::Mmap(m) = &self.backing {
            #[cfg(unix)]
            let _ = m.advise_range(memmap2::Advice::WillNeed, self.start, self.len);
            let (m, start, len) = (m.clone(), self.start, self.len);
            std::thread::spawn(move || {
                let sum = m[start..start + len].iter().step_by(4096).fold(0u8, |a, &b| a.wrapping_add(b));
                std::hint::black_box(sum);
            });
        }
    }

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

    /// Row `r` of a matrix as f32.
    pub fn row_f32(&self, r: usize) -> Vec<f32> {
        self.dequantized_rows(r..r + 1)
    }

    /// The rows `rows` of a matrix as f32.
    fn dequantized_rows(&self, rows: std::ops::Range<usize>) -> Vec<f32> {
        let k = self.shape[1];
        let row = self.dtype.bytes_for(k);
        crate::ggml::dequantize(self.dtype, &self.bytes()[rows.start * row..rows.end * row], rows.len() * k)
    }

    /// A tensor of bf16 values held in memory.
    pub fn from_bf16(shape: Vec<usize>, data: Vec<u16>) -> TensorRef {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        Self::from_bytes(shape, GgmlType::Bf16, data.iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    /// A tensor of f32 values held in memory.
    pub fn from_f32(shape: Vec<usize>, data: &[f32]) -> TensorRef {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        Self::from_bytes(shape, GgmlType::F32, data.iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    /// A tensor of f16 values (rounded from `data`) held in memory.
    pub fn from_f16(shape: Vec<usize>, data: &[f32]) -> TensorRef {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        Self::from_bytes(shape, GgmlType::F16, data.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect())
    }

    /// A tensor of `dtype` held in memory (`bytes` in that type's encoding).
    pub fn from_bytes(shape: Vec<usize>, dtype: GgmlType, bytes: Vec<u8>) -> TensorRef {
        // (a length that is not the shape's would not fail later: `dequantize` stops at the
        // shorter of the two and leaves the rest 0)
        assert_eq!(
            bytes.len(),
            dtype.bytes_for(shape.iter().product()),
            "{} bytes for a {dtype:?} tensor of shape {shape:?}",
            bytes.len()
        );
        let len = bytes.len();
        TensorRef { backing: Backing::Bytes(Arc::new(bytes)), start: 0, len, shape, dtype }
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

    /// Borrows the data as raw bf16 `u16`s when it is bf16 and suitably aligned.
    pub fn as_bf16(&self) -> Option<&[u16]> {
        let b = self.bytes();
        if self.dtype == GgmlType::Bf16 && cfg!(target_endian = "little") && (b.as_ptr() as usize).is_multiple_of(2) {
            // SAFETY: aligned, length is even (bf16), and every bit pattern is a valid u16.
            Some(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) })
        } else {
            None
        }
    }

    /// Whether a GPU keeps this embedding table as the file's Q4_K blocks (93 MB for the 0.8B
    /// instead of 330 MB in bf16), on every device: the browser needs the room and WebGPU's
    /// buffer limits, and native keeps the same numbers (the rows are the exact dequantized
    /// values, not bf16-rounded), so the CLI and the browser translate alike. Any other
    /// table is kept as bf16 (`opokay_gpu`'s `load_embedding`).
    pub fn embedding_kept_as_q4k(&self) -> bool {
        self.dtype == GgmlType::Q4K && self.shape.len() == 2 && self.shape[1].is_multiple_of(256)
    }

    /// The values as bf16 (`u16`), dequantized and rounded when stored otherwise.
    pub fn to_bf16_vec(&self) -> Vec<u16> {
        if self.dtype == GgmlType::Bf16 {
            return self.bytes().as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
        }
        self.to_f32_vec().into_iter().map(f32_to_bf16).collect()
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        crate::ggml::dequantize(self.dtype, self.bytes(), self.numel())
    }
}

/// Round to nearest even (NaN stays NaN).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

pub struct Weights {
    pub(crate) tensors: HashMap<String, TensorRef>,
}

impl Weights {
    /// Opens `model.safetensors.index.json` shards or a single `model.safetensors`.
    pub fn open(dir: &Path) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if index.exists() {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&index)?)?;
            let map = v["weight_map"].as_object().context("weight_map")?;
            let mut f: Vec<String> = map.values().filter_map(|x| x.as_str().map(String::from)).collect();
            f.sort();
            f.dedup();
            f.into_iter().map(|n| dir.join(n)).collect()
        } else {
            vec![dir.join("model.safetensors")]
        };
        let mut tensors = HashMap::new();
        for path in files {
            Self::add_file(&path, &mut tensors)?;
        }
        Ok(Weights { tensors })
    }

    /// The tensors of one safetensors file.
    pub fn open_file(path: &Path) -> Result<Self> {
        let mut tensors = HashMap::new();
        Self::add_file(path, &mut tensors)?;
        Ok(Weights { tensors })
    }

    fn add_file(path: &Path, tensors: &mut HashMap<String, TensorRef>) -> Result<()> {
        let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the file is treated as read-only; modifying it while mapped is UB
        // like with any mmap-based loader.
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });
        let (header_len, meta) = SafeTensors::read_metadata(&mmap[..])?;
        let data_start = 8 + header_len;
        for (name, info) in meta.tensors() {
            // bf16 weights, plus the f32/f16 tensors some checkpoints keep in full
            // precision (Qwen3.5's `A_log` and `linear_attn.norm.weight`).
            let dtype = match info.dtype {
                Dtype::BF16 => GgmlType::Bf16,
                Dtype::F32 => GgmlType::F32,
                Dtype::F16 => GgmlType::F16,
                other => bail!("{name}: dtype {other:?} is not supported (expected BF16, F32 or F16)"),
            };
            let (s, e) = info.data_offsets;
            let tensor = TensorRef {
                backing: Backing::Mmap(mmap.clone()),
                start: data_start + s,
                len: e - s,
                shape: info.shape.clone(),
                dtype,
            };
            // (a name in two shards would make one of them disappear)
            ensure!(
                tensors.insert(name.clone(), tensor).is_none(),
                "{name} is in {} and in another file of the checkpoint",
                path.display()
            );
        }
        Ok(())
    }

    /// The tensors by name, for what edits them before the model is built (an adapter).
    pub fn into_tensors(self) -> HashMap<String, TensorRef> {
        self.tensors
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Result<&TensorRef> {
        self.tensors.get(name).with_context(|| format!("missing tensor {name}"))
    }

    pub fn get_shaped(&self, name: &str, shape: &[usize]) -> Result<&TensorRef> {
        let t = self.get(name)?;
        ensure!(t.shape == shape, "{name}: shape {:?}, expected {:?}", t.shape, shape);
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even_and_quiets_nans() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        // halfway between two bf16 values goes to the even one
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(f32_to_bf16(f32::from_bits(0x7f80_0001)), 0x7fc0);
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

    #[test]
    #[should_panic(expected = "bytes for a Q8_0 tensor")]
    fn bytes_of_the_wrong_length_are_refused() {
        // two rows of one Q8_0 block each need 68 bytes
        TensorRef::from_bytes(vec![2, 32], GgmlType::Q8_0, vec![0; 34]);
    }

    #[test]
    fn only_a_q4k_table_of_whole_blocks_stays_q4k_on_a_gpu() {
        let of = |dtype, shape: Vec<usize>, bytes: usize| TensorRef::from_bytes(shape, dtype, vec![0; bytes]);
        assert!(of(GgmlType::Q4K, vec![2, 256], 2 * 144).embedding_kept_as_q4k());
        // (not Q4_K, or rows that are not whole blocks of 256: bf16 on the GPU)
        assert!(!of(GgmlType::Q6K, vec![2, 256], 2 * 210).embedding_kept_as_q4k());
        assert!(!TensorRef::from_bf16(vec![2, 256], vec![0; 512]).embedding_kept_as_q4k());
    }
}
