//! An importance matrix: for each weight of a model, the mean square of the values its columns met
//! when the model ran on some text. The K-quantizers weigh the error of a column by it
//! ([`crate::quantize::quantize_k`]): a column that sees large inputs matters more.
//!
//! The files are llama.cpp's (`llama-imatrix`): a GGUF file with `NAME.in_sum2` (the sums of squares, `[experts,
//! columns]`) and `NAME.counts` (the rows each was summed over) per weight, or the older flat `.dat`.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::ggml::GgmlType;
use crate::gguf::{Gguf, is_gguf};
use crate::gguf_write::{GgufWriter, Meta, OutType, encode};

/// The mean square of the input of each weight's columns, by the weight's GGUF name.
#[derive(Debug, Default, Clone)]
pub struct Imatrix {
    entries: BTreeMap<String, Vec<f32>>,
    /// The chunks of text it was made from.
    pub chunks: usize,
}

/// What a weight's inputs add up to: the sum of squares of each column, and the rows summed.
#[derive(Debug, Clone, Default)]
pub struct Sums {
    pub sum2: Vec<f64>,
    pub rows: usize,
}

impl Imatrix {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The importance of each column of the weight `name`.
    pub fn get(&self, name: &str) -> Option<&[f32]> {
        self.entries.get(name).map(Vec::as_slice)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// From sums as a run of the model collected them.
    pub fn from_sums(sums: impl IntoIterator<Item = (String, Sums)>, chunks: usize) -> Self {
        let entries = sums
            .into_iter()
            .filter(|(_, s)| s.rows > 0)
            .map(|(name, s)| (name, s.sum2.iter().map(|&v| (v / s.rows as f64) as f32).collect()))
            .collect();
        Imatrix { entries, chunks }
    }

    /// Reads llama.cpp's GGUF imatrix, or its legacy `.dat`.
    pub fn load(path: &Path) -> Result<Self> {
        if is_gguf(path) { Self::load_gguf(path) } else { Self::load_legacy(path) }
    }

    fn load_gguf(path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let tensor = |name: &str| g.tensors.iter().find(|(n, _)| n == name).map(|(_, t)| t);
        let mut entries = BTreeMap::new();
        for (name, t) in &g.tensors {
            let Some(base) = name.strip_suffix(".in_sum2") else { continue };
            let counts = tensor(&format!("{base}.counts")).with_context(|| format!("{base}: sums without counts"))?;
            ensure!(t.dtype == GgmlType::F32 && counts.dtype == GgmlType::F32, "{base}: sums and counts are F32");
            let (sums, counts) = (t.to_f32_vec(), counts.to_f32_vec());
            let per = sums.len() / counts.len().max(1);
            ensure!(
                per * counts.len() == sums.len() && per > 0,
                "{base}: {} sums for {} counts",
                sums.len(),
                counts.len()
            );
            // (one matrix per expert; a count of 0 is a matrix that saw nothing: all weights 1)
            let mean = sums
                .chunks(per)
                .zip(&counts)
                .flat_map(|(s, &c)| s.iter().map(move |&v| if c > 0.0 { v / c } else { 1.0 }).collect::<Vec<_>>())
                .collect();
            entries.insert(base.to_string(), mean);
        }
        ensure!(!entries.is_empty(), "{} has no importance matrix in it", path.display());
        let chunks = match g.meta.get("imatrix.chunk_count") {
            Some(v) => v.as_u64().unwrap_or(0) as usize,
            None => 0,
        };
        Ok(Imatrix { entries, chunks })
    }

    fn load_legacy(path: &Path) -> Result<Self> {
        let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8]> {
            let end = at.checked_add(n).filter(|&e| e <= b.len()).context("the importance matrix file is cut short")?;
            let s = &b[at..end];
            at = end;
            Ok(s)
        };
        let i32_of = |s: &[u8]| i32::from_le_bytes(s.try_into().unwrap());
        let n = i32_of(take(4)?);
        if n < 1 {
            bail!("{} is neither a GGUF file nor an importance matrix", path.display());
        }
        let mut entries = BTreeMap::new();
        for _ in 0..n {
            let len = i32_of(take(4)?);
            ensure!((0..4096).contains(&len), "a tensor name of {len} bytes");
            let name = String::from_utf8_lossy(take(len as usize)?).into_owned();
            let ncall = i32_of(take(4)?);
            let nval = i32_of(take(4)?);
            ensure!(nval > 0, "{name}: {nval} values");
            let sums: Vec<f32> =
                take(4 * nval as usize)?.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let div = if ncall > 0 { ncall as f32 } else { 1.0 };
            entries.insert(name, sums.iter().map(|v| v / div).collect());
        }
        // (the chunk count follows, optionally)
        let chunks = take(4).map(|s| i32_of(s).max(0) as usize).unwrap_or(0);
        Ok(Imatrix { entries, chunks })
    }

    /// Writes llama.cpp's GGUF imatrix: what `llama-quantize --imatrix` reads. Each entry's counts are 1
    /// and its sums the means, so that reading it back gives the same numbers.
    pub fn save(&self, path: &Path, dataset: &str, chunk_size: usize) -> Result<()> {
        let mut w = GgufWriter::new();
        w.add("general.type", Meta::Str("imatrix".into()));
        w.add("imatrix.datasets", Meta::StrArray(vec![dataset.to_string()]));
        w.add("imatrix.chunk_count", Meta::U32(self.chunks as u32));
        w.add("imatrix.chunk_size", Meta::U32(chunk_size as u32));
        for (name, v) in &self.entries {
            let v = v.clone();
            w.add_tensor(&format!("{name}.in_sum2"), &[1, v.len()], OutType::F32, move || encode(OutType::F32, &v))?;
            w.add_tensor(&format!("{name}.counts"), &[1, 1], OutType::F32, || encode(OutType::F32, &[1.0]))?;
        }
        w.write(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("opokay-imatrix-{}-{name}", std::process::id()))
    }

    #[test]
    fn a_saved_matrix_reads_back() {
        let sums = [
            ("blk.0.attn_q.weight".to_string(), Sums { sum2: vec![4.0, 8.0, 0.0], rows: 4 }),
            ("blk.0.ffn_down.weight".to_string(), Sums { sum2: vec![1.0, 3.0], rows: 2 }),
            ("unused.weight".to_string(), Sums { sum2: vec![1.0], rows: 0 }),
        ];
        let m = Imatrix::from_sums(sums, 7);
        assert_eq!(m.len(), 2);
        assert_eq!(m.get("blk.0.attn_q.weight").unwrap(), [1.0, 2.0, 0.0]);
        let path = scratch("rt.gguf");
        let _ = std::fs::remove_file(&path);
        m.save(&path, "text.txt", 512).unwrap();
        let back = Imatrix::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(back.chunks, 7);
        assert_eq!(back.get("blk.0.ffn_down.weight").unwrap(), [0.5, 1.5]);
        assert_eq!(back.get("blk.0.attn_q.weight").unwrap(), [1.0, 2.0, 0.0]);
    }

    #[test]
    fn the_legacy_file_is_read_as_llama_cpp_does() {
        // (one entry: 2 values, summed over 4 calls, then the chunk count)
        let mut b = Vec::new();
        b.extend(1i32.to_le_bytes());
        b.extend(3i32.to_le_bytes());
        b.extend(b"a.w");
        b.extend(4i32.to_le_bytes());
        b.extend(2i32.to_le_bytes());
        b.extend(8.0f32.to_le_bytes());
        b.extend(2.0f32.to_le_bytes());
        b.extend(9i32.to_le_bytes());
        let path = scratch("legacy.dat");
        std::fs::write(&path, &b).unwrap();
        let m = Imatrix::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((m.get("a.w").unwrap(), m.chunks), (&[2.0, 0.5][..], 9));
        b.truncate(12);
        std::fs::write(&path, &b).unwrap();
        assert!(Imatrix::load(&path).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
