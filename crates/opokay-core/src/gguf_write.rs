//! Writing GGUF files (llama.cpp's format, version 3), and the three ways the converter
//! stores a weight: f16, bf16 and Q8_0 (f32 for the 1-d tensors that stay as they are).
//!
//! What a reader needs of a file is its header, its key-value pairs, a description of each
//! tensor (name, shape in ggml's order, type, offset), and the data of each tensor on a
//! 32-byte boundary. The tensors are given as closures here, run one at a time while the file
//! is written, so that quantizing a model does not hold a second copy of it.
//!
//! The file is written beside its destination and linked into place, so that a failure
//! leaves nothing, and an existing file is never replaced.

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use rayon::prelude::*;

use crate::bf16::f32_to_bf16;
use crate::ggml::GgmlType;
use crate::gguf::ValueType;

pub const GGUF_VERSION: u32 = 3;
/// `general.alignment` when a file does not say.
pub const ALIGNMENT: u64 = 32;
/// `general.quantization_version` (GGML_QNT_VERSION).
pub const QUANT_VERSION: u32 = 2;

/// How a tensor is stored in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutType {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
}

impl OutType {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "f32" => OutType::F32,
            "f16" => OutType::F16,
            "bf16" => OutType::Bf16,
            "q8_0" => OutType::Q8_0,
            "q4_k" | "q4k" => OutType::Q4K,
            "q5_k" | "q5k" => OutType::Q5K,
            "q6_k" | "q6k" => OutType::Q6K,
            other => bail!("unknown output type {other:?} (f32, f16, bf16, q8_0, q4_k, q5_k or q6_k)"),
        })
    }

    /// The type as the reader knows it (its number in the tensor info, its block).
    pub fn ggml_type(self) -> GgmlType {
        match self {
            OutType::F32 => GgmlType::F32,
            OutType::F16 => GgmlType::F16,
            OutType::Bf16 => GgmlType::Bf16,
            OutType::Q8_0 => GgmlType::Q8_0,
            OutType::Q4K => GgmlType::Q4K,
            OutType::Q5K => GgmlType::Q5K,
            OutType::Q6K => GgmlType::Q6K,
        }
    }

    /// `general.file_type` (`llama_ftype`) of a file whose weights are of this type.
    pub fn file_type(self) -> u32 {
        match self {
            OutType::F32 => 0,
            OutType::F16 => 1,
            OutType::Q8_0 => 7,
            // (`llama_ftype` has no file of one K-quant alone: the "small" mixture of each is the nearest)
            OutType::Q4K => 14,
            OutType::Q5K => 16,
            OutType::Q6K => 18,
            OutType::Bf16 => 32,
        }
    }

    /// Bytes of `n` values stored this way (`n` a multiple of the block).
    pub fn nbytes(self, n: usize) -> usize {
        self.ggml_type().bytes_for(n)
    }

    /// Whether a row of `cols` values can be stored this way: the quantized types take whole blocks.
    pub fn fits(self, cols: usize) -> bool {
        cols.is_multiple_of(self.ggml_type().block().0)
    }
}

/// `x` stored as `ty`, as llama.cpp's converter (`gguf-py`) stores it. `x` is the tensor in
/// row-major order; Q8_0 blocks run along it, so its last dimension has to be a multiple of 32.
pub fn encode(ty: OutType, x: &[f32]) -> Result<Vec<u8>> {
    encode_rows(ty, x, x.len(), None)
}

/// [`encode`] for a matrix of rows of `n_per_row` values, with `imatrix` (the importance of each of a row's
/// columns: the mean square of the input that column meets) for the K-quants, which weigh their error by it as
/// llama.cpp's `quantize_*_impl` do. The other types ignore it.
pub fn encode_rows(ty: OutType, x: &[f32], n_per_row: usize, imatrix: Option<&[f32]>) -> Result<Vec<u8>> {
    ensure!(x.len().is_multiple_of(ty.ggml_type().block().0), "{} values are not whole blocks of {ty:?}", x.len());
    Ok(match ty {
        OutType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        OutType::F16 => x.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect(),
        OutType::Bf16 => x.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect(),
        OutType::Q8_0 => {
            let mut out = vec![0u8; ty.nbytes(x.len())];
            out.par_chunks_mut(34).zip(x.par_chunks(32)).for_each(|(o, block)| q8_0_block(block, o));
            out
        }
        OutType::Q4K | OutType::Q5K | OutType::Q6K => {
            ensure!(n_per_row.is_multiple_of(256) && x.len().is_multiple_of(n_per_row), "rows of {n_per_row} values");
            ensure!(imatrix.is_none_or(|w| w.len() == n_per_row), "an importance for each of {n_per_row} columns");
            crate::quantize::quantize_k(ty.ggml_type(), x, n_per_row, imatrix)
        }
    })
}

/// One Q8_0 block, as gguf-py (and so ggml-quants.c's reference) makes it: the scale `d` is the
/// largest magnitude over 127, in f32, and each value is `x / d` rounded half away from zero;
/// `d` is stored as f16.
fn q8_0_block(block: &[f32], out: &mut [u8]) {
    let d = block.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    out[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
    for (o, &v) in out[2..].iter_mut().zip(block) {
        *o = (v * id).round() as i8 as u8;
    }
}

/// A value of the file's key-value section.
#[derive(Debug, Clone)]
pub enum Meta {
    U32(u32),
    I32(i32),
    U64(u64),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArray(Vec<String>),
    I32Array(Vec<i32>),
}

impl Meta {
    fn value_type(&self) -> ValueType {
        match self {
            Meta::U32(_) => ValueType::U32,
            Meta::I32(_) => ValueType::I32,
            Meta::F32(_) => ValueType::F32,
            Meta::Bool(_) => ValueType::Bool,
            Meta::Str(_) => ValueType::Str,
            Meta::StrArray(_) | Meta::I32Array(_) => ValueType::Array,
            Meta::U64(_) => ValueType::U64,
        }
    }

    fn write(&self, w: &mut impl Write) -> Result<()> {
        match self {
            Meta::U32(v) => w.write_all(&v.to_le_bytes())?,
            Meta::I32(v) => w.write_all(&v.to_le_bytes())?,
            Meta::U64(v) => w.write_all(&v.to_le_bytes())?,
            Meta::F32(v) => w.write_all(&v.to_le_bytes())?,
            Meta::Bool(v) => w.write_all(&[*v as u8])?,
            Meta::Str(s) => write_str(w, s)?,
            Meta::StrArray(items) => {
                w.write_all(&ValueType::Str.id().to_le_bytes())?;
                w.write_all(&(items.len() as u64).to_le_bytes())?;
                for s in items {
                    write_str(w, s)?;
                }
            }
            Meta::I32Array(items) => {
                w.write_all(&ValueType::I32.id().to_le_bytes())?;
                w.write_all(&(items.len() as u64).to_le_bytes())?;
                for v in items {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }
}

fn write_str(w: &mut impl Write, s: &str) -> Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

type Source<'a> = Box<dyn FnOnce() -> Result<Vec<u8>> + 'a>;

struct PendingTensor<'a> {
    name: String,
    /// ggml's order: the innermost (fastest) dimension first.
    ne: Vec<u64>,
    ty: OutType,
    nbytes: u64,
    data: Source<'a>,
}

/// Puts the finished file at `path`, which must not hold a file. A hard link fails where a file
/// is, which a rename would replace; that is why it is the way. Where the file system has no hard
/// links (FAT and exFAT, some network mounts) it fails otherwise, and the rename after a look
/// for the file is the next best.
fn place(staged: &Path, path: &Path) -> Result<()> {
    match std::fs::hard_link(staged, path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            bail!("{} exists; this does not replace a file", path.display())
        }
        Err(link) => place_by_rename(staged, path)
            .with_context(|| format!("placing {} (a hard link did not work either: {link})", path.display())),
    }
}

fn place_by_rename(staged: &Path, path: &Path) -> Result<()> {
    ensure!(!path.exists(), "{} exists; this does not replace a file", path.display());
    std::fs::rename(staged, path)?;
    Ok(())
}

/// A GGUF file being put together.
#[derive(Default)]
pub struct GgufWriter<'a> {
    meta: Vec<(String, Meta)>,
    tensors: Vec<PendingTensor<'a>>,
}

impl<'a> GgufWriter<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, key: &str, value: Meta) {
        self.meta.push((key.to_string(), value));
    }

    /// A tensor of `shape` (row-major, outermost first, as safetensors says it) stored as `ty`;
    /// `data` makes its bytes, `ty.nbytes(numel)` of them, when the file is written.
    pub fn add_tensor(
        &mut self,
        name: &str,
        shape: &[usize],
        ty: OutType,
        data: impl FnOnce() -> Result<Vec<u8>> + 'a,
    ) -> Result<()> {
        ensure!(!shape.is_empty(), "{name}: a tensor has at least one dimension");
        ensure!(
            ty.fits(*shape.last().unwrap()),
            "{name}: a row of {} is not whole blocks of {ty:?}",
            shape.last().unwrap()
        );
        let numel: usize = shape.iter().product();
        self.tensors.push(PendingTensor {
            name: name.to_string(),
            ne: shape.iter().rev().map(|&d| d as u64).collect(),
            ty,
            nbytes: ty.nbytes(numel) as u64,
            data: Box::new(data),
        });
        Ok(())
    }

    /// Writes the file to `path`, which must not exist. Nothing is left behind on failure.
    pub fn write(self, path: &Path) -> Result<()> {
        ensure!(!path.exists(), "{} exists; this does not replace a file", path.display());
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let file_name = path.file_name().context("the output has no file name")?.to_string_lossy();
        let staged: PathBuf = dir.join(format!(".{file_name}.part-{}", std::process::id()));
        let result = self.write_to(&staged).and_then(|()| place(&staged, path));
        let _ = std::fs::remove_file(&staged);
        result
    }

    fn write_to(self, path: &Path) -> Result<()> {
        let file = std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        w.write_all(b"GGUF")?;
        w.write_all(&GGUF_VERSION.to_le_bytes())?;
        w.write_all(&(self.tensors.len() as u64).to_le_bytes())?;
        w.write_all(&(self.meta.len() as u64).to_le_bytes())?;
        let mut written: u64 = 4 + 4 + 8 + 8;
        let mut counted = |w: &mut BufWriter<std::fs::File>, bytes: &[u8]| -> Result<()> {
            w.write_all(bytes)?;
            written += bytes.len() as u64;
            Ok(())
        };
        for (key, value) in &self.meta {
            let mut entry = Vec::new();
            write_str(&mut entry, key)?;
            entry.extend_from_slice(&value.value_type().id().to_le_bytes());
            value.write(&mut entry)?;
            counted(&mut w, &entry)?;
        }
        let mut offset = 0u64;
        for t in &self.tensors {
            let mut info = Vec::new();
            write_str(&mut info, &t.name)?;
            info.extend_from_slice(&(t.ne.len() as u32).to_le_bytes());
            for d in &t.ne {
                info.extend_from_slice(&d.to_le_bytes());
            }
            info.extend_from_slice(&t.ty.ggml_type().id().to_le_bytes());
            info.extend_from_slice(&offset.to_le_bytes());
            counted(&mut w, &info)?;
            offset += t.nbytes.next_multiple_of(ALIGNMENT);
        }
        let pad = written.next_multiple_of(ALIGNMENT) - written;
        w.write_all(&vec![0u8; pad as usize])?;
        for t in self.tensors {
            let bytes = (t.data)().with_context(|| format!("tensor {}", t.name))?;
            ensure!(bytes.len() as u64 == t.nbytes, "{}: {} bytes made, {} declared", t.name, bytes.len(), t.nbytes);
            w.write_all(&bytes)?;
            w.write_all(&vec![0u8; (t.nbytes.next_multiple_of(ALIGNMENT) - t.nbytes) as usize])?;
        }
        w.flush()?;
        w.get_ref().sync_all()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;

    /// The bytes gguf-py makes of the same values (`tests/golden/gen_gguf_quant.py`).
    #[test]
    fn the_three_types_are_what_gguf_py_stores() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/gguf_quant.json");
        let golden: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let hex = |key: &str| -> Vec<u8> {
            let s = golden[key].as_str().unwrap();
            (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
        };
        let x: Vec<f32> =
            golden["x"].as_array().unwrap().iter().map(|b| f32::from_bits(b.as_u64().unwrap() as u32)).collect();

        assert_eq!(encode(OutType::F16, &x).unwrap(), hex("f16"), "f16");
        assert_eq!(encode(OutType::Bf16, &x).unwrap(), hex("bf16"), "bf16");
        let kept: Vec<f32> = golden["q8_0_blocks"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|i| x[i.as_u64().unwrap() as usize * 32..][..32].to_vec())
            .collect();
        let got = encode(OutType::Q8_0, &kept).unwrap();
        let want = hex("q8_0");
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.chunks(34).zip(want.chunks(34)).enumerate() {
            assert_eq!(g, w, "q8_0 block {i}");
        }
    }

    #[test]
    fn q8_0_of_a_known_block() {
        // d = 127 / 127 = 1, so the values are themselves
        let mut x = vec![0.0f32; 32];
        x[0] = 127.0;
        x[1] = -3.5;
        x[2] = 2.5;
        let out = encode(OutType::Q8_0, &x).unwrap();
        assert_eq!(out.len(), 34);
        assert_eq!(f16::from_le_bytes([out[0], out[1]]).to_f32(), 1.0);
        // -3.5 and 2.5 round half away from zero
        assert_eq!(out[2] as i8, 127);
        assert_eq!(out[3] as i8, -4);
        assert_eq!(out[4] as i8, 3);
        // an all-zero block has a zero scale and zeros
        assert!(encode(OutType::Q8_0, &[0.0; 32]).unwrap().iter().all(|&b| b == 0));
    }

    #[test]
    fn q4_k_reads_back_close_to_what_was_written() {
        let x: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let bytes = encode(OutType::Q4K, &x).unwrap();
        assert_eq!(bytes.len(), 2 * 144);
        let y = crate::ggml::dequantize(GgmlType::Q4K, &bytes, x.len());
        let worst = x.iter().zip(&y).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        // (16 levels over a sub-block's range of about 4: half a step is 0.13)
        assert!(worst < 0.15, "worst error {worst}");
        assert!(OutType::Q4K.fits(512) && !OutType::Q4K.fits(64));
        assert_eq!(OutType::parse("Q4_K").unwrap(), OutType::Q4K);
    }

    #[test]
    fn a_row_that_is_not_whole_blocks_is_refused() {
        let mut w = GgufWriter::new();
        assert!(w.add_tensor("w", &[2, 33], OutType::Q8_0, || Ok(vec![])).is_err());
        assert!(w.add_tensor("w", &[2, 64], OutType::Q8_0, || Ok(vec![0; 136])).is_ok());
    }

    #[test]
    fn what_is_written_reads_back() {
        let dir = std::env::temp_dir().join(format!("opokay-gguf-write-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        let values: Vec<f32> = (0..6).map(|i| i as f32 * 0.5).collect();
        let wide: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.1).collect();
        let mut w = GgufWriter::new();
        w.add("general.architecture", Meta::Str("qwen2".into()));
        w.add("qwen2.block_count", Meta::U32(3));
        w.add("tokenizer.ggml.tokens", Meta::StrArray(vec!["a".into(), "bc".into()]));
        w.add("tokenizer.ggml.token_type", Meta::I32Array(vec![1, 3]));
        w.add("tokenizer.ggml.add_bos_token", Meta::Bool(false));
        w.add("qwen2.rope.freq_base", Meta::F32(1_000_000.0));
        w.add_tensor("blk.0.attn_norm.weight", &[6], OutType::F32, || encode(OutType::F32, &values)).unwrap();
        w.add_tensor("token_embd.weight", &[2, 32], OutType::Q8_0, || encode(OutType::Q8_0, &wide)).unwrap();
        w.write(&path).unwrap();

        let g = Gguf::open(&path).unwrap();
        assert_eq!(g.meta["general.architecture"].as_str(), Some("qwen2"));
        assert_eq!(g.meta["qwen2.block_count"].as_u64(), Some(3));
        assert_eq!(g.meta["qwen2.rope.freq_base"].as_f64(), Some(1_000_000.0));
        let names: Vec<&str> = g.tensors.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["blk.0.attn_norm.weight", "token_embd.weight"]);
        // ggml's order: the inner dimension first, so [2, 32] is the file's 32 x 2
        assert_eq!(g.tensors[1].1.shape, vec![2, 32]);
        assert_eq!(g.tensors[0].1.to_f32_vec(), values);

        // it is not replaced, and nothing is left beside it
        let again = GgufWriter::new();
        assert!(again.write(&path).is_err());
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left.len(), 1, "{left:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_is_placed_by_rename_where_it_cannot_be_linked_and_never_over_another() {
        let dir = std::env::temp_dir().join(format!("opokay-place-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (staged, target) = (dir.join("staged"), dir.join("target"));
        std::fs::write(&staged, b"new").unwrap();
        place_by_rename(&staged, &target).unwrap();
        assert_eq!((std::fs::read(&target).unwrap(), staged.exists()), (b"new".to_vec(), false));
        // a file already there stays, whichever way it is placed
        std::fs::write(&staged, b"newer").unwrap();
        assert!(place_by_rename(&staged, &target).is_err());
        assert!(place(&staged, &target).unwrap_err().to_string().contains("exists"));
        assert_eq!(std::fs::read(&target).unwrap(), b"new");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_failed_tensor_leaves_no_file() {
        let dir = std::env::temp_dir().join(format!("opokay-gguf-fail-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        let mut w = GgufWriter::new();
        w.add_tensor("w", &[4], OutType::F32, || bail!("the source could not be read")).unwrap();
        assert!(w.write(&path).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
