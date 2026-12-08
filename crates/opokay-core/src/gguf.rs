//! GGUF files (llama.cpp): metadata and tensors, under the file's own names.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;

use crate::ggml::GgmlType;
use crate::weights::{Backing, TensorRef};

/// The type of a metadata value, by the number the file gives it (the reader and the
/// writer, [`crate::gguf_write`], both go by this one table).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    Str = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl ValueType {
    pub fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => ValueType::U8,
            1 => ValueType::I8,
            2 => ValueType::U16,
            3 => ValueType::I16,
            4 => ValueType::U32,
            5 => ValueType::I32,
            6 => ValueType::F32,
            7 => ValueType::Bool,
            8 => ValueType::Str,
            9 => ValueType::Array,
            10 => ValueType::U64,
            11 => ValueType::I64,
            12 => ValueType::F64,
            other => bail!("unknown GGUF value type {other}"),
        })
    }

    /// The number the file gives this type.
    pub fn id(self) -> u32 {
        self as u32
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    /// Any GGUF integer type, exactly (`i128` holds both `u64` and `i64`).
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Int(i) => u64::try_from(*i).ok(),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(f) => Some(*f),
            Value::Int(i) => Some(*i as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
}

pub struct Gguf {
    pub meta: HashMap<String, Value>,
    /// Tensors under their GGUF names, in file order.
    pub tensors: Vec<(String, TensorRef)>,
}

/// The names of the `count` files of a split model, from any one of them: `-NNNNN-of-MMMMM.gguf`.
fn split_names(path: &Path, count: usize) -> Result<Vec<std::path::PathBuf>> {
    let name = path.file_name().and_then(|n| n.to_str()).context("a GGUF file name")?;
    let stem = name.strip_suffix(".gguf").context("a split GGUF file's name ends in .gguf")?;
    let (head, tail) = stem.rsplit_once("-of-").with_context(|| format!("{name} is not named -NNNNN-of-MMMMM.gguf"))?;
    let (base, _) = head.rsplit_once('-').with_context(|| format!("{name} is not named -NNNNN-of-MMMMM.gguf"))?;
    ensure!(tail.len() == 5 && tail.parse::<usize>().ok() == Some(count), "{name}: the metadata says {count} parts");
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    Ok((1..=count).map(|i| dir.join(format!("{base}-{i:05}-of-{count:05}.gguf"))).collect())
}

/// True when `path` is a GGUF file (by its magic).
pub fn is_gguf(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    path.is_file() && std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut magic)).is_ok() && &magic == b"GGUF"
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

/// A count, size or offset from the file as a `usize`. On wasm32 a `u64 as usize` would
/// drop the upper 32 bits (2^32 tensors would read as none), so values that do not fit
/// are errors.
fn to_usize(v: u64, what: impl FnOnce() -> String) -> Result<usize> {
    usize::try_from(v).map_err(|_| anyhow::anyhow!("{}: {v} does not fit in memory", what()))
}

/// How deep arrays may nest (real files have none: a string list is the deepest). The
/// parser recurses, and a corrupt file must not be able to overflow the stack with it.
const MAX_ARRAY_DEPTH: usize = 4;

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        // Lengths come from the file: checked so that a corrupt one cannot overflow.
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).context("GGUF header is truncated")?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = to_usize(self.u64()?, || "GGUF string length".into())?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value_type(&mut self) -> Result<ValueType> {
        ValueType::from_id(self.u32()?)
    }
    fn value(&mut self, t: ValueType, depth: usize) -> Result<Value> {
        Ok(match t {
            ValueType::U8 => Value::Int(self.take(1)?[0] as i128),
            ValueType::I8 => Value::Int(self.take(1)?[0] as i8 as i128),
            ValueType::U16 => Value::Int(u16::from_le_bytes(self.take(2)?.try_into()?) as i128),
            ValueType::I16 => Value::Int(i16::from_le_bytes(self.take(2)?.try_into()?) as i128),
            ValueType::U32 => Value::Int(self.u32()? as i128),
            ValueType::I32 => Value::Int(self.u32()? as i32 as i128),
            ValueType::F32 => Value::Float(f32::from_le_bytes(self.take(4)?.try_into()?) as f64),
            ValueType::Bool => Value::Bool(self.take(1)?[0] != 0),
            ValueType::Str => Value::Str(self.string()?),
            ValueType::Array => {
                ensure!(depth < MAX_ARRAY_DEPTH, "GGUF arrays nest deeper than {MAX_ARRAY_DEPTH} levels");
                let it = self.value_type()?;
                let n = to_usize(self.u64()?, || "GGUF array length".into())?;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(it, depth + 1)?);
                }
                Value::Array(v)
            }
            ValueType::U64 => Value::Int(self.u64()? as i128),
            ValueType::I64 => Value::Int(self.u64()? as i64 as i128),
            ValueType::F64 => Value::Float(f64::from_le_bytes(self.take(8)?.try_into()?)),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: read-only mapping; modifying the file while mapped is UB like with any
        // mmap-based loader.
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });
        Self::from_backing(Backing::Mmap(mmap)).with_context(|| format!("reading {}", path.display()))
    }

    /// A model that may be split in files (`NAME-00001-of-00003.gguf`, the metadata's `split.count`):
    /// the metadata of the first and the tensors of every part, in order. Any part can be named; a
    /// file that is not split opens as [`Gguf::open`].
    pub fn open_split(path: &Path) -> Result<Self> {
        let g = Self::open(path)?;
        let count = g.meta.get("split.count").and_then(Value::as_u64).unwrap_or(1) as usize;
        if count <= 1 {
            return Ok(g);
        }
        let parts = split_names(path, count)?;
        // (the metadata lives in the first part, whichever one was named)
        let mut all = Self::open(&parts[0])?;
        for part in &parts[1..] {
            all.tensors.extend(Self::open(part)?.tensors);
        }
        Ok(all)
    }

    /// Parses a GGUF file already in memory (the browser reads the file the user chose).
    pub fn parse(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(Backing::Bytes(Arc::new(bytes)))
    }

    fn from_backing(backing: Backing) -> Result<Self> {
        let bytes = backing.as_slice();
        let mut r = Reader { b: bytes, at: 0 };
        ensure!(r.take(4)? == b"GGUF", "not a GGUF file");
        let version = r.u32()?;
        ensure!(version == 2 || version == 3, "GGUF version {version} is not supported");
        let n_tensors = to_usize(r.u64()?, || "GGUF tensor count".into())?;
        let n_kv = to_usize(r.u64()?, || "GGUF metadata count".into())?;
        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let k = r.string()?;
            let t = r.value_type()?;
            meta.insert(k, r.value(t, 0)?);
        }
        // Counts come from the file: reserve little up front and let a truncated file
        // fail on its first missing byte.
        let mut infos = Vec::with_capacity(n_tensors.min(1 << 16));
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            let mut dims = Vec::with_capacity(nd.min(8));
            for _ in 0..nd {
                dims.push(to_usize(r.u64()?, || format!("{name}: dimension"))?);
            }
            let t = GgmlType::from_id(r.u32()?).with_context(|| format!("tensor {name}"))?;
            let off = to_usize(r.u64()?, || format!("{name}: offset"))?;
            infos.push((name, dims, t, off));
        }
        // An alignment that is there but not an unsigned integer is an error, not 32.
        let align = match meta.get("general.alignment") {
            None => 32,
            Some(v) => {
                let a = v.as_u64().context("GGUF alignment is not an unsigned integer")?;
                to_usize(a, || "GGUF alignment".into())?
            }
        };
        ensure!(align.is_power_of_two(), "GGUF alignment {align} is not a power of two");
        let data = r.at.checked_next_multiple_of(align).context("GGUF alignment overflows")?;
        let mut tensors = Vec::with_capacity(n_tensors.min(1 << 16));
        for (name, dims, t, off) in infos {
            // GGUF lists dimensions innermost first.
            let shape: Vec<usize> = dims.into_iter().rev().collect();
            let n = shape
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .with_context(|| format!("{name}: too many elements"))?;
            ensure!(n.is_multiple_of(t.block().0), "{name}: {n} elements do not fill {t:?} blocks");
            let len =
                (n / t.block().0).checked_mul(t.block().1).with_context(|| format!("{name}: too many elements"))?;
            ensure!(off.is_multiple_of(align), "{name}: offset {off} is not a multiple of the alignment {align}");
            let end = data.checked_add(off).and_then(|s| s.checked_add(len));
            ensure!(end.is_some_and(|e| e <= bytes.len()), "{name}: data beyond the end of the file");
            let start = data + off;
            tensors.push((name, TensorRef { backing: backing.clone(), start, len, shape, dtype: t }));
        }
        Ok(Gguf { meta, tensors })
    }

    /// The most common matrix type, for display (e.g. `Q4_K`).
    pub fn main_type(&self) -> Option<GgmlType> {
        let mut count: HashMap<GgmlType, usize> = HashMap::new();
        for (_, t) in &self.tensors {
            if t.shape.len() == 2 {
                *count.entry(t.dtype).or_default() += t.numel();
            }
        }
        count.into_iter().max_by_key(|&(_, n)| n).map(|(t, _)| t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct File(std::path::PathBuf);
    impl Drop for File {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write(name: &str, bytes: &[u8]) -> File {
        let p = std::env::temp_dir().join(format!("opokay-gguf-{}-{name}.gguf", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        File(p)
    }

    /// Header: magic, version 3, tensor and key/value counts.
    fn head(n_tensors: u64, n_kv: u64) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(n_tensors.to_le_bytes());
        b.extend(n_kv.to_le_bytes());
        b
    }

    fn string(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }

    /// One tensor entry: name, dims (innermost first), F32, offset.
    fn tensor(b: &mut Vec<u8>, dims: &[u64], off: u64) {
        string(b, "t");
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(0u32.to_le_bytes());
        b.extend(off.to_le_bytes());
    }

    fn open_err(name: &str, bytes: &[u8]) -> String {
        let f = write(name, bytes);
        match Gguf::open(&f.0) {
            Ok(_) => panic!("{name}: opened"),
            Err(e) => format!("{e:#}"),
        }
    }

    #[test]
    fn the_parts_of_a_split_model_are_named_from_any_one_of_them() {
        let want: Vec<std::path::PathBuf> =
            (1..=3).map(|i| format!("/m/Q-UD-Q4_K_M-0000{i}-of-00003.gguf").into()).collect();
        for part in &want {
            assert_eq!(split_names(part, 3).unwrap(), want);
        }
        assert!(split_names(Path::new("/m/model.gguf"), 3).is_err());
        // (a file that says another number of parts than its metadata)
        assert!(split_names(&want[0], 2).is_err());
    }

    #[test]
    fn corrupt_files_are_errors_not_panics() {
        // A string length near u64::MAX.
        let mut b = head(0, 1);
        b.extend(u64::MAX.to_le_bytes());
        assert!(open_err("strlen", &b).contains("truncated"));

        // Alignment 0.
        let mut b = head(0, 1);
        string(&mut b, "general.alignment");
        b.extend(4u32.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        assert!(open_err("align", &b).contains("power of two"));

        // A tensor offset that overflows (aligned, so that the overflow is what fails).
        let mut b = head(1, 0);
        tensor(&mut b, &[4], u64::MAX - 31);
        assert!(open_err("offset", &b).contains("beyond the end"));

        // Dimensions whose product overflows.
        let mut b = head(1, 0);
        tensor(&mut b, &[u64::MAX / 2, 4], 0);
        assert!(open_err("dims", &b).contains("too many elements"));

        // A huge tensor count in a short file. On wasm32 the count itself does not fit (2^32
        // would read as 0 with `as usize`).
        assert!(open_err("count", &head(u64::MAX, 0)).contains("truncated"));
        let e = open_err("count32", &head(1 << 32, 0));
        assert!(e.contains("truncated") || e.contains("does not fit"), "{e}");

        // An alignment of 2^63 puts the data beyond the file (on wasm32 it does not even
        // fit a `usize`).
        let mut b = head(1, 1);
        string(&mut b, "general.alignment");
        b.extend(10u32.to_le_bytes());
        b.extend((1u64 << 63).to_le_bytes());
        tensor(&mut b, &[4], 0);
        let e = open_err("align63", &b);
        assert!(e.contains("beyond the end") || e.contains("does not fit"), "{e}");

        // Arrays of arrays of arrays ...: an error, not a stack overflow.
        let mut b = head(0, 1);
        string(&mut b, "nested");
        b.extend(9u32.to_le_bytes());
        for _ in 0..100_000 {
            b.extend(9u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
        }
        assert!(open_err("nested", &b).contains("nest deeper"));

        // A negative (INT64) alignment is an error, not the default of 32.
        let mut b = head(0, 1);
        string(&mut b, "general.alignment");
        b.extend(11u32.to_le_bytes());
        b.extend((-64i64).to_le_bytes());
        assert!(open_err("negalign", &b).contains("not an unsigned integer"));

        // A tensor offset that is not a multiple of the alignment.
        let mut b = head(1, 0);
        tensor(&mut b, &[1], 4);
        b.resize(b.len().div_ceil(32) * 32 + 8, 0);
        assert!(open_err("misaligned", &b).contains("not a multiple of the alignment"));
    }

    #[test]
    fn value_types_have_the_numbers_of_the_format() {
        for id in 0..=12 {
            assert_eq!(ValueType::from_id(id).unwrap().id(), id);
        }
        assert!(ValueType::from_id(13).is_err());
        // (the numbers of the GGUF spec, for the types the writer uses)
        assert_eq!(
            [ValueType::U32.id(), ValueType::Str.id(), ValueType::Array.id(), ValueType::U64.id()],
            [4, 8, 9, 10]
        );
    }

    #[test]
    fn integers_keep_their_value() {
        // UINT64 at and above 2^63, and a negative INT64.
        let mut b = head(0, 3);
        for (k, t, v) in [("a", 10u32, u64::MAX), ("b", 10, 1 << 63), ("c", 11, (-5i64) as u64)] {
            string(&mut b, k);
            b.extend(t.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
        let g = Gguf::parse(b).unwrap();
        assert_eq!(g.meta["a"].as_u64(), Some(u64::MAX));
        assert_eq!(g.meta["b"].as_u64(), Some(1 << 63));
        assert_eq!((g.meta["c"].as_u64(), g.meta["c"].as_f64()), (None, Some(-5.0)));
    }

    #[test]
    fn first_rows_drops_the_trailing_rows() {
        // A [3, 2] F32 matrix (dims innermost first).
        let mut b = head(1, 0);
        tensor(&mut b, &[2, 3], 0);
        b.resize(b.len().div_ceil(32) * 32, 0);
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            b.extend(v.to_le_bytes());
        }
        let f = write("rows", &b);
        let g = Gguf::open(&f.0).unwrap();
        let t = &g.tensors[0].1;
        let top = t.first_rows(2).unwrap();
        assert_eq!((top.shape.clone(), top.to_f32_vec()), (vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]));
        assert!(t.first_rows(4).is_none());
    }

    #[test]
    fn first_rows_of_a_quantized_matrix() {
        // Two rows of one Q8_0 block each (f16 scale, then 32 int8 values).
        let mut b = head(1, 0);
        string(&mut b, "t");
        b.extend(2u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(8u32.to_le_bytes()); // Q8_0
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().div_ceil(32) * 32, 0);
        for (scale, base) in [(0x3c00u16, 1i8), (0x4000u16, -1i8)] {
            b.extend(scale.to_le_bytes()); // 1.0, then 2.0
            b.extend((0..32).map(|i| (base * (i as i8 % 5)) as u8));
        }
        let f = write("q8rows", &b);
        let g = Gguf::open(&f.0).unwrap();
        let t = &g.tensors[0].1;
        let all = t.to_f32_vec();
        let top = t.first_rows(1).unwrap();
        assert_eq!(top.shape, [1, 32]);
        assert_eq!(top.to_f32_vec(), all[..32]);
    }

    #[test]
    fn an_in_memory_file_parses_like_a_mapped_one() {
        let mut b = head(1, 0);
        tensor(&mut b, &[2], 0);
        b.resize(b.len().div_ceil(32) * 32, 0);
        b.extend(1.5f32.to_le_bytes());
        b.extend((-2.0f32).to_le_bytes());
        let f = write("mem", &b);
        let mapped = Gguf::open(&f.0).unwrap();
        let parsed = Gguf::parse(b).unwrap();
        assert_eq!(parsed.tensors.len(), mapped.tensors.len());
        assert_eq!(parsed.tensors[0].1.shape, mapped.tensors[0].1.shape);
        assert_eq!(parsed.tensors[0].1.dtype, mapped.tensors[0].1.dtype);
        assert_eq!(parsed.tensors[0].1.bytes(), mapped.tensors[0].1.bytes());
        assert_eq!(parsed.tensors[0].1.to_f32_vec(), [1.5, -2.0]);
    }

    #[test]
    fn a_small_valid_file_opens() {
        let mut b = head(1, 0);
        tensor(&mut b, &[2], 0);
        b.resize(b.len().div_ceil(32) * 32, 0);
        b.extend(1.5f32.to_le_bytes());
        b.extend((-2.0f32).to_le_bytes());
        let f = write("valid", &b);
        let g = Gguf::open(&f.0).unwrap();
        assert_eq!(g.tensors.len(), 1);
        assert_eq!(g.tensors[0].1.to_f32_vec(), [1.5, -2.0]);
    }
}
