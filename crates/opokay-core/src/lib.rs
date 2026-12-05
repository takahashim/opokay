//! What the models share: GGUF and safetensors files, the ggml and opokay quantization
//! formats, and the paged KV cache with the row metadata of a forward pass.

pub mod ggml;
pub mod gguf;
pub mod gguf_write;
pub mod hub;
pub mod iq_tables;
pub mod kv;
pub mod lora;
pub mod quant;
pub mod weights;

use anyhow::Result;

pub use kv::{KvCache, KvFull, MAX_CACHED, MIN_REUSE, PAGE, PageCopy, PassRows, SeqId};
pub use weights::{TensorRef, Weights, bf16_to_f32};

/// How matrix weights are stored on the backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quant {
    /// As in the checkpoint (bf16), lossless.
    #[default]
    Bf16,
    /// The file's own format where the backend can keep it (GGUF Q8_0, Q4_0, Q2_K, Q3_K,
    /// Q4_K, Q6_K on Vulkan), otherwise Q8.
    Auto,
    /// For draft models: like `Auto` for tensors of at most 4 bits per weight, `Q4` for
    /// the others (a Q2_K file keeps its Q2_K/Q3_K/Q4_K tensors and gets its Q6_K output
    /// matrix at 4 bits; a checkpoint becomes Q4 throughout).
    Auto4,
    /// Blocks of 32 int8 values sharing one f16 scale (`max|w| / 127`).
    Q8,
    /// Blocks of 32 4-bit values sharing one f16 scale (`max|w| / 7`). Lossy enough to
    /// change outputs; meant for the speculative draft model (Vulkan only).
    Q4,
    /// GGUF Q4_K (4.5 bits per value, with mins and 6-bit sub-block scales), quantized at load
    /// from what the file has (`quant::quantize_q4_k`); a Q4_K tensor stays as it is.
    Q4K,
}

impl std::str::FromStr for Quant {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "bf16" => Ok(Quant::Bf16),
            "auto" => Ok(Quant::Auto),
            "auto4" => Ok(Quant::Auto4),
            "q8" => Ok(Quant::Q8),
            "q4" => Ok(Quant::Q4),
            "q4k" => Ok(Quant::Q4K),
            _ => anyhow::bail!("unknown quantization {s:?} (expected auto, auto4, bf16, q8, q4 or q4k)"),
        }
    }
}

/// Row metadata of one forward pass. Rows of the same sequence are consecutive and have
/// consecutive positions; every row sees the keys of its own sequence at positions `<= pos`.
#[derive(Debug, Clone, Default)]
pub struct PassMeta {
    /// Token id of each row.
    pub ids: Vec<u32>,
    /// Absolute position of each row in its sequence.
    pub pos: Vec<u32>,
    /// Arena slot (`page * PAGE + pos % PAGE`) where the row's K/V are written.
    pub kv_slot: Vec<u32>,
    /// Offset of the row's sequence page table in `pages`.
    pub pt_off: Vec<u32>,
    /// Page tables of the sequences in the pass, concatenated.
    pub pages: Vec<u32>,
}

impl PassMeta {
    /// The pass of the rows `rows` alone (in that order), with the same page tables.
    pub fn select(&self, rows: &[usize]) -> PassMeta {
        let pick = |v: &[u32]| rows.iter().map(|&r| v[r]).collect();
        PassMeta {
            ids: pick(&self.ids),
            pos: pick(&self.pos),
            kv_slot: pick(&self.kv_slot),
            pt_off: pick(&self.pt_off),
            pages: self.pages.clone(),
        }
    }

    /// The page table of row `row`'s sequence (followed by those of later sequences).
    pub fn page_table(&self, row: usize) -> &[u32] {
        &self.pages[self.pt_off[row] as usize..]
    }

    /// The arena slot of position `pos` of row `row`'s sequence.
    pub fn slot(&self, row: usize, pos: usize) -> usize {
        kv::slot(self.page_table(row), pos)
    }
}

/// The largest `|a - b|` over two equal-length slices, NaN if any difference is NaN.
/// (`fold(0.0, f32::max)` drops a NaN: a kernel that gave NaN would pass a tolerance check.)
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slices of different lengths");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, |m, d| if m.is_nan() || d.is_nan() { f32::NAN } else { m.max(d) })
}

#[cfg(test)]
mod max_abs_diff_tests {
    use super::max_abs_diff;

    #[test]
    fn a_nan_is_not_dropped() {
        assert_eq!(max_abs_diff(&[1.0, 2.0, 5.0], &[1.5, 2.0, 3.0]), 2.0);
        assert!(max_abs_diff(&[1.0, f32::NAN, 5.0], &[1.0, 2.0, 5.0]).is_nan());
        assert!(max_abs_diff(&[f32::NAN, 1.0], &[0.0, 0.0]).is_nan());
        assert!(max_abs_diff(&[f32::INFINITY, 1.0], &[f32::INFINITY, 0.0]).is_nan());
        assert!(max_abs_diff(&[], &[]) == 0.0);
    }
}
