//! The tensors of a checkpoint, by their names in either format.

use std::collections::HashMap;

use anyhow::{Context, Result};
use opokay_core::TensorRef;

/// Tensors by name, with the naming of either checkpoint format.
pub(super) struct Source {
    pub(super) map: HashMap<String, TensorRef>,
    pub(super) gguf: bool,
    /// The HF checkpoint's norm weights are used as they are (Qwen2's `w * x`), not as `1 + w`.
    pub(super) plain_norm: bool,
}

/// The tensors of a [`Source`] whose names begin with a prefix (a layer's, mostly).
pub(super) struct Named<'a> {
    s: &'a Source,
    hf: String,
    gg: String,
}

impl<'a> Named<'a> {
    /// Those of them whose names go on with `hf` or `gg`.
    pub(super) fn at(&self, hf: &str, gg: &str) -> Named<'a> {
        self.s.at(&format!("{}{hf}", self.hf), &format!("{}{gg}", self.gg))
    }

    pub(super) fn get(&self, hf: &str, gg: &str) -> Result<&'a TensorRef> {
        self.s.get(&format!("{}{hf}", self.hf), &format!("{}{gg}", self.gg))
    }

    pub(super) fn vec(&self, hf: &str, gg: &str) -> Result<Vec<f32>> {
        Ok(self.get(hf, gg)?.to_f32_vec())
    }

    pub(super) fn norm(&self, hf: &str, gg: &str) -> Result<Vec<f32>> {
        self.s.norm(&format!("{}{hf}", self.hf), &format!("{}{gg}", self.gg))
    }
}

impl Source {
    /// The tensors under `hf` in an HF checkpoint, under `gg` in a GGUF file.
    pub(super) fn at(&self, hf: &str, gg: &str) -> Named<'_> {
        Named { s: self, hf: hf.into(), gg: gg.into() }
    }

    /// Layer `i`'s tensors (`hf`: the HF checkpoint's prefix of the layers' names).
    pub(super) fn layer(&self, hf: &str, i: usize) -> Named<'_> {
        self.at(&format!("{hf}layers.{i}."), &format!("blk.{i}."))
    }

    pub(super) fn get(&self, hf: &str, gg: &str) -> Result<&TensorRef> {
        let name = if self.gguf { gg } else { hf };
        self.map.get(name).with_context(|| format!("tensor {name} missing"))
    }

    pub(super) fn vec(&self, hf: &str, gg: &str) -> Result<Vec<f32>> {
        Ok(self.get(hf, gg)?.to_f32_vec())
    }

    /// An RMSNorm weight as the layer takes it (it computes `1 + w`): llama.cpp's converter adds
    /// the 1 to Qwen3.5's stored weight, and Qwen2's weight (in its checkpoint and in GGUF) is the
    /// factor itself, so either way the 1 is taken off.
    pub(super) fn norm(&self, hf: &str, gg: &str) -> Result<Vec<f32>> {
        let mut v = self.vec(hf, gg)?;
        if self.gguf || self.plain_norm {
            v.iter_mut().for_each(|x| *x -= 1.0);
        }
        Ok(v)
    }
}
