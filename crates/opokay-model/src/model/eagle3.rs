//! An EAGLE-3 draft head (LLM-jp-4's `llm-jp-4.2-8b-thinking-eagle3`): one Llama layer that drafts the
//! token after next, as the MTP head does, but from the inputs of three of the main model's
//! layers rather than from its last hidden state, over a smaller vocabulary of its own.
//!
//! The row of the pair `(p, x_{p+1})` starts from `g = fc · [h_a; h_b; h_c]`, the inputs of the
//! layers `a, b, c` at position `p`. The main model's pass computes `g` ([`Eagle3::mix`]), so what
//! a speculative round carries between passes is one tensor of the hidden width, like the MTP
//! head's. A chained draft takes the layer's own output, before its last norm, as its `g`.
//!
//! The layer's attention reads `[in_norm(e); hidden_norm(g)]`, twice the hidden width: its q, k and
//! v are split by columns into two products each. Its RoPE is scaled (YaRN), so the store has a
//! table of its own for the head's KV layer ([`crate::backend::DraftRope`]).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use opokay_core::{TensorRef, Weights, ggml::GgmlType};
use serde_json::Value;

use super::draft::load_matrix;
use super::products;
use crate::backend::{Backend, Qkv};
use crate::config::Config;

/// A tensor every such head has (its name tells the file from an MTP head's).
pub(super) const MARK: &str = "midlayer.hidden_norm.weight";

/// Whether `path` (a directory or a safetensors file) holds an EAGLE-3 head rather than an MTP
/// head. A path that cannot be read is not one: loading it says why.
pub fn is_eagle3(path: &Path) -> bool {
    if !path.is_dir() && opokay_core::gguf::is_gguf(path) {
        return false;
    }
    let w = if path.is_dir() { Weights::open(path) } else { Weights::open_file(path) };
    w.is_ok_and(|w| w.names().any(|n| n == MARK))
}

pub(super) struct Eagle3<W> {
    /// The RoPE frequencies of its attention.
    inv_freq: Vec<f32>,
    /// The main model's layers whose inputs `g` is made of, and the columns of `fc` for each.
    mix: [(usize, W); 3],
    in_norm: W,
    hidden_norm: W,
    /// q, k and v: the columns that take the token's embedding, and those that take `g`.
    qkv_e: [W; 3],
    qkv_g: [W; 3],
    /// What the RoPE scaling multiplies the attention scores by (cos and sin of q and of k).
    score_scale: f32,
    o: W,
    post_norm: W,
    gate_up: W,
    down: W,
    norm: W,
    lm_head: W,
    /// The main model's token of each row of `lm_head`.
    tokens: Vec<u32>,
}

impl<W> Eagle3<W> {
    /// Adds to `g` what it takes of the input `x` of layer `layer`.
    pub(super) fn mix<B: Backend<Weight = W>>(
        &self,
        b: &mut B,
        layer: usize,
        x: &B::Tensor,
        g: &mut Option<B::Tensor>,
    ) {
        for (_, w) in self.mix.iter().filter(|(l, _)| *l == layer) {
            let y = b.matmul(x, w);
            match g {
                Some(g) => b.add_assign(g, &y),
                None => *g = Some(y),
            }
        }
    }

    /// The layer over the pass's rows (their tokens' embeddings `e`, and `g`), with its K and V in
    /// the store's layer `full`: its output, before and after the last norm.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer<B: Backend<Weight = W>>(
        &self,
        b: &mut B,
        store: &mut B::Store,
        full: usize,
        e: &B::Tensor,
        g: &B::Tensor,
        rows: usize,
        eps: f32,
    ) -> (B::Tensor, B::Tensor) {
        let en = b.rmsnorm(e, &self.in_norm, eps);
        let gn = b.rmsnorm(g, &self.hidden_norm, eps);
        let [mut q, mut k, mut v] = products(b, &en, self.qkv_e.each_ref());
        let [qg, kg, vg] = products(b, &gn, self.qkv_g.each_ref());
        b.add_assign(&mut q, &qg);
        b.add_assign(&mut k, &kg);
        b.add_assign(&mut v, &vg);
        b.scale(&mut q, self.score_scale);
        let att = b.gated_attention(store, full, 1, &Qkv { q: &q, k: &k, v: &v, norms: None });
        let a = b.matmul(&att, &self.o);
        // (the residual is `g` as it came, not normed)
        let mut y = b.select_rows(g, &(0..rows).collect::<Vec<_>>());
        let n = b.add_rmsnorm(&mut y, &a, &self.post_norm, eps);
        let act = b.matmul_glu(&n, &self.gate_up);
        let d = b.matmul(&act, &self.down);
        let normed = b.add_rmsnorm(&mut y, &d, &self.norm, eps);
        (y, normed)
    }

    /// The logits of final-normed rows, over the main model's `vocab` (`-inf` for the tokens the head
    /// does not have).
    pub(super) fn logits<B: Backend<Weight = W>>(&self, b: &mut B, x: &B::Tensor, vocab: usize) -> Vec<f32> {
        let l = b.matmul(x, &self.lm_head);
        let l = b.to_host(&l);
        let n = self.tokens.len();
        let mut out = vec![f32::NEG_INFINITY; l.len() / n * vocab];
        for (row, l) in out.chunks_mut(vocab).zip(l.chunks(n)) {
            for (&t, &v) in self.tokens.iter().zip(l) {
                row[t as usize] = v;
            }
        }
        out
    }

    /// The matrices a draft reads (the output matrix apart), and those the main model's pass does.
    pub(super) fn matrices(&self) -> Vec<&W> {
        let mix = self.mix.iter().map(|(_, w)| w);
        self.qkv_e.iter().chain(&self.qkv_g).chain([&self.o, &self.gate_up, &self.down]).chain(mix).collect()
    }

    pub(super) fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    pub(super) fn lm_head(&self) -> &W {
        &self.lm_head
    }
}

/// The RoPE frequencies of a YaRN scaling and what it multiplies cos and sin by, as HF's
/// `_compute_yarn_parameters` (with its defaults: `beta_fast` 32, `beta_slow` 1).
fn yarn(dim: usize, theta: f64, factor: f64, original: f64) -> (Vec<f32>, f32) {
    let d = dim as f64;
    let at = |rotations: f64| d * (original / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
    let low = at(32.0).floor().max(0.0);
    let high = at(1.0).ceil().min(d - 1.0);
    let inv = (0..dim / 2)
        .map(|i| {
            let plain = 1.0 / theta.powf(2.0 * i as f64 / d);
            let ramp = ((i as f64 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
            (plain * (1.0 - ramp) + plain / factor * ramp) as f32
        })
        .collect();
    let scale = if factor > 1.0 { 0.1 * factor.ln() + 1.0 } else { 1.0 };
    (inv, scale as f32)
}

/// What the head's `config.json` says.
struct HeadConfig {
    inv_freq: Vec<f32>,
    /// What the RoPE scaling multiplies cos and sin by.
    rope_scale: f32,
    /// The main model's layers whose inputs the head reads.
    reads: [usize; 3],
}

impl HeadConfig {
    /// Of the head `c` for the model `cfg`, which it must fit.
    fn parse(c: &Value, cfg: &Config) -> Result<Self> {
        let num =
            |v: &Value, k: &str| v.get(k).and_then(Value::as_f64).with_context(|| format!("config.json: {k} missing"));
        let own = |cfg: &Config| [cfg.hidden_size, cfg.vocab_size, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim];
        let keys = ["hidden_size", "vocab_size", "num_attention_heads", "num_key_value_heads", "head_dim"];
        for (k, want) in keys.iter().zip(own(cfg)) {
            let v = num(c, k)? as usize;
            ensure!(v == want, "the draft head's {k} is {v}, the model's {want}");
        }
        for k in ["norm_before_residual", "norm_before_fc"] {
            ensure!(!c.get(k).and_then(Value::as_bool).unwrap_or(false), "an EAGLE-3 head with {k} is not supported");
        }
        let rope = c.get("rope_parameters").or_else(|| c.get("rope_scaling")).filter(|v| v.is_object());
        let theta = match rope.and_then(|r| r.get("rope_theta")).or_else(|| c.get("rope_theta")) {
            Some(v) => v.as_f64().context("rope_theta")?,
            None => 10000.0,
        };
        let dim = cfg.head_dim;
        let (inv_freq, rope_scale) = match rope {
            Some(r) => match r.get("rope_type").and_then(Value::as_str).unwrap_or("default") {
                "default" => yarn(dim, theta, 1.0, 1.0e9),
                "yarn" => {
                    for k in ["beta_fast", "beta_slow", "attention_factor", "mscale"] {
                        ensure!(r.get(k).is_none_or(Value::is_null), "yarn with {k} is not supported");
                    }
                    yarn(dim, theta, num(r, "factor")?, num(r, "original_max_position_embeddings")?)
                }
                other => anyhow::bail!("rope scaling {other:?} is not supported"),
            },
            None => yarn(dim, theta, 1.0, 1.0e9),
        };
        // (the layers EAGLE-3 reads unless a config says others: the ones vLLM and llama.cpp take)
        let n = cfg.layers.len();
        let reads: Vec<usize> = match c.get("eagle_aux_hidden_state_layer_ids").and_then(Value::as_array) {
            Some(v) => v.iter().filter_map(Value::as_u64).map(|v| v as usize).collect(),
            None => vec![2, n / 2, n.saturating_sub(3)],
        };
        let known = reads.iter().all(|&l| l < n);
        let reads = <[usize; 3]>::try_from(reads)
            .ok()
            .filter(|_| known)
            .with_context(|| format!("the head reads three of the {n} layers"))?;
        Ok(HeadConfig { inv_freq, rope_scale, reads })
    }
}

impl<W> Eagle3<W> {
    /// The head of the model `cfg`, from its tensors `map` and the `config.json` beside their `file`.
    pub(super) fn load<B: Backend<Weight = W>>(
        b: &mut B,
        cfg: &Config,
        map: &HashMap<String, TensorRef>,
        file: &Path,
        requant: Option<GgmlType>,
    ) -> Result<Self> {
        ensure!(cfg.is_llama(), "an EAGLE-3 head goes with a Llama model");
        let path = file.with_file_name("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("the head's {}", path.display()))?;
        let HeadConfig { inv_freq, rope_scale, reads: at } = HeadConfig::parse(&serde_json::from_str(&text)?, cfg)?;
        let (h, vocab) = (cfg.hidden_size, cfg.vocab_size);
        let get = |n: &str| map.get(n).with_context(|| format!("tensor {n} missing"));
        let layer = |n: &str| get(&format!("midlayer.{n}.weight"));
        let mat = |b: &mut B, t: &TensorRef| load_matrix(b, t, requant);
        let vector =
            |b: &mut B, t: &TensorRef| b.load_vector(&t.to_f32_vec().iter().map(|w| w - 1.0).collect::<Vec<_>>());

        let fc = get("fc.weight")?;
        ensure!(fc.shape == [h, 3 * h], "the head's fc has shape {:?}", fc.shape);
        let (fa, rest) = fc.split_cols(h)?;
        let (fb, fc) = rest.split_cols(h)?;
        let mix = [(at[0], mat(b, &fa)?), (at[1], mat(b, &fb)?), (at[2], mat(b, &fc)?)];

        let mut halves = |n: &str| -> Result<(W, W)> {
            let t = layer(n)?;
            ensure!(t.shape[1] == 2 * h, "the head's {n} has shape {:?}", t.shape);
            let (e, g) = t.split_cols(h)?;
            Ok((mat(b, &e)?, mat(b, &g)?))
        };
        let (qe, qg) = halves("self_attn.q_proj")?;
        let (ke, kg) = halves("self_attn.k_proj")?;
        let (ve, vg) = halves("self_attn.v_proj")?;

        // (`d2t[i]`: how far row `i`'s token lies past `i`)
        let d2t = Weights::i64s(file, "d2t")?;
        let tokens: Vec<u32> = d2t.iter().enumerate().map(|(i, d)| (i as i64 + d) as u32).collect();
        let out = get("lm_head.weight")?;
        ensure!(out.shape == [tokens.len(), h], "the head's lm_head has shape {:?}", out.shape);
        ensure!(tokens.iter().all(|&t| (t as usize) < vocab), "the head has tokens the model does not");

        let gate_up = TensorRef::stack_rows(&[layer("mlp.gate_proj")?, layer("mlp.up_proj")?])?;
        Ok(Eagle3 {
            inv_freq,
            mix,
            in_norm: vector(b, layer("input_layernorm")?)?,
            hidden_norm: vector(b, layer("hidden_norm")?)?,
            qkv_e: [qe, ke, ve],
            qkv_g: [qg, kg, vg],
            score_scale: rope_scale * rope_scale,
            o: mat(b, layer("self_attn.o_proj")?)?,
            post_norm: vector(b, layer("post_attention_layernorm")?)?,
            gate_up: mat(b, &gate_up)?,
            down: mat(b, layer("mlp.down_proj")?)?,
            norm: vector(b, get("norm.weight")?)?,
            lm_head: mat(b, out)?,
            tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{HeadConfig, yarn};
    use crate::config::Config;

    /// The fast pairs keep their frequency, the slow ones are divided by the factor (HF's
    /// `_compute_yarn_parameters` for the head's config: dim 128, theta 500000, 8 times 8192).
    #[test]
    fn yarn_divides_the_slow_pairs() {
        let (inv, scale) = yarn(128, 500000.0, 8.0, 8192.0);
        let plain = |i: usize| 1.0 / 500000f64.powf(2.0 * i as f64 / 128.0);
        assert_eq!(inv.len(), 64);
        assert!((scale - 1.2079442).abs() < 1e-6);
        // (the ramp runs from pair 18 to pair 35)
        for (i, &f) in inv.iter().enumerate().filter(|(i, _)| !(19..35).contains(i)) {
            let want = if i < 19 { plain(i) } else { plain(i) / 8.0 };
            assert!((f as f64 / want - 1.0).abs() < 1e-6, "{i}");
        }
        assert!(inv[26] as f64 > plain(26) / 8.0 && (inv[26] as f64) < plain(26));
    }

    /// A head's configuration must fit the model's, and says which layers it reads (or the usual
    /// three are taken).
    #[test]
    fn a_head_config_fits_its_model() {
        let shape =
            r#""hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":100"#;
        let model = format!(
            r#"{{"model_type":"llama","architectures":["LlamaForCausalLM"],{shape},"intermediate_size":128,
            "num_hidden_layers":8,"rms_norm_eps":1e-5,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
        );
        let cfg = Config::from_hf_json(&model).unwrap();
        let parse = |c: String| HeadConfig::parse(&serde_json::from_str(&c).unwrap(), &cfg);
        let c = parse(format!("{{{shape}}}")).unwrap();
        assert_eq!((c.reads, c.inv_freq.len(), c.rope_scale), ([2, 4, 5], 8, 1.0));
        let ids = |ids: &str| parse(format!(r#"{{{shape},"eagle_aux_hidden_state_layer_ids":{ids}}}"#));
        assert_eq!(ids("[1, 3, 7]").unwrap().reads, [1, 3, 7]);
        assert!(ids("[1, 3]").is_err() && ids("[1, 3, 8]").is_err());
        assert!(parse(format!("{{{}}}", shape.replace("64", "32"))).is_err());
        assert!(parse(format!(r#"{{{shape},"norm_before_fc":true}}"#)).is_err());
    }
}
