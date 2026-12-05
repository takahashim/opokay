//! A LoRA adapter (PEFT's `adapter_config.json` and `adapter_model.safetensors`) applied to a
//! checkpoint's weights in memory: `W = W0 + (alpha / r) B A`, as `merge_and_unload` does, without
//! writing the merged model anywhere.
//!
//! What an adapter is for is a few megabytes against a model of a gigabyte, so trying one, or
//! generating with the one a fine-tune just made, should not mean writing the model out again.
//! The adapter is read when the model is, and the weights it touches are replaced by the sums,
//! held in f32 (a bf16 weight rounded again would lose the small differences an adapter is made
//! of; only the adapted matrices grow, and the rest is the file's own).
//!
//! **It reads what it understands and refuses the rest**: an adapter that looks like a LoRA and is
//! not (rsLoRA scales by `alpha / sqrt(r)`, DoRA trains a magnitude, trained biases, a rank or
//! alpha for each layer) would be applied as something it is not.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde_json::Value;

use crate::bf16::f32_to_bf16;
use crate::ggml::GgmlType;
use crate::weights::{TensorRef, Weights};

/// What PEFT puts before a module's own path in the file.
const PREFIX: &str = "base_model.model.";
const LORA_A: &str = ".lora_A.weight";
const LORA_B: &str = ".lora_B.weight";
/// Where a trained row of a table lives in PEFT's file, beside the table's module.
const TOKEN_ROWS: &str = ".token_adapter.trainable_tokens_delta";

/// What was applied, for a line of the load's log.
#[derive(Debug, PartialEq, Eq)]
pub struct Applied {
    pub rank: usize,
    pub weights: usize,
    pub token_rows: usize,
}

/// The adapter in `dir`, applied to `tensors` (a checkpoint's weights by their names).
pub fn apply(tensors: &mut HashMap<String, TensorRef>, dir: &Path) -> Result<Applied> {
    let config = read_config(dir)?;
    let rank = config["r"].as_u64().context("adapter_config.json has no r")? as usize;
    let alpha = config["lora_alpha"].as_f64().context("adapter_config.json has no lora_alpha")? as f32;
    ensure!(rank > 0, "adapter_config.json: r is 0, which is no adapter");
    let scale = alpha / rank as f32;
    let adapter = Weights::open_file(&dir.join("adapter_model.safetensors"))
        .with_context(|| format!("reading the adapter in {}", dir.display()))?;

    let found = AdapterTensors::parse(&adapter)?;
    ensure!(!found.pairs.is_empty() || !found.rows.is_empty(), "the adapter in {} holds no weights", dir.display());

    for (target, pair) in &found.pairs {
        let (Some(a), Some(b)) = *pair else {
            bail!("{target}: half an adapter (one of lora_A and lora_B is missing)");
        };
        let base = tensors
            .get(target)
            .with_context(|| format!("the adapter is for {target}, which the model does not have"))?;
        let merged = merge(base, a, b, scale, rank).with_context(|| format!("applying the adapter to {target}"))?;
        tensors.insert(target.clone(), merged);
    }
    let weights = found.pairs.len();

    // PEFT's rows are the rows themselves (`index_copy`): they replace the table's
    let tokens = token_ids(&config)?;
    for (target, delta) in &found.rows {
        let base =
            tensors.get(target).with_context(|| format!("trained rows for {target}, which the model does not have"))?;
        tensors.insert(target.clone(), replace_rows(base, delta, &tokens)?);
    }
    Ok(Applied { rank, weights, token_rows: tokens.len() * found.rows.len() })
}

/// What an adapter's file holds, by the checkpoint weight each part belongs to.
struct AdapterTensors<'a> {
    /// `(lora_A, lora_B)` of each weight (either may be missing: that is for the caller to refuse).
    pairs: BTreeMap<String, (Option<&'a TensorRef>, Option<&'a TensorRef>)>,
    /// The trained rows of each table.
    rows: Vec<(String, &'a TensorRef)>,
}

impl<'a> AdapterTensors<'a> {
    /// Sorts the tensors of `adapter` by PEFT's naming; a name it does not know is an error.
    fn parse(adapter: &'a Weights) -> Result<Self> {
        let mut found = AdapterTensors { pairs: BTreeMap::new(), rows: Vec::new() };
        for name in adapter.names() {
            let t = adapter.get(name)?;
            let path = name
                .strip_prefix(PREFIX)
                .with_context(|| format!("{name} is not under {PREFIX}: not a tensor of a PEFT adapter this reads"))?;
            let path = without_adapter_name(path);
            if let Some(module) = path.strip_suffix(LORA_A) {
                found.pairs.entry(format!("{module}.weight")).or_default().0 = Some(t);
            } else if let Some(module) = path.strip_suffix(LORA_B) {
                found.pairs.entry(format!("{module}.weight")).or_default().1 = Some(t);
            } else if let Some(module) = path.strip_suffix(TOKEN_ROWS) {
                found.rows.push((format!("{module}.weight"), t));
            } else {
                bail!("{name} is neither a low-rank matrix nor trained rows: what else an adapter holds is not read");
            }
        }
        found.rows.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(found)
    }
}

/// PEFT names the adapter in the file (`lora_A.default.weight`, `trainable_tokens_delta.default`);
/// the path without it. Only the end of the path is looked at.
fn without_adapter_name(path: &str) -> String {
    if let Some(head) = path.strip_suffix(".default.weight") {
        format!("{head}.weight")
    } else if let Some(head) = path.strip_suffix(".default").filter(|h| h.ends_with(TOKEN_ROWS)) {
        head.to_string()
    } else {
        path.to_string()
    }
}

fn read_config(dir: &Path) -> Result<Value> {
    let path = dir.join("adapter_config.json");
    let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let config: Value = serde_json::from_str(&text).with_context(|| format!("{} is not JSON", path.display()))?;
    ensure!(
        config["peft_type"].as_str() == Some("LORA"),
        "{}: peft_type is {}, only LORA is read",
        path.display(),
        config["peft_type"]
    );
    for (key, plain, why) in [
        ("use_rslora", Value::Bool(false), "it scales by alpha / sqrt(rank), not alpha / rank"),
        ("use_dora", Value::Bool(false), "it also trains a magnitude vector per weight"),
        ("bias", Value::String("none".into()), "it trains biases too"),
        ("fan_in_fan_out", Value::Bool(false), "its weights are stored transposed"),
        ("modules_to_save", Value::Null, "it saves whole modules beside the low-rank matrices"),
    ] {
        let value = &config[key];
        if !(value.is_null() || *value == plain || value.as_array().is_some_and(Vec::is_empty)) {
            bail!("{}: {key} is {value}, and {why}; that is not a LoRA this reads", path.display());
        }
    }
    for key in ["rank_pattern", "alpha_pattern"] {
        if config[key].as_object().is_some_and(|o| !o.is_empty()) {
            bail!("{}: {key} gives some layers another rank or alpha than the rest", path.display());
        }
    }
    ensure!(
        config["target_modules"].is_array(),
        "{}: target_modules is not a list of names (a regular expression is not read)",
        path.display()
    );
    Ok(config)
}

/// `trainable_token_indices`: a list of ids, or ids by module, which must be one set.
fn token_ids(config: &Value) -> Result<Vec<usize>> {
    let ids = |v: &Value| -> Result<Vec<usize>> {
        v.as_array()
            .context("trainable_token_indices is not a list")?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize).context("a token id is not a number"))
            .collect()
    };
    match &config["trainable_token_indices"] {
        Value::Null => Ok(vec![]),
        v @ Value::Array(_) => ids(v),
        Value::Object(by_module) => {
            let sets: Vec<Vec<usize>> = by_module.values().map(ids).collect::<Result<_>>()?;
            ensure!(
                sets.windows(2).all(|w| w[0] == w[1]),
                "trainable_token_indices names different tokens for different modules"
            );
            Ok(sets.into_iter().next().unwrap_or_default())
        }
        other => bail!("trainable_token_indices is {other}"),
    }
}

/// `base + scale * B A`, in f32, and kept in f32.
fn merge(base: &TensorRef, a: &TensorRef, b: &TensorRef, scale: f32, rank: usize) -> Result<TensorRef> {
    let &[out, inner] = &base.shape[..] else { bail!("the weight is not a matrix") };
    ensure!(
        a.shape == [rank, inner],
        "lora_A is {:?}, and a rank-{rank} adapter for a weight of {inner} inputs has [{rank}, {inner}]",
        a.shape
    );
    ensure!(
        b.shape == [out, rank],
        "lora_B is {:?}, and a rank-{rank} adapter for a weight of {out} outputs has [{out}, {rank}]",
        b.shape
    );
    let (a, b) = (a.to_f32_vec(), b.to_f32_vec());
    let mut w = base.to_f32_vec();
    w.par_chunks_mut(inner).enumerate().for_each(|(row, w_row)| {
        let b_row = &b[row * rank..(row + 1) * rank];
        for (k, &bk) in b_row.iter().enumerate() {
            let a_row = &a[k * inner..(k + 1) * inner];
            let s = scale * bk;
            for (x, &ak) in w_row.iter_mut().zip(a_row) {
                *x += s * ak;
            }
        }
    });
    Ok(TensorRef::from_f32(base.shape.clone(), &w))
}

/// `base` with the rows `tokens` made `delta`'s rows.
fn replace_rows(base: &TensorRef, delta: &TensorRef, tokens: &[usize]) -> Result<TensorRef> {
    let &[vocab, dim] = &base.shape[..] else { bail!("the table is not a matrix") };
    ensure!(
        delta.shape == [tokens.len(), dim],
        "the trained rows are {:?}, and {} tokens of {dim} values were named",
        delta.shape,
        tokens.len()
    );
    let rows = delta.to_f32_vec();
    let mut w = base.to_f32_vec();
    for (i, &token) in tokens.iter().enumerate() {
        ensure!(token < vocab, "token {token} is not in a table of {vocab} rows");
        w[token * dim..(token + 1) * dim].copy_from_slice(&rows[i * dim..(i + 1) * dim]);
    }
    held_as(base, w)
}

/// `values` as a tensor of `like`'s shape and type.
fn held_as(like: &TensorRef, values: Vec<f32>) -> Result<TensorRef> {
    let shape = like.shape.clone();
    Ok(match like.dtype {
        GgmlType::F32 => TensorRef::from_f32(shape, &values),
        GgmlType::Bf16 => TensorRef::from_bf16(shape, values.into_iter().map(f32_to_bf16).collect()),
        GgmlType::F16 => TensorRef::from_f16(shape, &values),
        other => {
            bail!("a weight of type {other:?} cannot take an adapter (a checkpoint's own weights are f32, f16 or bf16)")
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn write_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let views: BTreeMap<String, safetensors::tensor::TensorView> = tensors
            .iter()
            .map(|(n, shape, data)| {
                let bytes: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
                (
                    n.to_string(),
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        safetensors::serialize_to_file(views, None, path).unwrap();
    }

    fn adapter_dir(name: &str, config: Value, tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("opokay-lora-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("adapter_config.json"), config.to_string()).unwrap();
        write_safetensors(&dir.join("adapter_model.safetensors"), tensors);
        dir
    }

    fn config() -> Value {
        serde_json::json!({"peft_type": "LORA", "r": 2, "lora_alpha": 4.0, "target_modules": ["q_proj"],
                           "bias": "none", "use_rslora": false, "use_dora": false})
    }

    fn model() -> HashMap<String, TensorRef> {
        let f32s = |shape: Vec<usize>, v: Vec<f32>| TensorRef::from_f32(shape, &v);
        HashMap::from([
            (
                "model.layers.0.self_attn.q_proj.weight".to_string(),
                f32s(vec![3, 2], vec![0.5, -1.0, 0.0, 1.0, 2.0, 3.0]),
            ),
            ("model.embed_tokens.weight".to_string(), f32s(vec![4, 2], vec![0.0, 0.1, 1.0, 1.1, 2.0, 2.1, 3.0, 3.1])),
        ])
    }

    fn q_proj(tensors: &HashMap<String, TensorRef>) -> Vec<f32> {
        tensors["model.layers.0.self_attn.q_proj.weight"].to_f32_vec()
    }

    /// By hand: scale 4 / 2 = 2; B = [[1, 0], [0, 1], [2, 1]], A = [[1, 2], [3, 4]] so
    /// B A = [[1, 2], [3, 4], [5, 8]] and W + 2 B A = [[2.5, 3], [6, 9], [12, 19]].
    #[test]
    fn the_weight_is_w_plus_scale_b_a() {
        let dir = adapter_dir(
            "merge",
            config(),
            &[
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    vec![2, 2],
                    vec![1.0, 2.0, 3.0, 4.0],
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    vec![3, 2],
                    vec![1.0, 0.0, 0.0, 1.0, 2.0, 1.0],
                ),
            ],
        );
        let mut tensors = model();
        let applied = apply(&mut tensors, &dir).unwrap();

        assert_eq!(applied, Applied { rank: 2, weights: 1, token_rows: 0 });
        assert_eq!(q_proj(&tensors), vec![2.5, 3.0, 6.0, 9.0, 12.0, 19.0]);
        assert_eq!(
            tensors["model.embed_tokens.weight"].to_f32_vec(),
            model()["model.embed_tokens.weight"].to_f32_vec(),
            "the rest is the file's own"
        );
    }

    #[test]
    fn peft_rows_replace_the_tables_rows() {
        let mut cfg = config();
        cfg["trainable_token_indices"] = serde_json::json!([1, 3]);
        let dir = adapter_dir(
            "rows",
            cfg,
            &[
                ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", vec![2, 2], vec![0.0; 4]),
                ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", vec![3, 2], vec![0.0; 6]),
                (
                    "base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta",
                    vec![2, 2],
                    vec![9.0, 8.0, 7.0, 6.0],
                ),
            ],
        );
        let mut tensors = model();
        let applied = apply(&mut tensors, &dir).unwrap();

        assert_eq!(applied.token_rows, 2);
        assert_eq!(tensors["model.embed_tokens.weight"].to_f32_vec(), vec![0.0, 0.1, 9.0, 8.0, 2.0, 2.1, 7.0, 6.0]);
    }

    #[test]
    fn a_bf16_weight_is_summed_in_f32_so_nothing_is_rounded_away() {
        let dir = adapter_dir(
            "bf16",
            config(),
            &[
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    vec![2, 2],
                    vec![1.0, 2.0, 3.0, 4.0],
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    vec![3, 2],
                    vec![1.0, 0.0, 0.0, 1.0, 2.0, 1.0],
                ),
            ],
        );
        let mut tensors = model();
        let bf16 = TensorRef::from_bf16(
            vec![3, 2],
            [0.5f32, -1.0, 0.0, 1.0, 2.0, 3.0].iter().map(|&v| f32_to_bf16(v)).collect(),
        );
        tensors.insert("model.layers.0.self_attn.q_proj.weight".to_string(), bf16);
        apply(&mut tensors, &dir).unwrap();

        assert_eq!(tensors["model.layers.0.self_attn.q_proj.weight"].dtype, GgmlType::F32);
        assert_eq!(q_proj(&tensors), vec![2.5, 3.0, 6.0, 9.0, 12.0, 19.0]);
        // a difference that bf16 would not hold: 1.0 + 0.001 is 1.0 in bf16 (8 bits of mantissa)
        let mut small = model();
        small.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            TensorRef::from_bf16(vec![3, 2], vec![f32_to_bf16(1.0); 6]),
        );
        let tiny = adapter_dir(
            "tiny",
            config(),
            &[
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    vec![2, 2],
                    vec![0.0005, 0.0, 0.0, 0.0],
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    vec![3, 2],
                    vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                ),
            ],
        );
        apply(&mut small, &tiny).unwrap();
        assert!(q_proj(&small)[0] > 1.0009, "the 0.001 is kept: {}", q_proj(&small)[0]);
    }

    #[test]
    fn what_is_not_a_plain_lora_is_refused_by_name() {
        let matrices = [
            ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", vec![2, 2], vec![0.0; 4]),
            ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", vec![3, 2], vec![0.0; 6]),
        ];
        for (key, value, word) in [
            ("use_rslora", serde_json::json!(true), "sqrt"),
            ("use_dora", serde_json::json!(true), "magnitude"),
            ("bias", serde_json::json!("all"), "biases"),
            ("modules_to_save", serde_json::json!(["lm_head"]), "whole modules"),
            ("rank_pattern", serde_json::json!({"q_proj": 4}), "another rank"),
        ] {
            let mut cfg = config();
            cfg[key] = value;
            let error = apply(&mut model(), &adapter_dir("refused", cfg, &matrices)).unwrap_err().to_string();
            assert!(error.contains(key) && error.contains(word), "{error}");
        }
    }

    #[test]
    fn a_rank_of_zero_is_refused() {
        let mut cfg = config();
        cfg["r"] = serde_json::json!(0);
        let error = apply(&mut model(), &adapter_dir("rank0", cfg, &[])).unwrap_err().to_string();
        assert!(error.contains("r is 0"), "{error}");
    }

    #[test]
    fn a_weight_the_model_lacks_or_a_shape_it_does_not_have_is_named() {
        let lacking = adapter_dir(
            "lacking",
            config(),
            &[
                ("base_model.model.model.layers.9.self_attn.q_proj.lora_A.weight", vec![2, 2], vec![0.0; 4]),
                ("base_model.model.model.layers.9.self_attn.q_proj.lora_B.weight", vec![3, 2], vec![0.0; 6]),
            ],
        );
        assert!(apply(&mut model(), &lacking).unwrap_err().to_string().contains("layers.9"));

        let wrong = adapter_dir(
            "wrong",
            config(),
            &[
                ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", vec![2, 5], vec![0.0; 10]),
                ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", vec![3, 2], vec![0.0; 6]),
            ],
        );
        let error = format!("{:#}", apply(&mut model(), &wrong).unwrap_err());
        assert!(error.contains("lora_A is [2, 5]"), "{error}");

        let half = adapter_dir(
            "half",
            config(),
            &[("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", vec![2, 2], vec![0.0; 4])],
        );
        assert!(apply(&mut model(), &half).unwrap_err().to_string().contains("half an adapter"));
    }
}
