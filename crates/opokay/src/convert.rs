//! `opokay convert MODEL_DIR -o OUT.gguf`: a Hugging Face checkpoint (Qwen2 / Qwen2.5, or
//! Llama) as one GGUF file for llama.cpp, Ollama and opokay itself, without Python.
//!
//! What llama.cpp's `convert_hf_to_gguf.py` writes for these models, written the same way: the
//! hyperparameters under `qwen2.*` (or `llama.*`), the tensors under the names llama.cpp reads,
//! 1-d tensors and norms in f32 and the rest as the output type, and the tokenizer (`gpt2` BPE
//! with the `qwen2` or `llama-bpe` pre-tokenizer, the vocabulary padded to the model's size, the
//! merges, the special tokens and the chat template). A Llama `llama3` rope scaling rides as
//! the `rope_freqs.weight` tensor, as the converter writes it. The bytes of f16, bf16 and Q8_0
//! are gguf-py's (`opokay-core::gguf_write`).
//!
//! **It refuses what it does not know** rather than writing a file that loads and answers
//! wrongly: another architecture, a rope scaling it has no writing for, a pre-tokenizer other
//! than the architecture's, a sliding window, a tensor it has no name for.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use opokay_core::gguf_write::{GgufWriter, Meta, OutType, QUANT_VERSION, encode, encode_rows};
use opokay_core::imatrix::Imatrix;
use opokay_core::weights::Weights;
use serde_json::Value;

#[derive(Args, Clone)]
pub struct ConvertArgs {
    /// The checkpoint directory: config.json, tokenizer.json and the safetensors files.
    pub model_dir: PathBuf,
    /// The file to write (it must not exist).
    #[arg(short, long)]
    pub out: PathBuf,
    /// How the weights are stored (1-d tensors and norms stay f32): f32, f16, bf16, q8_0; one K-quant for
    /// every weight, q4_k, q5_k or q6_k; or one of llama.cpp's mixtures of them, q4_k_s, q4_k_m, q5_k_s or
    /// q5_k_m (the output matrix, half of the attention `v` and FFN `down` weights in a higher one).
    #[arg(long, default_value = "f16")]
    pub outtype: String,
    /// An importance matrix (`opokay imatrix`'s, or llama.cpp's, GGUF or the older `.dat`) the K-quants
    /// weigh their error by.
    #[arg(long)]
    pub imatrix: Option<PathBuf>,
    /// The model's name in the file (by default the directory's).
    #[arg(long)]
    pub name: Option<String>,
    /// Leave the chat template out, for a model fine-tuned on plain text.
    #[arg(long)]
    pub no_chat_template: bool,
}

pub fn run(args: &ConvertArgs) -> Result<()> {
    let mix = Mix::parse(&args.outtype)?;
    let imatrix = args.imatrix.as_deref().map(Imatrix::load).transpose()?;
    if let Some(m) = &imatrix {
        eprintln!("[importance matrix: {} tensors, {} chunks]", m.len(), m.chunks);
    }
    let started = std::time::Instant::now();
    let bytes =
        convert_with(&args.model_dir, &args.out, mix, imatrix.as_ref(), args.name.as_deref(), !args.no_chat_template)?;
    eprintln!(
        "[wrote {} ({:.2} GiB) in {:.1} s]",
        args.out.display(),
        bytes as f64 / (1u64 << 30) as f64,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// What the weights are stored as: one type for all of them, or one of llama.cpp's mixtures of K-quants
/// (`llama-quantize`'s `Q4_K_S`, ...), which keep the output matrix and some of the layers' weights in a
/// higher one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mix {
    Pure(OutType),
    Q4KS,
    Q4KM,
    Q5KS,
    Q5KM,
}

impl From<OutType> for Mix {
    fn from(t: OutType) -> Self {
        Mix::Pure(t)
    }
}

impl Mix {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "q4_k_s" | "q4ks" => Mix::Q4KS,
            "q4_k_m" | "q4km" => Mix::Q4KM,
            "q5_k_s" | "q5ks" => Mix::Q5KS,
            "q5_k_m" | "q5km" => Mix::Q5KM,
            other => Mix::Pure(OutType::parse(other)?),
        })
    }

    /// `general.file_type` (`llama_ftype`).
    fn file_type(self) -> u32 {
        match self {
            Mix::Pure(t) => t.file_type(),
            Mix::Q4KS => 14,
            Mix::Q4KM => 15,
            Mix::Q5KS => 16,
            Mix::Q5KM => 17,
        }
    }

    /// The type most weights have.
    fn base(self) -> OutType {
        match self {
            Mix::Pure(t) => t,
            Mix::Q4KS | Mix::Q4KM => OutType::Q4K,
            Mix::Q5KS | Mix::Q5KM => OutType::Q5K,
        }
    }
}

/// What the choice of a weight's type depends on besides the weight: how many there are of the ones the
/// mixtures give more bits (llama.cpp counts `attn_v` and `ffn_down` tensors), and whether the output
/// matrix is the embedding table.
#[derive(Debug, Clone, Copy)]
struct Counts {
    attn_v: usize,
    ffn_down: usize,
    tied: bool,
}

/// llama.cpp's `use_more_bits`: the first eighth of the layers, the last eighth, and every third of the rest.
fn use_more_bits(i: usize, n: usize) -> bool {
    i < n / 8 || i >= 7 * n / 8 || (i - n / 8) % 3 == 2
}

/// Writes the checkpoint in `dir` to `out` as `ty` (a type, or a [`Mix`]); returns the file's size.
#[cfg(test)]
pub fn convert(dir: &Path, out: &Path, ty: impl Into<Mix>, name: Option<&str>, chat_template: bool) -> Result<u64> {
    convert_with(dir, out, ty.into(), None, name, chat_template)
}

/// [`convert`], the K-quants weighing their error by `imatrix` where it has an entry for the tensor.
pub fn convert_with(
    dir: &Path,
    out: &Path,
    ty: Mix,
    imatrix: Option<&Imatrix>,
    name: Option<&str>,
    chat_template: bool,
) -> Result<u64> {
    let config = read_json(&dir.join("config.json"))?;
    let hp = Hyper::read(&config)?;
    let weights = Weights::open(dir).with_context(|| format!("reading the weights in {}", dir.display()))?;
    let plan = plan_tensors(&weights, &hp)?;
    let counts = Counts {
        attn_v: plan.iter().filter(|t| t.gguf_name.ends_with(".attn_v.weight")).count(),
        ffn_down: plan.iter().filter(|t| t.gguf_name.ends_with(".ffn_down.weight")).count(),
        tied: hp.tied,
    };
    let mut without = 0;

    let mut w = GgufWriter::new();
    let total: usize = plan.iter().map(|t| t.shape.iter().product::<usize>()).sum();
    let model_name = name.map(str::to_string).unwrap_or_else(|| dir_name(dir));
    w.add("general.architecture", Meta::Str(hp.arch.name().into()));
    w.add("general.type", Meta::Str("model".into()));
    w.add("general.name", Meta::Str(model_name));
    w.add("general.size_label", Meta::Str(size_label(total)));
    hp.add_to(&mut w, ty.file_type());
    w.add("general.quantization_version", Meta::U32(QUANT_VERSION));
    Tokenizer::read(dir, &config, hp.vocab_size, chat_template, hp.arch)?.add_to(&mut w);

    for t in plan {
        let (name, shape, dtype) = (t.gguf_name.clone(), t.shape.clone(), t.ty(ty, counts));
        let weights_of = imatrix.and_then(|m| m.get(&name)).map(<[f32]>::to_vec);
        if imatrix.is_some() && weights_of.is_none() && matches!(dtype, OutType::Q4K | OutType::Q5K | OutType::Q6K) {
            without += 1;
        }
        let tensor = weights.get(&t.hf_name)?;
        // (llama.cpp permutes a Llama's q and k rows for its rope; Qwen2's it leaves alone)
        let heads = hp.arch.permutes_qk().then(|| permuted_heads(&name, &hp)).flatten();
        // (the values are made when the file is written, one tensor at a time: all of them as f32
        // at once would take twice a bf16 checkpoint's size)
        let (rows, cols) = (shape[0], shape.last().copied().unwrap_or(1));
        w.add_tensor(&name, &shape, dtype, move || {
            let mut values = tensor.to_f32_vec();
            if let Some(heads) = heads {
                permute_rows(&mut values, rows, cols, heads);
            }
            encode_rows(dtype, &values, cols, weights_of.as_deref())
        })?;
    }
    if let Some(factors) = &hp.rope_factors {
        let factors = factors.clone();
        w.add_tensor("rope_freqs.weight", &[factors.len()], OutType::F32, move || encode(OutType::F32, &factors))?;
    }
    if without > 0 {
        eprintln!(
            "[{without} K-quantized tensors have no entry in the importance matrix and are quantized without it]"
        );
    }
    w.write(out)?;
    Ok(std::fs::metadata(out)?.len())
}

/// The head count of a q or k projection (the GGUF tensor `name`), whose rows llama.cpp permutes.
fn permuted_heads(name: &str, hp: &Hyper) -> Option<usize> {
    if name.ends_with("attn_q.weight") {
        Some(hp.heads)
    } else if name.ends_with("attn_k.weight") {
        Some(hp.kv_heads)
    } else {
        None
    }
}

/// llama.cpp's row order for a q or k projection (its `LlamaModel.permute`): within a head
/// of `rows / heads` rows, the checkpoint's rows `(2, head_dim / 2)` are transposed, so the
/// halves its NeoX rope pairs are interleaved in the file.
fn permute_rows(values: &mut [f32], rows: usize, cols: usize, heads: usize) {
    let hd = rows / heads;
    let src = values.to_vec();
    for h in 0..heads {
        for b in 0..hd / 2 {
            for a in 0..2 {
                let from = (h * hd + a * (hd / 2) + b) * cols;
                let to = (h * hd + b * 2 + a) * cols;
                values[to..to + cols].copy_from_slice(&src[from..from + cols]);
            }
        }
    }
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("{} is not JSON", path.display()))
}

fn dir_name(dir: &Path) -> String {
    let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into())
}

/// gguf-py's `size_label`: the parameter count in the largest unit, with at least two digits.
fn size_label(params: usize) -> String {
    let p = params as f64;
    let (scaled, suffix) = if p > 1e12 {
        (p * 1e-12, "T")
    } else if p > 1e9 {
        (p * 1e-9, "B")
    } else if p > 1e6 {
        (p * 1e-6, "M")
    } else {
        (p * 1e-3, "K")
    };
    let digits = format!("{}", scaled.round() as u64).trim_start_matches('0').len();
    format!("{:.*}{suffix}", 2usize.saturating_sub(digits), scaled)
}

/// The architectures this converts, and what differs between them in the file written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arch {
    Qwen2,
    Llama,
}

impl Arch {
    /// The GGUF architecture, which is also its metadata prefix.
    fn name(self) -> &'static str {
        match self {
            Arch::Qwen2 => "qwen2",
            Arch::Llama => "llama",
        }
    }

    /// The class `config.json` names under `architectures`.
    fn class(self) -> &'static str {
        match self {
            Arch::Qwen2 => "Qwen2ForCausalLM",
            Arch::Llama => "LlamaForCausalLM",
        }
    }

    /// The projections of q, k and v have a bias.
    fn has_qkv_bias(self) -> bool {
        self == Arch::Qwen2
    }

    /// llama.cpp permutes q and k's rows for its rope (its `LlamaModel.permute`); Qwen2's it
    /// leaves as they are.
    fn permutes_qk(self) -> bool {
        self == Arch::Llama
    }

    /// The pre-tokenizer's regex and the name llama.cpp knows its splitting by.
    fn pre_tokenizer(self) -> (&'static str, &'static str) {
        match self {
            Arch::Qwen2 => (QWEN2_SPLIT, "qwen2"),
            Arch::Llama => (LLAMA_SPLIT, "llama-bpe"),
        }
    }
}

/// The hyperparameters of a Qwen2 or Llama `config.json`.
#[derive(Debug)]
struct Hyper {
    arch: Arch,
    layers: usize,
    context: u64,
    hidden: usize,
    ffn: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: Option<usize>,
    rope_theta: Option<f64>,
    rms_eps: f64,
    vocab_size: usize,
    tied: bool,
    /// A Llama `llama3` rope scaling's frequency divisors, written as `rope_freqs.weight`.
    rope_factors: Option<Vec<f32>>,
    /// A Llama `linear` rope scaling's factor, written as metadata, as llama.cpp writes it.
    rope_linear: Option<f64>,
}

impl Hyper {
    fn read(c: &Value) -> Result<Self> {
        let model_type = c["model_type"].as_str().unwrap_or("");
        let arch = match model_type {
            "qwen2" => Arch::Qwen2,
            "llama" => Arch::Llama,
            _ => bail!(
                "this converts Qwen2 / Qwen2.5 and Llama checkpoints (model_type qwen2 or llama); this one is {model_type:?} {}",
                c["architectures"]
            ),
        };
        let class = arch.class();
        ensure!(
            c["architectures"].as_array().is_none_or(|a| a.iter().any(|x| x.as_str() == Some(class))),
            "this converts {class} checkpoints; this one is {}",
            c["architectures"]
        );
        ensure!(c["use_sliding_window"].as_bool() != Some(true), "use_sliding_window is true: a window is not written");
        ensure!(
            c["hidden_act"].as_str().is_none_or(|a| a == "silu"),
            "hidden_act is {}: llama.cpp's {} runs SiLU",
            c["hidden_act"],
            arch.name()
        );
        if arch == Arch::Llama {
            ensure!(c["attention_bias"].as_bool() != Some(true), "attention_bias is true: a bias is not written");
            ensure!(c["mlp_bias"].as_bool() != Some(true), "mlp_bias is true: a bias is not written");
        }
        let uint = |keys: &[&str]| -> Result<usize> {
            keys.iter()
                .find_map(|k| c[*k].as_u64())
                .map(|v| v as usize)
                .with_context(|| format!("config.json has none of {keys:?}"))
        };
        let heads = uint(&["num_attention_heads"])?;
        let head_dim = c["head_dim"].as_u64().map(|v| v as usize);
        // (rope: `rope_parameters` in new configs, the top level and `rope_scaling` in older ones)
        let rope = c.get("rope_parameters").filter(|v| v.is_object());
        let scaling = rope.or_else(|| c.get("rope_scaling").filter(|v| v.is_object()));
        let kind = scaling.and_then(|s| s.get("rope_type").or_else(|| s.get("type"))).and_then(Value::as_str);
        let rope_theta = rope.and_then(|r| r["rope_theta"].as_f64()).or_else(|| c["rope_theta"].as_f64());
        let mut rope_linear = None;
        let rope_factors = match (arch, kind) {
            (_, None) | (_, Some("default")) => None,
            (Arch::Llama, Some("llama3")) => {
                let s = scaling.expect("a scaling with a kind");
                let num = |k: &str| -> Result<f64> {
                    s.get(k).and_then(Value::as_f64).with_context(|| format!("rope_scaling has no {k}"))
                };
                let theta = rope_theta.context("config.json has no rope_theta for its rope scaling")?;
                let hd = head_dim.unwrap_or(uint(&["hidden_size"])? / heads);
                Some(opokay_model::config::llama3_rope_factors(
                    hd,
                    theta,
                    num("factor")?,
                    num("low_freq_factor")?,
                    num("high_freq_factor")?,
                    num("original_max_position_embeddings")?,
                ))
            }
            (Arch::Llama, Some("linear")) => {
                rope_linear = Some(
                    scaling
                        .and_then(|s| s.get("factor"))
                        .and_then(Value::as_f64)
                        .context("rope_scaling has no factor")?,
                );
                None
            }
            (_, Some(kind)) => {
                bail!("rope scaling {kind:?} is not written: llama.cpp would need its parameters")
            }
        };
        Ok(Hyper {
            arch,
            layers: uint(&["num_hidden_layers"])?,
            context: uint(&["max_position_embeddings"])? as u64,
            hidden: uint(&["hidden_size"])?,
            ffn: uint(&["intermediate_size"])?,
            heads,
            kv_heads: c["num_key_value_heads"].as_u64().map_or(heads, |v| v as usize),
            head_dim,
            rope_theta,
            rms_eps: c["rms_norm_eps"].as_f64().context("config.json has no rms_norm_eps")?,
            vocab_size: c["vocab_size"].as_u64().context("config.json has no vocab_size")? as usize,
            tied: c["tie_word_embeddings"].as_bool().unwrap_or(false),
            rope_factors,
            rope_linear,
        })
    }

    fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden / self.heads)
    }

    fn add_to(&self, w: &mut GgufWriter, file_type: u32) {
        let a = self.arch.name();
        w.add(&format!("{a}.block_count"), Meta::U32(self.layers as u32));
        w.add(&format!("{a}.context_length"), Meta::U32(self.context as u32));
        w.add(&format!("{a}.embedding_length"), Meta::U32(self.hidden as u32));
        w.add(&format!("{a}.feed_forward_length"), Meta::U32(self.ffn as u32));
        w.add(&format!("{a}.attention.head_count"), Meta::U32(self.heads as u32));
        w.add(&format!("{a}.attention.head_count_kv"), Meta::U32(self.kv_heads as u32));
        if let Some(theta) = self.rope_theta {
            w.add(&format!("{a}.rope.freq_base"), Meta::F32(theta as f32));
        }
        w.add(&format!("{a}.attention.layer_norm_rms_epsilon"), Meta::F32(self.rms_eps as f32));
        if self.arch == Arch::Llama {
            w.add(&format!("{a}.rope.dimension_count"), Meta::U32(self.head_dim() as u32));
        }
        if let Some(factor) = self.rope_linear {
            w.add(&format!("{a}.rope.scaling.type"), Meta::Str("linear".into()));
            w.add(&format!("{a}.rope.scaling.factor"), Meta::F32(factor as f32));
        }
        if let Some(d) = self.head_dim {
            w.add(&format!("{a}.attention.key_length"), Meta::U32(d as u32));
            w.add(&format!("{a}.attention.value_length"), Meta::U32(d as u32));
        }
        w.add("general.file_type", Meta::U32(file_type));
    }
}

/// A tensor to write: the checkpoint's name and shape, and the name llama.cpp reads it by.
struct Planned {
    hf_name: String,
    gguf_name: String,
    shape: Vec<usize>,
}

impl Planned {
    /// The layer a GGUF name (`blk.N.…`) is in.
    fn layer(&self) -> Option<usize> {
        self.gguf_name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
    }

    /// 1-d tensors and norms stay f32, as the converter keeps them. The rest is `mix`'s: for the
    /// mixtures what llama.cpp's `llama_tensor_get_type` chooses for a dense model without experts
    /// (the 70B's `attn_v` bump and the falcon rules are left out). A weight whose rows are not whole
    /// blocks of its type falls to Q8_0 if they are whole blocks of that, else to f16 (llama.cpp
    /// has Q5_0 and Q5_1 in between, which this does not write).
    fn ty(&self, mix: Mix, counts: Counts) -> OutType {
        if self.shape.len() <= 1 || self.gguf_name.ends_with("_norm.weight") {
            return OutType::F32;
        }
        let cols = *self.shape.last().unwrap();
        let name = self.gguf_name.as_str();
        let (i, base) = (self.layer().unwrap_or(0), mix.base());
        let wanted = match mix {
            Mix::Pure(_) => base,
            _ if name == "output.weight" || (counts.tied && name == "token_embd.weight") => {
                if !cols.is_multiple_of(256) { OutType::Q8_0 } else { OutType::Q6K }
            }
            Mix::Q4KM | Mix::Q5KM if name.ends_with(".attn_v.weight") && use_more_bits(i, counts.attn_v) => {
                OutType::Q6K
            }
            Mix::Q4KM | Mix::Q5KM if name.ends_with(".ffn_down.weight") && use_more_bits(i, counts.ffn_down) => {
                OutType::Q6K
            }
            Mix::Q4KS if name.ends_with(".attn_v.weight") && i < 4 => OutType::Q5K,
            Mix::Q4KS if name.ends_with(".ffn_down.weight") && i < counts.ffn_down / 8 => OutType::Q5K,
            _ => base,
        };
        if wanted.fits(cols) {
            wanted
        } else if OutType::Q8_0.fits(cols) && matches!(wanted, OutType::Q4K | OutType::Q5K | OutType::Q6K) {
            OutType::Q8_0
        } else {
            OutType::F16
        }
    }
}

/// llama.cpp's name for a checkpoint's tensor, or None for what is left out.
pub(crate) fn gguf_name(hf: &str) -> Result<Option<String>> {
    if hf.ends_with(".rotary_emb.inv_freq") || hf.ends_with(".attention.masked_bias") || hf.ends_with(".attention.bias")
    {
        return Ok(None);
    }
    let fixed = match hf {
        "model.embed_tokens.weight" => Some("token_embd.weight"),
        "model.norm.weight" => Some("output_norm.weight"),
        "lm_head.weight" => Some("output.weight"),
        _ => None,
    };
    if let Some(n) = fixed {
        return Ok(Some(n.into()));
    }
    let rest = hf.strip_prefix("model.layers.").with_context(|| format!("no name for the tensor {hf:?}"))?;
    let (layer, tail) = rest.split_once('.').with_context(|| format!("no name for the tensor {hf:?}"))?;
    ensure!(layer.parse::<usize>().is_ok(), "no name for the tensor {hf:?}");
    let name = match tail {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.q_proj.bias" => "attn_q.bias",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.k_proj.bias" => "attn_k.bias",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.v_proj.bias" => "attn_v.bias",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        _ => bail!("no name for the tensor {hf:?}"),
    };
    Ok(Some(format!("blk.{layer}.{name}")))
}

/// Every tensor of the model, in the order of the file (embeddings, then each block, then the
/// output), checked against what the config says the model is.
fn plan_tensors(weights: &Weights, hp: &Hyper) -> Result<Vec<Planned>> {
    let (hd, h) = (hp.head_dim(), hp.hidden);
    let biases = hp.arch.has_qkv_bias();
    let mut expected: Vec<(String, Vec<usize>)> = vec![("model.embed_tokens.weight".into(), vec![hp.vocab_size, h])];
    for i in 0..hp.layers {
        let l = |n: &str| format!("model.layers.{i}.{n}");
        expected.push((l("input_layernorm.weight"), vec![h]));
        for (proj, rows) in [("q_proj", hp.heads * hd), ("k_proj", hp.kv_heads * hd), ("v_proj", hp.kv_heads * hd)] {
            expected.push((l(&format!("self_attn.{proj}.weight")), vec![rows, h]));
            if biases {
                expected.push((l(&format!("self_attn.{proj}.bias")), vec![rows]));
            }
        }
        expected.extend([
            (l("self_attn.o_proj.weight"), vec![h, hp.heads * hd]),
            (l("post_attention_layernorm.weight"), vec![h]),
            (l("mlp.gate_proj.weight"), vec![hp.ffn, h]),
            (l("mlp.up_proj.weight"), vec![hp.ffn, h]),
            (l("mlp.down_proj.weight"), vec![h, hp.ffn]),
        ]);
    }
    expected.push(("model.norm.weight".into(), vec![h]));
    if !hp.tied {
        expected.push(("lm_head.weight".into(), vec![hp.vocab_size, h]));
    }

    // what the file holds beyond that must be what the converter leaves out (a tied model's
    // `lm_head`, rotary tables), or something it has no name for, which is refused
    let known: std::collections::HashSet<&str> = expected.iter().map(|(n, _)| n.as_str()).collect();
    let mut extra: Vec<&str> = weights.names().filter(|n| !known.contains(n)).collect();
    extra.sort_unstable();
    for name in extra {
        if hp.tied && name == "lm_head.weight" {
            continue;
        }
        ensure!(
            gguf_name(name)?.is_none(),
            "the checkpoint has {name}, which this model does not (is config.json the one for these weights?)"
        );
    }

    let mut out = Vec::with_capacity(expected.len());
    for (hf_name, shape) in expected {
        let held = weights.get(&hf_name).with_context(|| "the weights are not the ones config.json describes")?;
        ensure!(held.shape == shape, "{hf_name}: shape {:?}, and config.json says {shape:?}", held.shape);
        let gguf_name = gguf_name(&hf_name)?.expect("an expected tensor has a name");
        out.push(Planned { hf_name, gguf_name, shape });
    }
    Ok(out)
}

/// The tokenizer's part of the file, as gguf-py's `SpecialVocab` and the converter's
/// `get_vocab_base` make it.
struct Tokenizer {
    tokens: Vec<String>,
    /// `gguf.TokenType`: 1 normal, 3 control, 4 user defined, 5 unused.
    types: Vec<i32>,
    merges: Vec<String>,
    special_ids: BTreeMap<&'static str, u32>,
    add_special: BTreeMap<&'static str, bool>,
    chat_template: Option<String>,
    nfc: bool,
    /// Write `tokenizer.ggml.normalizer.nfc` even when false.
    say_nfc: bool,
    clean_spaces: Option<bool>,
    /// The `tokenizer.ggml.pre` name of the architecture's pre-tokenizer.
    pre_name: &'static str,
}

/// Qwen2's pre-tokenizer regex. llama.cpp picks its splitting by a name (`pre`), so a
/// tokenizer that splits otherwise must not be given the name.
const QWEN2_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*";

/// Llama 3's pre-tokenizer regex: Qwen2's, except that a number is one to three digits.
const LLAMA_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*";

impl Tokenizer {
    fn read(dir: &Path, config: &Value, vocab_size: usize, chat_template: bool, arch: Arch) -> Result<Self> {
        let tj = read_json(&dir.join("tokenizer.json"))?;
        ensure!(tj["model"]["type"].as_str() == Some("BPE"), "tokenizer.json is not a BPE tokenizer");
        let (split_re, pre_name) = arch.pre_tokenizer();
        let pre = serde_json::to_string(&tj["pre_tokenizer"])?;
        let split = split_re.replace('\\', "\\\\");
        ensure!(
            pre.contains(&split) && pre.contains("ByteLevel"),
            "the pre-tokenizer is not {}'s, so `tokenizer.ggml.pre = {pre_name}` would make llama.cpp split text differently",
            arch.name()
        );
        let tc = if dir.join("tokenizer_config.json").is_file() {
            read_json(&dir.join("tokenizer_config.json"))?
        } else {
            Value::Null
        };

        // ids to tokens: the base vocabulary, then the added tokens over it
        let mut by_id: BTreeMap<usize, String> = BTreeMap::new();
        for (token, id) in tj["model"]["vocab"].as_object().context("tokenizer.json has no vocabulary")? {
            by_id.insert(id.as_u64().context("a token id is not a number")? as usize, token.clone());
        }
        let mut added: BTreeMap<usize, (String, bool)> = BTreeMap::new();
        for a in tj["added_tokens"].as_array().into_iter().flatten() {
            let id = a["id"].as_u64().context("an added token has no id")? as usize;
            let content = a["content"].as_str().context("an added token has no content")?.to_string();
            by_id.insert(id, content.clone());
            added.insert(id, (content, a["special"].as_bool().unwrap_or(false)));
        }
        if let Some(max) = by_id.keys().next_back() {
            ensure!(*max < vocab_size, "token id {max} is beyond the model's vocab_size {vocab_size}");
        }

        let mut tokens = Vec::with_capacity(vocab_size);
        let mut types = Vec::with_capacity(vocab_size);
        for i in 0..vocab_size {
            match by_id.get(&i) {
                None => {
                    tokens.push(format!("[PAD{i}]"));
                    types.push(5);
                }
                Some(token) => match added.get(&i) {
                    Some((_, special)) if *special || looks_special(token) => {
                        tokens.push(token.clone());
                        types.push(3);
                    }
                    Some(_) => {
                        // (pre-normalized user-defined spaces)
                        tokens.push(token.replace('\u{2581}', " "));
                        types.push(4);
                    }
                    None => {
                        tokens.push(token.clone());
                        types.push(1);
                    }
                },
            }
        }

        let merges = merges(&tj["model"]["merges"])?;

        // the special tokens: tokenizer_config.json names them and tokenizer.json's added
        // tokens give the ids; config.json fills in what is left
        let mut special_ids: BTreeMap<&'static str, u32> = BTreeMap::new();
        const TYPES: [&str; 6] = ["bos", "eos", "unk", "sep", "pad", "mask"];
        for typ in TYPES {
            let entry = &tc[format!("{typ}_token")];
            let content = entry.as_str().or_else(|| entry["content"].as_str());
            if let Some(content) = content
                && let Some(id) = tj["added_tokens"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .find(|a| a["content"].as_str() == Some(content))
                    .and_then(|a| a["id"].as_u64())
            {
                special_ids.insert(typ, id as u32);
            }
        }
        for typ in TYPES {
            if !special_ids.contains_key(typ)
                && let Some(id) = config[format!("{typ}_token_id")].as_u64()
            {
                special_ids.insert(typ, id as u32);
            }
        }

        let mut add_special: BTreeMap<&'static str, bool> = BTreeMap::new();
        if let Some(pp) = tj.get("post_processor").filter(|v| !v.is_null()) {
            add_special.insert("bos", post_processor_adds_bos(pp, special_ids.get("bos").copied())?);
            add_special.insert("eos", false);
        }
        for typ in ["bos", "eos", "sep"] {
            if let Some(v) = tc[format!("add_{typ}_token")].as_bool() {
                add_special.entry(typ).or_insert(v);
            }
        }

        let template = if !chat_template {
            None
        } else if dir.join("chat_template.jinja").is_file() {
            Some(std::fs::read_to_string(dir.join("chat_template.jinja"))?)
        } else if dir.join("chat_template.json").is_file() {
            read_json(&dir.join("chat_template.json"))?["chat_template"].as_str().map(str::to_string)
        } else {
            ensure!(
                !tc["chat_template"].is_array(),
                "tokenizer_config.json holds several chat templates; this writes one"
            );
            tc["chat_template"].as_str().map(str::to_string)
        };

        Ok(Tokenizer {
            tokens,
            types,
            merges,
            special_ids,
            add_special,
            chat_template: template,
            nfc: opokay_model::tokenizer::normalizes_to_nfc(&tj["normalizer"]),
            // (the file says it unless the reader would guess it right: it takes Llama 3's as none)
            say_nfc: arch == Arch::Qwen2,
            clean_spaces: tc["clean_up_tokenization_spaces"].as_bool(),
            pre_name,
        })
    }

    fn add_to(&self, w: &mut GgufWriter) {
        w.add("tokenizer.ggml.model", Meta::Str("gpt2".into()));
        w.add("tokenizer.ggml.pre", Meta::Str(self.pre_name.into()));
        w.add("tokenizer.ggml.tokens", Meta::StrArray(self.tokens.clone()));
        w.add("tokenizer.ggml.token_type", Meta::I32Array(self.types.clone()));
        w.add("tokenizer.ggml.merges", Meta::StrArray(self.merges.clone()));
        for (typ, id) in &self.special_ids {
            let key = match *typ {
                "bos" => "bos_token_id",
                "eos" => "eos_token_id",
                "unk" => "unknown_token_id",
                "sep" => "seperator_token_id",
                "pad" => "padding_token_id",
                _ => "mask_token_id",
            };
            w.add(&format!("tokenizer.ggml.{key}"), Meta::U32(*id));
        }
        for (typ, value) in &self.add_special {
            w.add(&format!("tokenizer.ggml.add_{typ}_token"), Meta::Bool(*value));
        }
        if let Some(t) = &self.chat_template {
            w.add("tokenizer.chat_template", Meta::Str(t.clone()));
        }
        if self.nfc {
            w.add("tokenizer.ggml.normalizer.nfc", Meta::Bool(true));
        } else if self.say_nfc {
            w.add("tokenizer.ggml.normalizer.nfc", Meta::Bool(false));
        }
        if let Some(v) = self.clean_spaces {
            w.add("tokenizer.ggml.clean_spaces", Meta::Bool(v));
        }
    }
}

/// Whether a tokenizer.json's `post_processor` puts the bos token before a sequence. It is read
/// only in the forms that are known: `ByteLevel` (adds nothing) and `TemplateProcessing` whose
/// template for one sequence is `[bos] A` or `A` (Llama 3's is the first, after a `ByteLevel`, in
/// a `Sequence`); anything else could add tokens that `tokenizer.ggml.add_*_token` cannot say.
fn post_processor_adds_bos(pp: &Value, bos: Option<u32>) -> Result<bool> {
    let processors = if pp["type"].as_str() == Some("Sequence") {
        pp["processors"].as_array().context("the post-processor is a Sequence with no processors")?.iter().collect()
    } else {
        vec![pp]
    };
    let mut adds_bos = false;
    for p in processors {
        match p["type"].as_str() {
            Some("ByteLevel") => {}
            Some("TemplateProcessing") => {
                ensure!(!adds_bos, "two post-processors add the beginning-of-text token");
                let single = p["single"].as_array().context("a TemplateProcessing has no template for one sequence")?;
                let is_a = |t: &Value| t["Sequence"]["id"].as_str() == Some("A");
                match single.as_slice() {
                    [a] if is_a(a) => {}
                    [token, a] if is_a(a) => {
                        let name = token["SpecialToken"]["id"]
                            .as_str()
                            .context("the template's first part is not a special token")?;
                        let ids = p["special_tokens"][name]["ids"].as_array();
                        ensure!(
                            ids.is_some_and(|ids| ids.len() == 1 && ids[0].as_u64().map(|i| i as u32) == bos),
                            "the post-processor's {name:?} is not the bos token"
                        );
                        adds_bos = true;
                    }
                    _ => bail!("the post-processor's template for one sequence is not `[bos] A` or `A`: {single:?}"),
                }
            }
            other => bail!("post_processor {other:?} is not read"),
        }
    }
    Ok(adds_bos)
}

/// The converter's `does_token_look_special`, for an added token not marked special.
fn looks_special(token: &str) -> bool {
    matches!(token, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (token.starts_with("<|") && token.ends_with("|>"))
        || (token.starts_with("<\u{ff5c}") && token.ends_with("\u{ff5c}>"))
        || (token.starts_with("<unused") && token.ends_with('>'))
}

/// The merges as "a b" lines: a list of strings is that already, and a list of pairs (newer
/// tokenizers, which allow a space in a piece) has the space written as U+0120.
fn merges(v: &Value) -> Result<Vec<String>> {
    let list = v.as_array().context("tokenizer.json has no merges")?;
    ensure!(!list.is_empty(), "tokenizer.json has no merges");
    list.iter()
        .map(|m| match m {
            Value::String(s) => Ok(s.clone()),
            Value::Array(pair) if pair.len() == 2 => {
                let part = |p: &Value| -> Result<String> {
                    Ok(p.as_str()
                        .context("a merge is not text")?
                        .chars()
                        .map(|c| if c == ' ' { '\u{120}' } else { c })
                        .collect())
                };
                Ok(format!("{} {}", part(&pair[0])?, part(&pair[1])?))
            }
            other => bail!("unknown merge format: {other}"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_what_llama_cpp_reads() {
        for (hf, gg) in [
            ("model.embed_tokens.weight", "token_embd.weight"),
            ("model.norm.weight", "output_norm.weight"),
            ("lm_head.weight", "output.weight"),
            ("model.layers.0.input_layernorm.weight", "blk.0.attn_norm.weight"),
            ("model.layers.12.self_attn.q_proj.bias", "blk.12.attn_q.bias"),
            ("model.layers.3.self_attn.o_proj.weight", "blk.3.attn_output.weight"),
            ("model.layers.23.mlp.down_proj.weight", "blk.23.ffn_down.weight"),
            ("model.layers.2.post_attention_layernorm.weight", "blk.2.ffn_norm.weight"),
        ] {
            assert_eq!(gguf_name(hf).unwrap().as_deref(), Some(gg), "{hf}");
        }
        assert_eq!(gguf_name("model.layers.0.self_attn.rotary_emb.inv_freq").unwrap(), None);
        assert!(gguf_name("model.layers.0.mlp.experts.0.up_proj.weight").is_err());
        assert!(gguf_name("model.mystery.weight").is_err());
    }

    #[test]
    fn the_size_label_is_gguf_pys() {
        assert_eq!(size_label(494_032_768), "494M");
        // (what `gguf.size_label` answers for the same counts)
        assert_eq!(size_label(1_543_714_304), "1.5B");
        assert_eq!(size_label(7_615_616_512), "7.6B");
        assert_eq!(size_label(32_763_876_352), "33B");
        assert_eq!(size_label(70_000), "70K");
        assert_eq!(size_label(135_000_000), "135M");
        assert_eq!(size_label(999_999_999), "1000M");
    }

    #[test]
    fn merges_in_either_format() {
        let strings: Value = serde_json::json!(["\u{120} t", "h e"]);
        assert_eq!(merges(&strings).unwrap(), ["\u{120} t", "h e"]);
        let pairs: Value = serde_json::json!([["a b", "c"], ["x", "y"]]);
        assert_eq!(merges(&pairs).unwrap(), ["a\u{120}b c", "x y"]);
        assert!(merges(&serde_json::json!([])).is_err());
    }

    #[test]
    fn the_type_of_a_weight_follows_the_mixture_and_the_shape_of_its_rows() {
        let t = |name: &str, shape: &[usize]| Planned {
            hf_name: String::new(),
            gguf_name: name.into(),
            shape: shape.to_vec(),
        };
        const C0: Counts = Counts { attn_v: 1, ffn_down: 1, tied: false };
        assert_eq!(t("blk.0.attn_q.weight", &[4, 64]).ty(OutType::Q8_0.into(), C0), OutType::Q8_0);
        assert_eq!(t("blk.0.attn_q.weight", &[4, 48]).ty(OutType::Q8_0.into(), C0), OutType::F16);
        assert_eq!(t("blk.0.attn_q.bias", &[48]).ty(OutType::Q8_0.into(), C0), OutType::F32);
        // (Q4_K takes rows of 256: a Q8_0-sized row falls back to f16)
        let c = Counts { attn_v: 8, ffn_down: 8, tied: false };
        let (q4, mix) = (Mix::Pure(OutType::Q4K), Mix::Q4KM);
        assert_eq!(t("blk.0.attn_q.weight", &[4, 256]).ty(q4, c), OutType::Q4K);
        assert_eq!(t("blk.0.attn_q.weight", &[4, 64]).ty(q4, c), OutType::Q8_0);
        assert_eq!(t("blk.0.attn_q.weight", &[4, 48]).ty(q4, c), OutType::F16);
        // (Q4_K_M: the output matrix in Q6_K, `attn_v` in Q6_K for the first and last eighth of the layers
        // and every third of the middle ones, the rest in Q4_K)
        assert_eq!(t("output.weight", &[4, 256]).ty(mix, c), OutType::Q6K);
        assert_eq!(t("token_embd.weight", &[4, 256]).ty(mix, c), OutType::Q4K);
        assert_eq!(t("token_embd.weight", &[4, 256]).ty(mix, Counts { tied: true, ..c }), OutType::Q6K);
        let v: Vec<OutType> = (0..8).map(|i| t(&format!("blk.{i}.attn_v.weight"), &[4, 256]).ty(mix, c)).collect();
        assert_eq!(
            v,
            [
                OutType::Q6K,
                OutType::Q4K,
                OutType::Q4K,
                OutType::Q6K,
                OutType::Q4K,
                OutType::Q4K,
                OutType::Q6K,
                OutType::Q6K
            ]
        );
        assert_eq!(t("blk.0.ffn_down.weight", &[4, 256]).ty(Mix::Q4KS, c), OutType::Q5K);
        assert_eq!(t("blk.1.ffn_down.weight", &[4, 256]).ty(Mix::Q4KS, c), OutType::Q4K);
        assert_eq!(t("blk.3.attn_v.weight", &[4, 256]).ty(Mix::Q4KS, c), OutType::Q5K);
        assert_eq!(t("blk.4.attn_v.weight", &[4, 256]).ty(Mix::Q4KS, c), OutType::Q4K);
        assert_eq!(t("blk.0.attn_norm.weight", &[64]).ty(OutType::F16.into(), C0), OutType::F32);
        assert_eq!(t("token_embd.weight", &[10, 64]).ty(OutType::Bf16.into(), C0), OutType::Bf16);
    }

    #[test]
    fn what_is_not_qwen2_is_refused() {
        let cfg = |s: &str| serde_json::from_str::<Value>(s).unwrap();
        let base = r#"{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"num_hidden_layers":2,"max_position_embeddings":64,
            "hidden_size":8,"intermediate_size":16,"num_attention_heads":2,"num_key_value_heads":1,"rms_norm_eps":1e-6,"vocab_size":10}"#;
        assert!(Hyper::read(&cfg(base)).is_ok());
        assert!(Hyper::read(&cfg(&base.replace("qwen2\"", "gemma3\""))).is_err());
        assert!(
            Hyper::read(&cfg(&base.replace("\"vocab_size\":10", "\"vocab_size\":10,\"use_sliding_window\":true")))
                .is_err()
        );
        let scaled = base
            .replace("\"vocab_size\":10", "\"vocab_size\":10,\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0}");
        assert!(Hyper::read(&cfg(&scaled)).unwrap_err().to_string().contains("yarn"));
        let plain = base.replace(
            "\"vocab_size\":10",
            "\"vocab_size\":10,\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":1000000.0}",
        );
        assert_eq!(Hyper::read(&cfg(&plain)).unwrap().rope_theta, Some(1_000_000.0));
    }
    /// A model of one layer, as files: enough for the converter, not for a sentence.
    fn tiny_model(dir: &Path, tied: bool, extra_tensor: bool) {
        std::fs::create_dir_all(dir).unwrap();
        let (h, heads, kv, hd, ffn, vocab) = (32usize, 2usize, 1usize, 16usize, 64usize, 20usize);
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "num_hidden_layers": 1,
                "max_position_embeddings": 128, "hidden_size": h, "intermediate_size": ffn,
                "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0, "vocab_size": vocab, "tie_word_embeddings": tied,
                "bos_token_id": 3, "eos_token_id": 4
            })
            .to_string(),
        )
        .unwrap();
        let mut vocab_map = serde_json::Map::new();
        for (i, t) in ["a", "b", "c", "\u{120}a", "ab", "\u{120}ab"].iter().enumerate() {
            vocab_map.insert(t.to_string(), (i as u64).into());
        }
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::json!({
                "model": { "type": "BPE", "vocab": vocab_map, "merges": ["a b", "\u{120} ab"] },
                "pre_tokenizer": { "type": "Sequence", "pretokenizers": [
                    { "type": "Split", "pattern": { "Regex": QWEN2_SPLIT.to_string() + r"|\s*[\r\n]+|\s+(?!\S)|\s+" } },
                    { "type": "ByteLevel", "add_prefix_space": false } ] },
                "post_processor": { "type": "ByteLevel" },
                "normalizer": { "type": "NFC" },
                "added_tokens": [
                    { "id": 6, "content": "<|endoftext|>", "special": true },
                    { "id": 7, "content": "<|im_start|>", "special": true },
                    { "id": 8, "content": "<tool>", "special": false } ]
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"eos_token":"<|endoftext|>","pad_token":"<|endoftext|>","bos_token":null,"add_bos_token":false,"clean_up_tokenization_spaces":false,"chat_template":"{{ messages }}"}"#,
        )
        .unwrap();

        let mut tensors: Vec<(String, Vec<usize>)> = vec![("model.embed_tokens.weight".into(), vec![vocab, h])];
        for (n, shape) in [
            ("input_layernorm.weight", vec![h]),
            ("self_attn.q_proj.weight", vec![heads * hd, h]),
            ("self_attn.q_proj.bias", vec![heads * hd]),
            ("self_attn.k_proj.weight", vec![kv * hd, h]),
            ("self_attn.k_proj.bias", vec![kv * hd]),
            ("self_attn.v_proj.weight", vec![kv * hd, h]),
            ("self_attn.v_proj.bias", vec![kv * hd]),
            ("self_attn.o_proj.weight", vec![h, heads * hd]),
            ("post_attention_layernorm.weight", vec![h]),
            ("mlp.gate_proj.weight", vec![ffn, h]),
            ("mlp.up_proj.weight", vec![ffn, h]),
            ("mlp.down_proj.weight", vec![h, ffn]),
        ] {
            tensors.push((format!("model.layers.0.{n}"), shape));
        }
        tensors.push(("model.norm.weight".into(), vec![h]));
        if !tied {
            tensors.push(("lm_head.weight".into(), vec![vocab, h]));
        }
        if extra_tensor {
            tensors.push(("model.layers.0.mlp.experts.0.up_proj.weight".into(), vec![4, 4]));
        }
        // (f32 values that are exact in f16 and Q8_0: a step of 1/16)
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (i, (name, shape)) in tensors.iter().enumerate() {
            let n: usize = shape.iter().product();
            let start = data.len();
            for j in 0..n {
                data.extend_from_slice(&(((i * 7 + j) % 16) as f32 / 16.0).to_le_bytes());
            }
            header.insert(
                name.clone(),
                serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }),
            );
        }
        let header = serde_json::Value::Object(header).to_string();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    /// A Llama of one layer, as files: no biases, tied embeddings, a `llama3` rope scaling
    /// whose band the tiny head spans (theta 10000, an original context of 64: the first pair
    /// is left alone, the last is divided by 8).
    fn tiny_llama_model(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let (h, heads, kv, hd, ffn, vocab) = (32usize, 2usize, 1usize, 16usize, 64usize, 20usize);
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "architectures": ["LlamaForCausalLM"], "model_type": "llama", "num_hidden_layers": 1,
                "max_position_embeddings": 128, "hidden_size": h, "intermediate_size": ffn,
                "num_attention_heads": heads, "num_key_value_heads": kv, "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0, "vocab_size": vocab, "tie_word_embeddings": true,
                "rope_scaling": { "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0, "original_max_position_embeddings": 64 },
                "bos_token_id": 6, "eos_token_id": 7
            })
            .to_string(),
        )
        .unwrap();
        let mut vocab_map = serde_json::Map::new();
        for (i, t) in ["a", "b", "c", "\u{120}a", "ab", "\u{120}ab"].iter().enumerate() {
            vocab_map.insert(t.to_string(), (i as u64).into());
        }
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::json!({
                "model": { "type": "BPE", "vocab": vocab_map, "merges": ["a b", "\u{120} ab"] },
                "pre_tokenizer": { "type": "Sequence", "pretokenizers": [
                    { "type": "Split", "pattern": { "Regex": LLAMA_SPLIT.to_string() + r"|\s*[\r\n]+|\s+(?!\S)|\s+" } },
                    { "type": "ByteLevel", "add_prefix_space": false } ] },
                // (as Llama 3's tokenizer.json has it: a ByteLevel, then the template)
                "post_processor": { "type": "Sequence", "processors": [
                    { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true },
                    { "type": "TemplateProcessing",
                      "single": [{ "SpecialToken": { "id": "<|begin_of_text|>", "type_id": 0 } },
                                 { "Sequence": { "id": "A", "type_id": 0 } }],
                      "pair": [{ "SpecialToken": { "id": "<|begin_of_text|>", "type_id": 0 } },
                               { "Sequence": { "id": "A", "type_id": 0 } },
                               { "SpecialToken": { "id": "<|begin_of_text|>", "type_id": 1 } },
                               { "Sequence": { "id": "B", "type_id": 1 } }],
                      "special_tokens": { "<|begin_of_text|>": { "id": "<|begin_of_text|>", "ids": [6],
                          "tokens": ["<|begin_of_text|>"] } } } ] },
                "added_tokens": [
                    { "id": 6, "content": "<|begin_of_text|>", "special": true },
                    { "id": 7, "content": "<|end_of_text|>", "special": true },
                    { "id": 8, "content": "<|eot_id|>", "special": true } ]
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"bos_token":"<|begin_of_text|>","eos_token":"<|end_of_text|>","add_bos_token":true,"clean_up_tokenization_spaces":false,"chat_template":"{{ messages }}"}"#,
        )
        .unwrap();

        let mut tensors: Vec<(String, Vec<usize>)> = vec![("model.embed_tokens.weight".into(), vec![vocab, h])];
        for (n, shape) in [
            ("input_layernorm.weight", vec![h]),
            ("self_attn.q_proj.weight", vec![heads * hd, h]),
            ("self_attn.k_proj.weight", vec![kv * hd, h]),
            ("self_attn.v_proj.weight", vec![kv * hd, h]),
            ("self_attn.o_proj.weight", vec![h, heads * hd]),
            ("post_attention_layernorm.weight", vec![h]),
            ("mlp.gate_proj.weight", vec![ffn, h]),
            ("mlp.up_proj.weight", vec![ffn, h]),
            ("mlp.down_proj.weight", vec![h, ffn]),
        ] {
            tensors.push((format!("model.layers.0.{n}"), shape));
        }
        tensors.push(("model.norm.weight".into(), vec![h]));
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (i, (name, shape)) in tensors.iter().enumerate() {
            let n: usize = shape.iter().product();
            let start = data.len();
            for j in 0..n {
                // (a step of 1/1024 over a range that tells the rows apart)
                data.extend_from_slice(&(((i * 131 + j) % 1024) as f32 / 1024.0).to_le_bytes());
            }
            header.insert(
                name.clone(),
                serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }),
            );
        }
        let header = serde_json::Value::Object(header).to_string();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    #[test]
    fn a_post_processor_is_read_only_in_the_forms_that_are_known() {
        let template = |single: Value| {
            serde_json::json!({ "type": "TemplateProcessing", "single": single,
                "special_tokens": { "<|bos|>": { "id": "<|bos|>", "ids": [6], "tokens": ["<|bos|>"] } } })
        };
        let bos = serde_json::json!({ "SpecialToken": { "id": "<|bos|>", "type_id": 0 } });
        let eos = serde_json::json!({ "SpecialToken": { "id": "<|eos|>", "type_id": 0 } });
        let a = serde_json::json!({ "Sequence": { "id": "A", "type_id": 0 } });
        let byte_level = serde_json::json!({ "type": "ByteLevel" });
        // (bos then the sequence, bare or after a ByteLevel in a Sequence; the sequence alone; nothing added)
        assert!(post_processor_adds_bos(&template(serde_json::json!([bos, a])), Some(6)).unwrap());
        let nested = serde_json::json!({ "type": "Sequence", "processors": [byte_level, template(serde_json::json!([bos, a]))] });
        assert!(post_processor_adds_bos(&nested, Some(6)).unwrap());
        assert!(!post_processor_adds_bos(&template(serde_json::json!([a])), Some(6)).unwrap());
        assert!(!post_processor_adds_bos(&byte_level, None).unwrap());
        // (an eos after the sequence, another token before it, or a bos that is not the file's)
        assert!(post_processor_adds_bos(&template(serde_json::json!([bos, a, eos])), Some(6)).is_err());
        assert!(post_processor_adds_bos(&template(serde_json::json!([eos, a])), Some(6)).is_err());
        assert!(post_processor_adds_bos(&template(serde_json::json!([bos, a])), Some(7)).is_err());
        assert!(post_processor_adds_bos(&serde_json::json!({ "type": "BertProcessing" }), None).is_err());
    }

    #[test]
    fn an_activation_other_than_silu_is_refused() {
        let cfg = |act: &str| {
            serde_json::from_str::<Value>(&format!(
                r#"{{"model_type":"llama","architectures":["LlamaForCausalLM"],"num_hidden_layers":1,"max_position_embeddings":64,
                "hidden_size":32,"intermediate_size":64,"num_attention_heads":2,"rms_norm_eps":1e-5,"vocab_size":10{act}}}"#
            ))
            .unwrap()
        };
        assert!(Hyper::read(&cfg("")).is_ok());
        assert!(Hyper::read(&cfg(r#","hidden_act":"silu""#)).is_ok());
        assert!(Hyper::read(&cfg(r#","hidden_act":"gelu""#)).is_err());
    }

    #[test]
    fn a_tiny_llama_converts_and_runs_as_its_checkpoint_does() {
        use opokay_core::gguf::Gguf;
        use opokay_model::{Config, Model};
        let dir = scratch("llama");
        let m = dir.join("m");
        tiny_llama_model(&m);
        let out = dir.join("m.gguf");
        convert(&m, &out, OutType::F32, Some("tiny llama"), true).unwrap();

        let g = Gguf::open(&out).unwrap();
        let s = |k: &str| g.meta[k].as_str().map(str::to_string);
        assert_eq!(s("general.architecture").as_deref(), Some("llama"));
        assert_eq!(g.meta["llama.attention.head_count"].as_u64(), Some(2));
        assert_eq!(g.meta["llama.rope.dimension_count"].as_u64(), Some(16));
        assert_eq!(s("tokenizer.ggml.pre").as_deref(), Some("llama-bpe"));
        assert_eq!(g.meta["tokenizer.ggml.bos_token_id"].as_u64(), Some(6));
        assert_eq!(g.meta["tokenizer.ggml.eos_token_id"].as_u64(), Some(7));
        assert!(matches!(g.meta["tokenizer.ggml.add_bos_token"], opokay_core::gguf::Value::Bool(true)));
        // the scaling rides as rope_freqs.weight: 8 divisors, the first 1, the last 8
        let by: BTreeMap<&str, _> = g.tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let freqs = by["rope_freqs.weight"].to_f32_vec();
        assert_eq!(freqs.len(), 8);
        assert_eq!((freqs[0], freqs[7]), (1.0, 8.0));
        // tied, and no biases anywhere: embeddings, 9 to a layer, the final norm, the freqs
        assert_eq!(g.tensors.len(), 12);
        assert!(!by.contains_key("output.weight"));
        assert!(!by.keys().any(|n| n.ends_with(".bias")));
        // the file's q rows are the checkpoint's permuted (llama.cpp's order): within a head
        // of 16, file row r holds checkpoint row (r % 2) * 8 + r / 2 of tensor 2
        let q = by["blk.0.attn_q.weight"].to_f32_vec();
        let hf = |row: usize, col: usize| ((2 * 131 + row * 32 + col) % 1024) as f32 / 1024.0;
        for (head, r) in [(0, 1), (0, 2), (1, 5), (1, 15)] {
            let src = head * 16 + (r % 2) * 8 + r / 2;
            let got: Vec<f32> = q[(head * 16 + r) * 32..(head * 16 + r + 1) * 32].to_vec();
            let want: Vec<f32> = (0..32).map(|c| hf(src, c)).collect();
            assert_eq!(got, want, "q row {r} of head {head}");
        }

        let hf = Config::from_hf_dir(&m).unwrap();
        let gg = Config::from_gguf(&g).unwrap();
        assert!(gg.is_llama() && gg.tie_embeddings);
        assert_eq!(gg.inv_freq(), hf.inv_freq());
        assert_eq!(
            (gg.hidden_size, gg.num_layers(), gg.num_heads, gg.num_kv_heads, gg.head_dim),
            (hf.hidden_size, hf.num_layers(), hf.num_heads, hf.num_kv_heads, hf.head_dim)
        );

        let ids = [6, 0, 5, 3, 1, 4];
        let logits = |path: &Path| {
            let mut model = Model::open(path).unwrap();
            let mut st = model.new_state().unwrap();
            model.forward(&mut st, &ids, true, false).unwrap().logits
        };
        let (want, got) = (logits(&m), logits(&out));
        let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        let err = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs())) / scale;
        assert!(err < 1e-5, "logits differ by {err:.2e} of {scale}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_llama_with_a_bias_or_an_unknown_scaling_is_refused() {
        let cfg = |s: &str| serde_json::from_str::<Value>(s).unwrap();
        let base = r#"{"model_type":"llama","architectures":["LlamaForCausalLM"],"num_hidden_layers":2,"max_position_embeddings":64,
            "hidden_size":8,"intermediate_size":16,"num_attention_heads":2,"num_key_value_heads":1,"rms_norm_eps":1e-5,"vocab_size":10}"#;
        assert!(Hyper::read(&cfg(base)).is_ok());
        let biased = base.replace("\"vocab_size\":10", "\"vocab_size\":10,\"attention_bias\":true");
        assert!(Hyper::read(&cfg(&biased)).is_err());
        let yarn = base
            .replace("\"vocab_size\":10", "\"vocab_size\":10,\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0}");
        assert!(Hyper::read(&cfg(&yarn)).unwrap_err().to_string().contains("yarn"));
        let scaled = base.replace(
            "\"vocab_size\":10",
            "\"vocab_size\":10,\"rope_theta\":10000.0,\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\
             \"low_freq_factor\":1.0,\"high_freq_factor\":4.0,\"original_max_position_embeddings\":8192}",
        );
        let hp = Hyper::read(&cfg(&scaled)).unwrap();
        let factors = hp.rope_factors.expect("llama3 factors");
        assert_eq!((factors.len(), factors[0]), (2, 1.0));
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("opokay-convert-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_tiny_model_converts_and_reads_back() {
        use opokay_core::gguf::Gguf;
        let dir = scratch("tiny");
        tiny_model(&dir.join("m"), true, false);
        let out = dir.join("m.gguf");
        let size = convert(&dir.join("m"), &out, OutType::Q8_0, Some("tiny"), true).unwrap();
        assert_eq!(size, std::fs::metadata(&out).unwrap().len());

        let g = Gguf::open(&out).unwrap();
        let s = |k: &str| g.meta[k].as_str().map(str::to_string);
        assert_eq!(s("general.architecture").as_deref(), Some("qwen2"));
        assert_eq!(s("general.name").as_deref(), Some("tiny"));
        assert_eq!(g.meta["qwen2.attention.head_count"].as_u64(), Some(2));
        assert_eq!(g.meta["qwen2.attention.key_length"].as_u64(), Some(16));
        assert_eq!(g.meta["general.file_type"].as_u64(), Some(7));
        assert_eq!(s("tokenizer.ggml.pre").as_deref(), Some("qwen2"));
        assert_eq!(s("tokenizer.chat_template").as_deref(), Some("{{ messages }}"));
        // ids: eos and pad from the config's names, bos from config.json
        assert_eq!(g.meta["tokenizer.ggml.eos_token_id"].as_u64(), Some(6));
        assert_eq!(g.meta["tokenizer.ggml.padding_token_id"].as_u64(), Some(6));
        assert_eq!(g.meta["tokenizer.ggml.bos_token_id"].as_u64(), Some(3));
        assert!(matches!(g.meta["tokenizer.ggml.add_bos_token"], opokay_core::gguf::Value::Bool(false)));
        // one layer of 12 tensors, the embeddings and the final norm; tied, so no output
        assert_eq!(g.tensors.len(), 14);
        let by: BTreeMap<&str, _> = g.tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        assert!(!by.contains_key("output.weight"));
        assert_eq!(by["token_embd.weight"].shape, vec![20, 32]);
        assert_eq!(by["blk.0.attn_q.weight"].shape, vec![32, 32]);
        // 1-d tensors and norms are f32, the weights Q8_0 (rows of 32 fit)
        assert_eq!(by["blk.0.attn_q.bias"].dtype, opokay_core::ggml::GgmlType::F32);
        assert_eq!(by["blk.0.attn_norm.weight"].dtype, opokay_core::ggml::GgmlType::F32);
        assert_eq!(by["blk.0.attn_q.weight"].dtype, opokay_core::ggml::GgmlType::Q8_0);
        // the vocabulary is the model's size, the padding marked unused
        match &g.meta["tokenizer.ggml.tokens"] {
            opokay_core::gguf::Value::Array(t) => {
                assert_eq!(t.len(), 20);
                assert_eq!(t[8].as_str(), Some("<tool>"));
                assert_eq!(t[9].as_str(), Some("[PAD9]"));
            }
            other => panic!("{other:?}"),
        }
        match &g.meta["tokenizer.ggml.token_type"] {
            opokay_core::gguf::Value::Array(t) => {
                let types: Vec<i128> =
                    t.iter().map(|v| if let opokay_core::gguf::Value::Int(i) = v { *i } else { -1 }).collect();
                assert_eq!(&types[..10], [1, 1, 1, 1, 1, 1, 3, 3, 4, 5]);
            }
            other => panic!("{other:?}"),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_untied_model_has_an_output_and_the_chat_template_can_be_left_out() {
        use opokay_core::gguf::Gguf;
        let dir = scratch("untied");
        tiny_model(&dir.join("m"), false, false);
        let out = dir.join("m.gguf");
        convert(&dir.join("m"), &out, OutType::F16, None, false).unwrap();
        let g = Gguf::open(&out).unwrap();
        assert_eq!(g.tensors.len(), 15);
        assert!(g.tensors.iter().any(|(n, _)| n == "output.weight"));
        assert!(!g.meta.contains_key("tokenizer.chat_template"));
        assert_eq!(g.meta["general.name"].as_str(), Some("m"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn what_the_config_does_not_describe_is_refused_and_leaves_nothing() {
        let dir = scratch("refused");
        tiny_model(&dir.join("extra"), true, true);
        let out = dir.join("extra.gguf");
        let error = convert(&dir.join("extra"), &out, OutType::F16, None, true).unwrap_err().to_string();
        assert!(error.contains("experts"), "{error}");
        assert!(!out.exists());

        // a pre-tokenizer that is not Qwen2's
        tiny_model(&dir.join("pre"), true, false);
        let tj = std::fs::read_to_string(dir.join("pre/tokenizer.json")).unwrap();
        std::fs::write(dir.join("pre/tokenizer.json"), tj.replace("(?i:", "(?:")).unwrap();
        let error = convert(&dir.join("pre"), &dir.join("pre.gguf"), OutType::F16, None, true).unwrap_err().to_string();
        assert!(error.contains("pre-tokenizer"), "{error}");
        assert!(!dir.join("pre.gguf").exists());

        // weights of another shape than config.json says
        tiny_model(&dir.join("shape"), true, false);
        let cfg = std::fs::read_to_string(dir.join("shape/config.json")).unwrap();
        std::fs::write(
            dir.join("shape/config.json"),
            cfg.replace("\"intermediate_size\":64", "\"intermediate_size\":96"),
        )
        .unwrap();
        let error =
            convert(&dir.join("shape"), &dir.join("shape.gguf"), OutType::F16, None, true).unwrap_err().to_string();
        assert!(error.contains("shape"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What `convert` writes, opokay reads back as the model it came from: the same config, and
    /// the same logits (to the rounding of Q8_0).
    #[test]
    fn a_converted_model_runs_as_its_checkpoint_does() {
        use opokay_model::{Config, Model};
        let dir = scratch("roundtrip");
        for (ty, tied, tolerance) in [(OutType::F32, true, 1e-5), (OutType::Q8_0, false, 2e-2)] {
            let m = dir.join(format!("{ty:?}"));
            tiny_model(&m, tied, false);
            let out = dir.join(format!("{ty:?}.gguf"));
            convert(&m, &out, ty, None, true).unwrap();

            let hf = Config::from_hf_dir(&m).unwrap();
            let gg = Config::from_gguf(&opokay_core::gguf::Gguf::open(&out).unwrap()).unwrap();
            assert!(gg.is_qwen2() && gg.moe.is_none());
            let shape = |c: &Config| {
                (c.hidden_size, c.intermediate_size, c.vocab_size, c.num_layers(), c.num_heads, c.num_kv_heads)
            };
            assert_eq!(shape(&gg), shape(&hf));
            assert_eq!((gg.head_dim, gg.rotary_dim, gg.rope_theta), (hf.head_dim, hf.rotary_dim, hf.rope_theta));
            let system = |c: &Config| match c.family {
                opokay_model::Family::Qwen2 { system } => system,
                _ => unreachable!(),
            };
            assert_eq!((gg.tie_embeddings, system(&gg)), (tied, system(&hf)));
            assert_eq!(gg.rms_norm_eps, hf.rms_norm_eps);

            let ids = [0, 5, 3, 1, 4, 2];
            let logits = |path: &Path| {
                let mut model = Model::open(path).unwrap();
                let mut st = model.new_state().unwrap();
                model.forward(&mut st, &ids, true, false).unwrap().logits
            };
            let (want, got) = (logits(&m), logits(&out));
            assert_eq!(got.len(), want.len());
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let err = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs())) / scale;
            assert!(err < tolerance, "{ty:?}: logits differ by {err:.2e} of {scale}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
