//! `opokay chat MODEL [options] [PROMPT]`: a conversation in the terminal.
//! `opokay serve MODEL [--addr HOST:PORT]`: an OpenAI-compatible HTTP API (`/v1/chat/completions`,
//! `/v1/models`).
//! `opokay summarize MODEL FILE [-o OUT.md]`: a summary of a PDF, EPUB or text file
//! (`FILE... --out-dir DIR [--parallel N]`: of many, side by side).
//! `opokay worker MODEL`: the model behind a pipe, JSON lines in and out (the Ruby commands).
//! `opokay review MODEL FILE [--prompt PROMPT.md] [-o OUT.md]`: a reading of one with a prompt
//! of one's own (a technical article's first reading for its editor by default; many as
//! `summarize`).
//!
//! MODEL is a GGUF file or an HF checkpoint directory of a Qwen3.5 / Qwen3.8 model (or a GGUF file
//! of Gemma 4 26B-A4B). The model
//! runs on the GPU (`--cpu`: the f32 CPU reference, for small models).

mod batch;
mod convert;
mod doc;
mod imatrix;
mod load;
mod ocr;
mod review;
mod runlog;
mod server;
mod summarize;
mod worker;

use clap::{Args, Parser, Subcommand};

#[derive(Parser)]
#[command(name = "opokay", version, about = "Run Qwen3.5 / Qwen3.8 and Gemma 4 models on the GPU")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Chat in the terminal (one PROMPT, or turns from stdin).
    Chat {
        #[command(flatten)]
        load: LoadArgs,
        /// The options of the chat loop (`--think`, `--greedy`, `--temp T`, `-n N`, ...) and
        /// the prompt; `--file BOOK` to talk about a document (PDF, EPUB or text, opened as
        /// `summarize` opens it) in the system prompt, the KV cache sized for it and 8192 tokens
        /// more, replies of up to 2048 tokens unless `-n`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    /// Summarize PDF, EPUB or text files (in Markdown: the whole, then part by part).
    Summarize {
        #[command(flatten)]
        load: LoadArgs,
        #[command(flatten)]
        args: summarize::SummarizeArgs,
    },
    /// Read PDF, EPUB or text files with a prompt of one's own (by default, a first reading of
    /// a technical article for its editor), in Markdown.
    Review {
        #[command(flatten)]
        load: LoadArgs,
        #[command(flatten)]
        args: review::ReviewArgs,
    },
    /// The text of scanned PDFs (NDL OCR-Lite's models on the CPU), into ocr/STEM.txt beside each.
    Ocr {
        #[command(flatten)]
        args: ocr::OcrArgs,
    },
    /// A Hugging Face checkpoint (Qwen2 / Qwen2.5, or Llama) as one GGUF file, for llama.cpp,
    /// Ollama and opokay, without Python.
    Convert {
        #[command(flatten)]
        args: convert::ConvertArgs,
    },
    /// An importance matrix for the K-quantizers from a model run on a text (the input of `convert --imatrix`).
    Imatrix {
        #[command(flatten)]
        args: imatrix::ImatrixArgs,
    },
    /// The model behind a pipe: JSON requests on stdin, JSON answers on stdout (for the Ruby
    /// commands in `ruby/`; see `worker.rs`).
    Worker {
        #[command(flatten)]
        load: LoadArgs,
    },
    /// Serve the OpenAI chat API.
    Serve {
        #[command(flatten)]
        load: LoadArgs,
        /// Address to listen on.
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// The name `/v1/models` gives the model (default: the file name).
        #[arg(long)]
        name: Option<String>,
    },
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mix {
    Auto,
    On,
    Off,
}

#[derive(Args, Clone)]
pub struct LoadArgs {
    /// A GGUF file or an HF checkpoint directory.
    pub model: std::path::PathBuf,
    /// Run on the CPU (f32 reference) instead of the GPU.
    #[arg(long)]
    pub cpu: bool,
    /// Tokens the KV cache holds, over all sequences (by default 32768; for `summarize` and
    /// `review`, what their longest prompt and its output need, times the prompts read side by
    /// side).
    #[arg(long)]
    pub kv_tokens: Option<usize>,
    /// Sequences generating at once.
    #[arg(long, default_value_t = 4)]
    pub slots: usize,
    /// Conversation states kept for reuse by the next turn.
    #[arg(long, default_value_t = 4)]
    pub snapshots: usize,
    /// A LoRA adapter (PEFT's directory: `adapter_config.json` and `adapter_model.safetensors`),
    /// applied to the weights as they are read, with no merged model written. For a Qwen2 /
    /// Qwen2.5 checkpoint directory.
    #[arg(long)]
    pub lora: Option<std::path::PathBuf>,
    /// The MTP head (a safetensors file with the checkpoint's `mtp.*` tensors), or an EAGLE-3
    /// draft head (its directory, for a Llama model such as LLM-jp-4.2-8b), for speculative
    /// decoding.
    #[arg(long)]
    pub mtp: Option<std::path::PathBuf>,
    /// The most tokens the MTP head drafts per step (0: no speculation, not even with drafts
    /// from the context; at most 3). How many is chosen each step from how often drafts were
    /// kept.
    #[arg(long, default_value_t = 3)]
    pub drafts: usize,
    /// Keep the MTP head's matrices in Q4_K (quantized at load) instead of Q8: cheaper drafts
    /// (HISTORY 8.29). An EAGLE-3 head's are by default.
    #[arg(long)]
    pub mtp_q4k: bool,
    /// Keep an EAGLE-3 head's matrices in Q8 instead of Q4_K.
    #[arg(long, conflicts_with = "mtp_q4k")]
    pub mtp_q8: bool,
    /// Always draft `--drafts` tokens.
    #[arg(long)]
    pub fixed_drafts: bool,
    /// Draft the MTP head's most likely token instead of drawing from its distribution.
    #[arg(long)]
    pub argmax_drafts: bool,
    /// The most drafts taken from the context (the tokens that followed the last 3 earlier;
    /// 0: none), at most 7. A round takes them instead of the head's when they promise more.
    /// Without the head, a sequence generating alone verifies them in its pass when they promise
    /// more tokens per second (by the times its passes took, HISTORY 8.109).
    #[arg(long, default_value_t = 7)]
    pub context_drafts: usize,
    /// Keep the output matrix in another format (`q4k`: Q4_K, quantized at load; read at every
    /// step and by every draft, it gets lighter at a small cost in accuracy).
    #[arg(long)]
    pub output_quant: Option<opokay_core::Quant>,
    /// Keep the KV cache in f32 instead of f16 (twice the memory; the logits move by about 5e-4
    /// between the two).
    #[arg(long)]
    pub kv_f32: bool,
    /// Feed a piece of a prompt in the pass of the sequences generating meanwhile, which reads
    /// the weights once for both (their tokens are then computed with the prompt's int8
    /// activations): `auto` for the dense models (27B: 2-3% faster while they overlap) and not
    /// the mixtures of experts (no gain), or `on`, `off` (HISTORY 8.63, 8.64).
    #[arg(long, value_enum, default_value_t = Mix::Auto)]
    pub mix: Mix,
    /// Compute every logit with the output matrix (by default, on the GPU, a coarse copy picks
    /// 512 candidates per token and only theirs are computed exactly: HISTORY 8.24).
    #[arg(long)]
    pub exact_head: bool,
}

impl LoadArgs {
    /// The tokens the KV cache holds (`--kv-tokens`, by default 32768).
    pub fn kv(&self) -> usize {
        self.kv_tokens.unwrap_or(32768)
    }
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().cmd {
        Cmd::Chat { load, rest } => {
            // (`--file F` is this command's, the rest the chat loop's)
            let mut argv = vec![load.model.display().to_string()];
            let mut file = None;
            let mut it = rest.into_iter();
            while let Some(a) = it.next() {
                if a == "--file" {
                    file = Some(std::path::PathBuf::from(anyhow::Context::context(it.next(), "--file needs a value")?));
                } else {
                    argv.push(a);
                }
            }
            let args = opokay_model::repl::Args::parse(argv.into_iter(), &[])?;
            load::chat(&load, &args, file.as_deref())
        }
        Cmd::Summarize { load, args } => summarize::run(&load, &args),
        Cmd::Review { load, args } => review::run(&load, &args),
        Cmd::Serve { load, addr, name } => server::serve(load, &addr, name),
        Cmd::Worker { load } => worker::run(&load),
        Cmd::Ocr { args } => ocr::run(&args),
        Cmd::Convert { args } => convert::run(&args),
        Cmd::Imatrix { args } => imatrix::run(&args),
    }
}
