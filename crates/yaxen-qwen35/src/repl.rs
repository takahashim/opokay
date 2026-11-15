//! A terminal chat over any backend: the options, and the turn loop. The examples `chat`
//! (CPU) and `qwen_chat` (`yaxen-backend-gpu`) run it.
//!
//! ```text
//! MODEL [options] [PROMPT]
//!   MODEL    an HF checkpoint directory, or a GGUF file (its own tokenizer is used)
//!   PROMPT   one question; without it, turns are read from stdin
//!   --system TEXT       system prompt
//!   --think             let the model think first (default: off)
//!   --greedy            temperature 0
//!   --temp T --top-k K --top-p P --min-p P --presence-penalty X --repetition-penalty X --seed N
//!   -n N                at most N new tokens per turn (default 512)
//! ```
//!
//! Options the caller handles itself (the backend's) are passed over and returned.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::backend::QwenOps;
use crate::chat::{ChatOptions, Message, render};
use crate::model::Model;
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::{StreamDecoder, Tokenizer};

pub struct Args {
    pub model: PathBuf,
    pub system: Option<String>,
    pub prompt: Option<String>,
    pub think: bool,
    pub max_new: usize,
    pub sampler: SamplerConfig,
    /// Flags not listed above (for the caller), in order.
    pub rest: Vec<String>,
}

impl Args {
    /// Parses the command line; flags in `own` (taking no value) are left in `rest`.
    pub fn parse(args: impl Iterator<Item = String>, own: &[&str]) -> Result<Self> {
        let mut args = args.peekable();
        let model = PathBuf::from(args.next().context("MODEL missing")?);
        let mut a = Args {
            model,
            system: None,
            prompt: None,
            think: false,
            max_new: 512,
            sampler: SamplerConfig::default(),
            rest: Vec::new(),
        };
        while let Some(flag) = args.next() {
            let mut val = || args.next().with_context(|| format!("{flag} needs a value"));
            let cfg = &mut a.sampler;
            match flag.as_str() {
                "--system" => a.system = Some(val()?),
                "--think" => a.think = true,
                "--greedy" => *cfg = SamplerConfig { seed: cfg.seed, ..SamplerConfig::greedy() },
                "--temp" => cfg.temperature = val()?.parse()?,
                "--top-k" => cfg.top_k = val()?.parse()?,
                "--top-p" => cfg.top_p = val()?.parse()?,
                "--min-p" => cfg.min_p = val()?.parse()?,
                "--presence-penalty" => cfg.presence_penalty = val()?.parse()?,
                "--repetition-penalty" => cfg.repetition_penalty = val()?.parse()?,
                "--seed" => cfg.seed = val()?.parse()?,
                "-n" => a.max_new = val()?.parse()?,
                f if own.contains(&f) => a.rest.push(flag),
                f if f.starts_with("--") => bail!("unknown option {f}"),
                _ => a.prompt = Some(flag),
            }
        }
        Ok(a)
    }
}

/// The tokenizer of a checkpoint directory (`tokenizer.json`) or a GGUF file.
pub fn tokenizer(model: &Path) -> Result<Tokenizer> {
    if model.is_dir() {
        Tokenizer::from_hf_json(&std::fs::read_to_string(model.join("tokenizer.json"))?)
    } else {
        Tokenizer::from_gguf(&yaxen_model::gguf::Gguf::open(model)?)
    }
}

/// The turns of a conversation: the prompt, or the lines of stdin. A turn's prompt starts
/// with the previous one, so the state at the end of each prompt (and of each reply) is kept
/// as a snapshot (when the model has room for them, `Options::snapshots`) and the next turn
/// feeds only what follows it.
pub fn run<B: QwenOps>(model: &mut Model<B>, tok: &Tokenizer, a: &Args) -> Result<()> {
    let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tok.token_id(s)).collect();
    let opts = ChatOptions { enable_thinking: a.think, ..Default::default() };
    let mut sampler = Sampler::new(a.sampler.clone());
    let mut messages: Vec<Message> = a.system.clone().map(Message::system).into_iter().collect();
    let turns: Box<dyn Iterator<Item = String>> = match &a.prompt {
        Some(p) => Box::new(std::iter::once(p.clone())),
        None => Box::new(std::io::stdin().lock().lines().map_while(Result::ok).filter(|l| !l.trim().is_empty())),
    };
    let vocab = model.cfg.vocab_size;
    for user in turns {
        messages.push(Message::user(user));
        let ids = tok.encode(&render(&messages, &opts)?);
        let mut st = model.resume(&ids)?;
        let reused = st.pos;
        let start = Instant::now();
        let mut f = model.forward(&mut st, &ids[reused..], false, false)?;
        let prefill = start.elapsed().as_secs_f64();
        model.snapshot(&st)?;
        let (mut out, mut dec) = (Vec::<u32>::new(), StreamDecoder::new());
        let gen_start = Instant::now();
        while out.len() < a.max_new {
            let next = sampler.sample(&f.logits[f.logits.len() - vocab..], &out);
            if stops.contains(&next) {
                break;
            }
            out.push(next);
            print!("{}", dec.push(tok, next, false));
            std::io::stdout().flush()?;
            f = model.forward(&mut st, &[next], false, false)?;
        }
        println!("{}", dec.finish());
        model.snapshot(&st)?;
        model.free_state(st);
        let secs = gen_start.elapsed().as_secs_f64();
        let fed = ids.len() - reused;
        eprintln!(
            "[prompt {} tokens ({reused} reused), {fed} in {prefill:.1} s ({:.1} tok/s); {} new tokens, {:.1} tok/s]",
            ids.len(),
            fed as f64 / prefill.max(1e-9),
            out.len(),
            out.len() as f64 / secs.max(1e-9)
        );
        // Keep the reply (and its thinking, if any) for the next turn.
        let text = tok.decode(&out, true);
        let reply = match text.split_once("</think>") {
            Some((r, c)) => Message::assistant(c.trim()).with_reasoning(r.trim()),
            None => Message::assistant(text.trim()),
        };
        messages.push(reply);
    }
    Ok(())
}
