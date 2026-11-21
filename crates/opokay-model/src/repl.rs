//! A terminal chat over any backend: the options, and the turn loop. The examples `chat`
//! (CPU) and `qwen_chat` (`opokay-gpu`) run it.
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
use crate::engine::{Engine, Event, Request};
use crate::sampler::SamplerConfig;
use crate::tokenizer::{StreamDecoder, Tokenizer};

#[derive(Clone)]
pub struct Args {
    pub model: PathBuf,
    pub system: Option<String>,
    pub prompt: Option<String>,
    pub think: bool,
    pub max_new: usize,
    /// Whether `-n` was given (else `max_new` is the default).
    pub max_new_given: bool,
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
            max_new_given: false,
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
                "-n" => (a.max_new, a.max_new_given) = (val()?.parse()?, true),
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
        Tokenizer::from_gguf(&opokay_core::gguf::Gguf::open(model)?)
    }
}

/// The turns of a conversation: the prompt, or the lines of stdin, run on the engine. A
/// turn's prompt starts with the previous one, and the engine keeps the state at the end of
/// each prompt and reply as a snapshot (when the model has room for them,
/// `Options::snapshots`), so the next turn feeds only what follows it.
pub fn run<B: QwenOps>(engine: &mut Engine<B>, tok: &Tokenizer, a: &Args) -> Result<()> {
    let format = crate::chat::Format::of(&engine.model.cfg);
    let stop: Vec<u32> = format.stop_tokens().iter().filter_map(|s| tok.token_id(s)).collect();
    let opts = ChatOptions { format, enable_thinking: a.think, ..Default::default() };
    let mut messages: Vec<Message> = a.system.clone().map(Message::system).into_iter().collect();
    let turns: Box<dyn Iterator<Item = String>> = match &a.prompt {
        Some(p) => Box::new(std::iter::once(p.clone())),
        None => Box::new(std::io::stdin().lock().lines().map_while(Result::ok).filter(|l| !l.trim().is_empty())),
    };
    // (the engine samples with one sampler per request: a conversation continues its seed)
    let mut seed = a.sampler.seed;
    for user in turns {
        messages.push(Message::user(user));
        let prompt = tok.encode(&render(&messages, &opts)?);
        let (tx, rx) = std::sync::mpsc::channel();
        let sampler = crate::sampler::SamplerConfig { seed, ..a.sampler.clone() };
        seed = seed.wrapping_add(1);
        let req = Request { prompt, sampler, max_new: a.max_new, stop: stop.clone(), keep: None };
        engine.submit(req, Box::new(move |ev| tx.send(ev).is_ok()));
        let (mut out, mut dec) = (Vec::<u32>::new(), StreamDecoder::new());
        let start = Instant::now();
        let mut first = None;
        let mut done = None;
        while engine.busy() {
            engine.step()?;
            for ev in rx.try_iter() {
                match ev {
                    Event::Token(t) => {
                        first.get_or_insert_with(|| start.elapsed().as_secs_f64());
                        out.push(t);
                        print!("{}", dec.push(tok, t, false));
                        std::io::stdout().flush()?;
                    }
                    Event::Done { prompt_tokens, reused, .. } => done = Some((prompt_tokens, reused)),
                    Event::Error(e) => anyhow::bail!("{e}"),
                }
            }
        }
        println!("{}", dec.finish());
        let secs = start.elapsed().as_secs_f64();
        let prefill = first.unwrap_or(secs);
        let (prompt_tokens, reused) = done.unwrap_or_default();
        let fed = prompt_tokens - reused;
        eprintln!(
            "[prompt {prompt_tokens} tokens ({reused} reused), {fed} in {prefill:.1} s ({:.1} tok/s); {} new tokens, {:.1} tok/s]",
            fed as f64 / prefill.max(1e-9),
            out.len(),
            out.len().saturating_sub(1) as f64 / (secs - prefill).max(1e-9)
        );
        // Keep the reply (and its thinking, if any) for the next turn.
        let text = tok.decode(&out, true);
        let reply = match format.split_reasoning(&text) {
            (Some(r), c) => Message::assistant(c).with_reasoning(r),
            (None, c) => Message::assistant(c),
        };
        messages.push(reply);
    }
    Ok(())
}
