//! `opokay worker MODEL [load options]`: the model behind a pipe, for a program in another
//! language (the Ruby commands in `ruby/`) that writes the prompts and the outputs itself.
//!
//! A line of JSON per request on stdin, a line of JSON per answer or event on stdout (notes go
//! to stderr). Requests carry an `id`, which their answers repeat. Only the tokenizer is read
//! at first; `load` reads the model, with the KV cache sized by the caller (who has counted
//! its prompts by then):
//!
//! - `{"op":"extract","path":P}`: a document's title and sections (`doc::open`), and the
//!   request for its title when it has none of its own (`title_prompt`).
//! - `{"op":"count","texts":[...]}`: their token counts.
//! - `{"op":"tokenize","texts":[...]}`: their token ids (`{"ids":[[...],...]}`), as `count` takes
//!   them: added tokens (`<|im_start|>`) recognised, no BOS or EOS added.
//! - `{"op":"split","sections":[{"title":T,"text":X}],"limit":N}`: the parts `summarize` reads.
//! - `{"op":"render","messages":[...],"think":B,"generation_prompt":B}`: the prompt as the model's chat
//!   template has it, with the start of the assistant's turn at its end unless `generation_prompt`
//!   (true if left out) is false.
//! - `{"op":"load","kv_tokens":N,"slots":N,"snapshots":N}`: the model (once).
//! - `{"op":"generate","messages":[...] | "prompt":TEXT, "max_new":N, "think":B, "effort":E,
//!   "temp":T, "top_p":P, "top_k":K, "seed":S, "keep":"system"|N, "stream":B}`: a reply. With
//!   `stream`, `delta` events with its text as it comes; then `done` with the text, the
//!   thinking, why it stopped, the tokens and the seconds. Many may be in flight: the engine
//!   generates them side by side, up to its slots. A reply to `messages` is trimmed and its
//!   thinking split off; one to a `prompt` is the text that follows it, as the deltas are.
//! - `{"op":"cancel","target":ID}`: ends a reply (at its next token).
//! - `{"op":"shutdown"}`, or the end of stdin: ends when the replies in flight are done.
//!
//! Errors are `{"id":ID,"event":"error","message":M}`; a failure of the model ends the worker
//! (`{"event":"fatal",...}`).

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use opokay_model::chat::{ChatOptions, Effort, Format, Message, render};
use opokay_model::engine::{Engine, Event, Finish, Request};
use opokay_model::{Backend, Config, SamplerConfig, StreamDecoder, Tokenizer};
use serde_json::{Value, json};

use crate::LoadArgs;
use crate::doc::{self, Section};
use crate::load::{OnModel, with_model};

/// The version of the requests and answers.
///
/// 2: the `tokenize` op, and `generation_prompt` of `render`.
const PROTOCOL: u32 = 2;

/// Writes a line of JSON to stdout.
fn emit(v: Value) {
    let mut o = std::io::stdout().lock();
    let _ = writeln!(o, "{v}");
    let _ = o.flush();
}

fn error(id: &Value, msg: impl std::fmt::Display) {
    emit(json!({"id": id, "event": "error", "message": msg.to_string()}));
}

/// A line of stdin: a request, or why it is not one.
type Line = std::result::Result<Value, String>;

/// The model's chat format, from its configuration (without the weights).
fn format_of(model: &Path) -> Result<Format> {
    let cfg = if model.is_dir() {
        Config::from_hf_dir(model)?
    } else {
        Config::from_gguf(&opokay_core::gguf::Gguf::open(model)?)?
    };
    Ok(Format::of(&cfg))
}

pub fn run(load: &LoadArgs) -> Result<()> {
    let tok = Arc::new(opokay_model::repl::tokenizer(&load.model)?);
    let format = format_of(&load.model)?;
    let (tx, rx) = channel::<Line>();
    std::thread::spawn(move || read_stdin(tx));
    let name = load.model.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    emit(json!({"event": "ready", "protocol": PROTOCOL, "model": name, "format": format.name()}));
    let ctx = Ctx { tok, format };
    // Before the model: what needs only the tokenizer, until `load`.
    while let Ok(line) = rx.recv() {
        let v = match line {
            Ok(v) => v,
            Err(e) => {
                error(&Value::Null, e);
                continue;
            }
        };
        let id = v.get("id").cloned().unwrap_or(Value::Null);
        match v.get("op").and_then(Value::as_str) {
            Some("load") => {
                let mut a = load.clone();
                if let Some(n) = v.get("kv_tokens").and_then(Value::as_u64) {
                    a.kv_tokens = Some(n as usize);
                }
                if let Some(n) = v.get("slots").and_then(Value::as_u64) {
                    a.slots = n as usize;
                }
                if let Some(n) = v.get("snapshots").and_then(Value::as_u64) {
                    a.snapshots = n as usize;
                }
                let t = Instant::now();
                return with_model(&a, Serve { ctx, rx, load_id: id, start: t, slots: a.slots })
                    .inspect_err(|e| emit(json!({"event": "fatal", "message": format!("{e:#}")})));
            }
            Some("shutdown") => return Ok(()),
            Some("generate" | "cancel") => error(&id, "load the model first (\"op\":\"load\")"),
            _ => ctx.answer(&id, &v),
        }
    }
    Ok(())
}

fn read_stdin(tx: Sender<Line>) {
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let v = serde_json::from_str::<Value>(&line).map_err(|e| format!("not JSON: {e}"));
        if tx.send(v).is_err() {
            break;
        }
    }
}

/// What every request needs: the tokenizer and the chat format.
struct Ctx {
    tok: Arc<Tokenizer>,
    format: Format,
}

impl Ctx {
    /// Answers a request that needs no model (or an unknown one with an error).
    fn answer(&self, id: &Value, v: &Value) {
        let r = match v.get("op").and_then(Value::as_str) {
            Some("extract") => self.extract(v),
            Some("count") => self.count(v),
            Some("tokenize") => self.tokenize(v),
            Some("split") => self.split(v),
            Some("render") => self.render_op(v),
            Some(op) => Err(anyhow!("unknown op {op:?}")),
            None => Err(anyhow!("no \"op\"")),
        };
        match r {
            Ok(Value::Object(mut m)) => {
                m.insert("id".into(), id.clone());
                emit(Value::Object(m));
            }
            Ok(other) => emit(json!({"id": id, "result": other})),
            Err(e) => error(id, format!("{e:#}")),
        }
    }

    fn extract(&self, v: &Value) -> Result<Value> {
        let path = v.get("path").and_then(Value::as_str).context("extract needs \"path\"")?;
        let d = doc::open(Path::new(path))?;
        let sections: Vec<Value> = d.sections.iter().map(|s| json!({"title": s.title, "text": s.text})).collect();
        let title_prompt = (!d.title_known).then(|| doc::title_prompt(&d));
        Ok(json!({
            "title": d.title, "title_known": d.title_known, "title_clues": d.title_clues,
            "title_prompt": title_prompt, "sections": sections,
        }))
    }

    fn count(&self, v: &Value) -> Result<Value> {
        let texts = v.get("texts").and_then(Value::as_array).context("count needs \"texts\"")?;
        let counts = texts.iter().map(|t| t.as_str().map(|s| self.tok.encode(s).len()).context("texts are strings"));
        Ok(json!({"counts": counts.collect::<Result<Vec<_>>>()?}))
    }

    fn tokenize(&self, v: &Value) -> Result<Value> {
        let texts = v.get("texts").and_then(Value::as_array).context("tokenize needs \"texts\"")?;
        let ids = texts.iter().map(|t| t.as_str().map(|s| self.tok.encode(s)).context("texts are strings"));
        Ok(json!({"ids": ids.collect::<Result<Vec<_>>>()?}))
    }

    fn split(&self, v: &Value) -> Result<Value> {
        let limit = v.get("limit").and_then(Value::as_u64).context("split needs \"limit\"")? as usize;
        let sections = v.get("sections").and_then(Value::as_array).context("split needs \"sections\"")?;
        let sections: Vec<Section> = sections
            .iter()
            .map(|s| {
                let text = s.get("text").and_then(Value::as_str).context("a section needs \"text\"")?;
                let title = s.get("title").and_then(Value::as_str).map(str::to_string);
                Ok(Section { title, text: text.to_string() })
            })
            .collect::<Result<_>>()?;
        let parts = crate::summarize::split(&sections, limit, &|s| self.tok.encode(s).len());
        let parts: Vec<Value> =
            parts.iter().map(|p| json!({"label": p.label, "text": p.text, "tokens": p.tokens})).collect();
        Ok(json!({"parts": parts}))
    }

    fn render_op(&self, v: &Value) -> Result<Value> {
        let (messages, mut opts) = self.chat(v)?;
        opts.add_generation_prompt = v.get("generation_prompt").and_then(Value::as_bool).unwrap_or(true);
        let text = render(&messages, &opts)?;
        let tokens = self.tok.encode(&text).len();
        Ok(json!({"text": text, "tokens": tokens}))
    }

    /// The messages and the template's options of a request.
    fn chat(&self, v: &Value) -> Result<(Vec<Message>, ChatOptions)> {
        let list = v.get("messages").and_then(Value::as_array).context("needs \"messages\" (or \"prompt\")")?;
        let messages = list
            .iter()
            .map(|m| {
                let content = m.get("content").and_then(Value::as_str).context("a message needs \"content\"")?;
                Ok(match m.get("role").and_then(Value::as_str) {
                    Some("system") => Message::system(content),
                    Some("user") => Message::user(content),
                    Some("assistant") => {
                        let mut a = Message::assistant(content);
                        a.reasoning = m.get("reasoning").and_then(Value::as_str).map(str::to_string);
                        a
                    }
                    r => bail!("unknown role {r:?}"),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut opts = ChatOptions {
            format: self.format,
            enable_thinking: v.get("think").and_then(Value::as_bool).unwrap_or(false),
            ..Default::default()
        };
        if let Some(e) = v.get("effort").and_then(Value::as_str) {
            opts.effort = e.parse::<Effort>()?;
        }
        Ok((messages, opts))
    }

    /// A `generate` request as the engine's, with whether its text streams.
    fn request(&self, v: &Value) -> Result<(Request, bool)> {
        let num = |k: &str| v.get(k).and_then(Value::as_f64);
        let prompt = if let Some(p) = v.get("prompt").and_then(Value::as_str) {
            self.tok.encode(p)
        } else {
            let (messages, opts) = self.chat(v)?;
            self.tok.encode(&render(&messages, &opts)?)
        };
        // (`keep: "system"`: the state after the system prompt, which later asks with the same
        // one start from, as summarize's do: HISTORY 8.66)
        let keep = match v.get("keep") {
            Some(Value::String(s)) if s == "system" => {
                let (messages, opts) = self.chat(v)?;
                let system = messages.first().filter(|m| m.role == opokay_model::Role::System);
                let system = system.context("keep \"system\" needs a system message first")?;
                let base = self.tok.encode(&render(&[system.clone(), Message::user("")], &opts)?);
                let shared = prompt.iter().zip(&base).take_while(|(x, y)| x == y).count();
                (shared > 0 && shared < prompt.len()).then_some(shared)
            }
            Some(Value::Number(n)) => n.as_u64().map(|n| n as usize).filter(|&n| n > 0 && n < prompt.len()),
            None | Some(Value::Null) => None,
            Some(k) => bail!("keep is \"system\" or a number of tokens, not {k}"),
        };
        let sampler = SamplerConfig {
            temperature: num("temp").unwrap_or(0.7) as f32,
            top_p: num("top_p").unwrap_or(0.8) as f32,
            top_k: num("top_k").unwrap_or(20.0) as usize,
            seed: v.get("seed").and_then(Value::as_u64).unwrap_or(0),
            ..SamplerConfig::default()
        };
        let stop: Vec<u32> = self.format.stop_tokens().iter().filter_map(|s| self.tok.token_id(s)).collect();
        let max_new = v.get("max_new").and_then(Value::as_u64).unwrap_or(1024) as usize;
        let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
        Ok((Request { prompt, sampler, max_new, stop, keep }, stream))
    }
}

/// A reply in flight.
struct Reply {
    id: Value,
    start: Instant,
    first_s: Option<f64>,
    tokens: Vec<u32>,
    stream: Option<StreamDecoder>,
    cancel: Arc<AtomicBool>,
    /// Asked with a `prompt`, not `messages`.
    continues: bool,
}

/// A reply's thinking and text: a turn of a chat trimmed, with its thinking apart; the
/// continuation of a `prompt` as it was generated (its first space is the text's, as in
/// Transformers' decode, and a `</think>` in it is no turn's end).
fn reply_text(format: Format, all: String, continues: bool) -> (Option<String>, String) {
    if continues { (None, all) } else { format.split_reasoning(&all) }
}

/// The loaded model's loop.
struct Serve {
    ctx: Ctx,
    rx: Receiver<Line>,
    load_id: Value,
    start: Instant,
    slots: usize,
}

impl OnModel for Serve {
    type Out = ();
    fn run<B: Backend>(self, mut engine: Engine<B>) -> Result<()> {
        let Serve { ctx, rx, load_id, start, slots } = self;
        emit(json!({
            "id": load_id, "event": "loaded", "kv_tokens": engine.model.context(), "slots": slots,
            "mtp": engine.model.has_mtp(), "seconds": start.elapsed().as_secs_f64(),
        }));
        let (etx, erx) = channel::<(u64, Event)>();
        let mut replies: HashMap<u64, Reply> = HashMap::new();
        let mut next = 0u64;
        let mut open = true;
        loop {
            for (key, ev) in erx.try_iter() {
                let Some(r) = replies.get_mut(&key) else { continue };
                match ev {
                    Event::Token(t) => {
                        r.first_s.get_or_insert(r.start.elapsed().as_secs_f64());
                        r.tokens.push(t);
                        if let Some(d) = &mut r.stream {
                            let text = d.push(&ctx.tok, t, ctx.format.skip_special());
                            if !text.is_empty() {
                                emit(json!({"id": r.id, "event": "delta", "text": text}));
                            }
                        }
                    }
                    Event::Done { finish, prompt_tokens, reused, completion_tokens } => {
                        let r = replies.remove(&key).expect("a reply in flight");
                        let total = r.start.elapsed().as_secs_f64();
                        let all = ctx.tok.decode(&r.tokens, r.continues || ctx.format.skip_special());
                        let (reasoning, text) = reply_text(ctx.format, all, r.continues);
                        let stop = match finish {
                            Finish::Stop => "stop",
                            Finish::Length => "length",
                            Finish::Cancelled => "cancelled",
                        };
                        emit(json!({
                            "id": r.id, "event": "done", "text": text, "reasoning": reasoning, "stop": stop,
                            "prompt_tokens": prompt_tokens, "reused_tokens": reused, "output_tokens": completion_tokens,
                            "first_token_s": r.first_s.unwrap_or(total), "total_s": total,
                        }));
                    }
                    Event::Error(e) => {
                        let r = replies.remove(&key).expect("a reply in flight");
                        error(&r.id, e);
                    }
                }
            }
            // Requests: waiting for one only when nothing is in flight.
            while open {
                let idle = !engine.busy() && replies.is_empty();
                let line = if idle {
                    rx.recv().ok()
                } else {
                    match rx.try_recv() {
                        Ok(l) => Some(l),
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => None,
                    }
                };
                let Some(line) = line else {
                    open = false;
                    break;
                };
                let v = match line {
                    Ok(v) => v,
                    Err(e) => {
                        error(&Value::Null, e);
                        continue;
                    }
                };
                let id = v.get("id").cloned().unwrap_or(Value::Null);
                match v.get("op").and_then(Value::as_str) {
                    Some("generate") => match ctx.request(&v) {
                        Ok((req, stream)) => {
                            let key = next;
                            next += 1;
                            let cancel = Arc::new(AtomicBool::new(false));
                            let (etx, c) = (etx.clone(), cancel.clone());
                            let reply = Reply {
                                id,
                                start: Instant::now(),
                                first_s: None,
                                tokens: Vec::new(),
                                stream: stream.then(StreamDecoder::new),
                                cancel,
                                continues: v.get("prompt").is_some_and(Value::is_string),
                            };
                            replies.insert(key, reply);
                            engine.submit(
                                req,
                                Box::new(move |ev| etx.send((key, ev)).is_ok() && !c.load(Ordering::Relaxed)),
                            );
                        }
                        Err(e) => error(&id, format!("{e:#}")),
                    },
                    Some("cancel") => {
                        let target = v.get("target").cloned().unwrap_or(Value::Null);
                        let mut found = false;
                        for r in replies.values().filter(|r| r.id == target) {
                            r.cancel.store(true, Ordering::Relaxed);
                            found = true;
                        }
                        if !found {
                            error(&id, format!("no reply {target} in flight"));
                        }
                    }
                    Some("load") => error(&id, "the model is loaded already"),
                    Some("shutdown") => open = false,
                    _ => ctx.answer(&id, &v),
                }
            }
            if !open && !engine.busy() && replies.is_empty() {
                return Ok(());
            }
            if engine.busy() {
                engine.step()?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tokenizer and the chat format of Qwen2.5 (the HF cache), without the model's weights.
    fn qwen2() -> Option<Ctx> {
        let dir = opokay_core::hub::snapshot("Qwen/Qwen2.5-0.5B").ok().filter(|d| d.join("config.json").exists())?;
        Some(Ctx { tok: Arc::new(opokay_model::repl::tokenizer(&dir).ok()?), format: format_of(&dir).ok()? })
    }

    #[test]
    fn tokenize_is_encode() {
        let Some(ctx) = qwen2() else { return eprintln!("skipped: no Qwen/Qwen2.5-0.5B in the HF cache") };
        assert!(matches!(ctx.format, Format::Qwen2 { system: Some(_) }), "{:?}", ctx.format);
        let texts = ["", "こんにちは", "<|im_start|>user\nhi<|im_end|>", "a  \n\n b"];
        let got = ctx.tokenize(&json!({"texts": texts})).unwrap();
        let want: Vec<Vec<u32>> = texts.iter().map(|t| ctx.tok.encode(t)).collect();
        assert_eq!(got, json!({"ids": want}));
        // (the added tokens are single ids, and nothing is added)
        assert_eq!(got["ids"][2][0], json!(ctx.tok.token_id("<|im_start|>").unwrap()));
        assert_eq!(got["ids"][0], json!([]));
        assert!(ctx.tokenize(&json!({"texts": [1]})).is_err());
        assert!(ctx.tokenize(&json!({})).is_err());
    }

    #[test]
    fn a_prompt_is_continued_as_generated_and_a_turn_is_trimmed() {
        let qwen2 = Format::Qwen2 { system: None };
        assert_eq!(reply_text(qwen2, " To find\n".into(), true), (None, " To find\n".to_string()));
        assert_eq!(reply_text(qwen2, " To find\n".into(), false), (None, "To find".to_string()));
        assert_eq!(reply_text(Format::Qwen, "a</think> b".into(), true), (None, "a</think> b".to_string()));
        assert_eq!(reply_text(Format::Qwen, "a</think> b".into(), false), (Some("a".into()), "b".to_string()));
    }

    #[test]
    fn render_without_the_generation_prompt() {
        let Some(ctx) = qwen2() else { return eprintln!("skipped: no Qwen/Qwen2.5-0.5B in the HF cache") };
        let messages = json!([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]);
        let with = ctx.render_op(&json!({"messages": messages})).unwrap();
        let without = ctx.render_op(&json!({"messages": messages, "generation_prompt": false})).unwrap();
        let (with, without) = (with["text"].as_str().unwrap(), without["text"].as_str().unwrap());
        assert!(with.ends_with("<|im_start|>assistant\n"), "{with:?}");
        assert_eq!(with.strip_suffix("<|im_start|>assistant\n"), Some(without));
        assert!(without.ends_with("<|im_start|>assistant\nA<|im_end|>\n"), "{without:?}");
        let explicit = ctx.render_op(&json!({"messages": messages, "generation_prompt": true})).unwrap();
        assert_eq!(explicit["text"].as_str().unwrap(), with);
    }
}
