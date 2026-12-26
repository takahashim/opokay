//! The OpenAI-compatible chat API.
//!
//! - `POST /v1/chat/completions`: `messages` (system, developer, user, assistant with
//!   `reasoning_content`; content as a string or text parts), `stream`, `max_tokens` /
//!   `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`,
//!   `repetition_penalty`, `seed`, and thinking: `reasoning_effort` (`none` turns it off;
//!   `low`, `medium`, `high`) or `chat_template_kwargs.enable_thinking`. The reply's thinking
//!   comes as `reasoning_content`, apart from `content`.
//! - `GET /v1/models`, `GET /health`.
//!
//! One thread owns the model and runs the [`Engine`]; each request sends it a job and
//! receives its tokens over a channel. A client that goes away cancels its generation.

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use opokay_model::chat::{ChatOptions, Effort, Format, Message, harmony_thinks, render};
use opokay_model::engine::{Engine, Event, Finish, Request};
use opokay_model::{Backend, SamplerConfig, StreamDecoder, Tokenizer, repl};
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::LoadArgs;
use crate::load::{OnModel, with_model};

type Job = (Request, UnboundedSender<Event>);

struct App {
    jobs: mpsc::Sender<Job>,
    tok: Arc<Tokenizer>,
    name: String,
    /// Tokens a sequence may reach.
    context: usize,
    stops: Vec<u32>,
    /// The model's chat format; the token that ends its thinking, and the one that starts it
    /// in the reply (Gemma 4's `<|channel>`, followed by `thought`), not shown.
    format: Format,
    think_end: Option<u32>,
    think_start: Option<u32>,
    next_id: AtomicU64,
}

/// The engine's thread: loads the model, then runs the jobs until the server goes.
struct EngineLoop {
    jobs: mpsc::Receiver<Job>,
    ready: mpsc::Sender<Result<(usize, Format)>>,
}

impl OnModel for EngineLoop {
    type Out = ();
    fn run<B: Backend>(self, mut engine: Engine<B>) -> Result<()> {
        let _ = self.ready.send(Ok((engine.model.context(), Format::of(&engine.model.cfg))));
        let submit = |engine: &mut Engine<B>, (req, tx): Job| {
            engine.submit(req, Box::new(move |ev| tx.send(ev).is_ok()));
        };
        loop {
            if !engine.busy() {
                match self.jobs.recv() {
                    Ok(job) => submit(&mut engine, job),
                    Err(_) => return Ok(()),
                }
            }
            while let Ok(job) = self.jobs.try_recv() {
                submit(&mut engine, job);
            }
            if let Err(e) = engine.step() {
                eprintln!("[engine] {e:#}");
            }
        }
    }
}

pub fn serve(load: LoadArgs, addr: &str, name: Option<String>) -> Result<()> {
    let tok = Arc::new(repl::tokenizer(&load.model)?);
    let name = name.unwrap_or_else(|| {
        let p = &load.model;
        p.file_stem().or(p.file_name()).map_or("model".into(), |s| s.to_string_lossy().into_owned())
    });
    let (jobs, rx) = mpsc::channel();
    let (ready, ready_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let fail = ready.clone();
        if let Err(e) = with_model(&load, EngineLoop { jobs: rx, ready }) {
            let _ = fail.send(Err(e));
        }
    });
    let (context, format) = ready_rx.recv().context("the engine thread ended")??;
    let stops = format.stop_tokens().iter().filter_map(|s| tok.token_id(s)).collect();
    let (think_end, think_start) = match format {
        Format::Qwen | Format::Qwen4 => (tok.token_id("</think>"), None),
        // (no thinking)
        Format::Qwen2 { .. } | Format::Llama { .. } => (None, None),
        Format::Gemma4 { .. } => (tok.token_id("<channel|>"), tok.token_id("<|channel>")),
        // (every message says what it is: `Splitter::header`)
        Format::Harmony(_) => (None, None),
    };
    let app =
        Arc::new(App { jobs, tok, name, context, stops, format, think_end, think_start, next_id: AtomicU64::new(0) });
    let router = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(models))
        .route("/health", get(|| async { "ok" }))
        .with_state(app);
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr).await.with_context(|| format!("binding {addr}"))?;
        eprintln!("[serving on http://{addr}]");
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok(())
    })
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": app.name, "object": "model", "owned_by": "opokay"}]}))
}

fn error(status: StatusCode, msg: impl std::fmt::Display) -> Response {
    let kind = if status.is_client_error() { "invalid_request_error" } else { "server_error" };
    (status, Json(json!({"error": {"message": msg.to_string(), "type": kind}}))).into_response()
}

/// A request's messages and options, as the template and the engine take them.
struct Parsed {
    messages: Vec<Message>,
    opts: ChatOptions,
    sampler: SamplerConfig,
    max_new: Option<usize>,
    stream: bool,
}

fn text_of(content: &Value) -> Result<String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match (p.get("type").and_then(Value::as_str), p.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(t)) => out += t,
                    (kind, _) => bail!("content parts of type {kind:?} are not supported (only text)"),
                }
            }
            Ok(out)
        }
        _ => bail!("content must be a string or an array of parts"),
    }
}

fn parse(body: &Value) -> Result<Parsed> {
    // (tools are not supported: a request that offers some is refused, not answered in plain
    // text as if they had been offered; `null` and `[]` offer none)
    for key in ["tools", "functions"] {
        if body.get(key).is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty())) {
            bail!("{key} are not supported (the server does not call tools)");
        }
    }
    let msgs = body.get("messages").and_then(Value::as_array).context("messages missing")?;
    let mut messages = Vec::with_capacity(msgs.len());
    for m in msgs {
        let content = text_of(m.get("content").unwrap_or(&Value::Null))?;
        let msg = match m.get("role").and_then(Value::as_str) {
            Some("system" | "developer") => Message::system(content),
            Some("user") => Message::user(content),
            Some("assistant") => {
                let msg = Message::assistant(content);
                match m.get("reasoning_content").and_then(Value::as_str) {
                    Some(r) if !r.is_empty() => msg.with_reasoning(r),
                    _ => msg,
                }
            }
            Some(r) => bail!("messages of role {r:?} are not supported"),
            None => bail!("a message without a role"),
        };
        messages.push(msg);
    }
    let mut opts = ChatOptions::default();
    match body.get("reasoning_effort").and_then(Value::as_str) {
        None => {}
        Some("none" | "minimal") => opts.enable_thinking = false,
        Some("low") => opts.effort = Effort::Low,
        Some("medium") => opts.effort = Effort::Medium,
        Some("high") => opts.effort = Effort::High,
        Some("xhigh") => opts.effort = Effort::XHigh,
        Some(e) => bail!("unknown reasoning_effort {e:?}"),
    }
    if let Some(t) = body.pointer("/chat_template_kwargs/enable_thinking").and_then(Value::as_bool) {
        opts.enable_thinking = t;
    }
    let mut sampler = SamplerConfig::default();
    let f = |k: &str| body.get(k).and_then(Value::as_f64);
    if let Some(v) = f("temperature") {
        sampler.temperature = v as f32;
    }
    if let Some(v) = f("top_p") {
        sampler.top_p = v as f32;
    }
    if let Some(v) = f("min_p") {
        sampler.min_p = v as f32;
    }
    if let Some(v) = f("presence_penalty") {
        sampler.presence_penalty = v as f32;
    }
    if let Some(v) = f("repetition_penalty") {
        sampler.repetition_penalty = v as f32;
    }
    if let Some(v) = body.get("top_k").and_then(Value::as_u64) {
        sampler.top_k = v as usize;
    }
    if let Some(v) = body.get("seed").and_then(Value::as_u64) {
        sampler.seed = v;
    }
    let max_new = body.get("max_completion_tokens").or(body.get("max_tokens")).and_then(Value::as_u64);
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    Ok(Parsed { messages, opts, sampler, max_new: max_new.map(|v| v as usize), stream })
}

/// Turns a reply's tokens into text, the thinking (before `</think>`) apart from the answer,
/// each without its leading whitespace.
struct Splitter {
    tok: Arc<Tokenizer>,
    think_end: Option<u32>,
    think_start: Option<u32>,
    /// A word the thinking starts with, not shown (Gemma 4's `thought`).
    think_word: &'static str,
    reasoning: bool,
    /// The thinking is on but the reply has not opened it yet: the text is the answer's until
    /// `think_start` comes (Gemma 4's turn does not begin inside its thought channel, and a
    /// reply to a plain question may not open one at all).
    opens: bool,
    dec: StreamDecoder,
    /// Still at the start of the current part (whitespace is dropped).
    lead: bool,
    /// Harmony: the header of the message being opened, from its `<|channel|>` or `<|start|>` to its
    /// `<|message|>` (`None` inside a message, as a reply begins when the prompt opened its answer).
    harmony: bool,
    header: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Reasoning,
    Content,
}

impl Splitter {
    fn new(app: &App, thinking: bool) -> Self {
        // (26B-A4B's turn is taken as inside its thought channel from the start, as before;
        // E4B's template has no channel in the prompt and its reply may open none)
        let opens = thinking
            && matches!(app.format, Format::Gemma4 { empty_thought: false })
            && app.think_start.is_some()
            && app.think_end.is_some();
        Splitter {
            tok: app.tok.clone(),
            think_end: app.think_end,
            think_start: app.think_start,
            think_word: if matches!(app.format, Format::Gemma4 { .. }) { "thought" } else { "" },
            // (a model with no end of thinking has none)
            reasoning: thinking && app.think_end.is_some() && !opens,
            opens,
            dec: StreamDecoder::new(),
            lead: true,
            harmony: matches!(app.format, Format::Harmony(_)),
            header: None,
        }
    }

    fn part(&self) -> Part {
        if self.reasoning { Part::Reasoning } else { Part::Content }
    }

    fn emit(&mut self, text: String) -> Option<(Part, String)> {
        let text = if self.lead {
            let t = text.trim_start();
            let t = if self.reasoning { t.strip_prefix(self.think_word).unwrap_or(t).trim_start() } else { t };
            t.to_string()
        } else {
            text
        };
        if text.is_empty() {
            return None;
        }
        self.lead = false;
        Some((self.part(), text))
    }

    /// A token of a Harmony reply: a marker, a piece of a header, or a message's text.
    fn push_harmony(&mut self, id: u32) -> Vec<(Part, String)> {
        // (a character a marker cuts short is shown as it is)
        let marker = self.tok.added_tokens().iter().any(|a| a.id == id);
        let cut = if marker { self.dec.finish() } else { String::new() };
        let mut out: Vec<_> = if self.header.is_none() { self.emit(cut).into_iter().collect() } else { Vec::new() };
        let text = self.dec.push(&self.tok, id, false);
        match text.as_str() {
            "<|start|>" | "<|channel|>" => self.header.get_or_insert_default().push_str(&text),
            "<|message|>" => {
                self.reasoning = harmony_thinks(&self.header.take().unwrap_or_default());
                self.lead = true;
            }
            // (what comes before the next message is not text)
            "<|end|>" | "<|return|>" | "<|call|>" => self.header = Some(String::new()),
            _ => match &mut self.header {
                Some(h) => h.push_str(&text),
                None => out.extend(self.emit(text)),
            },
        }
        out
    }

    fn push(&mut self, id: u32) -> Vec<(Part, String)> {
        if self.harmony {
            return self.push_harmony(id);
        }
        if self.opens && Some(id) == self.think_start {
            let rest = self.dec.finish();
            let out = self.emit(rest);
            self.opens = false;
            self.reasoning = true;
            self.lead = true;
            return out.into_iter().collect();
        }
        if self.reasoning && Some(id) == self.think_start {
            return Vec::new();
        }
        if self.opens && Some(id) == self.think_end {
            // (a thought closed that was never opened)
            return Vec::new();
        }
        if self.reasoning && Some(id) == self.think_end {
            let rest = self.dec.finish();
            let out = self.emit(rest);
            self.reasoning = false;
            self.lead = true;
            return out.into_iter().collect();
        }
        let text = self.dec.push(&self.tok, id, true);
        self.emit(text).into_iter().collect()
    }

    fn finish(&mut self) -> Vec<(Part, String)> {
        let rest = self.dec.finish();
        self.emit(rest).into_iter().collect()
    }
}

fn finish_reason(f: Finish) -> &'static str {
    match f {
        Finish::Stop => "stop",
        Finish::Length => "length",
        Finish::Cancelled => "cancelled",
    }
}

fn usage(prompt: usize, reused: usize, completion: usize) -> Value {
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": reused},
    })
}

async fn chat_completions(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let mut p = match parse(&body) {
        Ok(p) => p,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    p.opts.format = app.format;
    let text = match render(&p.messages, &p.opts) {
        Ok(t) => t,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    let prompt = app.tok.encode(&text);
    if prompt.len() >= app.context {
        return error(
            StatusCode::BAD_REQUEST,
            format!("the prompt has {} tokens; the context holds {}", prompt.len(), app.context),
        );
    }
    let room = app.context - prompt.len();
    let max_new = p.max_new.unwrap_or(room).min(room);
    let req = Request { prompt, sampler: p.sampler, max_new, stop: app.stops.clone(), keep: None };
    let (tx, rx) = unbounded_channel();
    if app.jobs.send((req, tx)).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "the engine is gone");
    }
    let id = format!("chatcmpl-{}", app.next_id.fetch_add(1, Ordering::Relaxed));
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let split = Splitter::new(&app, p.opts.enable_thinking);
    if p.stream {
        stream(app, rx, split, id, created).into_response()
    } else {
        whole(app, rx, split, id, created).await
    }
}

async fn whole(
    app: Arc<App>,
    mut rx: UnboundedReceiver<Event>,
    mut split: Splitter,
    id: String,
    created: u64,
) -> Response {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut add = |parts: Vec<(Part, String)>| {
        for (part, t) in parts {
            match part {
                Part::Reasoning => reasoning += &t,
                Part::Content => content += &t,
            }
        }
    };
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Token(t) => add(split.push(t)),
            Event::Error(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e),
            Event::Done { finish, prompt_tokens, reused, completion_tokens } => {
                add(split.finish());
                let mut message = json!({"role": "assistant", "content": content.trim_end()});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = json!(reasoning.trim_end());
                }
                return Json(json!({
                    "id": id,
                    "object": "chat.completion",
                    "created": created,
                    "model": app.name,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason(finish)}],
                    "usage": usage(prompt_tokens, reused, completion_tokens),
                }))
                .into_response();
            }
        }
    }
    error(StatusCode::INTERNAL_SERVER_ERROR, "the generation ended without a result")
}

fn stream(
    app: Arc<App>,
    rx: UnboundedReceiver<Event>,
    split: Splitter,
    id: String,
    created: u64,
) -> Sse<impl futures_util::Stream<Item = Result<SseEvent, Infallible>>> {
    let chunk = move |delta: Value, finish: Option<&str>, usage: Option<Value>| {
        let mut c = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": app.name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        });
        if let Some(u) = usage {
            c["usage"] = u;
        }
        SseEvent::default().data(c.to_string())
    };
    let delta = |parts: Vec<(Part, String)>| -> Vec<Value> {
        parts
            .into_iter()
            .map(|(part, t)| match part {
                Part::Reasoning => json!({"reasoning_content": t}),
                Part::Content => json!({"content": t}),
            })
            .collect()
    };
    let first = chunk(json!({"role": "assistant", "content": ""}), None, None);
    // (state: the receiver, the splitter, whether the stream has ended)
    let events = futures_util::stream::unfold((rx, split, false), move |(mut rx, mut split, ended)| {
        let chunk = chunk.clone();
        async move {
            if ended {
                return None;
            }
            let out: Vec<SseEvent> = match rx.recv().await {
                Some(Event::Token(t)) => delta(split.push(t)).into_iter().map(|d| chunk(d, None, None)).collect(),
                Some(Event::Done { finish, prompt_tokens, reused, completion_tokens }) => {
                    let mut v: Vec<SseEvent> =
                        delta(split.finish()).into_iter().map(|d| chunk(d, None, None)).collect();
                    let u = usage(prompt_tokens, reused, completion_tokens);
                    v.push(chunk(json!({}), Some(finish_reason(finish)), Some(u)));
                    v.push(SseEvent::default().data("[DONE]"));
                    return Some((v, (rx, split, true)));
                }
                Some(Event::Error(e)) => {
                    let err = json!({"error": {"message": e, "type": "server_error"}});
                    return Some((vec![SseEvent::default().data(err.to_string())], (rx, split, true)));
                }
                None => return None,
            };
            Some((out, (rx, split, false)))
        }
    });
    let all = futures_util::stream::iter([vec![first]])
        .chain(events)
        .flat_map(|v| futures_util::stream::iter(v.into_iter().map(Ok)));
    Sse::new(all).keep_alive(KeepAlive::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use opokay_model::AddedToken;

    #[test]
    fn requests_parse_into_messages_and_options() {
        let body = json!({
            "messages": [
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "text", "text": "!"}]},
                {"role": "assistant", "content": "Hello.", "reasoning_content": "greet"},
                {"role": "user", "content": "Again"},
            ],
            "temperature": 0.5, "top_k": 7, "seed": 3, "max_tokens": 9, "stream": true,
            "reasoning_effort": "low",
        });
        let p = parse(&body).unwrap();
        assert_eq!(p.messages.len(), 4);
        assert_eq!(p.messages[1].content, "Hi!");
        assert_eq!(p.messages[2].reasoning.as_deref(), Some("greet"));
        assert!(p.opts.enable_thinking && p.opts.effort == Effort::Low);
        assert_eq!((p.sampler.temperature, p.sampler.top_k, p.sampler.seed), (0.5, 7, 3));
        assert_eq!((p.max_new, p.stream), (Some(9), true));

        let off = parse(&json!({"messages": [], "chat_template_kwargs": {"enable_thinking": false}})).unwrap();
        assert!(!off.opts.enable_thinking);
        assert!(!parse(&json!({"messages": [], "reasoning_effort": "none"})).unwrap().opts.enable_thinking);
    }

    /// A tokenizer of the single bytes and Gemma 4's channel tokens.
    fn channel_tokenizer() -> Arc<Tokenizer> {
        // (GPT-2's byte -> character table, as the tokenizer reads a vocabulary)
        let keep: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
        let mut extra = 0;
        let vocab: Vec<(String, u32)> = (0u32..256)
            .map(|b| {
                let c = if keep.contains(&b) {
                    char::from_u32(b).unwrap()
                } else {
                    extra += 1;
                    char::from_u32(255 + extra).unwrap()
                };
                (c.to_string(), b)
            })
            .collect();
        // (`thought` is one token in the real vocabulary, which the word's removal relies on)
        let added = [("<|channel>", 300, true), ("<channel|>", 301, true), ("thought", 302, false)]
            .map(|(content, id, special)| AddedToken { content: content.into(), id, special })
            .to_vec();
        Arc::new(Tokenizer::new(&vocab, &[], added).unwrap())
    }

    /// What a reply's tokens make of a `Splitter` with the thinking `thinking`, as (reasoning, content).
    fn split_reply(tok: &Arc<Tokenizer>, thinking: bool, ids: &[u32]) -> (String, String) {
        let (think_end, think_start) = (tok.token_id("<channel|>"), tok.token_id("<|channel>"));
        let opens = thinking;
        let mut split = Splitter {
            tok: tok.clone(),
            think_end,
            think_start,
            think_word: "thought",
            reasoning: false,
            opens,
            dec: StreamDecoder::new(),
            lead: true,
            harmony: false,
            header: None,
        };
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut parts: Vec<(Part, String)> = ids.iter().flat_map(|&id| split.push(id)).collect();
        parts.extend(split.finish());
        for (part, t) in parts {
            match part {
                Part::Reasoning => reasoning += &t,
                Part::Content => content += &t,
            }
        }
        (reasoning, content)
    }

    #[test]
    fn gemma_answers_without_a_thought_channel_are_content() {
        let tok = channel_tokenizer();
        let ids = |s: &str| tok.encode(s);
        // thinking on, a reply that opens no channel (E4B on a plain question): all answer
        assert_eq!(split_reply(&tok, true, &ids("Tokyo.")), (String::new(), "Tokyo.".to_string()));
        // thinking on, a reply that thinks first
        assert_eq!(
            split_reply(&tok, true, &ids("<|channel>thought\nhmm<channel|>Yes.")),
            ("hmm".to_string(), "Yes.".to_string())
        );
        // a thought closed that was never opened is not shown
        assert_eq!(split_reply(&tok, true, &ids("a<channel|>b")), (String::new(), "ab".to_string()));
        // thinking off, the channel already empty in the prompt: the reply is the answer
        assert_eq!(split_reply(&tok, false, &ids("Yes.")), (String::new(), "Yes.".to_string()));
    }

    #[test]
    fn harmony_replies_stream_by_channel() {
        let mut vocab: Vec<(String, u32, f64)> = (0..256).map(|b| (format!("<0x{b:02X}>"), b, 0.0)).collect();
        vocab.push(("▁".into(), 256, -1.0));
        let marks = ["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>"];
        let added = (257..).zip(marks).map(|(id, t)| AddedToken { content: t.into(), id, special: true }).collect();
        let tok = Arc::new(Tokenizer::new_unigram(&vocab, added).unwrap());
        let read = |text: &str| {
            let mut split = Splitter {
                tok: tok.clone(),
                think_end: None,
                think_start: None,
                think_word: "",
                reasoning: false,
                opens: false,
                dec: StreamDecoder::new(),
                lead: true,
                harmony: true,
                header: None,
            };
            let mut parts: Vec<(Part, String)> = tok.encode(text).iter().flat_map(|&id| split.push(id)).collect();
            parts.extend(split.finish());
            let of = |p: Part| parts.iter().filter(|x| x.0 == p).map(|x| x.1.as_str()).collect::<String>();
            (of(Part::Reasoning), of(Part::Content))
        };
        let s = |a: &str, b: &str| (a.to_string(), b.to_string());
        let think = "<|channel|>analysis<|message|>考える a<|end|><|start|>assistant";
        assert_eq!(read(&format!("{think}<|channel|>final<|message|>はい b")), s("考える a", "はい b"));
        assert_eq!(read(think), s("考える a", ""));
        // (the prompt opened the answer)
        assert_eq!(read("はい b"), s("", "はい b"));
    }

    #[test]
    fn unsupported_requests_are_errors() {
        assert!(parse(&json!({})).is_err());
        assert!(parse(&json!({"messages": [{"role": "tool", "content": "x"}]})).is_err());
        let image = json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]});
        assert!(parse(&image).is_err());
        assert!(parse(&json!({"messages": [], "reasoning_effort": "max"})).is_err());
        // tools: refused when offered, not when there are none
        let tool = json!([{"type": "function", "function": {"name": "f", "parameters": {}}}]);
        assert!(parse(&json!({"messages": [], "tools": tool})).is_err());
        assert!(parse(&json!({"messages": [], "functions": [{"name": "f"}]})).is_err());
        assert!(parse(&json!({"messages": [], "tools": "f"})).is_err());
        assert!(parse(&json!({"messages": [], "tools": []})).is_ok());
        assert!(parse(&json!({"messages": [], "tools": null})).is_ok());
    }
}
