//! `opokay summarize MODEL FILE`: a summary of a PDF, EPUB or text file, in Markdown.
//!
//! The document's sections (`doc`) are grouped, in order, into parts of at most
//! `--part-tokens` tokens (a section too long for one is split at its paragraphs). Each part
//! is summarized on its own, then the parts' summaries together give the summary of the
//! whole (in rounds, if they are too long for one prompt). A document of one part is
//! summarized in one prompt.

use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
use clap::Args;
use opokay_model::chat::{ChatOptions, Message, render};
use opokay_model::engine::{Engine, Request};
use opokay_model::{Backend, SamplerConfig, Tokenizer};

use crate::LoadArgs;
use crate::batch::EngineClient;
use crate::doc::{self, Document, Section};
use crate::load::{OnModel, with_model};
use crate::runlog::{Reply, RunLog};

#[derive(Args, Clone)]
pub struct SummarizeArgs {
    /// The documents: `.pdf` (its text, through poppler's `pdftotext`), `.epub`, or a UTF-8
    /// text file (an OCR's output, for instance). Many are read side by side (`--parallel`). A document's title is
    /// its own (a PDF's or EPUB's, a Markdown file's first heading), else asked of the model;
    /// a `titles.tsv` beside the documents (a line each: the file name, a tab, the title) overrides both.
    #[arg(required = true)]
    pub files: Vec<PathBuf>,
    /// Tokens of the document in one part (the model reads each part in one prompt).
    #[arg(long, default_value_t = 12000)]
    pub part_tokens: usize,
    /// About how many characters each part's summary takes.
    #[arg(long, default_value_t = 400)]
    pub part_chars: usize,
    /// About how many characters the summary of the whole takes.
    #[arg(long, default_value_t = 800)]
    pub summary_chars: usize,
    /// More to ask of every summary (what to focus on, the language, ...).
    #[arg(long)]
    pub instruction: Option<String>,
    /// Let the model think before each summary (slower).
    #[arg(long)]
    pub think: bool,
    /// The style asked of the output (in the prompt; empty: none asked)
    #[arg(long, default_value = "です・ます調（敬体）")]
    pub style: String,
    #[arg(long, default_value_t = 0.7)]
    pub temp: f32,
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Write the Markdown here instead of to stdout (one file).
    #[arg(long, short)]
    pub out: Option<PathBuf>,
    /// Write each document's Markdown into this directory, as `NAME.summary.md`.
    #[arg(long)]
    pub out_dir: Option<PathBuf>,
    /// Leave out the documents whose output exists (to go on with a run that stopped).
    #[arg(long)]
    pub skip_existing: bool,
    /// Only show the parts the document is read in (without loading the model).
    #[arg(long)]
    pub dry_run: bool,
    /// Append a line of JSON per reply to this file (the tokens in and out, the seconds to the
    /// first token and in all, the model and settings).
    #[arg(long)]
    pub log: Option<PathBuf>,
    /// Summarize up to this many parts side by side (and with many files, as many documents at
    /// a time) (the KV cache holds them all: as many as
    /// `--kv-tokens` has room for). A pass of N rows reads the weights once: 2 rows take 1.25
    /// (35B-A3B) to 1.35 (Gemma 4) times one's, about one's on dense models.
    #[arg(long, default_value_t = 1)]
    pub parallel: usize,
}

/// A document to read: where it is and its output goes, its text and the parts it is read in.
pub(crate) struct Doc {
    pub file: PathBuf,
    pub out: Option<PathBuf>,
    pub doc: Document,
    pub parts: Vec<Part>,
}

/// A part of the document: its label (the first and last headings or pages) and text.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Part {
    pub label: String,
    pub text: String,
    pub tokens: usize,
}

const SYSTEM: &str = "あなたは文書を正確に要約するアシスタントです。本文に書かれていないことは書かず、固有名詞や数値は本文のとおりに書いてください。";

pub fn run(load: &LoadArgs, args: &SummarizeArgs) -> Result<()> {
    let tok = opokay_model::repl::tokenizer(&load.model)?;
    let many = args.files.len() > 1;
    ensure!(!(many && args.out.is_some()), "-o is for one file; give --out-dir for many");
    if args.dry_run {
        for f in &args.files {
            let doc = doc::open(f)?;
            let parts = split(&doc.sections, args.part_tokens, &|s| tok.encode(s).len());
            let total: usize = parts.iter().map(|p| p.tokens).sum();
            println!(
                "{}: {}, {} sections, {total} tokens in {} parts",
                f.display(),
                doc.shown_title(),
                doc.sections.len(),
                parts.len()
            );
            for (i, p) in parts.iter().enumerate() {
                let head: String = p.text.chars().take(60).collect::<String>().replace('\n', " ");
                println!("{}. {} ({} tokens): {head}…", i + 1, p.label, p.tokens);
            }
        }
        return Ok(());
    }
    let todo = crate::batch::outputs(
        &args.files,
        args.out.as_deref(),
        args.out_dir.as_deref(),
        "summary",
        args.skip_existing,
    )?;
    if todo.is_empty() {
        eprintln!("[nothing to do: every output exists]");
        return Ok(());
    }
    // (the documents read before loading, for the KV cache their longest part needs)
    let (docs, unread) = crate::batch::open_all(todo, many, |file, out| {
        let doc = doc::open(&file)?;
        let parts = split(&doc.sections, args.part_tokens, &|s| tok.encode(s).len());
        Ok(Doc { file, out, doc, parts })
    })?;
    if docs.is_empty() {
        return crate::batch::finish(unread);
    }
    // (the longest prompt: a part and the instructions)
    let longest = docs.iter().flat_map(|d| d.parts.iter().map(|p| p.tokens)).max().unwrap_or(0);
    let need = longest + 1024 + max_new(args, args.summary_chars);
    let most = docs.iter().map(|d| d.parts.len()).sum();
    struct Job<'a>(&'a SummarizeArgs, &'a LoadArgs, Tokenizer, Vec<Doc>, bool);
    impl OnModel for Job<'_> {
        type Out = Vec<Result<()>>;
        fn run<B: Backend>(self, mut engine: Engine<B>) -> Result<Vec<Result<()>>> {
            let Job(args, load, tok, docs, many) = self;
            let parallel = engine.max_active;
            let workers = if many { parallel } else { 1 };
            crate::batch::run(&mut engine, docs, workers, |client, d| {
                let name = many.then(|| d.file.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()));
                let r = summarize_file(client, &tok, args, load, &d, parallel, name.clone());
                if let (Err(e), Some(n)) = (&r, &name) {
                    eprintln!("[{n}] failed: {e:#}");
                }
                r
            })
        }
    }
    let load2 = load_for(load, need, args.parallel, most)?;
    let mut results = with_model(&load2, Job(args, &load2, tok, docs, many))?;
    results.extend(unread);
    crate::batch::finish(results)
}

/// One document: its parts, their summaries, the whole, written to `out` (or stdout).
#[allow(clippy::too_many_arguments)]
fn summarize_file(
    client: &EngineClient,
    tok: &Tokenizer,
    args: &SummarizeArgs,
    load: &LoadArgs,
    d: &Doc,
    parallel: usize,
    name: Option<String>,
) -> Result<()> {
    let Doc { file, out, doc, parts } = d;
    let (file, out) = (file.as_path(), out.as_deref());
    let total: usize = parts.iter().map(|p| p.tokens).sum();
    let log = match &args.log {
        Some(p) => Some(RunLog::open(
            p,
            "summarize",
            file,
            load,
            serde_json::json!({
                "temp": crate::runlog::f32_value(args.temp), "think": args.think, "style": args.style, "seed": args.seed,
                "part_tokens": args.part_tokens, "part_chars": args.part_chars, "summary_chars": args.summary_chars, "doc_tokens": total,
                "parts": parts.len(), "parallel": parallel,
            }),
        )?),
        None => None,
    };
    let opts = GenOpts {
        system: format!("{SYSTEM}{}", style(&args.style)),
        think: args.think,
        temp: args.temp,
        seed: args.seed,
    };
    let mut g = Gen { client, tok, opts, log, parallel, name };
    g.note(&format!(
        "[{}: {}, {} sections, {total} tokens in {} part{}]",
        file.display(),
        doc.shown_title(),
        doc.sections.len(),
        parts.len(),
        if parts.len() == 1 { "" } else { "s" }
    ));
    let md = summarize(&mut g, args, file, doc, parts)?;
    crate::batch::write_out(&g, out, &md)
}

/// The load for prompts needing up to `need` tokens each (a prompt with its output), `most` of
/// them in all and at most `parallel` side by side: with `--kv-tokens`, as many side by side as
/// it holds; without, a KV cache for them all. One snapshot: the system prompt's state, which
/// every ask starts from (HISTORY 8.66).
pub(crate) fn load_for(load: &LoadArgs, need: usize, parallel: usize, most: usize) -> Result<LoadArgs> {
    let side = parallel.min(most).max(1);
    let (kv, slots) = match load.kv_tokens {
        Some(kv) => {
            ensure!(need <= kv, "the longest prompt and its output need --kv-tokens of at least {need}");
            (kv, fit_parallel(side, need, kv))
        }
        None => {
            let kv = (need * side).next_multiple_of(1024);
            eprintln!("[KV cache: {kv} tokens, {side} prompt(s) of up to {need} with the output]");
            (kv, side)
        }
    };
    Ok(LoadArgs { kv_tokens: Some(kv), slots, snapshots: 1, ..load.clone() })
}

/// `parallel` capped to what `kv_tokens` holds of prompts needing `need` tokens each (with a
/// note when it is).
pub(crate) fn fit_parallel(parallel: usize, need: usize, kv_tokens: usize) -> usize {
    let fit = (kv_tokens / need.max(1)).max(1);
    if parallel > fit {
        eprintln!("[--parallel {parallel}: the KV cache holds {fit} (--kv-tokens {kv_tokens}, {need} tokens each)]");
    }
    parallel.clamp(1, fit)
}

/// Tokens a summary of about `chars` characters may take (a Japanese character is about
/// 0.7 tokens; the rest is room), with room for the thinking if any.
fn max_new(args: &SummarizeArgs, chars: usize) -> usize {
    chars * 2 + 512 + if args.think { 4096 } else { 0 }
}

/// The sections in order as parts of at most `limit` tokens (`count` counts them), as few as
/// that takes and about the same size: whole sections where they fit, a longer one in pieces
/// of its paragraphs (or of its lines, or of its characters, where a paragraph alone is
/// longer).
pub(crate) fn split(sections: &[Section], limit: usize, count: &dyn Fn(&str) -> usize) -> Vec<Part> {
    // The pieces: (label, text, tokens), none longer than `limit`.
    let mut pieces: Vec<(String, String, usize)> = Vec::new();
    for (i, s) in sections.iter().enumerate() {
        let label = s.title.clone().unwrap_or_else(|| format!("{}", i + 1));
        let n = count(&s.text);
        if n <= limit {
            pieces.push((label, s.text.clone(), n));
            continue;
        }
        for (j, t) in pieces_of(&s.text, limit, count).into_iter().enumerate() {
            let n = count(&t);
            pieces.push((format!("{label} ({})", j + 1), t, n));
        }
    }
    // (as many parts as `limit` needs, of about the same size)
    let total: usize = pieces.iter().map(|p| p.2).sum();
    let target = total.div_ceil(total.div_ceil(limit.max(1)).max(1));
    let cap = limit.min(target + target / 8);
    let mut parts: Vec<Part> = Vec::new();
    let mut first: Option<String> = None;
    let mut last = String::new();
    let mut text = String::new();
    let mut tokens = 0;
    let mut close = |first: &mut Option<String>, last: &str, text: &mut String, tokens: &mut usize| {
        if let Some(f) = first.take() {
            let label = if f == last { f } else { format!("{f} 〜 {last}") };
            parts.push(Part { label, text: std::mem::take(text), tokens: *tokens });
        }
        *tokens = 0;
    };
    for (label, t, n) in pieces {
        // (a part is closed when the next piece would pass `cap`, unless it is still tiny, as a
        // chapter's number alone, and the two fit in `limit`)
        let tiny = tokens < cap / 4 && tokens + n <= limit;
        if tokens > 0 && tokens + n > cap && !tiny {
            close(&mut first, &last, &mut text, &mut tokens);
        }
        if first.is_none() {
            first = Some(label.clone());
        }
        if !text.is_empty() {
            text.push_str("\n\n");
        }
        text.push_str(&t);
        tokens += n;
        last = label;
    }
    close(&mut first, &last, &mut text, &mut tokens);
    parts
}

/// `text` in pieces of at most `limit` tokens, cut between paragraphs, else lines, else
/// characters.
fn pieces_of(text: &str, limit: usize, count: &dyn Fn(&str) -> usize) -> Vec<String> {
    for sep in ["\n\n", "\n"] {
        let units: Vec<&str> = text.split(sep).collect();
        if units.len() > 1 && units.iter().all(|u| count(u) <= limit) {
            let mut out: Vec<String> = Vec::new();
            let mut cur = String::new();
            for u in units {
                let joined = if cur.is_empty() { u.to_string() } else { format!("{cur}{sep}{u}") };
                if !cur.is_empty() && count(&joined) > limit {
                    out.push(std::mem::replace(&mut cur, u.to_string()));
                } else {
                    cur = joined;
                }
            }
            if !cur.is_empty() {
                out.push(cur);
            }
            return out;
        }
        if units.len() > 1 {
            // (some paragraph is too long alone: cut each as needed)
            return units.iter().flat_map(|u| pieces_of(u, limit, count)).collect();
        }
    }
    // One line longer than `limit`: by characters, about `limit` tokens' worth each.
    let chars: Vec<char> = text.chars().collect();
    let per = (chars.len() * limit / count(text).max(1)).max(1);
    chars.chunks(per).map(|c| c.iter().collect()).collect()
}

/// How [`Gen`] asks: the system prompt, thinking, and the sampler's temperature and seed.
/// The document's title: its own, or else the model's answer to [`doc::title_prompt`] (greedy,
/// without thinking), or the guess when the answer is not one.
pub(crate) fn title_of(g: &mut Gen, d: &Document) -> Result<String> {
    if d.title_known {
        return Ok(d.title.clone());
    }
    let saved = (g.opts.think, g.opts.temp);
    (g.opts.think, g.opts.temp) = (false, 0.0);
    let r = g.ask(&doc::title_prompt(d), 128, ("title", ""));
    (g.opts.think, g.opts.temp) = saved;
    let (reply, secs) = r?;
    match doc::title_from_reply(&reply) {
        Some(t) => {
            g.note(&format!("[title: 「{t}」 ({secs:.1} s)]"));
            Ok(t)
        }
        None => {
            g.note(&format!("[title: no answer ({secs:.1} s), 「{}」 kept]", d.title));
            Ok(d.title.clone())
        }
    }
}

/// The request for the output's style (none for an empty one).
pub(crate) fn style(style: &str) -> String {
    if style.is_empty() { String::new() } else { format!("文体は{style}で統一してください。") }
}

pub(crate) struct GenOpts {
    pub system: String,
    pub think: bool,
    pub temp: f32,
    pub seed: u64,
}

/// The replies of a document, asked through an engine shared with the other documents (each
/// recorded in `log`, if any).
pub(crate) struct Gen<'a> {
    pub client: &'a EngineClient,
    pub tok: &'a Tokenizer,
    pub opts: GenOpts,
    pub log: Option<RunLog>,
    /// Replies generated side by side at most (the engine's slots).
    pub parallel: usize,
    /// The document's name before the notes on stderr, when many are read at once.
    pub name: Option<String>,
}

impl Gen<'_> {
    /// A note on stderr (with the document's name when many are read at once).
    pub fn note(&self, msg: &str) {
        note_as(self.name.as_deref(), msg);
    }

    /// The reply to `user` (after the system prompt), its thinking left out, and the seconds
    /// it took. `kind` and `label` name the call in the log.
    pub fn ask(&mut self, user: &str, max_new: usize, (kind, label): (&str, &str)) -> Result<(String, f64)> {
        let mut r = self.ask_many(
            &[Ask { user: user.to_string(), max_new, kind: kind.to_string(), label: label.to_string() }],
            &mut |_, _, _| {},
        )?;
        Ok(r.remove(0))
    }

    /// The replies to `asks`, submitted together: the engine reads their prompts one at a
    /// time and generates those it has read side by side (up to its slots), each row's
    /// results as alone. With the seconds each took from the submission; `on_done` is told
    /// of each reply (its index, text and seconds) as it ends.
    pub fn ask_many(&mut self, asks: &[Ask], on_done: &mut dyn FnMut(usize, &str, f64)) -> Result<Vec<(String, f64)>> {
        let tok = self.tok;
        let format = self.client.format;
        let stop: Vec<u32> = format.stop_tokens().iter().filter_map(|s| tok.token_id(s)).collect();
        let opts = ChatOptions { format, enable_thinking: self.opts.think, ..Default::default() };
        let sampler = SamplerConfig {
            temperature: self.opts.temp,
            top_p: 0.8,
            top_k: 20,
            seed: self.opts.seed,
            ..SamplerConfig::default()
        };
        // (the system prompt's tokens, which every ask begins with: their state is kept, and
        // later asks start from it, HISTORY 8.66)
        let base = tok.encode(&render(&[Message::system(&self.opts.system), Message::user("")], &opts)?);
        let mut reqs = Vec::new();
        for a in asks {
            let prompt = tok.encode(&render(&[Message::system(&self.opts.system), Message::user(&a.user)], &opts)?);
            let shared = prompt.iter().zip(&base).take_while(|(x, y)| x == y).count();
            let keep = (shared > 0 && shared < prompt.len()).then_some(shared);
            reqs.push(Request { prompt, sampler: sampler.clone(), max_new: a.max_new, stop: stop.clone(), keep });
        }
        let prompt_tokens: Vec<usize> = reqs.iter().map(|r| r.prompt.len()).collect();
        let outcomes = self.client.call(reqs, &mut |i, o| {
            let text = tok.decode(&o.tokens, true);
            on_done(i, format.split_reasoning(&text).1.as_str(), o.total_s);
        })?;
        let n = asks.len();
        let mut replies = Vec::with_capacity(n);
        for (i, (a, o)) in asks.iter().zip(outcomes).enumerate() {
            let text = tok.decode(&o.tokens, true);
            let reply = format.split_reasoning(&text).1;
            if let Some(log) = &mut self.log {
                log.record(&Reply {
                    kind: &a.kind,
                    label: &a.label,
                    prompt_tokens: prompt_tokens[i],
                    reused: o.reused,
                    output_tokens: o.tokens.len(),
                    chars: reply.chars().count(),
                    first_s: o.first_s.unwrap_or(o.total_s),
                    total_s: o.total_s,
                    together: n,
                })?;
            }
            replies.push((reply, o.total_s));
        }
        Ok(replies)
    }

    /// The replies to `asks`: one at a time (each timed alone), or with `parallel` > 1 all
    /// submitted together ([`Gen::ask_many`]: the engine generates up to its slots side by side).
    /// `on_done` is told of each reply as it ends.
    pub fn ask_each(&mut self, asks: &[Ask], on_done: &mut dyn FnMut(usize, &str, f64)) -> Result<Vec<(String, f64)>> {
        if self.parallel > 1 {
            return self.ask_many(asks, on_done);
        }
        let mut out = Vec::new();
        for (i, a) in asks.iter().enumerate() {
            out.push(self.ask_many(std::slice::from_ref(a), &mut |_, s, t| on_done(i, s, t))?.remove(0));
        }
        Ok(out)
    }
}

/// A note on stderr, after the document's `name` if any.
pub(crate) fn note_as(name: Option<&str>, msg: &str) {
    match name {
        Some(n) => eprintln!("[{n}] {msg}"),
        None => eprintln!("{msg}"),
    }
}

/// A question for [`Gen::ask_many`]: the user's message, the most tokens of the reply, and the
/// call's kind and label for the log.
pub(crate) struct Ask {
    pub user: String,
    pub max_new: usize,
    pub kind: String,
    pub label: String,
}

/// Added to every prompt that asks for a summary, so that bullets in the Markdown are all of one kind.
const BULLETS: &str = "箇条書きにする場合は、各項目を行頭の `* `（アスタリスクと半角の空白）で始める Markdown の箇条書きにし、`-` や `・`、番号は使わないでください。";

fn extra(args: &SummarizeArgs) -> String {
    args.instruction.as_ref().map_or(String::new(), |i| format!("\n{i}"))
}

fn summarize(g: &mut Gen, args: &SummarizeArgs, file: &Path, doc: &Document, parts: &[Part]) -> Result<String> {
    let title = &title_of(g, doc)?;
    let name = file.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let total: usize = parts.iter().map(|p| p.tokens).sum();
    let whole = |chars: usize| {
        format!(
            "文書全体の要約を{chars}字程度で書いてください。続けて、主な論点や出来事を5〜10項目の箇条書きにしてください。\
             見出し（「要約」「箇条書き」など）は付けず、要約の段落、空行、箇条書きの順に書いてください。{BULLETS}"
        )
    };
    let mut md = format!("# 「{title}」の要約\n\n({name}、{total} トークン、{} 部分)\n\n", parts.len());
    if parts.len() == 1 {
        let user = format!(
            "以下は「{title}」の本文です。{}{}\n\n---\n{}",
            whole(args.summary_chars),
            extra(args),
            parts[0].text
        );
        let (s, secs) = g.ask(&user, max_new(args, args.summary_chars), ("whole", ""))?;
        g.note(&format!("[the whole, {} tokens: {} characters in {secs:.1} s]", parts[0].tokens, s.chars().count()));
        md.push_str(&s);
        md.push('\n');
        return Ok(md);
    }
    let asks: Vec<Ask> = parts
        .iter()
        .enumerate()
        .map(|(i, p)| Ask {
            user: format!(
                "以下は「{title}」の一部（{}/{}：{}）です。この部分の内容を、話の流れや主張、重要な事実・数値・人物を落とさずに、\
                 {}字程度で要約してください。前置きや見出しは不要です。{BULLETS}{}\n\n---\n{}",
                i + 1,
                parts.len(),
                p.label,
                args.part_chars,
                extra(args),
                p.text
            ),
            max_new: max_new(args, args.part_chars),
            kind: "part".into(),
            label: p.label.clone(),
        })
        .collect();
    let name = g.name.clone();
    let mut sums: Vec<(String, String)> = Vec::new();
    let replies = g.ask_each(&asks, &mut |i, s, secs| {
        let p = &parts[i];
        let n = s.chars().count();
        note_as(
            name.as_deref(),
            &format!("[{}/{}] {}: {} tokens -> {n} characters ({secs:.1} s)", i + 1, parts.len(), p.label, p.tokens),
        );
    })?;
    for (p, (s, _)) in parts.iter().zip(replies) {
        sums.push((p.label.clone(), s));
    }
    // The whole from the parts' summaries; in rounds while they are too long for one prompt.
    let mut level = sums.clone();
    loop {
        let listing: Vec<String> = level.iter().map(|(l, s)| format!("### {l}\n{s}")).collect();
        let joined = listing.join("\n\n");
        let n = g.tok.encode(&joined).len();
        if n <= args.part_tokens || level.len() <= 2 {
            let user = format!(
                "以下は「{title}」を前から順に区切って要約したものです。これをもとに{}部分要約にないことは書かないでください。{}\n\n---\n{joined}",
                whole(args.summary_chars),
                extra(args)
            );
            let (s, secs) = g.ask(&user, max_new(args, args.summary_chars), ("whole", ""))?;
            g.note(&format!(
                "[the whole from {} summaries: {} characters in {secs:.1} s]",
                level.len(),
                s.chars().count()
            ));
            md.push_str("## 全体\n\n");
            md.push_str(&s);
            md.push_str("\n\n## 部分ごとの要約\n");
            for (i, (l, s)) in sums.iter().enumerate() {
                md.push_str(&format!("\n### {}. {l}\n\n{s}\n", i + 1));
            }
            return Ok(md);
        }
        // (groups of summaries that fit in a prompt, each summarized again)
        let sections: Vec<Section> =
            level.iter().map(|(l, s)| Section { title: Some(l.clone()), text: s.clone() }).collect();
        let groups = split(&sections, args.part_tokens / 2, &|s| g.tok.encode(s).len());
        let asks: Vec<Ask> = groups
            .iter()
            .map(|grp| Ask {
                user: format!(
                    "以下は「{title}」の一部（{}）を区切って要約したものです。これらをまとめて{}字程度の要約にしてください。前置きや見出しは不要です。{BULLETS}{}\n\n---\n{}",
                    grp.label,
                    args.part_chars * 2,
                    extra(args),
                    grp.text
                ),
                max_new: max_new(args, args.part_chars * 2),
                kind: "group".into(),
                label: grp.label.clone(),
            })
            .collect();
        let name = g.name.clone();
        let replies = g.ask_each(&asks, &mut |i, s, secs| {
            note_as(
                name.as_deref(),
                &format!("[{}: {} characters in {secs:.1} s]", groups[i].label, s.chars().count()),
            );
        })?;
        let next: Vec<_> = groups.iter().zip(replies).map(|(grp, (s, _))| (grp.label.clone(), s)).collect();
        ensure!(next.len() < level.len(), "the summaries do not get shorter");
        level = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sec(t: &str, text: &str) -> Section {
        Section { title: Some(t.into()), text: text.into() }
    }

    #[test]
    fn sections_group_into_parts() {
        // (a character a token)
        let count = |s: &str| s.chars().count();
        let secs = [sec("一", "aaaa"), sec("二", "bbb"), sec("三", "cc"), sec("四", "dddddddddd")];
        // (a chapter's number alone goes with what follows)
        let lone = [sec("一", "x"), sec("二", "yyyyyyyy"), sec("三", "zzzzzzzz")];
        let got: Vec<usize> = split(&lone, 10, &count).iter().map(|p| p.tokens).collect();
        assert_eq!(got, [9, 8]);
        let parts = split(&secs, 8, &count);
        let got: Vec<(&str, usize)> = parts.iter().map(|p| (p.label.as_str(), p.tokens)).collect();
        assert_eq!(got, [("一 〜 二", 7), ("三", 2), ("四 (1)", 8), ("四 (2)", 2)]);
        assert_eq!(parts[0].text, "aaaa\n\nbbb");
        // (10 sections of 3 in parts of at most 20: two of 15, not 18 and 12)
        let secs: Vec<Section> = (0..10).map(|i| sec(&i.to_string(), "xyz")).collect();
        let sizes: Vec<usize> = split(&secs, 20, &count).iter().map(|p| p.tokens).collect();
        assert_eq!(sizes, [15, 15]);
    }

    #[test]
    fn long_sections_split_at_paragraphs() {
        let count = |s: &str| s.chars().count();
        let pieces = pieces_of("aaa\n\nbbb\n\ncc\n\nd", 8, &count);
        assert_eq!(pieces, ["aaa\n\nbbb", "cc\n\nd"]);
        let pieces = pieces_of("aaaaaa\nbbbbbb", 8, &count);
        assert_eq!(pieces, ["aaaaaa", "bbbbbb"]);
    }
}
