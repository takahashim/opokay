//! `opokay review MODEL FILE [--prompt PROMPT.md]`: the model reads a document with a prompt of
//! one's own, a technical article's first reading for an editor by default
//! (`review_prompt.md`), and writes what the prompt asks for, in Markdown.
//!
//! The prompt is the system prompt and the document the user's message. A document longer
//! than one part (`summarize::split`) is read part by part: each part gives notes, under the
//! prompt's headings, of what in it bears on them (concrete passages, claims, examples,
//! figures), and the notes together give the output the prompt asks for.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use clap::Args;
use opokay_model::engine::Engine;
use opokay_model::{QwenOps, Tokenizer};

use crate::LoadArgs;
use crate::batch::EngineClient;
use crate::doc::{self, Document};
use crate::load::{OnModel, with_model};
use crate::runlog::RunLog;
use crate::summarize::{Ask, Doc, Gen, GenOpts, Part, load_for, note_as, split};

/// The default prompt: a first reading of a technical article for its editor.
const DEFAULT_PROMPT: &str = include_str!("review_prompt.md");

#[derive(Args, Clone)]
pub struct ReviewArgs {
    /// The documents: `.pdf`, `.epub`, or UTF-8 text (Markdown, ...) files. Many are read side
    /// by side (`--parallel`). A document's title is
    /// its own (a PDF's or EPUB's, a Markdown file's first heading), else asked of the model;
    /// a `titles.tsv` beside the documents (a line each: the file name, a tab, the title) overrides both.
    #[arg(required = true)]
    pub files: Vec<PathBuf>,
    /// The instructions (a text file; the system prompt). By default, a first reading of a
    /// technical article for an editor: its points, values, readers and questions.
    #[arg(long)]
    pub prompt: Option<PathBuf>,
    /// Tokens of the document read in one prompt (longer ones are read in parts of about the
    /// same size). `auto`: the whole document in one prompt up to 64000 tokens, a longer one in
    /// parts of 16000 (HISTORY 8.67).
    #[arg(long, default_value = "auto")]
    pub part_tokens: PartTokens,
    /// At most this many tokens of output.
    #[arg(long, default_value_t = 6000)]
    pub max_tokens: usize,
    /// About how many characters the output should have (asked in the prompt; a long
    /// document's notes on each part, and the whole from them, half of it: from the notes the
    /// output comes out longer, HISTORY 8.68). 0: not asked.
    #[arg(long, default_value_t = 4000)]
    pub chars: usize,
    /// Let the model think first (slower).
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
    /// Write each document's Markdown into this directory, as `NAME.review.md`.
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
    /// Read up to this many parts side by side, and with many files as many documents at a time
    /// (as `summarize --parallel`).
    #[arg(long, default_value_t = 1)]
    pub parallel: usize,
}

/// `--part-tokens`: a limit, or `auto` (the whole up to [`ONE_PROMPT`], else parts of
/// [`AUTO_PART`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartTokens {
    Auto,
    Limit(usize),
}

impl std::str::FromStr for PartTokens {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            _ => s.parse().map(Self::Limit).map_err(|_| format!("`auto` or a number of tokens, not `{s}`")),
        }
    }
}

/// The longest document `auto` reads in one prompt: book_1 (56k tokens) took 19.0 min on the
/// 27B in one prompt and 19.8 in parts, its review shorter and as good (HISTORY 8.67).
const ONE_PROMPT: usize = 64000;
/// The parts of a longer one under `auto`.
const AUTO_PART: usize = 16000;

/// The parts `doc` is read in.
fn parts_of(doc: &Document, limit: PartTokens, tok: &Tokenizer) -> Vec<Part> {
    let count = |s: &str| tok.encode(s).len();
    let limit = match limit {
        PartTokens::Limit(n) => n,
        PartTokens::Auto => {
            let total: usize = doc.sections.iter().map(|s| count(&s.text)).sum();
            if total <= ONE_PROMPT { total.max(1) } else { AUTO_PART }
        }
    };
    split(&doc.sections, limit, &count)
}

pub fn run(load: &LoadArgs, args: &ReviewArgs) -> Result<()> {
    let prompt = match &args.prompt {
        Some(p) => std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?,
        None => DEFAULT_PROMPT.to_string(),
    };
    let tok = opokay_model::repl::tokenizer(&load.model)?;
    let many = args.files.len() > 1;
    ensure!(!(many && args.out.is_some()), "-o is for one file; give --out-dir for many");
    if args.dry_run {
        for f in &args.files {
            let doc = doc::open(f)?;
            let parts = parts_of(&doc, args.part_tokens, &tok);
            let total: usize = parts.iter().map(|p| p.tokens).sum();
            println!("{}: {}, {total} tokens in {} part(s)", f.display(), doc.shown_title(), parts.len());
            for (i, p) in parts.iter().enumerate() {
                let head: String = p.text.chars().take(60).collect::<String>().replace('\n', " ");
                println!("{}. {} ({} tokens): {head}…", i + 1, p.label, p.tokens);
            }
        }
        return Ok(());
    }
    let todo =
        crate::batch::outputs(&args.files, args.out.as_deref(), args.out_dir.as_deref(), "review", args.skip_existing)?;
    if todo.is_empty() {
        eprintln!("[nothing to do: every output exists]");
        return Ok(());
    }
    // (the documents read before loading, for the KV cache their longest part needs)
    let (docs, unread) = crate::batch::open_all(todo, many, |file, out| {
        let doc = doc::open(&file)?;
        let parts = parts_of(&doc, args.part_tokens, &tok);
        Ok(Doc { file, out, doc, parts })
    })?;
    if docs.is_empty() {
        return crate::batch::finish(unread);
    }
    let think = if args.think { 8192 } else { 0 };
    let longest = docs.iter().flat_map(|d| d.parts.iter().map(|p| p.tokens)).max().unwrap_or(0);
    let need = longest + tok.encode(&prompt).len() + 512 + args.max_tokens + think;
    let most = docs.iter().map(|d| d.parts.len()).sum();
    struct Job<'a>(&'a ReviewArgs, &'a LoadArgs, Tokenizer, String, Vec<Doc>, bool);
    impl OnModel for Job<'_> {
        type Out = Vec<Result<()>>;
        fn run<B: QwenOps>(self, mut engine: Engine<B>) -> Result<Vec<Result<()>>> {
            let Job(args, load, tok, prompt, docs, many) = self;
            let parallel = engine.max_active;
            let workers = if many { parallel } else { 1 };
            crate::batch::run(&mut engine, docs, workers, |client, d| {
                let name = many.then(|| d.file.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()));
                let r = review_file(client, &tok, args, load, &prompt, &d, parallel, name.clone());
                if let (Err(e), Some(n)) = (&r, &name) {
                    eprintln!("[{n}] failed: {e:#}");
                }
                r
            })
        }
    }
    let load2 = load_for(load, need, args.parallel, most)?;
    let mut results = with_model(&load2, Job(args, &load2, tok, prompt, docs, many))?;
    results.extend(unread);
    crate::batch::finish(results)
}

/// The request for an output of about `chars` characters (none for 0).
fn length(chars: usize) -> String {
    if chars == 0 { String::new() } else { format!("出力は全体で{chars}字程度にしてください。") }
}

/// The length asked of the whole from the parts' notes: half of `chars`, as from the notes the
/// 27B wrote about 1.5 times what was asked (asked 4000 characters, 6304 and, asked more
/// firmly, 5940) and from the document itself 0.7 times (2824): HISTORY 8.68.
fn whole_length(chars: usize) -> String {
    if chars == 0 {
        String::new()
    } else {
        format!("メモの量にかかわらず、出力は全体で{}字程度に収めてください。", chars / 2)
    }
}

/// One document read with the prompt, written to `out` (or stdout).
#[allow(clippy::too_many_arguments)]
fn review_file(
    client: &EngineClient,
    tok: &Tokenizer,
    args: &ReviewArgs,
    load: &LoadArgs,
    prompt: &str,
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
            "review",
            file,
            load,
            serde_json::json!({
                "temp": crate::runlog::f32_value(args.temp), "think": args.think, "style": args.style, "seed": args.seed, "part_tokens": match args.part_tokens { PartTokens::Auto => serde_json::json!("auto"), PartTokens::Limit(n) => serde_json::json!(n) },
                "max_tokens": args.max_tokens, "chars": args.chars, "doc_tokens": total, "parts": parts.len(), "parallel": parallel,
                "prompt": args.prompt.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()),
            }),
        )?),
        None => None,
    };
    let opts = GenOpts { system: prompt.to_string(), think: args.think, temp: args.temp, seed: args.seed };
    let mut g = Gen { client, tok, opts, log, parallel, name };
    g.note(&format!("[{}: {}, {total} tokens in {} part(s)]", file.display(), doc.shown_title(), parts.len()));
    let md = review(&mut g, args, file, doc, parts)?;
    crate::batch::write_out(&g, out, &md)
}

fn review(g: &mut Gen, args: &ReviewArgs, file: &Path, doc: &Document, parts: &[Part]) -> Result<String> {
    let title = &crate::summarize::title_of(g, doc)?;
    let name = file.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let total: usize = parts.iter().map(|p| p.tokens).sum();
    let think = if args.think { 8192 } else { 0 };
    let mut md = format!("# 「{title}」\n\n({name}、{total} トークン)\n\n");
    let body = if parts.len() == 1 {
        let user = format!(
            "以下が対象の文書「{title}」です。指示に従って出力してください。{}{}\n\n---\n{}",
            length(args.chars),
            crate::summarize::style(&args.style),
            parts[0].text
        );
        let (s, secs) = g.ask(&user, args.max_tokens + think, ("whole", ""))?;
        g.note(&format!("[{} tokens read: {} characters in {secs:.1} s]", parts[0].tokens, s.chars().count()));
        s
    } else {
        let asks: Vec<Ask> = parts
            .iter()
            .enumerate()
            .map(|(i, p)| Ask {
                user: format!(
                    "以下は対象の文書「{title}」の一部（{}/{}：{}）です。文書は長いので部分ごとに読んでいます。この部分について、\
                     指示の出力内容の各項目に使えそうな材料（具体的な記述、主張、例、数値、コード、印象的な箇所）を、項目ごとに\
                     箇条書きのメモにしてください。文書全体についての結論はまだ出さないでください。{}\n\n---\n{}",
                    i + 1,
                    parts.len(),
                    p.label,
                    length(args.chars / 2),
                    p.text
                ),
                max_new: args.max_tokens / 2 + think,
                kind: "part".into(),
                label: p.label.clone(),
            })
            .collect();
        let name = g.name.clone();
        let replies = g.ask_each(&asks, &mut |i, s, secs| {
            let p = &parts[i];
            let n = s.chars().count();
            let msg = format!(
                "[{}/{}] {}: {} tokens -> {n} characters of notes ({secs:.1} s)",
                i + 1,
                parts.len(),
                p.label,
                p.tokens
            );
            note_as(name.as_deref(), &msg);
        })?;
        let notes: Vec<String> = replies
            .into_iter()
            .enumerate()
            .map(|(i, (s, _))| format!("### 部分 {}（{}）のメモ\n{s}", i + 1, parts[i].label))
            .collect();
        let user = format!(
            "対象の文書「{title}」は長いため、部分ごとに読んでメモを取りました。以下がそのメモです。これをもとに、文書全体について\
             指示に従って出力してください。メモは部分ごとに細かく取ってあるので、すべてを盛り込まず、文書全体にとって重要なものを\
             選んでください。{}{}\n\n---\n{}",
            whole_length(args.chars),
            crate::summarize::style(&args.style),
            notes.join("\n\n")
        );
        let (s, secs) = g.ask(&user, args.max_tokens + think, ("whole", ""))?;
        g.note(&format!(
            "[the whole from {} parts' notes: {} characters in {secs:.1} s]",
            parts.len(),
            s.chars().count()
        ));
        s
    };
    md.push_str(&body);
    md.push('\n');
    Ok(md)
}

#[cfg(test)]
mod tests {
    use super::PartTokens;

    #[test]
    fn part_tokens_are_auto_or_a_number() {
        assert_eq!("auto".parse(), Ok(PartTokens::Auto));
        assert_eq!("16000".parse(), Ok(PartTokens::Limit(16000)));
        assert!("16k".parse::<PartTokens>().is_err());
    }
}
