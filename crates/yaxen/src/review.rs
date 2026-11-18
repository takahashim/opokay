//! `yaxen review MODEL FILE [--prompt PROMPT.md]`: the model reads a document with a prompt of
//! one's own, a technical article's first reading for an editor by default
//! (`review_prompt.md`), and writes what the prompt asks for, in Markdown.
//!
//! The prompt is the system prompt and the document the user's message. A document longer
//! than one part (`summarize::split`) is read part by part: each part gives notes, under the
//! prompt's headings, of what in it bears on them (concrete passages, claims, examples,
//! figures), and the notes together give the output the prompt asks for.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::Args;
use yaxen_qwen35::engine::Engine;
use yaxen_qwen35::{QwenOps, Tokenizer};

use crate::LoadArgs;
use crate::doc::{self, Document};
use crate::load::{OnModel, with_model};
use crate::runlog::RunLog;
use crate::summarize::{Ask, Gen, GenOpts, Part, fit_parallel, split};

/// The default prompt: a first reading of a technical article for its editor.
const DEFAULT_PROMPT: &str = include_str!("review_prompt.md");

#[derive(Args, Clone)]
pub struct ReviewArgs {
    /// The document: `.pdf`, `.epub`, or a UTF-8 text (Markdown, ...) file.
    pub file: PathBuf,
    /// The instructions (a text file; the system prompt). By default, a first reading of a
    /// technical article for an editor: its points, values, readers and questions.
    #[arg(long)]
    pub prompt: Option<PathBuf>,
    /// Tokens of the document read in one prompt (longer ones are read in parts).
    #[arg(long, default_value_t = 16000)]
    pub part_tokens: usize,
    /// At most this many tokens of output.
    #[arg(long, default_value_t = 6000)]
    pub max_tokens: usize,
    /// Let the model think first (slower).
    #[arg(long)]
    pub think: bool,
    #[arg(long, default_value_t = 0.7)]
    pub temp: f32,
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Write the Markdown here instead of to stdout.
    #[arg(long, short)]
    pub out: Option<PathBuf>,
    /// Only show the parts the document is read in (without loading the model).
    #[arg(long)]
    pub dry_run: bool,
    /// Append a line of JSON per reply to this file (the tokens in and out, the seconds to the
    /// first token and in all, the model and settings).
    #[arg(long)]
    pub log: Option<PathBuf>,
    /// Read up to this many parts side by side (as `summarize --parallel`).
    #[arg(long, default_value_t = 1)]
    pub parallel: usize,
}

pub fn run(load: &LoadArgs, args: &ReviewArgs) -> Result<()> {
    let prompt = match &args.prompt {
        Some(p) => std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?,
        None => DEFAULT_PROMPT.to_string(),
    };
    let doc = doc::open(&args.file)?;
    let tok = yaxen_qwen35::repl::tokenizer(&load.model)?;
    let parts = split(&doc.sections, args.part_tokens, &|s| tok.encode(s).len());
    let total: usize = parts.iter().map(|p| p.tokens).sum();
    eprintln!("[{}: 「{}」, {total} tokens in {} part(s)]", args.file.display(), doc.title, parts.len());
    if args.dry_run {
        for (i, p) in parts.iter().enumerate() {
            let head: String = p.text.chars().take(60).collect::<String>().replace('\n', " ");
            println!("{}. {} ({} tokens): {head}…", i + 1, p.label, p.tokens);
        }
        return Ok(());
    }
    let think = if args.think { 8192 } else { 0 };
    let need = args.part_tokens + tok.encode(&prompt).len() + 512 + args.max_tokens + think;
    ensure!(
        need <= load.kv_tokens,
        "a part of {} tokens and the output need --kv-tokens of at least {need}",
        args.part_tokens
    );
    let log = match &args.log {
        Some(p) => Some(RunLog::open(
            p,
            "review",
            &args.file,
            load,
            serde_json::json!({
                "temp": crate::runlog::f32_value(args.temp), "think": args.think, "seed": args.seed, "part_tokens": args.part_tokens,
                "max_tokens": args.max_tokens, "doc_tokens": total, "parts": parts.len(), "parallel": args.parallel,
                "prompt": args.prompt.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()),
            }),
        )?),
        None => None,
    };
    struct Job<'a>(&'a ReviewArgs, Tokenizer, Document, Vec<Part>, String, Option<RunLog>);
    impl OnModel for Job<'_> {
        type Out = String;
        fn run<B: QwenOps>(self, mut engine: Engine<B>) -> Result<String> {
            let Job(args, tok, doc, parts, prompt, log) = self;
            let opts = GenOpts { system: prompt, think: args.think, temp: args.temp, seed: args.seed };
            let parallel = engine.max_active;
            review(&mut Gen { engine: &mut engine, tok: &tok, opts, log, parallel }, args, &doc, &parts)
        }
    }
    let slots = fit_parallel(args.parallel, need, load.kv_tokens);
    let load = LoadArgs { slots, snapshots: 0, ..load.clone() };
    let md = with_model(&load, Job(args, tok, doc, parts, prompt, log))?;
    match &args.out {
        Some(p) => {
            std::fs::write(p, &md)?;
            eprintln!("[written to {}]", p.display());
        }
        None => {
            print!("{md}");
            std::io::stdout().flush()?;
        }
    }
    Ok(())
}

fn review<B: QwenOps>(g: &mut Gen<B>, args: &ReviewArgs, doc: &Document, parts: &[Part]) -> Result<String> {
    let title = &doc.title;
    let name = args.file.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let total: usize = parts.iter().map(|p| p.tokens).sum();
    let think = if args.think { 8192 } else { 0 };
    let mut md = format!("# 「{title}」\n\n({name}、{total} トークン)\n\n");
    let body = if parts.len() == 1 {
        let user = format!("以下が対象の文書「{title}」です。指示に従って出力してください。\n\n---\n{}", parts[0].text);
        let (s, secs) = g.ask(&user, args.max_tokens + think, ("whole", ""))?;
        eprintln!("[{} tokens read: {} characters in {secs:.1} s]", parts[0].tokens, s.chars().count());
        s
    } else {
        let asks: Vec<Ask> = parts
            .iter()
            .enumerate()
            .map(|(i, p)| Ask {
                user: format!(
                    "以下は対象の文書「{title}」の一部（{}/{}：{}）です。文書は長いので部分ごとに読んでいます。この部分について、\
                     指示の出力内容の各項目に使えそうな材料（具体的な記述、主張、例、数値、コード、印象的な箇所）を、項目ごとに\
                     箇条書きのメモにしてください。文書全体についての結論はまだ出さないでください。\n\n---\n{}",
                    i + 1,
                    parts.len(),
                    p.label,
                    p.text
                ),
                max_new: args.max_tokens / 2 + think,
                kind: "part".into(),
                label: p.label.clone(),
            })
            .collect();
        let mut notes = Vec::new();
        for (i, (s, secs)) in g.ask_each(&asks)?.into_iter().enumerate() {
            let p = &parts[i];
            eprintln!(
                "[{}/{}] {}: {} tokens -> {} characters of notes ({secs:.1} s)",
                i + 1,
                parts.len(),
                p.label,
                p.tokens,
                s.chars().count()
            );
            notes.push(format!("### 部分 {}（{}）のメモ\n{s}", i + 1, p.label));
        }
        let user = format!(
            "対象の文書「{title}」は長いため、部分ごとに読んでメモを取りました。以下がそのメモです。これをもとに、文書全体について\
             指示に従って出力してください。\n\n---\n{}",
            notes.join("\n\n")
        );
        let (s, secs) = g.ask(&user, args.max_tokens + think, ("whole", ""))?;
        eprintln!("[the whole from {} parts' notes: {} characters in {secs:.1} s]", parts.len(), s.chars().count());
        s
    };
    md.push_str(&body);
    md.push('\n');
    Ok(md)
}
