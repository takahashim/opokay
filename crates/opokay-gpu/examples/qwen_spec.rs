//! Greedy decoding with MTP drafts against plain greedy decoding: the same tokens, and how
//! much faster.
//!
//! `cargo run --release -p opokay-gpu --example qwen_spec -- MODEL MTP.safetensors [N] [--two-stage] [--mtp-q4k] [--think] [--ids] [--long FILE CHARS]`
//!
//! (the head: MTP layers, or an EAGLE-3 head's directory; `--ids` prints the prompts' tokens, to give
//! another implementation the same ones)
//!
//! `--long FILE CHARS`: the first CHARS characters of FILE, then a request to summarize them, as the only prompt.

use std::time::Instant;

use opokay_core::Quant;
use opokay_gpu::{GpuBackend, QwenGpu};
use opokay_model::chat::{ChatOptions, Format, Message, render};
use opokay_model::{Model, Options, argmax, repl};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (model_path, mtp_path) = (std::path::PathBuf::from(&args[0]), std::path::PathBuf::from(&args[1]));
    let n: usize = args.get(2).filter(|a| !a.starts_with("--")).map_or(200, |s| s.parse().unwrap());
    let tok = repl::tokenizer(&model_path)?;
    let long = args.iter().position(|a| a == "--long").map(|i| {
        let text = std::fs::read_to_string(&args[i + 1]).expect("the --long file");
        let chars: usize = args[i + 2].parse().expect("CHARS");
        format!("{}\n\n上の文書を日本語で三行に要約してください。", text.chars().take(chars).collect::<String>())
    });
    let gpu = QwenGpu::new(GpuBackend::new()?, Quant::Auto);
    let mut model = Model::load(
        &model_path,
        gpu,
        Options { kv_tokens: if long.is_some() { 12288 } else { 4096 }, slots: 1, snapshots: 0 },
    )?;
    let requant = args.iter().any(|a| a == "--mtp-q4k").then_some(opokay_core::ggml::GgmlType::Q4K);
    model.load_mtp_as(&mtp_path, requant)?;
    println!("a draft costs {:.3} of a step", model.draft_cost());
    if args.iter().any(|a| a == "--two-stage") {
        model.enable_two_stage_head()?;
    }
    model.backend.gpu.precompile();
    let format = Format::of(&model.cfg);
    let stop: Vec<u32> = format.stop_tokens().iter().filter_map(|s| tok.token_id(s)).collect();
    let prompts: Vec<String> = if let Some(l) = &long {
        vec![l.clone()]
    } else {
        [
            "東京の特徴を三つ、簡潔に挙げてください。",
            "Write a Python function that returns the n-th Fibonacci number, with a short explanation.",
            "日本の四季について、それぞれ二文ずつ説明してください。",
            "Explain the difference between TCP and UDP in a few paragraphs.",
        ]
        .map(String::from)
        .to_vec()
    };
    let opts = ChatOptions { format, enable_thinking: args.iter().any(|a| a == "--think"), ..Default::default() };
    // (a first run warms the kernels up)
    model.generate(&[1, 2, 3], 4)?;
    println!("{:>8} {:>8} {:>8} {:>8} {:>8}", "drafts", "tokens", "tok/s", "accept", "same");
    for p in prompts {
        let ids = tok.encode(&render(&[Message::user(&p)], &opts)?);
        if args.iter().any(|a| a == "--ids") {
            println!("ids {ids:?}");
        }
        // Plain greedy (timed after the prompt).
        let mut st = model.new_state()?;
        let mut logits = model.forward(&mut st, &ids, false, false)?.logits;
        let t = Instant::now();
        let mut plain = vec![];
        while plain.len() < n {
            let next = argmax(&logits);
            plain.push(next);
            if stop.contains(&next) {
                break;
            }
            logits = model.forward(&mut st, &[next], false, false)?.logits;
        }
        let plain_s = t.elapsed().as_secs_f64();
        model.free_state(st);
        println!(
            "{:>8} {:>8} {:>8.1} {:>8} {:>8}   {}",
            0,
            plain.len(),
            plain.len() as f64 / plain_s,
            "-",
            "-",
            p.chars().take(16).collect::<String>()
        );
        for k in 1..=3 {
            let mut st = model.new_state()?;
            let (logits, pend) = model.prefill_mtp(&mut st, &ids)?;
            let first = argmax(&logits);
            let mut pend = pend.then(first);
            let mut out = vec![first];
            let (mut drafted, mut kept) = (0, 0);
            let t = Instant::now();
            while out.len() < n && !out.iter().any(|t| stop.contains(t)) {
                let new = model.spec_round(&mut st, &mut pend, k, &[], &mut Greedy)?;
                drafted += k;
                kept += new.len() - 1;
                out.extend(new);
            }
            let s = t.elapsed().as_secs_f64();
            model.free_state(st);
            // (rounds may run past the end: compare what both have)
            let m = plain.len().min(out.len());
            let same = plain[..m] == out[..m];
            println!(
                "{k:>8} {:>8} {:>8.1} {:>7.0}% {:>8}",
                out.len(),
                out.len() as f64 / s,
                100.0 * kept as f64 / drafted as f64,
                same
            );
        }
    }
    Ok(())
}

/// Greedy drafts and choices.
struct Greedy;

impl opokay_model::Speculate for Greedy {
    fn draft(&mut self, logits: &[f32]) -> opokay_model::Draft {
        opokay_model::Draft::one_hot(argmax(logits))
    }

    fn choose(&mut self, logits: &[f32], draft: Option<&opokay_model::Draft>) -> (u32, bool) {
        let t = argmax(logits);
        (t, draft.is_some_and(|d| d.token == t))
    }
}
