//! Checks a model's verification pass and rollback against feeding the tokens one at a time:
//! the logits of each row of a verified pass, and of the token fed after a rollback to each
//! kept length.
//!
//! `cargo run --release -p opokay-gpu --example qwen_rollback -- MODEL [PROMPT_TOKENS]`

use opokay_core::Quant;
use opokay_gpu::{GpuBackend, QwenGpu};
use opokay_model::chat::{ChatOptions, Message, render};
use opokay_model::{Model, Options, argmax, repl};

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(&args[0]);
    let raw = std::env::var("RAW_IDS").is_ok();
    let mut model = Model::load(
        &path,
        QwenGpu::new(GpuBackend::new()?, Quant::Auto),
        Options { kv_tokens: 4096, slots: 1, snapshots: 0 },
    )?;
    if std::env::var("NO_MTP").is_err() {
        model.load_mtp(&path)?;
    }
    let vocab = model.cfg.vocab_size;
    let opts = ChatOptions { enable_thinking: false, ..Default::default() };
    let prompt = "Write a Python function that returns the n-th Fibonacci number, with a short explanation.";
    let ids: Vec<u32> = if raw {
        (0..40).map(|i| (i * 7919 % 500) as u32 + 2).collect()
    } else {
        repl::tokenizer(&path)?.encode(&render(&[Message::user(prompt)], &opts)?)
    };
    // the continuation to feed: plain greedy, 7 tokens
    let mut st = model.new_state()?;
    let mut logits = model.forward(&mut st, &ids, false, false)?.logits;
    let mut toks = vec![];
    let mut plain: Vec<Vec<f32>> = vec![];
    for _ in 0..7 {
        let t = argmax(&logits);
        toks.push(t);
        logits = model.forward(&mut st, &[t], false, false)?.logits;
        plain.push(logits.clone());
    }
    model.free_state(st);
    println!("fed {:?}", toks);
    // the verified pass over all 7 and each row against the plain logits after it
    for keep in [3usize, 1, 2, 1, 7, 4] {
        let mut st = model.new_state()?;
        model.forward(&mut st, &ids, false, false)?;
        let (rows, _h) = model.verify(&mut st, &toks)?;
        if keep == 3 {
            for j in 0..7 {
                println!(
                    "row {j}: rel {:.2e} argmax {} vs {}",
                    rel(&rows[j * vocab..(j + 1) * vocab], &plain[j]),
                    argmax(&rows[j * vocab..(j + 1) * vocab]),
                    argmax(&plain[j])
                );
            }
        }
        model.rollback(&mut st, 7, keep);
        // the state is as after `keep` of them: the next token fed gives what the plain run gave
        if keep < 7 {
            let l = model.forward(&mut st, &[toks[keep]], false, false)?.logits;
            println!(
                "keep {keep}: next rel {:.2e} argmax {} vs {}",
                rel(&l, &plain[keep]),
                argmax(&l),
                argmax(&plain[keep])
            );
        }
        model.free_state(st);
    }
    Ok(())
}
