//! Perplexity on a text file by the f32 CPU reference, as `llama-perplexity` computes it: the tokens in
//! chunks of `--ctx` (default 512), each from an empty state, the second half of every chunk scored. For
//! a model whose chunks start with no BOS token (Qwen); the GPU one is `qwen_ppl`.
//!
//! `cargo run --release -p opokay-model --example ppl -- MODEL FILE [--ctx N] [--chunks N]`

use std::time::Instant;

use anyhow::{Context, Result};
use opokay_model::{Model, Options, repl};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = std::path::PathBuf::from(args.next().context("MODEL")?);
    let file = args.next().context("FILE")?;
    let (mut ctx, mut max_chunks) = (512usize, usize::MAX);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--ctx" => ctx = args.next().context("--ctx N")?.parse()?,
            "--chunks" => max_chunks = args.next().context("--chunks N")?.parse()?,
            _ => anyhow::bail!("unknown option {a}"),
        }
    }
    let tok = repl::tokenizer(&model_path)?;
    let ids = tok.encode(&std::fs::read_to_string(&file)?);
    let mut model = Model::load(
        &model_path,
        opokay_model::Cpu::new(),
        Options { kv_tokens: ctx.next_multiple_of(128) * 2, slots: 1, snapshots: 0 },
    )?;
    let vocab = model.cfg.vocab_size;
    let chunks = (ids.len() / ctx).min(max_chunks);
    eprintln!("{} tokens, {chunks} chunks of {ctx}", ids.len());
    let rows: Vec<usize> = (ctx / 2..ctx - 1).collect();
    let (mut nll, mut nll2, mut count) = (0f64, 0f64, 0usize);
    let t = Instant::now();
    for c in 0..chunks {
        let chunk = &ids[c * ctx..(c + 1) * ctx];
        let mut st = model.new_state()?;
        let logits = model.forward_rows(&mut st, chunk, &rows)?;
        model.free_state(st);
        for (i, row) in logits.chunks(vocab).enumerate() {
            let target = chunk[rows[i] + 1] as usize;
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx + row.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
            let v = lse - row[target] as f64;
            nll += v;
            nll2 += v * v;
            count += 1;
        }
        eprint!("[{}]{:.4} ({:.0} s) ", c + 1, (nll / count as f64).exp(), t.elapsed().as_secs_f64());
    }
    let mean = nll / count as f64;
    let var = (nll2 / count as f64 - mean * mean).max(0.0) / (count as f64 - 1.0);
    let ppl = mean.exp();
    eprintln!();
    println!("PPL = {ppl:.4} +/- {:.4} ({count} predictions, {:.1} s)", ppl * var.sqrt(), t.elapsed().as_secs_f64());
    Ok(())
}
