//! Perplexity of an Inkling 2 Mini GGUF on a text file, cut as `llama-perplexity` does (windows of
//! `--ctx` tokens, the second half of each scored), with the CPU reference.
//!
//! `cargo run --release -p opokay-model --example inkling2_ppl -- MODEL.gguf FILE [--ctx N] [--chunks N]`

use std::time::Instant;

use anyhow::{Context, Result};
use opokay_model::inkling2::Model;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = std::path::PathBuf::from(args.next().context("MODEL")?);
    let file = args.next().context("FILE")?;
    let (mut ctx, mut max_chunks) = (512usize, usize::MAX);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--ctx" => ctx = args.next().context("--ctx N")?.parse()?,
            "--chunks" => max_chunks = args.next().context("--chunks N")?.parse()?,
            _ => anyhow::bail!("unknown option {a}"),
        }
    }
    let tok = opokay_model::repl::tokenizer(&path)?;
    let ids = tok.encode(&std::fs::read_to_string(&file)?);
    let t = Instant::now();
    let model = Model::open_gguf(&path)?;
    eprintln!("loaded in {:.1} s", t.elapsed().as_secs_f64());
    let v = model.cfg.vocab_unpadded;
    let chunks = (ids.len() / ctx).min(max_chunks);
    eprintln!("{} tokens, {chunks} chunks of {ctx}", ids.len());
    let first = ctx / 2;
    let (mut nll, mut nll2, mut count) = (0f64, 0f64, 0usize);
    let t = Instant::now();
    for c in 0..chunks {
        let chunk = &ids[c * ctx..(c + 1) * ctx];
        let mut st = model.new_state();
        let logits = model.forward_from(&mut st, chunk, first, None)?;
        // (the rows `first..ctx - 1` predict the tokens after them)
        for (i, row) in logits.chunks(v).take(ctx - 1 - first).enumerate() {
            let target = chunk[first + i + 1] as usize;
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx + row.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
            let n = lse - row[target] as f64;
            nll += n;
            nll2 += n * n;
            count += 1;
        }
        eprint!("[{}]{:.4} ", c + 1, (nll / count as f64).exp());
    }
    let mean = nll / count as f64;
    let var = (nll2 / count as f64 - mean * mean).max(0.0) / (count as f64 - 1.0);
    let ppl = mean.exp();
    eprintln!();
    println!(
        "PPL = {ppl:.4} +/- {:.4} ({count} predictions, {:.1} s, {:.2} tok/s)",
        ppl * var.sqrt(),
        t.elapsed().as_secs_f64(),
        (chunks * ctx) as f64 / t.elapsed().as_secs_f64()
    );
    Ok(())
}
