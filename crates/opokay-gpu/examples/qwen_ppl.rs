//! Perplexity of a qwen35 model on a text file, as llama.cpp's `llama-perplexity` computes
//! it: the tokens in chunks of `--ctx` (default 512), each chunk from an empty state, and the
//! second half of every chunk scored (`ctx / 2 - 1` predictions per chunk; Gemma 4's chunks
//! start with `<bos>`, Llama's with `<|begin_of_text|>`).
//!
//! `cargo run --release -p opokay-gpu --example qwen_ppl -- MODEL FILE [--ctx N] [--chunks N] [--pass N] [--f32] [--gemm KIND] [--output q4|q8] [--kv-f32]`

use std::time::Instant;

use anyhow::{Context, Result};
use opokay_core::Quant;
use opokay_gpu::{GemmKind, Gemv, GpuBackend, QwenGpu};
use opokay_model::{Model, Options, QwenOps, repl};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = std::path::PathBuf::from(args.next().context("MODEL")?);
    let file = args.next().context("FILE")?;
    let (mut ctx, mut max_chunks, mut f32_path, mut gemm, mut output) = (512usize, usize::MAX, false, None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--pass" => {
                args.next();
            }
            "--ctx" => ctx = args.next().context("--ctx N")?.parse()?,
            "--chunks" => max_chunks = args.next().context("--chunks N")?.parse()?,
            "--f32" => f32_path = true,
            "--kv-f32" => {}
            "--output" => output = Some(args.next().context("--output q4|q8")?.parse::<Quant>()?),
            "--gemm" => gemm = Some(args.next().context("--gemm KIND")?.parse::<GemmKind>()?),
            _ => anyhow::bail!("unknown option {a}"),
        }
    }
    let tok = repl::tokenizer(&model_path)?;
    let mut ids = tok.encode(&std::fs::read_to_string(&file)?);
    let mut gpu = GpuBackend::new()?;
    let quant = if f32_path {
        gpu.set_gemm(GemmKind::F32);
        gpu.set_gemv(Gemv::F32);
        Quant::Bf16
    } else {
        Quant::Auto
    };
    if let Some(k) = gemm {
        gpu.set_gemm(k);
    }
    let mut backend = QwenGpu::new(gpu, quant);
    backend.output_quant = output;
    // (the f32 path keeps an f32 KV too, as the comparison with the CPU does)
    backend.kv_f16 = !f32_path && !std::env::args().any(|a| a == "--kv-f32");
    let mut model = Model::load(&model_path, backend, Options { kv_tokens: ctx, slots: 1, snapshots: 0 })?;
    model.backend.gpu.precompile();
    // (a pass's logits are one tensor: `--pass N` keeps them under a buffer's limit, 2 GiB, with a large vocabulary)
    if let Some(n) = std::env::args().skip_while(|a| a != "--pass").nth(1) {
        model.chunk = n.parse()?;
    }
    let vocab = model.cfg.vocab_size;
    let bos = if model.cfg.gemma().is_some() {
        tok.token_id("<bos>")
    } else if model.cfg.is_llama() {
        // (LLM-jp-4's is the other)
        tok.token_id("<|begin_of_text|>").or_else(|| tok.token_id("<|startoftext|>"))
    } else {
        None
    };
    // (llama-perplexity tokenizes with the BOS in front, which shifts the chunks by one token)
    if model.cfg.is_llama()
        && let Some(b) = bos
    {
        ids.insert(0, b);
    }
    let chunks = (ids.len() / ctx).min(max_chunks);
    eprintln!("{} tokens, {chunks} chunks of {ctx} on {}", ids.len(), model.backend.name());
    let first = ctx / 2;
    let rows: Vec<usize> = (first..ctx - 1).collect();
    let (mut nll, mut nll2, mut count) = (0f64, 0f64, 0usize);
    let t = Instant::now();
    for c in 0..chunks {
        let mut chunk = ids[c * ctx..(c + 1) * ctx].to_vec();
        // (Gemma 4 and Llama want their BOS first: llama-perplexity puts it in place of the chunk's
        // first token)
        if let Some(b) = bos {
            chunk[0] = b;
        }
        let chunk = &chunk[..];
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
        eprint!("[{}]{:.4} ", c + 1, (nll / count as f64).exp());
    }
    let mean = nll / count as f64;
    // (the standard error of the mean NLL, carried to the perplexity as llama.cpp does)
    let var = (nll2 / count as f64 - mean * mean).max(0.0) / (count as f64 - 1.0);
    let ppl = mean.exp();
    eprintln!();
    println!(
        "PPL = {ppl:.4} +/- {:.4} ({count} predictions, {:.1} s, {:.1} tok/s)",
        ppl * var.sqrt(),
        t.elapsed().as_secs_f64(),
        (chunks * ctx) as f64 / t.elapsed().as_secs_f64()
    );
    Ok(())
}
