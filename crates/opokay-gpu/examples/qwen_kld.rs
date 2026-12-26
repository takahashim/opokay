//! KL divergence of a model's next-token distributions from the ones in a `llama-perplexity
//! --kl-divergence-base` file (the "base"), with the statistics `llama-perplexity --kl-divergence`
//! prints. The chunks, their tokens and the scored rows (the second half of each chunk, as `qwen_ppl`) come from the base file, so the same tokens meet the same rows in both.
//!
//! The base is usually llama.cpp on the same GGUF (CPU for the least noise); the same statistics for
//! llama.cpp's own Vulkan run against that CPU base (`llama-perplexity --kl-divergence`) say how big a
//! difference two correct implementations still show.
//!
//! `cargo run --release -p opokay-gpu --example qwen_kld -- MODEL BASE.bin [--chunks N] [--text FILE] [--f32] [--gemm KIND] [--output q4|q8] [--kv-f32] [--pass N] [--cpu]`
//!
//! `--cpu`: the f32 CPU reference instead of the GPU (slow: Qwen4-35B-A3B prefills at 7-8 tok/s)
//!
//! `--text FILE`: also tokenize FILE and check that the base's tokens are what opokay's tokenizer gives.

use std::io::Read;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use opokay_core::Quant;
use opokay_gpu::{GemmKind, Gemv, GpuBackend, QwenGpu};
use opokay_model::{Backend, Cpu, EmbeddingRows, Model, Options, repl};

fn rd<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn mean_unc(sum: f64, sum2: f64, n: usize) -> (f64, f64) {
    let f = sum / n as f64;
    let df = sum2 / n as f64 - f * f;
    (f, if df > 0.0 && n > 10 { (df / (n as f64 - 1.0)).sqrt() } else { 0.0 })
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if q <= 0.0 {
        return sorted[0];
    }
    if q >= 1.0 {
        return sorted[sorted.len() - 1];
    }
    let p = q * (sorted.len() - 1) as f64;
    let ip = p as usize;
    let fr = p - ip as f64;
    (1.0 - fr) * sorted[ip] + fr * sorted[(ip + 1).min(sorted.len() - 1)]
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = std::path::PathBuf::from(args.next().context("MODEL")?);
    let base_path = args.next().context("BASE.bin")?;
    let (mut max_chunks, mut f32_path, mut gemm, mut output, mut text, mut pass, mut cpu) =
        (usize::MAX, false, None, None, None, None, false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--chunks" => max_chunks = args.next().context("--chunks N")?.parse()?,
            "--pass" => pass = Some(args.next().context("--pass N")?.parse::<usize>()?),
            "--text" => text = Some(args.next().context("--text FILE")?),
            "--cpu" => cpu = true,
            "--f32" => f32_path = true,
            "--kv-f32" => {}
            "--output" => output = Some(args.next().context("--output q4|q8")?.parse::<Quant>()?),
            "--gemm" => gemm = Some(args.next().context("--gemm KIND")?.parse::<GemmKind>()?),
            _ => bail!("unknown option {a}"),
        }
    }

    // the base file: "_logits_", n_ctx u32, n_vocab i32, n_chunk i32, the tokens (n_ctx * n_chunk i32),
    // then per chunk the rows ctx/2 .. ctx-2, each `nv = 2 * ((n_vocab + 1) / 2) + 4` u16: a f32 scale,
    // a f32 minimum, then the log-probabilities as `scale * q + min` (q = 0 below the minimum).
    let mut f = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(&base_path)?);
    if &rd::<8>(&mut f)? != b"_logits_" {
        bail!("{base_path} is not a llama.cpp log-probability file");
    }
    let n_ctx = u32::from_le_bytes(rd(&mut f)?) as usize;
    let n_vocab = i32::from_le_bytes(rd(&mut f)?) as usize;
    let n_chunk = i32::from_le_bytes(rd(&mut f)?) as usize;
    let mut tokens = vec![0u32; n_ctx * n_chunk];
    for t in tokens.iter_mut() {
        *t = i32::from_le_bytes(rd(&mut f)?) as u32;
    }
    let chunks = n_chunk.min(max_chunks);

    let tok = repl::tokenizer(&model_path)?;
    if let Some(file) = &text {
        let ids = tok.encode(&std::fs::read_to_string(file)?);
        let n = tokens.len().min(ids.len());
        let diff = (0..n).filter(|&i| tokens[i] != ids[i]).count();
        println!("tokenizer check: {n} tokens compared, {diff} differ (opokay has {} in all)", ids.len());
    }

    // (the BOS llama.cpp put first: Llama 3's, LLM-jp-4's, Gemma's; Qwen has none)
    let bos = ["<|begin_of_text|>", "<|startoftext|>", "<bos>"].iter().find_map(|b| tok.token_id(b));
    let bos = bos.filter(|b| tokens.first() == Some(b));

    let opts = Options { kv_tokens: n_ctx, slots: 1, snapshots: 0 };
    if cpu {
        let model = Model::load(&model_path, Cpu::with_embedding(EmbeddingRows::LikeGpu), opts)?;
        return kld(model, &tokens, bos, n_ctx, n_vocab, chunks, &mut f);
    }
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
    backend.kv_f16 = !f32_path && !std::env::args().any(|a| a == "--kv-f32");
    let mut model = Model::load(&model_path, backend, opts)?;
    model.backend.gpu.precompile();
    if let Some(n) = pass {
        model.chunk = n;
    }
    kld(model, &tokens, bos, n_ctx, n_vocab, chunks, &mut f)
}

fn kld<B: Backend>(
    mut model: Model<B>,
    tokens: &[u32],
    bos: Option<u32>,
    n_ctx: usize,
    n_vocab: usize,
    chunks: usize,
    f: &mut impl Read,
) -> Result<()> {
    let first = n_ctx / 2;
    let n_rows = n_ctx - 1 - first;
    let nv = 2 * n_vocab.div_ceil(2) + 4;
    let vocab = model.cfg.vocab_size;
    if vocab != n_vocab {
        bail!("vocabulary: the model has {vocab}, the base file {n_vocab}");
    }
    eprintln!("{chunks} chunks of {n_ctx}, {n_rows} rows each");

    let rows: Vec<usize> = (first..n_ctx - 1).collect();
    let mut buf = vec![0u8; n_rows * nv * 2];
    let mut base = vec![0f32; vocab];
    let mut kld_values: Vec<f64> = Vec::with_capacity(chunks * n_rows);
    let mut p_diff_values: Vec<f64> = Vec::with_capacity(chunks * n_rows);
    // sums: nll, nll2, nll_base, nll_base2, nll*nll_base, kld, kld2, p_diff, p_diff2, p_diff4
    let mut s = [0f64; 10];
    let (mut same_top, mut max_p_diff, mut count) = (0usize, 0f64, 0usize);
    let t = Instant::now();
    for c in 0..chunks {
        let mut chunk = tokens[c * n_ctx..(c + 1) * n_ctx].to_vec();
        // (a model with a BOS: llama-perplexity puts it over every chunk's first token, but the file
        // keeps the text's token there)
        if let Some(b) = bos {
            chunk[0] = b;
        }
        let mut st = model.new_state()?;
        let logits = model.forward_rows(&mut st, &chunk, &rows)?;
        model.free_state(st);
        f.read_exact(&mut buf)?;
        for (i, row) in logits.chunks(vocab).enumerate() {
            let raw = &buf[i * nv * 2..(i + 1) * nv * 2];
            let scale = f32::from_le_bytes(raw[0..4].try_into()?);
            let minlp = f32::from_le_bytes(raw[4..8].try_into()?);
            for (j, b) in base.iter_mut().enumerate() {
                let q = u16::from_le_bytes([raw[8 + 2 * j], raw[9 + 2 * j]]);
                *b = scale * q as f32 + minlp;
            }
            let target = chunk[rows[i] + 1] as usize;
            let (mut mx, mut imax) = (row[0], 0usize);
            for (j, &v) in row.iter().enumerate() {
                if v > mx {
                    mx = v;
                    imax = j;
                }
            }
            let lse = mx as f64 + row.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln();
            let nll = lse - row[target] as f64;
            let nll_base = -(base[target] as f64);
            let (mut kl, mut imax_b, mut pmax_b) = (0f64, 0usize, f32::NEG_INFINITY);
            for (j, &lb) in base.iter().enumerate() {
                if lb > pmax_b {
                    pmax_b = lb;
                    imax_b = j;
                }
                if lb > -16.0 {
                    kl += (lb as f64).exp() * (lb as f64 - (row[j] as f64 - lse));
                }
            }
            let p_diff = (-nll).exp() - (-nll_base).exp();
            s[0] += nll;
            s[1] += nll * nll;
            s[2] += nll_base;
            s[3] += nll_base * nll_base;
            s[4] += nll * nll_base;
            s[5] += kl;
            s[6] += kl * kl;
            s[7] += p_diff;
            s[8] += p_diff * p_diff;
            s[9] += p_diff.powi(4);
            max_p_diff = max_p_diff.max(p_diff.abs());
            same_top += (imax == imax_b) as usize;
            count += 1;
            kld_values.push(kl);
            p_diff_values.push(p_diff);
        }
        let kl = mean_unc(s[5], s[6], count);
        eprint!("[{}] KLD {:.5} ", c + 1, kl.0);
    }
    eprintln!();

    let n = count as f64;
    let ppl = mean_unc(s[0], s[1], count);
    let ppl_b = mean_unc(s[2], s[3], count);
    let cov = {
        let var = s[4] / n - (s[0] / n) * (s[2] / n);
        var / (n - 1.0)
    };
    let ratio = ppl.0 - ppl_b.0;
    let ratio_unc = (ppl.1 * ppl.1 + ppl_b.1 * ppl_b.1 - 2.0 * cov).max(0.0).sqrt();
    println!("====== Perplexity statistics ({count} predictions, {:.1} s) ======", t.elapsed().as_secs_f64());
    println!("Mean PPL(Q)                   : {:.6} ± {:.6}", ppl.0.exp(), ppl.0.exp() * ppl.1);
    println!("Mean PPL(base)                : {:.6} ± {:.6}", ppl_b.0.exp(), ppl_b.0.exp() * ppl_b.1);
    println!("Mean ln(PPL(Q)/PPL(base))     : {:.6} ± {:.6}", ratio, ratio_unc);
    println!("Mean PPL(Q)/PPL(base)         : {:.6}", ratio.exp());
    kld_values.sort_by(|a, b| a.total_cmp(b));
    let kl = mean_unc(s[5], s[6], count);
    println!("\n====== KL divergence statistics ======");
    println!("Mean    KLD: {:.6} ± {:.6}", kl.0, kl.1);
    for (name, q) in
        [("Maximum", 1.0), ("99.9%", 0.999), ("99.0%", 0.99), ("95.0%", 0.95), ("90.0%", 0.9), ("Median", 0.5)]
    {
        println!("{name:>7} KLD: {:.6}", percentile(&kld_values, q));
    }
    p_diff_values.sort_by(|a, b| a.total_cmp(b));
    let mse = mean_unc(s[8], s[9], count);
    let rms = mse.0.sqrt();
    println!("\n====== Token probability statistics ======");
    println!("Mean    Δp: {:.3} ± {:.3} %", 100.0 * s[7] / n, 100.0 * mean_unc(s[7], s[8], count).1);
    println!("Maximum Δp: {:.3} %", 100.0 * max_p_diff);
    println!("RMS Δp    : {:.3} ± {:.3} %", 100.0 * rms, 100.0 * 0.5 / rms * mse.1);
    let top = same_top as f64 / n;
    println!("Same top p: {:.3} ± {:.3} %", 100.0 * top, 100.0 * (top * (1.0 - top) / (n - 1.0)).sqrt());
    Ok(())
}
