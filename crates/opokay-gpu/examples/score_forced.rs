//! The log probability the model gives each token of a sequence after the ones before it
//! (teacher forced), one `index logprob` line per scored token on stdout: to compare with
//! another implementation's probabilities of the same tokens (`llama-server`'s `n_probs`).
//!
//! `cargo run --release -p opokay-gpu --example score_forced -- MODEL IDS.json START [--f32] [--cpu]`
//!
//! `IDS.json` is an array of token ids (the BOS first, if the model wants one); the tokens
//! from index `START` on are scored. `--f32`: the GPU's f32 kernels and KV cache.

use anyhow::{Context, Result};
use opokay_core::Quant;
use opokay_gpu::{GemmKind, Gemv, GpuBackend, QwenGpu};
use opokay_model::{Backend, Cpu, EmbeddingRows, Model, Options};

fn score<B: Backend>(mut m: Model<B>, ids: &[u32], start: usize) -> Result<()> {
    let vocab = m.cfg.vocab_size;
    let rows: Vec<usize> = (start - 1..ids.len() - 1).collect();
    let mut st = m.new_state()?;
    let logits = m.forward_rows(&mut st, ids, &rows)?;
    m.free_state(st);
    for (i, row) in logits.chunks(vocab).enumerate() {
        let target = ids[rows[i] + 1] as usize;
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = mx + row.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
        println!("{} {:.6}", rows[i] + 1, row[target] as f64 - lse);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(args.first().context("MODEL")?);
    let ids: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(args.get(1).context("IDS.json")?)?)?;
    let start: usize = args.get(2).context("START")?.parse()?;
    anyhow::ensure!((1..ids.len()).contains(&start), "START must be inside the sequence");
    let opts = Options { kv_tokens: ids.len() + 64, slots: 1, snapshots: 0 };
    if args.iter().any(|a| a == "--cpu") {
        // (the rows rounded as the GPU's are)
        return score(Model::load(&path, Cpu::with_embedding(EmbeddingRows::LikeGpu), opts)?, &ids, start);
    }
    let f32_path = args.iter().any(|a| a == "--f32");
    let mut gpu = GpuBackend::new()?;
    if f32_path {
        gpu.set_gemm(GemmKind::F32);
        gpu.set_gemv(Gemv::F32);
    }
    let mut b = QwenGpu::new(gpu, Quant::Auto);
    b.kv_f16 = !f32_path;
    score(Model::load(&path, b, opts)?, &ids, start)
}
