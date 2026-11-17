//! The most likely next tokens after a prompt of token ids (a JSON array in a file), with
//! their probabilities, on the GPU or the CPU reference (`--cpu`): to compare with another
//! implementation's.
//!
//! `cargo run --release -p yaxen-backend-gpu --example top_probs -- MODEL IDS.json [--cpu] [--f32]`

use yaxen_backend_gpu::{GemmKind, Gemv, GpuBackend, QwenGpu};
use yaxen_model::Quant;
use yaxen_qwen35::{Cpu, Model, Options, QwenOps};

fn top<B: QwenOps>(mut m: Model<B>, ids: &[u32]) -> Vec<(u32, f32)> {
    let mut st = m.new_state().unwrap();
    let l = m.forward(&mut st, ids, false, false).unwrap().logits;
    let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = l.iter().map(|&v| ((v - mx) as f64).exp()).sum();
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
    idx[..10].iter().map(|&i| (i as u32, (((l[i] - mx) as f64).exp() / z) as f32)).collect()
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(&args[0]);
    let ids: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(&args[1])?)?;
    let opts = Options { kv_tokens: ids.len() + 64, slots: 1, snapshots: 0 };
    let out = if args.iter().any(|a| a == "--cpu") {
        top(Model::load(&path, Cpu::new(), opts)?, &ids)
    } else {
        let mut gpu = GpuBackend::new()?;
        if args.iter().any(|a| a == "--f32") {
            gpu.set_gemm(GemmKind::F32);
            gpu.set_gemv(Gemv::F32);
        }
        let mut b = QwenGpu::new(gpu, Quant::Auto);
        b.kv_f16 = !args.iter().any(|a| a == "--f32");
        top(Model::load(&path, b, opts)?, &ids)
    };
    let tok = yaxen_qwen35::repl::tokenizer(&path)?;
    for (id, p) in out {
        println!("{id:>7} {p:.5} {:?}", tok.decode(&[id], false));
    }
    Ok(())
}
