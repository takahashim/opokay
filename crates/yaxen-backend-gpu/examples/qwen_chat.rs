//! Chat with a Qwen3.5 / Qwen3.8 model on the GPU.
//! `cargo run --release -p yaxen-backend-gpu --example qwen_chat -- MODEL [options] [PROMPT]`;
//! the options are those of `yaxen_qwen35::repl`, and `--f32` (bf16 matrices, f32 kernels).

use std::time::Instant;

use yaxen_backend_gpu::{GemmKind, Gemv, GpuBackend, QwenGpu};
use yaxen_model::Quant;
use yaxen_qwen35::{Model, Options, QwenOps, repl};

fn main() -> anyhow::Result<()> {
    let args = repl::Args::parse(std::env::args().skip(1), &["--f32"])?;
    let tok = repl::tokenizer(&args.model)?;
    let mut gpu = GpuBackend::new()?;
    let quant = if args.rest.iter().any(|a| a == "--f32") {
        gpu.set_gemm(GemmKind::F32);
        gpu.set_gemv(Gemv::F32);
        Quant::Bf16
    } else {
        Quant::Auto
    };
    let t = Instant::now();
    let mut model =
        Model::load(&args.model, QwenGpu::new(gpu, quant), Options { kv_tokens: 16384, slots: 1, snapshots: 2 })?;
    model.backend.gpu.precompile();
    eprintln!("[{} loaded in {:.1} s]", model.backend.name(), t.elapsed().as_secs_f64());
    repl::run(&mut model, &tok, &args)
}
