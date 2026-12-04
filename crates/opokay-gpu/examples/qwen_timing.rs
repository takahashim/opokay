//! Times a qwen35 prefill and decode on the GPU, and prints the greedy continuation of a
//! short prompt so that the output can be eyeballed.
//!
//! `cargo run --release -p opokay-gpu --example qwen_timing -- MODEL [TOKENS] [--f32] [--gemm KIND] [--output q4] [--kv-f32] [--two-stage] [--sync-chunks] [--rows N,M,..] [--steps N]`
//!
//! By default the matrices keep a GGUF file's format (a checkpoint's bf16 becomes Q8) and
//! the device's tuned kernels run; `--f32` keeps bf16 and runs the f32 GEMM and GEMV, as
//! the comparison with the CPU reference does.

use std::time::Instant;

use opokay_core::Quant;
use opokay_gpu::{GemmKind, Gemv, GpuBackend, QwenGpu};
use opokay_model::{Model, Options, QwenOps};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let f32_path = args.iter().any(|a| a == "--f32");
    let gemm: Option<GemmKind> = args.iter().position(|a| a == "--gemm").map(|i| args[i + 1].parse().unwrap());
    let output: Option<Quant> = args.iter().position(|a| a == "--output").map(|i| args[i + 1].parse().unwrap());
    let mut pos = args
        .iter()
        .enumerate()
        .filter(|(i, a)| {
            !a.starts_with("--")
                && (*i == 0 || !["--gemm", "--output", "--rows", "--steps"].contains(&args[i - 1].as_str()))
        })
        .map(|(_, a)| a);
    let path = std::path::PathBuf::from(pos.next().expect("model directory or GGUF file"));
    let n: usize = pos.next().map_or(256, |s| s.parse().unwrap());

    let mut gpu = GpuBackend::new().unwrap();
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
    let t = Instant::now();
    let mut backend = QwenGpu::new(gpu, quant);
    backend.output_quant = output;
    // (the f32 path keeps an f32 KV too, as the comparison with the CPU does)
    backend.kv_f16 = !f32_path && !std::env::args().any(|a| a == "--kv-f32");
    // (room for the decode steps and the `--rows` passes after the prompt, 16 of each)
    let rows_after: usize = args
        .iter()
        .position(|a| a == "--rows")
        .map_or(0, |i| args[i + 1].split(',').map(|r| r.parse::<usize>().unwrap()).sum());
    let kv_tokens = n.max(1024) + 64 + 16 * rows_after;
    let mut model = Model::load(&path, backend, Options { kv_tokens, slots: 1, snapshots: 0 }).unwrap();
    if args.iter().any(|a| a == "--two-stage") {
        model.enable_two_stage_head().unwrap();
    }
    model.backend.gpu.precompile();
    eprintln!(
        "{} on {}: {} MB of matrices in the file, loaded in {:.1} s",
        path.display(),
        model.backend.name(),
        model.weight_bytes() / 1_000_000,
        t.elapsed().as_secs_f64()
    );

    let ids: Vec<u32> = (0..n as u32).map(|i| 1000 + i * 7 % 5000).collect();
    // (a first pass warms the kernels and buffers up)
    model.generate(&ids[..16], 2).unwrap();
    let mut st = model.new_state().unwrap();
    let t = Instant::now();
    // (`--sync-chunks`: one call, so one sync, per chunk; `OPOKAY_PROFILE=2` times at most
    // 2048 dispatches between syncs, about two chunks)
    let mut logits = if args.iter().any(|a| a == "--sync-chunks") {
        let mut l = Vec::new();
        for c in ids.chunks(model.chunk) {
            l = model.forward(&mut st, c, false, false).unwrap().logits;
        }
        l
    } else {
        model.forward(&mut st, &ids, false, false).unwrap().logits
    };
    let pre = t.elapsed().as_secs_f64();
    // (`--steps N`: the decode steps to time; 0 leaves a profile with the prefill alone)
    let steps: usize = args.iter().position(|a| a == "--steps").map_or(16, |i| args[i + 1].parse().unwrap());
    let t = Instant::now();
    for _ in 0..steps {
        let next = opokay_model::argmax(&logits);
        logits = model.forward(&mut st, &[next], false, false).unwrap().logits;
    }
    let dec = t.elapsed().as_secs_f64() / steps.max(1) as f64;
    // (`--rows N,M,..`: passes of that many rows after the prompt, as a verification of drafts
    // takes, against one row)
    if let Some(i) = args.iter().position(|a| a == "--rows") {
        for rows in args[i + 1].split(',').map(|r| r.parse::<usize>().unwrap()) {
            let t = Instant::now();
            for _ in 0..steps {
                let ids: Vec<u32> = (0..rows as u32).map(|j| 1000 + j * 13 % 4000).collect();
                model.forward(&mut st, &ids, true, false).unwrap();
            }
            let pass = t.elapsed().as_secs_f64() / steps as f64;
            println!("pass of {rows} rows: {:.1} ms ({:.2} of one row's)", pass * 1e3, pass / dec);
        }
    }
    model.free_state(st);
    println!(
        "prefill {n} tokens: {pre:.2} s ({:.1} tok/s), decode: {:.1} ms/token ({:.1} tok/s)",
        n as f64 / pre,
        dec * 1e3,
        1.0 / dec
    );
}
