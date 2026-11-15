//! qwen35 on the GPU against the f32 CPU reference (`yaxen_qwen35::Cpu`), with the GPU's
//! f32 kernels throughout (bf16 matrices kept as they are, f32 GEMM and GEMV). Needs a GPU
//! and a model: `YAXEN_QWEN35` (an HF directory or a GGUF file), by default Qwen3.5-0.8B
//! from the HF cache.
//!
//! `cargo test --release -p yaxen-backend-gpu --test qwen_vs_cpu -- --ignored --nocapture`

use std::path::PathBuf;

use yaxen_backend_gpu::{GemmKind, Gemv, GpuBackend, QwenGpu};
use yaxen_model::Quant;
use yaxen_qwen35::{Cpu, Model, Options, QwenOps, argmax};

fn model_path() -> Option<PathBuf> {
    match std::env::var("YAXEN_QWEN35") {
        Ok(p) => Some(PathBuf::from(p)),
        Err(_) => yaxen_model::hub::snapshot("Qwen/Qwen3.5-0.8B").ok(),
    }
}

/// `|a - b| / |b|` over the whole tensor.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn models() -> Option<(Model<QwenGpu>, Model<Cpu>, bool)> {
    let path = model_path()?;
    let gguf = !path.is_dir();
    let gpu = GpuBackend::new().unwrap();
    gpu.set_gemm(GemmKind::F32);
    let mut gpu = gpu;
    gpu.set_gemv(Gemv::F32);
    // (a checkpoint stays bf16; a GGUF file keeps its blocks)
    let quant = if gguf { Quant::Auto } else { Quant::Bf16 };
    let opts = Options { kv_tokens: 1024, slots: 2 };
    let g = Model::load(&path, QwenGpu::new(gpu, quant), opts).unwrap();
    let c = Model::load(&path, Cpu::new(), opts).unwrap();
    eprintln!("{} on {}", path.display(), g.backend.name());
    Some((g, c, gguf))
}

fn prompt(n: usize) -> Vec<u32> {
    (0..n).map(|i| (i * 7919 % 50000) as u32 + 100).collect()
}

#[test]
#[ignore]
fn gpu_matches_cpu() {
    let Some((mut g, mut c, gguf)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    // (a GGUF file's embedding table goes to bf16 on the GPU: looser)
    let tol = if gguf { 2e-2 } else { 1e-4 };
    let vocab = c.cfg.vocab_size;

    // One pass of 40 rows: every layer's input and every row's logits.
    let ids = prompt(40);
    let (mut sg, mut sc) = (g.new_state().unwrap(), c.new_state().unwrap());
    let fg = g.forward(&mut sg, &ids, true, true).unwrap();
    let fc = c.forward(&mut sc, &ids, true, true).unwrap();
    g.free_state(sg);
    c.free_state(sc);
    let mut worst = 0f64;
    let mut line = String::new();
    for (i, (a, b)) in fg.hidden.iter().zip(&fc.hidden).enumerate() {
        let e = rel(a, b);
        worst = worst.max(e);
        if i % 4 == 0 || i + 1 == fg.hidden.len() || e > tol {
            line += &format!(" {i}:{e:.1e}");
        }
    }
    eprintln!("hidden states, rel err by layer:{line}");
    let el = rel(&fg.logits, &fc.logits);
    let agree = fg.logits.chunks(vocab).zip(fc.logits.chunks(vocab)).filter(|(a, b)| argmax(a) == argmax(b)).count();
    eprintln!("logits rel err {el:.2e}, argmax agrees at {agree}/{}", ids.len());
    assert!(worst < tol && el < tol, "hidden {worst:.2e}, logits {el:.2e}");
    if !gguf {
        assert_eq!(agree, ids.len());
    }

    // In pieces that cross a KV page (128 positions), then decoding.
    let ids = prompt(300);
    let (mut sg, mut sc) = (g.new_state().unwrap(), c.new_state().unwrap());
    for (from, to) in [(0, 1), (1, 130), (130, 300)] {
        let a = g.forward(&mut sg, &ids[from..to], false, false).unwrap().logits;
        let b = c.forward(&mut sc, &ids[from..to], false, false).unwrap().logits;
        let e = rel(&a, &b);
        eprintln!("piece {from}..{to}: logits rel err {e:.2e}");
        assert!(e < tol, "piece {from}..{to}: {e:.2e}");
    }
    let mut tok = 1000;
    for step in 0..4 {
        let a = g.forward(&mut sg, &[tok], false, false).unwrap().logits;
        let b = c.forward(&mut sc, &[tok], false, false).unwrap().logits;
        let e = rel(&a, &b);
        eprintln!("decode {step}: logits rel err {e:.2e}");
        assert!(e < tol, "decode {step}: {e:.2e}");
        tok = argmax(&b);
    }
    g.free_state(sg);
    c.free_state(sc);

    // Greedy.
    let ids = prompt(20);
    let (a, b) = (g.generate(&ids, 16).unwrap(), c.generate(&ids, 16).unwrap());
    let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    eprintln!("greedy agrees for {same}/16 tokens");
    if !gguf {
        assert_eq!(a, b);
    }
}

/// Two sequences in one pass (two runs with their own state slots and pages) give what each
/// gives alone.
#[test]
#[ignore]
fn two_sequences_in_one_pass_match_alone() {
    let Some((mut g, _, _)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let (a, b) = (prompt(37), prompt(90)[50..].to_vec());
    let alone = |g: &mut Model<QwenGpu>, ids: &[u32]| {
        let mut st = g.new_state().unwrap();
        let f = g.forward(&mut st, ids, false, false).unwrap();
        g.free_state(st);
        f.logits
    };
    let (la, lb) = (alone(&mut g, &a), alone(&mut g, &b));
    let (mut s1, mut s2) = (g.new_state().unwrap(), g.new_state().unwrap());
    let both = g.forward_batch(&mut [(&mut s1, &a[..]), (&mut s2, &b[..])]).unwrap();
    g.free_state(s1);
    g.free_state(s2);
    let (ea, eb) = (rel(&both[0], &la), rel(&both[1], &lb));
    eprintln!("together vs alone: {ea:.2e}, {eb:.2e}");
    assert!(ea < 1e-5 && eb < 1e-5);
}
