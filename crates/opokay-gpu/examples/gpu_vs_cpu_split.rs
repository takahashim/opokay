//! `gpu_matches_cpu` of `tests/qwen_vs_cpu.rs` for a model too large to hold on the CPU and
//! the GPU at once (Gemma 4 31B: the CPU's copy of the weights is 41 GB, the GPU's 17.6 GB, of
//! 60 GiB): the CPU run writes what the test compares to a file, then the GPU run reads it.
//!
//! `cargo run --release -p opokay-gpu --example gpu_vs_cpu_split -- MODEL cpu OUT`
//! `cargo run --release -p opokay-gpu --example gpu_vs_cpu_split -- MODEL gpu OUT [--tuned] [--kv-f16]`
//!
//! Without `--tuned` the GPU runs its f32 kernels with an f32 KV cache, as the test does; with
//! it, its default (int8) kernels, which round their inputs.

use std::io::{Read, Write};

use anyhow::{Context, Result, ensure};
use opokay_core::Quant;
use opokay_gpu::{GemmKind, Gemv, GpuBackend, QwenGpu};
use opokay_model::{Backend, Cpu, EmbeddingRows, Model, Options};

fn prompt(n: usize) -> Vec<u32> {
    (0..n).map(|i| (i * 7919 % 50000) as u32 + 100).collect()
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

/// What one model gives: the traced pass, the pieces, the decode steps and the greedy tokens.
#[derive(Default)]
struct Run {
    hidden: Vec<Vec<f32>>,
    logits40: Vec<f32>,
    pieces: Vec<Vec<f32>>,
    decode: Vec<Vec<f32>>,
    /// The tokens fed to the decode steps (the CPU's argmaxes).
    decode_tokens: Vec<u32>,
    greedy: Vec<u32>,
}

/// Runs the test's steps. `follow`: the decode tokens to feed (the CPU's), else this model's own.
fn run<B: Backend>(m: &mut Model<B>, follow: Option<&[u32]>) -> Result<Run> {
    let mut r = Run::default();
    let ids = prompt(40);
    let mut st = m.new_state()?;
    let f = m.forward(&mut st, &ids, true, true)?;
    m.free_state(st);
    r.hidden = f.hidden;
    r.logits40 = f.logits;
    eprintln!("40-row pass done");
    let ids = prompt(300);
    let mut st = m.new_state()?;
    for (from, to) in [(0, 1), (1, 130), (130, 300)] {
        r.pieces.push(m.forward(&mut st, &ids[from..to], false, false)?.logits);
        eprintln!("piece {from}..{to} done");
    }
    let mut tok = 1000;
    for step in 0..4 {
        if let Some(t) = follow {
            tok = t[step];
        }
        r.decode_tokens.push(tok);
        let l = m.forward(&mut st, &[tok], false, false)?.logits;
        tok = argmax(&l);
        r.decode.push(l);
        eprintln!("decode {step} done");
    }
    m.free_state(st);
    r.greedy = m.generate(&prompt(20), 16)?;
    eprintln!("greedy done");
    Ok(r)
}

fn put(w: &mut impl Write, v: &[f32]) -> Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    w.write_all(bytemuck::cast_slice(v))?;
    Ok(())
}

fn get(r: &mut impl Read) -> Result<Vec<f32>> {
    let mut n = [0u8; 8];
    r.read_exact(&mut n)?;
    let n = u64::from_le_bytes(n) as usize;
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes)?;
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn ids_as_f32(v: &[u32]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(args.first().context("MODEL")?);
    let which = args.get(1).context("cpu or gpu")?.as_str();
    let out = args.get(2).context("OUT")?;
    let opts = Options { kv_tokens: 2048, slots: 2, snapshots: 2 };
    match which {
        "cpu" => {
            // (the GPU keeps an embedding table that is not Q4_K as bf16: the CPU rounds its rows the same)
            let mut c = Model::load(&path, Cpu::with_embedding(EmbeddingRows::LikeGpu), opts)?;
            let r = run(&mut c, None)?;
            let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
            put(&mut w, &[r.hidden.len() as f32])?;
            for h in &r.hidden {
                put(&mut w, h)?;
            }
            put(&mut w, &r.logits40)?;
            for p in r.pieces.iter().chain(&r.decode) {
                put(&mut w, p)?;
            }
            put(&mut w, &ids_as_f32(&r.decode_tokens))?;
            put(&mut w, &ids_as_f32(&r.greedy))?;
            w.flush()?;
            eprintln!("written to {out}");
        }
        "gpu" => {
            let tuned = args.iter().any(|a| a == "--tuned");
            let kv_f16 = args.iter().any(|a| a == "--kv-f16");
            let mut gpu = GpuBackend::new()?;
            if !tuned {
                gpu.set_gemm(GemmKind::F32);
                gpu.set_gemv(Gemv::F32);
            }
            let mut b = QwenGpu::new(gpu, Quant::Auto);
            b.kv_f16 = kv_f16 || tuned;
            let mut g = Model::load(&path, b, opts)?;
            let mut rd = std::io::BufReader::new(std::fs::File::open(out)?);
            let layers = get(&mut rd)?[0] as usize;
            let mut want = Run::default();
            for _ in 0..layers {
                want.hidden.push(get(&mut rd)?);
            }
            want.logits40 = get(&mut rd)?;
            for _ in 0..3 {
                want.pieces.push(get(&mut rd)?);
            }
            for _ in 0..4 {
                want.decode.push(get(&mut rd)?);
            }
            want.decode_tokens = get(&mut rd)?.into_iter().map(|x| x as u32).collect();
            want.greedy = get(&mut rd)?.into_iter().map(|x| x as u32).collect();
            let got = run(&mut g, Some(&want.decode_tokens))?;
            ensure!(got.hidden.len() == want.hidden.len(), "layer counts differ");
            let vocab = want.logits40.len() / 40;
            let mut line = String::new();
            let mut worst = (0usize, 0f64);
            for (i, (a, b)) in got.hidden.iter().zip(&want.hidden).enumerate() {
                let e = rel(a, b);
                if e > worst.1 || e.is_nan() {
                    worst = (i, e);
                }
                if i % 4 == 0 || i + 1 == got.hidden.len() {
                    line += &format!(" {i}:{e:.1e}");
                }
            }
            println!("hidden states, rel err by layer:{line}");
            println!("worst hidden: layer {} at {:.2e}", worst.0, worst.1);
            let agree = got
                .logits40
                .chunks(vocab)
                .zip(want.logits40.chunks(vocab))
                .filter(|(a, b)| argmax(a) == argmax(b))
                .count();
            println!("logits rel err {:.2e}, argmax agrees at {agree}/40", rel(&got.logits40, &want.logits40));
            for (i, (a, b)) in got.pieces.iter().zip(&want.pieces).enumerate() {
                println!("piece {i}: logits rel err {:.2e}, argmax {} vs {}", rel(a, b), argmax(a), argmax(b));
            }
            for (i, (a, b)) in got.decode.iter().zip(&want.decode).enumerate() {
                println!("decode {i}: logits rel err {:.2e}, argmax {} vs {}", rel(a, b), argmax(a), argmax(b));
            }
            let same = got.greedy.iter().zip(&want.greedy).take_while(|(x, y)| x == y).count();
            println!("greedy agrees for {same}/16 tokens");
        }
        _ => anyhow::bail!("cpu or gpu"),
    }
    Ok(())
}
