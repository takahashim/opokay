//! Whether a request's tokens are the same alone and among others on the engine (their
//! prompts read between its steps, their rows in its passes): `cargo run --release -p
//! yaxen-backend-gpu --example engine_rows -- MODEL [N]`.
use std::sync::mpsc::channel;

use yaxen_backend_gpu::{GpuBackend, QwenGpu};
use yaxen_model::Quant;
use yaxen_qwen35::engine::{Engine, Event, Request};
use yaxen_qwen35::{Model, Options, SamplerConfig};

fn run(e: &mut Engine<QwenGpu>, reqs: Vec<Request>) -> Vec<Vec<u32>> {
    let (tx, rx) = channel();
    let n = reqs.len();
    for (i, r) in reqs.into_iter().enumerate() {
        let tx = tx.clone();
        e.submit(r, Box::new(move |ev| tx.send((i, ev)).is_ok()));
    }
    let mut out = vec![Vec::new(); n];
    while e.busy() {
        e.step().unwrap();
        for (i, ev) in rx.try_iter() {
            if let Event::Token(t) = ev {
                out[i].push(t);
            }
        }
    }
    out
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(&args[0]);
    let n: usize = args.get(1).map_or(300, |v| v.parse().unwrap());
    let mut m = Model::load(
        &path,
        QwenGpu::new(GpuBackend::new()?, Quant::Auto),
        Options { kv_tokens: 16384, slots: 3, snapshots: 0 },
    )?;
    m.enable_two_stage_head()?;
    let mut e = Engine::new(m, 3);
    let prompt = |len: usize, s: u32| -> Vec<u32> { (0..len as u32).map(|i| 1000 + (i * 7 + s) % 5000).collect() };
    let sampler = SamplerConfig { temperature: 0.7, top_p: 0.8, top_k: 20, seed: 0, ..SamplerConfig::default() };
    let req = |p: Vec<u32>, max_new: usize| Request {
        prompt: p,
        sampler: sampler.clone(),
        max_new,
        stop: vec![],
        keep: None,
    };
    let x = prompt(1162, 0);
    let alone = run(&mut e, vec![req(x.clone(), n)]).remove(0);
    // (X first, then two longer prompts read while X generates, and generating beside it)
    let mut others = vec![req(prompt(2800, 5), n / 2), req(prompt(2200, 9), n)];
    // (with `crowd`: more requests than slots, queued, their pages freed and taken again)
    if args.iter().any(|a| a == "--crowd") {
        for j in 0..6u32 {
            others.push(req(prompt(1500 + 400 * j as usize, 20 + j), n / 3 + 40 * j as usize));
        }
    }
    let mut all = others;
    all.insert(if args.iter().any(|a| a == "--late") { 4 } else { 0 }, req(x.clone(), n));
    let pos = all.iter().position(|r| r.prompt == x).unwrap();
    let together = run(&mut e, all).remove(pos);
    let same = alone.iter().zip(&together).take_while(|(a, b)| a == b).count();
    println!("{} tokens alone, {} together, the same for the first {same}", alone.len(), together.len());
    let again = run(&mut e, vec![req(x, n)]).remove(0);
    println!("alone again: the same for the first {}", alone.iter().zip(&again).take_while(|(a, b)| a == b).count());
    Ok(())
}
