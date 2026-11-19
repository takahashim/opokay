//! A prompt read while another request generates, with its pieces in the generating one's
//! passes (`Engine::mix`) and in passes of their own, alternately: how long the prompt takes,
//! how many tokens the other makes meanwhile, and whether its tokens are the same.
//!
//! `cargo run --release -p yaxen-backend-gpu --example engine_mix -- MODEL TEXT [PROMPT_TOKENS] [ROUNDS] [--mtp]`
//! (TEXT: a plain text file the prompts are cut from; `--mtp`: the model's GGUF has the head.)
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::time::Instant;

use yaxen_backend_gpu::{GpuBackend, QwenGpu};
use yaxen_model::Quant;
use yaxen_qwen35::chat::{ChatOptions, Message, render};
use yaxen_qwen35::engine::{Engine, Event, Request};
use yaxen_qwen35::{Model, Options, SamplerConfig, repl};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(&args[0]);
    let text = std::fs::read_to_string(&args[1])?;
    let num = |i: usize, d: usize| args.get(i).filter(|a| !a.starts_with("--")).map_or(d, |s| s.parse().unwrap());
    let (long, rounds) = (num(2, 8000), num(3, 2));
    let tok = repl::tokenizer(&path)?;
    let mut m = Model::load(
        &path,
        QwenGpu::new(GpuBackend::new()?, Quant::Auto),
        Options { kv_tokens: 32768, slots: 2, snapshots: 0 },
    )?;
    if args.iter().any(|a| a == "--mtp") {
        m.load_mtp_as(&path, None)?;
    }
    m.enable_two_stage_head()?;
    m.backend.gpu.precompile();
    let mut e = Engine::new(m, 2);
    let ids = tok.encode(&text);
    let opts = ChatOptions { enable_thinking: false, ..Default::default() };
    // (A: a short passage to go on with at length; B: a long one read meanwhile)
    let a_text = tok.decode(&ids[..600], false);
    let a = tok.encode(&render(
        &[Message::user(format!("次の文章の続きを、同じ文体で長く書いてください。\n\n{a_text}"))],
        &opts,
    )?);
    let b_text = tok.decode(&ids[1000..1000 + long], false);
    let b = tok.encode(&render(&[Message::user(format!("次の文章を要約してください。\n\n{b_text}"))], &opts)?);
    let req = |p: &Vec<u32>, n: usize| Request {
        prompt: p.clone(),
        sampler: SamplerConfig::greedy(),
        max_new: n,
        stop: vec![],
        keep: None,
    };
    println!("A: {} prompt tokens, B: {} prompt tokens", a.len(), b.len());
    let mut first: Option<Vec<u32>> = None;
    for r in 0..2 * rounds {
        e.mix = r % 2 == 0;
        e.mixed_passes = 0;
        let (tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (txa, sa) = (tx.clone(), stop.clone());
        e.submit(req(&a, 100_000), Box::new(move |ev| txa.send((0, ev)).is_ok() && !sa.load(Ordering::Relaxed)));
        let mut a_out = Vec::new();
        let mut b_done = false;
        let pump = |e: &mut Engine<QwenGpu>, a_out: &mut Vec<u32>, b_done: &mut bool| -> anyhow::Result<()> {
            e.step()?;
            for (i, ev) in rx.try_iter() {
                match (i, ev) {
                    (0, Event::Token(t)) => a_out.push(t),
                    (1, Event::Done { .. }) => *b_done = true,
                    _ => {}
                }
            }
            Ok(())
        };
        // (A generates for a while first)
        while a_out.len() < 16 {
            pump(&mut e, &mut a_out, &mut b_done)?;
        }
        let txb = tx.clone();
        e.submit(req(&b, 1), Box::new(move |ev| txb.send((1, ev)).is_ok()));
        let (t, n0) = (Instant::now(), a_out.len());
        while !b_done {
            pump(&mut e, &mut a_out, &mut b_done)?;
        }
        let secs = t.elapsed().as_secs_f64();
        let a_toks = a_out.len() - n0;
        // (A goes on alone for a bit)
        let (t2, n1) = (Instant::now(), a_out.len());
        while a_out.len() < n1 + 64 {
            pump(&mut e, &mut a_out, &mut b_done)?;
        }
        let alone = (a_out.len() - n1) as f64 / t2.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        while e.busy() {
            pump(&mut e, &mut a_out, &mut b_done)?;
        }
        let same = match &first {
            None => {
                first = Some(a_out.clone());
                a_out.len()
            }
            Some(f) => f.iter().zip(&a_out).take_while(|(x, y)| x == y).count(),
        };
        println!(
            "mix {:5}: B's prompt in {secs:6.2} s ({:6.1} tok/s), A made {a_toks} tokens meanwhile; {} passes with a \
             piece; then A alone {alone:.2} tok/s; A's first {same} tokens as in the first run",
            e.mix,
            b.len() as f64 / secs,
            e.mixed_passes,
        );
    }
    Ok(())
}
