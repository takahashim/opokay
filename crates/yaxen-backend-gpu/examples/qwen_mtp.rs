//! How often the MTP head's draft is the token the model then picks (greedy), and what a
//! step of each costs: the main model decodes as usual, and at every step the head drafts
//! the token after the next one.
//!
//! `cargo run --release -p yaxen-backend-gpu --example qwen_mtp -- MODEL MTP.safetensors [N]`

use std::time::Instant;

use yaxen_backend_gpu::{GpuBackend, QwenGpu};
use yaxen_model::Quant;
use yaxen_qwen35::chat::{ChatOptions, Message, render};
use yaxen_qwen35::{Model, Options, argmax, repl};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (model_path, mtp_path) = (std::path::PathBuf::from(&args[0]), std::path::PathBuf::from(&args[1]));
    let n: usize = args.get(2).map_or(200, |s| s.parse().unwrap());
    let tok = repl::tokenizer(&model_path)?;
    let gpu = QwenGpu::new(GpuBackend::new()?, Quant::Auto);
    let mut model = Model::load(&model_path, gpu, Options { kv_tokens: 4096, slots: 1, snapshots: 0 })?;
    model.load_mtp(&mtp_path)?;
    model.backend.gpu.precompile();
    let stop = tok.token_id("<|im_end|>");
    let prompts = [
        "東京の特徴を三つ、簡潔に挙げてください。",
        "Write a Python function that returns the n-th Fibonacci number, with a short explanation.",
        "日本の四季について、それぞれ二文ずつ説明してください。",
        "Explain the difference between TCP and UDP in a few paragraphs.",
    ];
    let opts = ChatOptions { enable_thinking: false, ..Default::default() };
    let (mut all_hit, mut all_n) = (0, 0);
    for p in prompts {
        let ids = tok.encode(&render(&[Message::user(p)], &opts)?);
        let mut st = model.new_state()?;
        let (logits, h) = model.forward_hidden(&mut st, &ids, &[ids.len() - 1])?;
        let mut next = argmax(&logits);
        // The head over the prompt: (h_p, x_{p+1}) at p + 1, the last pair with the token just picked.
        let mut pairs: Vec<u32> = ids[1..].to_vec();
        pairs.push(next);
        let (mut draft, _) = model.mtp(&st, &h, &pairs, 1)?;
        let (mut hit, mut steps, mut t_main, mut t_mtp) = (0, 0, 0f64, 0f64);
        let mut out = vec![next];
        while out.len() < n && Some(next) != stop {
            let guess = argmax(&draft);
            let t = Instant::now();
            let (logits, h) = model.forward_hidden(&mut st, &[next], &[0])?;
            t_main += t.elapsed().as_secs_f64();
            next = argmax(&logits);
            hit += (guess == next) as usize;
            steps += 1;
            out.push(next);
            let t = Instant::now();
            draft = model.mtp(&st, &h, &[next], st.pos)?.0;
            t_mtp += t.elapsed().as_secs_f64();
        }
        model.free_state(st);
        println!(
            "{:>3}/{:<3} drafts right ({:.0}%), main {:.1} ms, head {:.1} ms per step: {}",
            hit,
            steps,
            100.0 * hit as f64 / steps.max(1) as f64,
            1e3 * t_main / steps.max(1) as f64,
            1e3 * t_mtp / steps.max(1) as f64,
            tok.decode(&out, true).chars().take(40).collect::<String>().replace('\n', " ")
        );
        (all_hit, all_n) = (all_hit + hit, all_n + steps);
    }
    println!("all: {all_hit}/{all_n} ({:.0}%)", 100.0 * all_hit as f64 / all_n.max(1) as f64);
    Ok(())
}
