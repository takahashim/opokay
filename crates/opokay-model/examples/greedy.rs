//! Greedy continuation of a raw text (no chat template) by the CPU reference, as JSON: the prompt's
//! ids, the ids chosen, and each step's log-probability of the chosen token and of the runner-up,
//! to compare with another engine's (llama.cpp's `/completion` with `n_probs`).
//!
//! `cargo run --release -p opokay-model --example greedy -- MODEL "TEXT" [N] [--ids 1,2,3]`
//! (`--ids` gives the prompt as token ids instead of text).

use std::time::Instant;

fn log_softmax_of(logits: &[f32], i: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&v| ((v - max) as f64).exp()).sum();
    logits[i] - max - sum.ln() as f32
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(args.first().expect("MODEL"));
    let ids_arg = args.iter().position(|a| a == "--ids").map(|i| args[i + 1].clone());
    let n: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(8);
    let tok = opokay_model::repl::tokenizer(&path)?;
    let prompt: Vec<u32> = match ids_arg {
        Some(s) => s.split(',').map(|v| v.trim().parse().expect("a token id")).collect(),
        None => tok.encode(args.get(1).expect("TEXT")),
    };
    let t0 = Instant::now();
    let mut model = opokay_model::Model::open(&path)?;
    eprintln!("[loaded in {:.1} s, {} MB of weights]", t0.elapsed().as_secs_f64(), model.weight_bytes() / 1_000_000);
    let mut st = model.new_state()?;
    let (mut out, mut steps) = (Vec::new(), Vec::new());
    let mut next = prompt.clone();
    for step in 0..n {
        let t = Instant::now();
        let f = model.forward(&mut st, &next, false, false)?;
        let l = &f.logits;
        let mut order: Vec<usize> = (0..l.len()).collect();
        order.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        let (top, second) = (order[0], order[1]);
        steps.push(serde_json::json!({
            "id": top, "logprob": log_softmax_of(l, top), "runner_up": second, "runner_up_logprob": log_softmax_of(l, second),
        }));
        eprintln!(
            "[step {step}: {} tokens in {:.1} s -> {top} {:?}]",
            next.len(),
            t.elapsed().as_secs_f64(),
            tok.decode(&[top as u32], false)
        );
        out.push(top as u32);
        next = vec![top as u32];
    }
    println!(
        "{}",
        serde_json::json!({ "prompt": prompt, "out": out, "text": tok.decode(&out, false), "steps": steps })
    );
    Ok(())
}
