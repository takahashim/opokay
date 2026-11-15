//! Chat with a Qwen3.5 / Qwen3.8 model on the CPU (f32 reference: slow, meant for small models).
//!
//! ```text
//! cargo run --release -p yaxen-qwen35 --example chat -- MODEL [options] [PROMPT]
//!   MODEL    an HF checkpoint directory, or a GGUF file (its own tokenizer is used)
//!   PROMPT   one question; without it, turns are read from stdin
//!   --system TEXT       system prompt
//!   --think             let the model think first (default: off)
//!   --greedy            temperature 0
//!   --temp T --top-k K --top-p P --min-p P --presence-penalty X --repetition-penalty X --seed N
//!   -n N                at most N new tokens per turn (default 512)
//! ```

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use yaxen_qwen35::chat::{ChatOptions, Message, render};
use yaxen_qwen35::{Model, Sampler, SamplerConfig, StreamDecoder, Tokenizer};

fn main() {
    let mut args = std::env::args().skip(1);
    let model_path = PathBuf::from(args.next().expect("MODEL"));
    let (mut system, mut prompt, mut think, mut max_new) = (None, None, false, 512usize);
    let mut cfg = SamplerConfig::default();
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--system" => system = Some(val()),
            "--think" => think = true,
            "--greedy" => cfg = SamplerConfig { seed: cfg.seed, ..SamplerConfig::greedy() },
            "--temp" => cfg.temperature = val().parse().unwrap(),
            "--top-k" => cfg.top_k = val().parse().unwrap(),
            "--top-p" => cfg.top_p = val().parse().unwrap(),
            "--min-p" => cfg.min_p = val().parse().unwrap(),
            "--presence-penalty" => cfg.presence_penalty = val().parse().unwrap(),
            "--repetition-penalty" => cfg.repetition_penalty = val().parse().unwrap(),
            "--seed" => cfg.seed = val().parse().unwrap(),
            "-n" => max_new = val().parse().unwrap(),
            _ if a.starts_with("--") => panic!("unknown option {a}"),
            _ => prompt = Some(a),
        }
    }
    let tok = if model_path.is_dir() {
        Tokenizer::from_hf_json(&std::fs::read_to_string(model_path.join("tokenizer.json")).unwrap()).unwrap()
    } else {
        Tokenizer::from_gguf(&yaxen_model::gguf::Gguf::open(&model_path).unwrap()).unwrap()
    };
    let t = Instant::now();
    let mut model = Model::open(&model_path).unwrap();
    eprintln!("[loaded in {:.1} s]", t.elapsed().as_secs_f64());
    let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tok.token_id(s)).collect();
    let opts = ChatOptions { enable_thinking: think, ..Default::default() };
    let mut sampler = Sampler::new(cfg);
    let mut messages: Vec<Message> = system.map(Message::system).into_iter().collect();

    let turns: Box<dyn Iterator<Item = String>> = match prompt {
        Some(p) => Box::new(std::iter::once(p)),
        None => Box::new(std::io::stdin().lock().lines().map_while(Result::ok).filter(|l| !l.trim().is_empty())),
    };
    for user in turns {
        messages.push(Message::user(user));
        let ids = tok.encode(&render(&messages, &opts).unwrap());
        let mut st = model.new_state().unwrap();
        let start = Instant::now();
        let mut f = model.forward(&mut st, &ids, false, false).unwrap();
        let prefill = start.elapsed().as_secs_f64();
        let (mut out, mut dec) = (Vec::<u32>::new(), StreamDecoder::new());
        let gen_start = Instant::now();
        while out.len() < max_new {
            let next = sampler.sample(&f.logits[f.logits.len() - model.cfg.vocab_size..], &out);
            if stops.contains(&next) {
                break;
            }
            out.push(next);
            print!("{}", dec.push(&tok, next, false));
            std::io::stdout().flush().unwrap();
            f = model.forward(&mut st, &[next], false, false).unwrap();
        }
        println!("{}", dec.finish());
        model.free_state(st);
        let secs = gen_start.elapsed().as_secs_f64();
        eprintln!(
            "[prompt {} tokens in {prefill:.1} s; {} new tokens, {:.1} tok/s]",
            ids.len(),
            out.len(),
            out.len() as f64 / secs.max(1e-9)
        );
        // Keep the reply (and its thinking, if any) for the next turn.
        let text = tok.decode(&out, true);
        let reply = match text.split_once("</think>") {
            Some((r, c)) => Message::assistant(c.trim()).with_reasoning(r.trim()),
            None => Message::assistant(text.trim()),
        };
        messages.push(reply);
    }
}
