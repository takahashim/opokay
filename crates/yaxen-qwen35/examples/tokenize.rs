//! Tokenizes the JSON-lines on stdin (`{"text": ...}` per line) and prints `{"ids": [...]}` per line,
//! for comparing with HF: `cargo run --release -p yaxen-qwen35 --example tokenize -- DIR_OR_GGUF < in > out`.

use std::io::{BufRead, Write};
use std::path::Path;

use yaxen_qwen35::Tokenizer;

fn main() {
    let path = std::env::args().nth(1).expect("an HF directory with tokenizer.json, or a GGUF file");
    let path = Path::new(&path);
    let tok = if path.is_dir() {
        Tokenizer::from_hf_json(&std::fs::read_to_string(path.join("tokenizer.json")).unwrap()).unwrap()
    } else {
        Tokenizer::from_gguf(&yaxen_model::gguf::Gguf::open(path).unwrap()).unwrap()
    };
    let out = std::io::stdout();
    let mut out = std::io::BufWriter::new(out.lock());
    for line in std::io::stdin().lock().lines() {
        let v: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let ids = tok.encode(v["text"].as_str().unwrap());
        writeln!(out, "{}", serde_json::json!({ "ids": ids })).unwrap();
    }
}
