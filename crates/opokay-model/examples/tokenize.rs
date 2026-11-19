//! The token ids of texts (one per line of stdin), as JSON arrays, one per line: to compare
//! the tokenizer with another's.
//!
//! `cargo run --release -p opokay-model --example tokenize -- MODEL < texts.jsonl` (each line a
//! JSON string)

use std::io::BufRead;

fn main() -> anyhow::Result<()> {
    let path = std::path::PathBuf::from(std::env::args().nth(1).expect("MODEL"));
    let tok = opokay_model::repl::tokenizer(&path)?;
    for line in std::io::stdin().lock().lines() {
        let text: String = serde_json::from_str(&line?)?;
        println!("{}", serde_json::to_string(&tok.encode(&text))?);
    }
    Ok(())
}
