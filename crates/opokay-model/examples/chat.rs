//! Chat with a Qwen3.5 / Qwen3.8 model on the CPU (f32 reference: slow, meant for small models).
//! `cargo run --release -p opokay-model --example chat -- MODEL [options] [PROMPT]`; the options
//! are those of `opokay_model::repl`.

use std::time::Instant;

use opokay_model::engine::Engine;
use opokay_model::{Model, repl};

fn main() -> anyhow::Result<()> {
    let args = repl::Args::parse(std::env::args().skip(1), &[])?;
    let tok = repl::tokenizer(&args.model)?;
    let t = Instant::now();
    let model = Model::open(&args.model)?;
    eprintln!("[loaded in {:.1} s]", t.elapsed().as_secs_f64());
    repl::run(&mut Engine::new(model, 1), &tok, &args)
}
