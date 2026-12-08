//! `opokay imatrix`: an importance matrix for the K-quantizers (`opokay convert --imatrix`,
//! `llama-quantize --imatrix`) from a model run on a text, as `llama-imatrix` makes it: the text in chunks
//! of `--ctx` tokens, each run as a sequence of its own, and for every weight the mean square of the values
//! each column of its input met. The model runs on the f32 CPU backend.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Args;
use opokay_core::imatrix::{Imatrix, Sums};
use opokay_model::{Cpu, Model, Options};

#[derive(Args, Clone)]
pub struct ImatrixArgs {
    /// The model: a Hugging Face checkpoint directory (the matrix is named for the GGUF file
    /// `opokay convert` makes of it) or a GGUF file.
    pub model: PathBuf,
    /// The text to run it on (UTF-8).
    pub text: PathBuf,
    /// The file to write (it must not exist).
    #[arg(short, long)]
    pub out: PathBuf,
    /// Tokens per chunk.
    #[arg(long, default_value_t = 512)]
    pub ctx: usize,
    /// Stop after this many chunks.
    #[arg(long)]
    pub chunks: Option<usize>,
}

pub fn run(args: &ImatrixArgs) -> Result<()> {
    ensure!(args.ctx >= 8, "a chunk of at least 8 tokens");
    ensure!(!args.out.exists(), "{} exists; this does not replace a file", args.out.display());
    let tok = opokay_model::repl::tokenizer(&args.model)?;
    let text = std::fs::read_to_string(&args.text).with_context(|| format!("reading {}", args.text.display()))?;
    // (a model whose chunks begin with a token of their own, as Llama 3's do)
    let bos = Some(tok.encode("<|begin_of_text|>")).filter(|v| v.len() == 1).map(|v| v[0]);
    let body = tok.encode(&text);
    let step = args.ctx - usize::from(bos.is_some());
    let mut chunks: Vec<Vec<u32>> = body
        .chunks(step)
        .filter(|c| c.len() == step)
        .map(|c| bos.into_iter().chain(c.iter().copied()).collect())
        .collect();
    if let Some(n) = args.chunks {
        chunks.truncate(n);
    }
    ensure!(
        !chunks.is_empty(),
        "{} gives {} tokens, fewer than one chunk of {}",
        args.text.display(),
        body.len(),
        args.ctx
    );
    eprintln!("[{} tokens in {} chunks of {}]", body.len(), chunks.len(), args.ctx);

    let started = Instant::now();
    let opts = Options { kv_tokens: args.ctx.next_multiple_of(opokay_core::PAGE) * 2, slots: 1, snapshots: 0 };
    let mut model = Model::load(&args.model, Cpu::collecting_imatrix(), opts)?;
    eprintln!("[loaded in {:.1} s]", started.elapsed().as_secs_f64());

    let mut total: BTreeMap<String, Sums> = BTreeMap::new();
    for (i, chunk) in chunks.iter().enumerate() {
        let t = Instant::now();
        let mut st = model.new_state()?;
        // (every row's logits: the output matrix is multiplied with each position's hidden state)
        model.forward(&mut st, chunk, true, false)?;
        model.free_state(st);
        for (name, s) in model.backend.take_imatrix() {
            let Some(name) = gguf_name(&name, &args.model) else { continue };
            let e = total.entry(name).or_insert_with(|| Sums { sum2: vec![0.0; s.sum2.len()], rows: 0 });
            e.sum2.iter_mut().zip(&s.sum2).for_each(|(a, b)| *a += b);
            e.rows += s.rows;
        }
        eprintln!("[chunk {}/{} in {:.1} s]", i + 1, chunks.len(), t.elapsed().as_secs_f64());
    }
    let m = Imatrix::from_sums(total, chunks.len());
    m.save(&args.out, &args.text.display().to_string(), args.ctx)?;
    eprintln!("[wrote {} tensors to {} in {:.1} s]", m.len(), args.out.display(), started.elapsed().as_secs_f64());
    Ok(())
}

/// The GGUF name a matrix of the model is known by in an importance matrix.
fn gguf_name(name: &str, model: &std::path::Path) -> Option<String> {
    if model.is_dir() { crate::convert::gguf_name(name).ok().flatten() } else { Some(name.to_string()) }
}
