//! Loading a model on the chosen backend, and running a closure on it (the backends are
//! different types, and the code over them is generic).

use std::time::Instant;

use anyhow::Result;
use yaxen_backend_gpu::{GpuBackend, QwenGpu};
use yaxen_model::Quant;
use yaxen_qwen35::{Cpu, Model, Options, QwenOps, repl};

use crate::LoadArgs;

/// What runs on a loaded model, whichever the backend.
pub trait OnModel {
    type Out;
    fn run<B: QwenOps>(self, model: Model<B>) -> Result<Self::Out>;
}

pub fn with_model<F: OnModel>(a: &LoadArgs, f: F) -> Result<F::Out> {
    let opts = Options { kv_tokens: a.kv_tokens, slots: a.slots, snapshots: a.snapshots };
    let t = Instant::now();
    if a.cpu {
        let model = Model::load(&a.model, Cpu::new(), opts)?;
        eprintln!("[{} loaded in {:.1} s]", model.backend.name(), t.elapsed().as_secs_f64());
        f.run(model)
    } else {
        let model = Model::load(&a.model, QwenGpu::new(GpuBackend::new()?, Quant::Auto), opts)?;
        model.backend.gpu.precompile();
        eprintln!("[{} loaded in {:.1} s]", model.backend.name(), t.elapsed().as_secs_f64());
        f.run(model)
    }
}

pub fn chat(load: &LoadArgs, args: &repl::Args) -> Result<()> {
    struct Chat<'a>(&'a repl::Args, yaxen_qwen35::Tokenizer);
    impl OnModel for Chat<'_> {
        type Out = ();
        fn run<B: QwenOps>(self, mut model: Model<B>) -> Result<()> {
            repl::run(&mut model, &self.1, self.0)
        }
    }
    let tok = repl::tokenizer(&load.model)?;
    // (the chat loop runs one conversation)
    let load = LoadArgs { slots: 1, ..load.clone() };
    with_model(&load, Chat(args, tok))
}
