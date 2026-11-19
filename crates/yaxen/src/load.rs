//! Loading a model on the chosen backend, and running a closure on it (the backends are
//! different types, and the code over them is generic).

use std::time::Instant;

use anyhow::Result;
use yaxen_backend_gpu::{GpuBackend, QwenGpu};
use yaxen_model::Quant;
use yaxen_qwen35::engine::Engine;
use yaxen_qwen35::{Cpu, Model, Options, QwenOps, repl};

use crate::LoadArgs;

/// What runs on a loaded model (an engine over it), whichever the backend.
pub trait OnModel {
    type Out;
    fn run<B: QwenOps>(self, engine: Engine<B>) -> Result<Self::Out>;
}

fn engine<B: QwenOps>(a: &LoadArgs, mut model: Model<B>, t: Instant) -> Result<Engine<B>> {
    if let Some(mtp) = &a.mtp {
        model.load_mtp_as(mtp, a.mtp_q4k.then_some(yaxen_model::ggml::GgmlType::Q4K))?;
    }
    if !a.cpu && !a.exact_head {
        model.enable_two_stage_head()?;
    }
    eprintln!(
        "[{} loaded in {:.1} s{}]",
        model.backend.name(),
        t.elapsed().as_secs_f64(),
        if model.has_mtp() {
            format!(
                ", MTP drafts up to {}, a draft costs {:.2} of a step, rounds of up to {} sequences",
                a.drafts,
                model.draft_cost(),
                model.spec_seqs()
            )
        } else {
            String::new()
        }
    );
    let mut e = Engine::new(model, a.slots);
    e.drafts = a.drafts;
    e.adaptive = !a.fixed_drafts;
    e.sampled_drafts = !a.argmax_drafts;
    e.context_drafts = a.context_drafts;
    e.mix = match a.mix {
        crate::Mix::Auto => !e.model.is_moe(),
        crate::Mix::On => true,
        crate::Mix::Off => false,
    };
    Ok(e)
}

pub fn with_model<F: OnModel>(a: &LoadArgs, f: F) -> Result<F::Out> {
    let opts = Options { kv_tokens: a.kv_tokens, slots: a.slots, snapshots: a.snapshots };
    let t = Instant::now();
    if a.cpu {
        let model = Model::load(&a.model, Cpu::new(), opts)?;
        f.run(engine(a, model, t)?)
    } else {
        let mut backend = QwenGpu::new(GpuBackend::new()?, Quant::Auto);
        backend.output_quant = a.output_quant;
        backend.kv_f16 = !a.kv_f32;
        let model = Model::load(&a.model, backend, opts)?;
        model.backend.gpu.precompile();
        f.run(engine(a, model, t)?)
    }
}

pub fn chat(load: &LoadArgs, args: &repl::Args) -> Result<()> {
    struct Chat<'a>(&'a repl::Args, yaxen_qwen35::Tokenizer);
    impl OnModel for Chat<'_> {
        type Out = ();
        fn run<B: QwenOps>(self, mut engine: Engine<B>) -> Result<()> {
            repl::run(&mut engine, &self.1, self.0)
        }
    }
    let tok = repl::tokenizer(&load.model)?;
    // (the chat loop runs one conversation)
    let load = LoadArgs { slots: 1, ..load.clone() };
    with_model(&load, Chat(args, tok))
}
