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

/// The GPU's memory in use and in all (bytes) as the amdgpu driver counts it: GTT (system
/// memory the GPU maps, about 31 GiB here) and VRAM (the carve-out), over every process.
/// `None` without the driver's counters (another driver or system).
fn gpu_memory() -> Option<(u64, u64)> {
    let read = |dev: &std::path::Path, f: &str| -> Option<u64> {
        std::fs::read_to_string(dev.join(format!("mem_info_{f}"))).ok()?.trim().parse().ok()
    };
    let (mut used, mut total) = (0, 0);
    for e in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let dev = e.path().join("device");
        let name = e.file_name();
        // (cardN, not its connectors cardN-DP-1 ...)
        if !name.to_string_lossy().strip_prefix("card").is_some_and(|n| n.chars().all(|c| c.is_ascii_digit())) {
            continue;
        }
        if let (Some(gu), Some(gt), Some(vu), Some(vt)) =
            (read(&dev, "gtt_used"), read(&dev, "gtt_total"), read(&dev, "vram_used"), read(&dev, "vram_total"))
        {
            used += gu + vu;
            total += gt + vt;
        }
    }
    (total > 0).then_some((used, total))
}

/// What a pass's temporary buffers may add after loading (27B: about 0.6 GiB over a summary
/// in 512-row passes with the MTP head, HISTORY 8.65), with room to spare.
const PASS_MARGIN: u64 = 3 << 29;

/// Warns when what this process has made on the GPU (the weights, the KV cache, the state
/// slots: all allocated by the time the model is loaded), with room for a pass's temporaries
/// and what other processes held before loading (`before`), is more than the GPU's memory.
/// The driver commits buffers as they are first used, so a run can start and later stall or
/// fail when the KV cache fills.
fn warn_on_gpu_memory(a: &LoadArgs, before: u64) {
    let Some((_, total)) = gpu_memory() else { return };
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let made = GpuBackend::live_bytes();
    let need = made + PASS_MARGIN + before;
    if need > total {
        eprintln!(
            "[warning: this needs more GPU memory than there is: {:.1} GiB of buffers (weights, KV cache, state) \
             + {:.1} for passes + {:.1} held by other processes, of {:.1} GiB (GTT and VRAM). \
             A smaller --kv-tokens (now {}) or fewer --slots / --snapshots (now {} / {}) need less]",
            gib(made),
            gib(PASS_MARGIN),
            gib(before),
            gib(total),
            a.kv_tokens,
            a.slots,
            a.snapshots
        );
    }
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
        // (what other processes hold on the GPU before this one allocates)
        let before = gpu_memory().map_or(0, |(used, _)| used);
        let mut backend = QwenGpu::new(GpuBackend::new()?, Quant::Auto);
        backend.output_quant = a.output_quant;
        backend.kv_f16 = !a.kv_f32;
        let model = Model::load(&a.model, backend, opts)?;
        model.backend.gpu.precompile();
        let e = engine(a, model, t)?;
        warn_on_gpu_memory(a, before);
        f.run(e)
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
