//! Loading a model on the chosen backend, and running a closure on it (the backends are
//! different types, and the code over them is generic).

use std::time::Instant;

use anyhow::Result;
use opokay_core::Quant;
use opokay_gpu::{GpuBackend, QwenGpu};
use opokay_model::engine::Engine;
use opokay_model::{Backend, Cpu, Model, Options, repl};

use crate::LoadArgs;

/// What runs on a loaded model (an engine over it), whichever the backend.
pub trait OnModel {
    type Out;
    fn run<B: Backend>(self, engine: Engine<B>) -> Result<Self::Out>;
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

/// The GPU's memory a process should keep within, and what it is called.
fn gpu_total() -> Option<(u64, &'static str)> {
    match gpu_memory() {
        Some((_, total)) => Some((total, "GTT and VRAM")),
        None => GpuBackend::memory_budget().map(|total| (total, "Metal's recommended working set")),
    }
}

/// Room kept beyond what a KV cache sized by [`fit_kv`] is counted to take: the state slots,
/// the output head's copy, the MTP layer.
const FIT_SLACK: u64 = 1 << 30;

/// The tokens of a KV cache that fits, when `want` tokens (`bytes` of a number of tokens,
/// which grows with it) with the weights (`weights` bytes), a pass's temporaries and what
/// other processes hold (`before`) would be more than `total` bytes: the largest multiple of
/// 1024 that does, or `None` when `want` fits already or not even 2048 tokens do (the warning
/// then says so).
fn fit_kv(want: usize, bytes: impl Fn(usize) -> u64, weights: u64, total: u64, before: u64) -> Option<usize> {
    let fixed = weights + PASS_MARGIN + before;
    if fixed + bytes(want) <= total {
        return None;
    }
    let free = total.checked_sub(fixed + FIT_SLACK)?;
    (2..want.div_ceil(1024)).rev().map(|k| k * 1024).find(|&kv| bytes(kv) <= free)
}

/// `a` with `--kv-tokens` filled in by [`fit_kv`] when it was not given and the default
/// cache would not fit in the GPU's memory with the model's weights (the file's size).
fn with_fitted_kv(a: &LoadArgs, before: u64) -> LoadArgs {
    let mut a = a.clone();
    if a.kv_tokens.is_some() || a.model.is_dir() {
        return a;
    }
    let kv_bytes = Model::<QwenGpu>::kv_bytes(&a.model, !a.kv_f32, QwenGpu::window_kv_default(), a.slots + a.snapshots);
    let (Some((total, _)), Ok(file), Ok(kv_bytes)) = (gpu_total(), std::fs::metadata(&a.model), kv_bytes) else {
        return a;
    };
    if let Some(kv) = fit_kv(a.kv(), |kv| kv_bytes.of(kv), file.len(), total, before) {
        eprintln!(
            "[the default KV cache of {} tokens would not fit in the GPU's memory with the weights: {kv} tokens \
             (--kv-tokens to choose)]",
            a.kv()
        );
        a.kv_tokens = Some(kv);
    }
    a
}

/// What a pass's temporary buffers may add after loading (27B: about 0.6 GiB over a summary
/// in 512-row passes with the MTP head, HISTORY 8.65), with room to spare.
const PASS_MARGIN: u64 = 3 << 29;

/// Warns when what this process has made on the GPU (the weights, the KV cache, the state
/// slots: all allocated by the time the model is loaded), with room for a pass's temporaries
/// and what other processes held before loading (`before`), is more than the GPU's memory.
/// The driver commits buffers as they are first used, so a run can start and later stall or
/// fail when the KV cache fills.
/// On macOS, Metal's recommended working set stands for the GPU's memory (what other
/// processes hold is not counted: `before` is 0).
fn warn_on_gpu_memory(a: &LoadArgs, before: u64) {
    let Some((total, what)) = gpu_total() else { return };
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let made = GpuBackend::live_bytes();
    let need = made + PASS_MARGIN + before;
    if need > total {
        eprintln!(
            "[warning: this needs more GPU memory than there is: {:.1} GiB of buffers (weights, KV cache, state) \
             + {:.1} for passes + {:.1} held by other processes, of {:.1} GiB ({}). \
             A smaller --kv-tokens (now {}) or fewer --slots / --snapshots (now {} / {}) need less]",
            gib(made),
            gib(PASS_MARGIN),
            gib(before),
            gib(total),
            what,
            a.kv(),
            a.slots,
            a.snapshots
        );
    }
}

fn engine<B: Backend>(a: &LoadArgs, mut model: Model<B>, t: Instant) -> Result<Engine<B>> {
    if let Some(mtp) = &a.mtp {
        // (an EAGLE-3 head is faster so and its drafts are kept as often, HISTORY 8.141)
        let q4k = a.mtp_q4k || (!a.cpu && !a.mtp_q8 && opokay_model::is_eagle3(mtp));
        model.load_mtp_as(mtp, q4k.then_some(opokay_core::ggml::GgmlType::Q4K))?;
    }
    if !a.cpu && !a.exact_head {
        if model.two_stage_head_fits() {
            model.enable_two_stage_head()?;
        } else {
            eprintln!("[the output matrix's rows are not whole blocks of 256: exact logits (as --exact-head)]");
        }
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
    e.policy.drafts = a.drafts;
    e.policy.adaptive = !a.fixed_drafts;
    e.policy.sampled = !a.argmax_drafts;
    e.policy.context_drafts = a.context_drafts;
    e.mix = match a.mix {
        crate::Mix::Auto => !e.model.is_moe(),
        crate::Mix::On => true,
        crate::Mix::Off => false,
    };
    Ok(e)
}

pub fn with_model<F: OnModel>(a: &LoadArgs, f: F) -> Result<F::Out> {
    let opts = Options { kv_tokens: a.kv(), slots: a.slots, snapshots: a.snapshots };
    let t = Instant::now();
    if a.cpu {
        let model = Model::load_with(&a.model, Cpu::new(), opts, a.lora.as_deref())?;
        f.run(engine(a, model, t)?)
    } else {
        // (what other processes hold on the GPU before this one allocates)
        let before = gpu_memory().map_or(0, |(used, _)| used);
        let a = &with_fitted_kv(a, before);
        let opts = Options { kv_tokens: a.kv(), ..opts };
        let mut backend = QwenGpu::new(GpuBackend::new()?, Quant::Auto);
        backend.output_quant = a.output_quant;
        backend.kv_f16 = !a.kv_f32;
        let model = Model::load_with(&a.model, backend, opts, a.lora.as_deref())?;
        model.backend.gpu.precompile();
        let e = engine(a, model, t)?;
        warn_on_gpu_memory(a, before);
        f.run(e)
    }
}

pub fn chat(load: &LoadArgs, args: &repl::Args, file: Option<&std::path::Path>) -> Result<()> {
    struct Chat<'a>(&'a repl::Args, opokay_model::Tokenizer);
    impl OnModel for Chat<'_> {
        type Out = ();
        fn run<B: Backend>(self, mut engine: Engine<B>) -> Result<()> {
            repl::run(&mut engine, &self.1, self.0)
        }
    }
    let tok = repl::tokenizer(&load.model)?;
    // (the chat loop runs one conversation)
    let mut load = LoadArgs { slots: 1, ..load.clone() };
    let mut args_file;
    let args = match file {
        None => args,
        Some(f) => {
            let (system, tokens) = file_system(f, args.system.as_deref(), &tok)?;
            let need = (tokens + CHAT_ROOM).div_ceil(1024) * 1024;
            match load.kv_tokens {
                Some(kv) => anyhow::ensure!(
                    kv >= need,
                    "{} is {tokens} tokens: --kv-tokens {kv} leaves no room for the conversation (it needs {need})",
                    f.display()
                ),
                None => load.kv_tokens = Some(need.max(load.kv())),
            }
            eprintln!("[{}: {tokens} tokens in the system prompt, the KV cache {} tokens]", f.display(), load.kv());
            args_file = repl::Args { system: Some(system), ..args.clone() };
            if !args.max_new_given {
                args_file.max_new = 2048;
            }
            &args_file
        }
    };
    with_model(&load, Chat(args, tok))
}

/// The KV cache's room for a conversation about a file beyond the file (`chat --file`).
const CHAT_ROOM: usize = 8192;

/// The system prompt of a conversation about the document `path` (opened as `summarize` opens
/// it: an EPUB's chapters, a PDF's pages or its OCR text, a title from `titles.tsv`), after
/// `system` if given, and its tokens.
pub fn file_system(
    path: &std::path::Path,
    system: Option<&str>,
    tok: &opokay_model::Tokenizer,
) -> Result<(String, usize)> {
    let doc = crate::doc::open(path)?;
    let text = crate::summarize::split(&doc.sections, usize::MAX / 4, &|s| s.len())
        .into_iter()
        .map(|p| p.text)
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut s = String::new();
    if let Some(sys) = system {
        s.push_str(sys);
        s.push_str("\n\n");
    }
    s.push_str(&format!(
        "以下は文書「{}」です。この文書について、ユーザーの質問に答えてください。文書に書かれていることに基づいて答え、\
         根拠になる箇所 (章、節、ページ) を示してください。文書に書かれていないことを述べるときは、推測や一般的な知識で\
         あることを明示してください。\n\n---\n{text}",
        doc.title
    ));
    let tokens = tok.encode(&s).len();
    Ok((s, tokens))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn a_kv_cache_that_fits_is_left_alone() {
        // 9B: 16 full layers x 2 x 1024 x 2 bytes per token, 5.4 GiB of weights, 32.3 GiB
        assert_eq!(fit_kv(32768, |kv| kv as u64 * 131_072, 5 * GIB + GIB / 2, 32 * GIB + GIB / 3, 0), None);
    }

    #[test]
    fn gemma_31b_gets_a_cache_that_fits_with_its_weights() {
        // 60 layers x 2 x 4096 x 2 bytes = 983,040 bytes a token; 17.65 GB of weights
        let (per_token, weights, total) = (983_040u64, 17_651_001_568u64, 34_680_000_000u64);
        let kv = fit_kv(32768, |kv| kv as u64 * per_token, weights, total, 100_000_000).unwrap();
        assert_eq!(kv % 1024, 0);
        assert!((8192..32768).contains(&kv), "{kv}");
        // what it takes, the weights and the margins fit, and one more step would not (the slack)
        assert!(weights + kv as u64 * per_token + PASS_MARGIN + 100_000_000 + FIT_SLACK <= total);
        assert!(weights + (kv as u64 + 1024) * per_token + PASS_MARGIN + 100_000_000 + FIT_SLACK > total);
    }

    #[test]
    fn nothing_is_chosen_when_not_even_a_small_cache_fits() {
        let bytes = |kv: usize| kv as u64 * 983_040;
        assert_eq!(fit_kv(32768, bytes, 33 * GIB, 32 * GIB, 0), None);
        // (2048 tokens of 31B's would fit in 2 GiB, but the slack leaves less than that)
        assert_eq!(fit_kv(32768, bytes, 30 * GIB, 32 * GIB, 0), None);
    }

    #[test]
    fn a_window_arena_counts_up_to_its_pages() {
        // Gemma 4 31B with its sliding-window layers apart: 10 layers of 2 x 2048 x 2 bytes
        // a token, 50 of 2 x 4096 x 2 a position in an arena of 128 pages.
        let b = opokay_model::KvBytes { per_token: 10 * 8192, window: (50 * 16384, 128) };
        assert_eq!(b.of(1024), 1024 * (10 * 8192 + 50 * 16384));
        assert_eq!(b.of(32768), 32768 * 10 * 8192 + 128 * 128 * 50 * 16384);
        let (weights, total) = (17_651_001_568u64, 34_680_000_000u64);
        // (16.1 GB at 32768 tokens: with the weights and the margins it does not fit; a
        // cache with fewer pages than the arena's has all its tokens there, each layer as
        // wide as its own heads: more tokens than at 983,040 bytes each)
        let kv = fit_kv(32768, |kv| b.of(kv), weights, total, 0).unwrap();
        assert!(weights + b.of(kv) + PASS_MARGIN + FIT_SLACK <= total);
        assert!(weights + b.of(kv + 1024) + PASS_MARGIN + FIT_SLACK > total);
        let uniform = fit_kv(32768, |kv| kv as u64 * 983_040, weights, total, 0).unwrap();
        assert!(kv > uniform, "{kv} against {uniform}");
    }
}
