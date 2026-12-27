//! Prints digests of the exact bits of the GPU's logits for the ways a model is fed (a prompt in
//! one pass and in pieces, decoding, two sequences in a pass, a verification rolled back, a
//! snapshot resumed, and with a draft head its rounds) and what the drafts are taken to cost, so that a refactoring can be checked to
//! change nothing. (`examples/bits` of opokay-model is the CPU's.)
//!
//! `cargo run --release -p opokay-gpu --example gpu_bits -- MODEL [--mtp HEAD] [--kv-f32] [--no-matrices]`

use opokay_core::Quant;
use opokay_gpu::{GpuBackend, QwenGpu};
use opokay_model::{Draft, Model, Options, Speculate, argmax};

fn digest(v: &[f32]) -> u64 {
    // FNV-1a over the bits.
    v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

struct Greedy;

impl Speculate for Greedy {
    fn draft(&mut self, logits: &[f32]) -> Draft {
        println!("draft {:016x}", digest(logits));
        Draft::one_hot(argmax(logits))
    }

    fn choose(&mut self, logits: &[f32], draft: Option<&Draft>) -> (u32, bool) {
        println!("verified {:016x}", digest(logits));
        let t = argmax(logits);
        (t, draft.is_some_and(|d| d.token == t))
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |f: &str| args.iter().any(|a| a == f);
    let mut backend = QwenGpu::new(GpuBackend::new()?, Quant::Auto);
    backend.kv_f16 = !has("--kv-f32");
    backend.coop_attention = !has("--no-matrices");
    let opts = Options { kv_tokens: 8192, slots: 2, snapshots: 2 };
    let mut m = Model::load(std::path::Path::new(&args[0]), backend, opts)?;
    if let Some(i) = args.iter().position(|a| a == "--mtp") {
        m.load_mtp(std::path::Path::new(&args[i + 1]))?;
    }
    println!("costs {} {} {} moe {}", m.draft_cost(), m.row_cost(), m.mtp_feed_cost(), m.is_moe());
    let vocab = m.cfg.vocab_size;
    let ids: Vec<u32> = (0..2600).map(|i| ((i * 7919 % 50000) as u32 + 100) % vocab as u32).collect();

    let mut st = m.new_state()?;
    println!("all rows {:016x}", digest(&m.forward(&mut st, &ids[..40], true, false)?.logits));
    // In pieces (across a KV page at 128, and past where Qwen4's indexer starts to choose), then decoding.
    let mut st2 = m.new_state()?;
    for (from, to) in [(0, 1), (1, 130), (130, 700), (700, 2590)] {
        println!("piece {from}..{to} {:016x}", digest(&m.forward(&mut st2, &ids[from..to], false, false)?.logits));
    }
    for &t in &ids[2590..2594] {
        println!("decode {:016x}", digest(&m.forward(&mut st2, &[t], false, false)?.logits));
    }
    for (a, b) in [(1, 1), (3, 2), (30, 20)] {
        let out = m.forward_batch(&mut [(&mut st, &ids[40..40 + a]), (&mut st2, &ids[60..60 + b])])?;
        println!("two of {a} and {b} rows {:016x} {:016x}", digest(&out[0]), digest(&out[1]));
    }
    m.free_state(st2);
    println!("verify {:016x}", digest(&m.verify(&mut st, &ids[200..205])?.0));
    m.rollback(&mut st, 5, 2);
    println!("rolled back {:016x}", digest(&m.forward(&mut st, &ids[300..301], false, false)?.logits));
    m.free_state(st);
    // (a snapshot, whose sequence goes on: the slot and the last KV page are copied)
    let mut st = m.new_state()?;
    m.forward(&mut st, &ids[..150], false, false)?;
    let kept = m.snapshot(&st)?;
    m.forward(&mut st, &ids[500..520], false, false)?;
    let mut st2 = m.resume(&ids[..160])?;
    println!("snapshot {kept}, resumed at {}", st2.pos);
    let from = st2.pos;
    println!("resumed {:016x}", digest(&m.forward(&mut st2, &ids[from..160], false, false)?.logits));
    m.free_state(st);
    m.free_state(st2);
    if m.has_mtp() {
        let mut st = m.new_state()?;
        let (logits, pend) = m.prefill_mtp(&mut st, &ids[..90])?;
        let mut pend = pend.then(argmax(&logits));
        for _ in 0..4 {
            println!("round {:?}", m.spec_round(&mut st, &mut pend, 3, &[], &mut Greedy)?);
        }
        m.free_state(st);
    }
    Ok(())
}
