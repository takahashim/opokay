//! qwen35 on the GPU against the f32 CPU reference (`opokay_model::Cpu`), with the GPU's
//! f32 kernels throughout (bf16 matrices kept as they are, f32 GEMM and GEMV). Needs a GPU
//! and a model: `OPOKAY_QWEN35` (an HF directory or a GGUF file), by default Qwen3.5-0.8B
//! from the HF cache.
//!
//! `cargo test --release -p opokay-gpu --test qwen_vs_cpu -- --ignored --nocapture`
//!
//! `OPOKAY_GPU_TUNED=1` runs the GPU as it runs by default instead (matrices in the file's
//! format, a checkpoint's bf16 as Q8, and the device's integer kernels); the outputs are then
//! compared loosely (argmax and greedy agreement).

use std::path::PathBuf;

use opokay_core::Quant;
use opokay_gpu::{GemmKind, Gemv, GpuBackend, QwenGpu};
use opokay_model::{Backend, Cpu, EmbeddingRows, Model, Options, QwenOps, argmax};

fn model_path() -> Option<PathBuf> {
    match std::env::var("OPOKAY_QWEN35") {
        Ok(p) => Some(PathBuf::from(p)),
        Err(_) => opokay_core::hub::snapshot("Qwen/Qwen3.5-0.8B").ok(),
    }
}

/// The draft head: `OPOKAY_MTP` (an MTP head's file, or an EAGLE-3 head's directory), or the
/// model's own when it is an HF checkpoint.
fn mtp_path() -> Option<PathBuf> {
    match std::env::var("OPOKAY_MTP") {
        Ok(p) => Some(PathBuf::from(p)),
        Err(_) => model_path().filter(|p| p.is_dir()),
    }
}

/// `|a - b| / |b|` over the whole tensor.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

/// `OPOKAY_KV_F16=1`: the GPU keeps its KV cache in f16 (compared loosely, as lossy).
fn kv_f16() -> bool {
    std::env::var("OPOKAY_KV_F16").is_ok_and(|v| v == "1")
}

fn tuned() -> bool {
    std::env::var("OPOKAY_GPU_TUNED").is_ok_and(|v| v == "1")
}

/// Whether the GPU holds the output matrix in another format than the file's, as `Quant::Auto`
/// does for a type it has no layout for (Q8 for bf16, f16 and f32): a checkpoint's bf16 when
/// `OPOKAY_GPU_TUNED=1`, a GGUF file's when it stores the matrix so.
fn head_is_converted(path: &std::path::Path) -> bool {
    use opokay_core::ggml::GgmlType;
    if path.is_dir() {
        return tuned();
    }
    let g = opokay_core::gguf::Gguf::open(path).unwrap();
    let head = ["output.weight", "token_embd.weight"].into_iter().find_map(|n| g.tensors.iter().find(|(t, _)| t == n));
    head.is_some_and(|(_, t)| matches!(t.dtype, GgmlType::Bf16 | GgmlType::F16 | GgmlType::F32))
}

/// The two models, and whether the GPU's output is only close (lossy).
fn models() -> Option<(Model<QwenGpu>, Model<Cpu>, bool)> {
    let path = model_path()?;
    let gguf = !path.is_dir();
    let mut gpu = GpuBackend::new().unwrap();
    let quant = if tuned() {
        Quant::Auto
    } else {
        gpu.set_gemm(GemmKind::F32);
        gpu.set_gemv(Gemv::F32);
        // (a checkpoint stays bf16; a GGUF file keeps its blocks)
        if gguf { Quant::Auto } else { Quant::Bf16 }
    };
    // (`OPOKAY_GEMM=int8`: the prefill GEMM of that kind, on either setting)
    if let Ok(kind) = std::env::var("OPOKAY_GEMM") {
        gpu.set_gemm(kind.parse().unwrap());
    }
    let opts = Options { kv_tokens: 2048, slots: 2, snapshots: 2 };
    let mut backend = QwenGpu::new(gpu, quant);
    backend.kv_f16 = kv_f16();
    let g = Model::load(&path, backend, opts).unwrap();
    // (the GPU keeps an embedding table that is not Q4_K as bf16: the CPU rounds its rows the same)
    let c = Model::load(&path, Cpu::with_embedding(EmbeddingRows::LikeGpu), opts).unwrap();
    eprintln!("{} on {}", path.display(), g.backend.name());
    Some((g, c, gguf || tuned() || kv_f16()))
}

fn prompt(n: usize) -> Vec<u32> {
    (0..n).map(|i| (i * 7919 % 50000) as u32 + 100).collect()
}

#[test]
#[ignore]
fn gpu_matches_cpu() {
    let Some((mut g, mut c, lossy)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    // (the tuned kernels round their inputs, and a GGUF file's weights are read in their own
    // formats: looser)
    let tol = if lossy { 5e-2 } else { 1e-4 };
    let vocab = c.cfg.vocab_size;

    // One pass of 40 rows: every layer's input and every row's logits.
    let ids = prompt(40);
    let (mut sg, mut sc) = (g.new_state().unwrap(), c.new_state().unwrap());
    let fg = g.forward(&mut sg, &ids, true, true).unwrap();
    let fc = c.forward(&mut sc, &ids, true, true).unwrap();
    g.free_state(sg);
    c.free_state(sc);
    let mut worst = 0f64;
    let mut line = String::new();
    for (i, (a, b)) in fg.hidden.iter().zip(&fc.hidden).enumerate() {
        let e = rel(a, b);
        worst = worst.max(e);
        if i % 4 == 0
            || i + 1 == fg.hidden.len()
            || e > tol
            || e.is_nan()
            || std::env::var_os("OPOKAY_ALL_LAYERS").is_some()
        {
            line += &format!(" {i}:{e:.1e}");
        }
    }
    eprintln!("hidden states, rel err by layer:{line}");
    let el = rel(&fg.logits, &fc.logits);
    let agree = fg.logits.chunks(vocab).zip(fc.logits.chunks(vocab)).filter(|(a, b)| argmax(a) == argmax(b)).count();
    eprintln!("logits rel err {el:.2e}, argmax agrees at {agree}/{}", ids.len());
    assert!(worst < tol && el < tol, "hidden {worst:.2e}, logits {el:.2e}");
    if lossy {
        assert!(agree * 10 >= ids.len() * 9, "argmax agrees at only {agree}/{}", ids.len());
    } else {
        assert_eq!(agree, ids.len());
    }

    // In pieces that cross a KV page (128 positions), then decoding.
    let ids = prompt(300);
    let (mut sg, mut sc) = (g.new_state().unwrap(), c.new_state().unwrap());
    for (from, to) in [(0, 1), (1, 130), (130, 300)] {
        let a = g.forward(&mut sg, &ids[from..to], false, false).unwrap().logits;
        let b = c.forward(&mut sc, &ids[from..to], false, false).unwrap().logits;
        let e = rel(&a, &b);
        eprintln!("piece {from}..{to}: logits rel err {e:.2e}");
        assert!(e < tol, "piece {from}..{to}: {e:.2e}");
    }
    let mut tok = 1000;
    for step in 0..4 {
        let a = g.forward(&mut sg, &[tok], false, false).unwrap().logits;
        let b = c.forward(&mut sc, &[tok], false, false).unwrap().logits;
        let e = rel(&a, &b);
        eprintln!("decode {step}: logits rel err {e:.2e}");
        assert!(e < tol, "decode {step}: {e:.2e}");
        tok = argmax(&b);
    }
    g.free_state(sg);
    c.free_state(sc);

    // Greedy.
    let ids = prompt(20);
    let (a, b) = (g.generate(&ids, 16).unwrap(), c.generate(&ids, 16).unwrap());
    let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    eprintln!("greedy agrees for {same}/16 tokens");
    if !lossy {
        assert_eq!(a, b);
    }
}

/// Two sequences in one pass (two runs with their own state slots and pages) give what each
/// gives alone, and a sequence gives the same again in pages another one used (what their
/// slots past its end hold does not reach it, HISTORY 8.33).
#[test]
#[ignore]
fn two_sequences_in_one_pass_match_alone() {
    let Some((mut g, _, _)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let (a, b) = (prompt(37), prompt(90)[50..].to_vec());
    let alone = |g: &mut Model<QwenGpu>, ids: &[u32]| {
        let mut st = g.new_state().unwrap();
        let f = g.forward(&mut st, ids, false, false).unwrap();
        g.free_state(st);
        f.logits
    };
    let (la, lb) = (alone(&mut g, &a), alone(&mut g, &b));
    let again = rel(&alone(&mut g, &a), &la);
    eprintln!("alone again: {again:.2e}");
    assert!(again < 1e-5);
    let (mut s1, mut s2) = (g.new_state().unwrap(), g.new_state().unwrap());
    let both = g.forward_batch(&mut [(&mut s1, &a[..]), (&mut s2, &b[..])]).unwrap();
    g.free_state(s1);
    g.free_state(s2);
    let (ea, eb) = (rel(&both[0], &la), rel(&both[1], &lb));
    eprintln!("together vs alone: {ea:.2e}, {eb:.2e}");
    assert!(ea < 1e-5 && eb < 1e-5);
}

/// A prompt longer than `Model::chunk` is fed in pieces, with the result of one pass.
/// (With the tuned kernels the matrix products round the activations, to half on Apple GPUs,
/// and the per-row attention sums a row's keys in spans that depend on the pass's rows: a
/// last bit there moves a rounded value. Gemma 4 E4B on an M2 with an f32 KV: 4.1e-4, and
/// the same bits with the f16 KV of the default, whose prefill attention does not split.)
#[test]
#[ignore]
fn chunked_prefill_matches_one_pass() {
    let Some((mut g, _, _)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let ids = prompt(300);
    let run = |g: &mut Model<QwenGpu>, chunk: usize| {
        g.chunk = chunk;
        let mut st = g.new_state().unwrap();
        let f = g.forward(&mut st, &ids, false, false).unwrap();
        g.free_state(st);
        f.logits
    };
    let (one, pieces) = (run(&mut g, 512), run(&mut g, 100));
    let e = rel(&pieces, &one);
    eprintln!("chunks of 100 vs one pass: logits rel err {e:.2e}");
    // (the default path: E4B's chunks of 64 differ by 2.9e-3 with the GELU apart, 1.9e-3 with it
    // in the GEMM, HISTORY 8.99)
    let tol = if tuned() { 5e-3 } else { 1e-4 };
    assert!(e < tol, "{e:.2e}");
}

/// A pass asked for its last row's logits only gives what a pass asked for all rows' gives in
/// that row, and writes the same K and V (the next tokens' logits): Gemma 4 E2B and E4B then take
/// the last layer with K and V of its own on that row alone (HISTORY 8.99). On the CPU the
/// same bits; on the GPU within rounding (the row goes to the kernels of a 1-row pass).
#[test]
#[ignore]
fn pruned_pass_matches_all_rows() {
    let Some((mut g, mut c, lossy)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    fn run<B: Backend>(m: &mut Model<B>, ids: &[u32], all: bool) -> Vec<Vec<f32>> {
        let mut st = m.new_state().unwrap();
        let f = m.forward(&mut st, ids, all, false).unwrap();
        let mut out = vec![f.logits[f.logits.len() - f.logits.len() / f.rows..].to_vec()];
        for _ in 0..2 {
            let tok = argmax(out.last().unwrap());
            out.push(m.forward(&mut st, &[tok], false, false).unwrap().logits);
        }
        m.free_state(st);
        out
    }
    let ids = prompt(40);
    let (a, b) = (run(&mut c, &ids, true), run(&mut c, &ids, false));
    assert!(a == b, "CPU: logits differ ({:.2e})", rel(&a.concat(), &b.concat()));
    let (a, b) = (run(&mut g, &ids, true), run(&mut g, &ids, false));
    let tol = if lossy { 1e-3 } else { 1e-4 };
    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
        let e = rel(b, a);
        eprintln!("step {i}: last row alone vs all rows: logits rel err {e:.2e}");
        assert!(e < tol, "step {i}: {e:.2e}");
    }
}

/// Decoding after a long prompt (the attention's keys split over several workgroups, the
/// prompt in several passes) gives what the CPU gives.
#[test]
#[ignore]
fn long_context_decode_matches_cpu() {
    let Some((mut g, mut c, lossy)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let tol = if lossy { 5e-2 } else { 1e-4 };
    let ids = prompt(1500);
    let (mut sg, mut sc) = (g.new_state().unwrap(), c.new_state().unwrap());
    let a = g.forward(&mut sg, &ids, false, false).unwrap().logits;
    let b = c.forward(&mut sc, &ids, false, false).unwrap().logits;
    eprintln!("prompt of {}: logits rel err {:.2e}", ids.len(), rel(&a, &b));
    let mut tok = argmax(&b);
    for step in 0..3 {
        let a = g.forward(&mut sg, &[tok], false, false).unwrap().logits;
        let b = c.forward(&mut sc, &[tok], false, false).unwrap().logits;
        let e = rel(&a, &b);
        eprintln!("decode {step} at {}: logits rel err {e:.2e}", sg.pos);
        assert!(e < tol, "decode {step}: {e:.2e}");
        tok = argmax(&b);
    }
}

/// A pass of several rows after a long prompt (as a verification of drafts: the rows share
/// the attention's loads of the keys, in groups) gives each row what it gets alone, one pass
/// per row: with the tuned (integer) kernels the same bits, else within rounding.
#[test]
#[ignore]
fn rows_of_a_pass_match_one_at_a_time() {
    let Some((mut g, _, _)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let ids = prompt(1500);
    let more = prompt(1506)[1500..].to_vec();
    let mut sa = g.new_state().unwrap();
    g.forward(&mut sa, &ids, false, false).unwrap();
    let all = g.forward(&mut sa, &more, true, false).unwrap().logits;
    g.free_state(sa);
    let mut sb = g.new_state().unwrap();
    g.forward(&mut sb, &ids, false, false).unwrap();
    let v = all.len() / more.len();
    for (i, &t) in more.iter().enumerate() {
        let one = g.forward(&mut sb, &[t], false, false).unwrap().logits;
        let row = &all[i * v..(i + 1) * v];
        let same = one.iter().zip(row).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let e = rel(row, &one);
        eprintln!("row {i}: {same} of {v} logits the same bits, rel err {e:.2e}");
        if tuned() {
            assert_eq!(same, v, "row {i} of the pass differs from it alone");
        } else {
            assert!(e < 1e-5, "row {i}: {e:.2e}");
        }
    }
    g.free_state(sb);
}

/// A prompt resumed from a snapshot gives what it gives from the start, on the GPU and on
/// the CPU; the snapshot outlives the sequence it was taken from.
#[test]
#[ignore]
fn resumed_from_a_snapshot_matches_fresh() {
    let Some((mut g, mut c, lossy)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let tol = if lossy { 5e-2 } else { 1e-4 };
    // (130 tokens: the snapshot's last KV page is partly used, and copied)
    let (a, b) = (prompt(130), prompt(200));
    let ab: Vec<u32> = a.iter().chain(&b[130..]).copied().collect();
    fn run<B: Backend>(m: &mut Model<B>, a: &[u32], ab: &[u32]) -> (Vec<f32>, Vec<f32>, usize) {
        let mut st = m.new_state().unwrap();
        m.forward(&mut st, a, false, false).unwrap();
        assert!(m.snapshot(&st).unwrap());
        m.free_state(st);
        let mut st = m.resume(ab).unwrap();
        let reused = st.pos;
        let resumed = m.forward(&mut st, &ab[reused..], false, false).unwrap().logits;
        m.free_state(st);
        m.drop_snapshots();
        let mut st = m.new_state().unwrap();
        let fresh = m.forward(&mut st, ab, false, false).unwrap().logits;
        m.free_state(st);
        (resumed, fresh, reused)
    }
    for (name, (resumed, fresh, reused)) in [("gpu", run(&mut g, &a, &ab)), ("cpu", run(&mut c, &a, &ab))] {
        let e = rel(&resumed, &fresh);
        eprintln!("{name}: reused {reused} tokens, resumed vs fresh {e:.2e}");
        assert_eq!(reused, a.len());
        assert!(e < tol, "{name}: {e:.2e}");
    }
}

/// After a verification of 4 tokens rolled back to its first 2, the sequence goes on as if
/// only those 2 had been fed, on the GPU and on the CPU.
#[test]
#[ignore]
fn rollback_matches_feeding_the_kept_tokens() {
    let Some((mut g, mut c, lossy)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let tol = if lossy { 5e-2 } else { 1e-4 };
    let ids = prompt(60);
    let (drafts, next) = ([11u32, 22, 33, 44], [55u32]);
    fn run<B: Backend>(m: &mut Model<B>, ids: &[u32], drafts: &[u32], next: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let mut st = m.new_state().unwrap();
        m.forward(&mut st, ids, false, false).unwrap();
        m.verify(&mut st, drafts).unwrap();
        m.rollback(&mut st, drafts.len(), 2);
        let after = m.forward(&mut st, next, false, false).unwrap().logits;
        m.free_state(st);
        let mut st = m.new_state().unwrap();
        m.forward(&mut st, ids, false, false).unwrap();
        m.forward(&mut st, &drafts[..2], false, false).unwrap();
        let want = m.forward(&mut st, next, false, false).unwrap().logits;
        m.free_state(st);
        (after, want)
    }
    for (name, (after, want)) in
        [("gpu", run(&mut g, &ids, &drafts, &next)), ("cpu", run(&mut c, &ids, &drafts, &next))]
    {
        let e = rel(&after, &want);
        eprintln!("{name}: rolled back vs fed {e:.2e}");
        assert!(e < tol, "{name}: {e:.2e}");
    }
}

/// A sequence longer than the sliding-window layers' arena (Gemma 4: the pages behind its
/// window return to that arena and are written again) gives the bits of the same model with
/// every layer keeping the whole context (`QwenGpu::window_kv` off): through a prefill in
/// passes, a snapshot resumed, and a verification rolled back. Skipped for a model without
/// sliding-window layers.
#[test]
#[ignore]
fn window_arena_matches_the_whole_context() {
    let Some(path) = model_path() else {
        eprintln!("no model; skipping");
        return;
    };
    let run = |window: bool| -> Option<Vec<Vec<f32>>> {
        let mut backend = QwenGpu::new(GpuBackend::new().unwrap(), Quant::Auto);
        backend.kv_f16 = true;
        backend.window_kv = window;
        let opts = Options { kv_tokens: 16384, slots: 2, snapshots: 1 };
        let mut g = Model::load(&path, backend, opts).unwrap();
        let w = g.cfg.kv_window(opts.kv_tokens.div_ceil(128), 3)?;
        // (past the arena by a few pages, whatever the model's window and passes)
        let n = (w.pages + 6) * 128 + 50;
        assert!(n + 600 < opts.kv_tokens, "a window arena of {} pages", w.pages);
        let ids = prompt(n + 500);
        let mut out = Vec::new();
        let mut st = g.new_state().unwrap();
        for piece in ids[..n].chunks(g.chunk) {
            out.push(g.forward(&mut st, piece, false, false).unwrap().logits);
        }
        assert!(g.snapshot(&st).unwrap());
        // The sequence goes on: drafts verified and half of them dropped, then more rows.
        g.verify(&mut st, &[11, 22, 33, 44]).unwrap();
        g.rollback(&mut st, 4, 2);
        out.push(g.forward(&mut st, &ids[n..n + 300], false, false).unwrap().logits);
        // Another one from the snapshot (it shares the pages the first no longer writes),
        // then both in turn.
        let other: Vec<u32> = ids[..n].iter().copied().chain((0..200).map(|i| 300 + i * 13)).collect();
        let mut st2 = g.resume(&other).unwrap();
        assert_eq!(st2.pos, n);
        out.push(g.forward(&mut st2, &other[n..], false, false).unwrap().logits);
        out.push(g.forward(&mut st, &ids[n + 300..], false, false).unwrap().logits);
        out.push(g.forward(&mut st2, &[7, 8, 9], false, false).unwrap().logits);
        g.free_state(st);
        g.free_state(st2);
        eprintln!("{} tokens, a window arena of {} pages ({})", n, w.pages, if window { "used" } else { "not used" });
        Some(out)
    };
    let Some(a) = run(true) else {
        eprintln!("no sliding-window layers; skipping");
        return;
    };
    let b = run(false).unwrap();
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let same = x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());
        assert!(same, "logits {i} differ: {:.2e}", rel(x, y));
    }
}

/// The MTP head of an HF checkpoint (its `mtp.*` tensors): its draft on the GPU is the
/// CPU's, and the engine's speculative greedy decoding gives plain greedy's tokens on both.
#[test]
#[ignore]
fn mtp_drafts_and_speculation_match() {
    use opokay_model::SamplerConfig;
    use opokay_model::engine::{Engine, Event, Request};
    let Some((mut g, mut c, lossy)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let Some(path) = mtp_path() else {
        eprintln!("needs an HF checkpoint with its mtp.* tensors, or OPOKAY_MTP; skipping");
        return;
    };
    g.load_mtp(&path).unwrap();
    c.load_mtp(&path).unwrap();
    let tol = if lossy { 5e-2 } else { 1e-4 };
    let ids = prompt(40);
    fn draft<B: Backend>(m: &mut Model<B>, ids: &[u32]) -> Vec<f32> {
        let mut st = m.new_state().unwrap();
        let (logits, pend) = m.prefill_mtp(&mut st, ids).unwrap();
        let pend = pend.then(argmax(&logits));
        let d = m.mtp(&st, &pend.h, &pend.next, pend.first_pos).unwrap().0;
        m.free_state(st);
        d
    }
    // (an EAGLE-3 head has no logits for the tokens outside its vocabulary)
    let (dg, dc) = (draft(&mut g, &ids), draft(&mut c, &ids));
    assert!(dg.iter().zip(&dc).all(|(a, b)| a.is_finite() == b.is_finite()), "the same tokens");
    let finite = |v: Vec<f32>| v.into_iter().filter(|x| x.is_finite()).collect::<Vec<_>>();
    let e = rel(&finite(dg), &finite(dc));
    eprintln!("MTP draft logits, GPU vs CPU: {e:.2e}");
    assert!(e < tol, "{e:.2e}");

    fn speculative<B: Backend>(m: Model<B>, ids: &[u32], n: usize) -> (Vec<u32>, Model<B>) {
        let mut e = Engine::new(m, 1);
        e.policy.drafts = 2;
        let (tx, rx) = std::sync::mpsc::channel();
        let req =
            Request { prompt: ids.to_vec(), sampler: SamplerConfig::greedy(), max_new: n, stop: vec![], keep: None };
        e.submit(req, Box::new(move |ev| tx.send(ev).is_ok()));
        while e.busy() {
            e.step().unwrap();
        }
        let toks = rx.try_iter().filter_map(|ev| if let Event::Token(t) = ev { Some(t) } else { None }).collect();
        (toks, e.model)
    }
    fn check<B: Backend>(name: &str, m: Model<B>, ids: &[u32]) {
        let (spec, mut m) = speculative(m, ids, 24);
        let plain = m.generate(ids, 24).unwrap();
        eprintln!("{name}: speculative greedy {} tokens, same as plain: {}", spec.len(), spec == plain);
        assert_eq!(spec, plain, "{name}");
    }
    check("gpu", g, &ids);
    check("cpu", c, &ids);
}

/// Sequences speculating together (one round for all, their verification in one pass, a
/// third waiting for a slot): each one's greedy tokens are plain greedy's, on both.
#[test]
#[ignore]
fn speculation_of_many_sequences_matches() {
    use opokay_model::SamplerConfig;
    use opokay_model::engine::{Engine, Event, Request};
    let Some((mut g, mut c, _)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let Some(path) = mtp_path() else {
        eprintln!("needs an HF checkpoint with its mtp.* tensors, or OPOKAY_MTP; skipping");
        return;
    };
    g.load_mtp(&path).unwrap();
    c.load_mtp(&path).unwrap();
    let prompts: Vec<Vec<u32>> = [30, 45, 38].iter().map(|&n| prompt(n)).collect();
    // (`chunk`: the third prompt is fed in pieces while the others generate, each piece in
    // their verification's pass)
    fn check<B: Backend>(name: &str, mut m: Model<B>, prompts: &[Vec<u32>], chunk: usize) -> Model<B> {
        assert!(m.spec_seqs() >= 2, "two sequences per round");
        let chunk0 = m.chunk;
        m.chunk = chunk;
        let mut e = Engine::new(m, 2);
        e.policy.drafts = 3;
        let (tx, rx) = std::sync::mpsc::channel();
        for (i, p) in prompts.iter().enumerate() {
            let req =
                Request { prompt: p.clone(), sampler: SamplerConfig::greedy(), max_new: 24, stop: vec![], keep: None };
            let tx = tx.clone();
            e.submit(req, Box::new(move |ev| tx.send((i, ev)).is_ok()));
        }
        while e.busy() {
            e.step().unwrap();
        }
        eprintln!(
            "{name}, chunk {chunk}: speculative rounds by sequences {:?}, passes with a prompt's piece {}",
            e.stats.rounds_of, e.stats.mixed_passes
        );
        assert!(e.stats.rounds_of.get(2).is_some_and(|&r| r > 0), "rounds of two sequences");
        assert!(e.stats.mixed_passes > 0, "a prompt's piece in a round's pass");
        let mut m = e.model;
        m.chunk = chunk0;
        let mut toks = vec![Vec::new(); prompts.len()];
        for (i, ev) in rx.try_iter() {
            if let Event::Token(t) = ev {
                toks[i].push(t);
            }
        }
        for (i, (p, spec)) in prompts.iter().zip(toks).enumerate() {
            let plain = m.generate(p, 24).unwrap();
            eprintln!("{name} {i}: same as plain: {}", spec == plain);
            assert_eq!(spec, plain, "{name} {i}");
        }
        m.drop_snapshots();
        m
    }
    let g = check("gpu", g, &prompts, 512);
    check("gpu", g, &prompts, 16);
    let c = check("cpu", c, &prompts, 512);
    check("cpu", c, &prompts, 16);
}

/// How often the MTP head's draft is the token greedy decoding then picks, over a few chat
/// prompts. The conventions of reading the head (the halves of `fc`, the norms' `1 + w`, the
/// positions of its rows) leave the output right when they are wrong, through verification,
/// and only lower this: so a floor on it pins them down.
fn draft_accuracy<B: Backend>(m: &mut Model<B>, tok: &opokay_model::Tokenizer, n: usize) -> (usize, usize) {
    use opokay_model::chat::{ChatOptions, Message, render};
    let prompts = [
        "東京の特徴を三つ、簡潔に挙げてください。",
        "Explain the difference between TCP and UDP in a few sentences.",
        "日本の四季について、それぞれ一文ずつ説明してください。",
        "Write a Python function that reverses a string.",
    ];
    let format = opokay_model::chat::Format::of(&m.cfg);
    let opts = ChatOptions { format, enable_thinking: false, ..Default::default() };
    let (mut hit, mut all) = (0, 0);
    for p in prompts {
        let ids = tok.encode(&render(&[Message::user(p)], &opts).unwrap());
        let mut st = m.new_state().unwrap();
        let (logits, pend) = m.prefill_mtp(&mut st, &ids).unwrap();
        let mut next = argmax(&logits);
        let pend = pend.then(next);
        let mut draft = argmax(&m.mtp(&st, &pend.h, &pend.next, pend.first_pos).unwrap().0);
        for _ in 0..n {
            let (logits, h) = m.forward_hidden(&mut st, &[next], &[0]).unwrap();
            next = argmax(&logits);
            hit += (draft == next) as usize;
            all += 1;
            draft = argmax(&m.mtp(&st, &h, &[next], st.pos).unwrap().0);
        }
        m.free_state(st);
    }
    (hit, all)
}

#[test]
#[ignore]
fn mtp_drafts_are_mostly_right() {
    let Some((mut g, _, _)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let Some(path) = mtp_path() else {
        eprintln!("needs an HF checkpoint with its mtp.* tensors, or OPOKAY_MTP; skipping");
        return;
    };
    g.load_mtp(&path).unwrap();
    let tok = opokay_model::repl::tokenizer(&model_path().unwrap()).unwrap();
    let (hit, all) = draft_accuracy(&mut g, &tok, 64);
    let rate = hit as f64 / all as f64;
    eprintln!("MTP drafts right: {hit}/{all} ({:.0}%)", 100.0 * rate);
    assert!(rate >= MTP_FLOOR, "MTP drafts right only {:.0}% of the time", 100.0 * rate);
}

/// The floor of `mtp_drafts_are_mostly_right` (0.8B, f32: 68% measured; 1% with the halves of
/// `fc` swapped, 0% with the norms read without their `1 +`; HISTORY 8.20).
const MTP_FLOOR: f64 = 0.5;

/// The two-stage head (a coarse copy picks the candidates, whose logits are exact): the top 20 of
/// every row are candidates, even for a prompt of random tokens (a flat distribution, harder for
/// the coarse copy than text), and greedy decoding gives the same tokens.
///
/// The candidates' logits are the file's rows against the hidden state, so they are compared
/// with the full head's within 1e-3 only where the GPU holds the head as the file has it. Where
/// it holds it as Q8 (`head_is_converted`: a bf16 head under `Quant::Auto`) the full head carries
/// the Q8 rounding the exact logits do not: 3.3e-3 measured on the 0.8B, from a checkpoint or its
/// BF16 GGUF alike (7e-8 and 2e-7 where the head is kept: HF bf16, Q4_K_S, Q8_0).
#[test]
#[ignore]
fn two_stage_head_keeps_the_top() {
    let Some((mut g, _, _)) = models() else {
        eprintln!("no model; skipping");
        return;
    };
    let tol = if head_is_converted(&model_path().unwrap()) { 1e-2 } else { 1e-3 };
    let vocab = g.cfg.vocab_size;
    let ids = prompt(40);
    let run = |g: &mut Model<QwenGpu>| {
        let mut st = g.new_state().unwrap();
        let f = g.forward(&mut st, &ids, false, true).unwrap();
        g.free_state(st);
        f.logits
    };
    let full = run(&mut g);
    g.enable_two_stage_head().unwrap();
    let two = run(&mut g);
    let mut worst = 0f32;
    for (a, b) in full.chunks(vocab).zip(two.chunks(vocab)) {
        let mut top: Vec<usize> = (0..vocab).collect();
        top.sort_by(|&i, &j| a[j].total_cmp(&a[i]));
        for &i in &top[..20] {
            assert!(b[i].is_finite(), "a top-20 token is not a candidate");
            worst = worst.max((a[i] - b[i]).abs() / a[top[0]].abs().max(1.0));
        }
        assert_eq!(argmax(a), argmax(b));
    }
    eprintln!("two-stage head: top 20 of 40 rows are candidates, logits within {worst:.1e} (of {tol:.0e})");
    assert!(worst < tol, "{worst:.1e} against {tol:.0e}");
    let short = prompt(20);
    let a = g.generate(&short, 16).unwrap();
    g.set_two_stage_head(false);
    let b = g.generate(&short, 16).unwrap();
    assert_eq!(a, b);
}

/// The prefill attention on cooperative matrices against the other kernels, on the GPU alone
/// (f16 KV): every layer's input after a pass of 1500 rows (past Gemma 4's window of 1024,
/// and through its global layers' heads of 512), by the median row, over the first 8 layers
/// (Gemma 4 amplifies any rounding layer by layer, to 0.3 at its last against the CPU from
/// either kernel: HISTORY 8.40).
#[test]
#[ignore]
fn coop_attention_matches_the_other_kernels() {
    let Some(path) = model_path() else {
        eprintln!("no model; skipping");
        return;
    };
    let mut backend = QwenGpu::new(GpuBackend::new().unwrap(), Quant::Auto);
    backend.kv_f16 = true;
    let mut g = Model::load(&path, backend, Options { kv_tokens: 2048, slots: 1, snapshots: 0 }).unwrap();
    let ids = prompt(1500);
    let mut run = |coop: bool| {
        g.backend.coop_attention = coop;
        let mut st = g.new_state().unwrap();
        let f = g.forward(&mut st, &ids, false, true).unwrap();
        g.free_state(st);
        f
    };
    let (a, b) = (run(true), run(false));
    let h = g.cfg.hidden_size;
    let mut line = String::new();
    let mut worst = 0f64;
    for (i, (x, y)) in a.hidden.iter().zip(&b.hidden).enumerate() {
        let mut per: Vec<f64> = (0..ids.len()).map(|r| rel(&x[r * h..(r + 1) * h], &y[r * h..(r + 1) * h])).collect();
        per.sort_by(f64::total_cmp);
        let med = per[per.len() / 2];
        if i < 8 {
            worst = worst.max(med);
        }
        line += &format!(" {i}:{med:.1e}");
    }
    eprintln!("median row's rel err by layer:{line}");
    assert!(worst < 5e-2, "median row {worst:.2e}");
}

/// Qwen2.5-0.5B on the GPU as it runs by default (the checkpoint's bf16 as Q8, the integer kernels,
/// f16 KV) against HF's logits for real text (`tests/golden/qwen2.5-0.5b.forward.json`, torobi's oracle):
/// the same next token, and the top 10's logits within the quantization's error. (The random-token
/// prompts of the tests above are a harsher input for a model this small: flat logits, and
/// `OPOKAY_GPU_TUNED=1` moves them by a few percent.)
#[test]
#[ignore]
fn qwen2_default_gpu_matches_hf() {
    let Some(dir) =
        opokay_core::hub::snapshot("Qwen/Qwen2.5-0.5B").ok().filter(|d| d.join("model.safetensors").exists())
    else {
        eprintln!("no Qwen/Qwen2.5-0.5B (with its weights); skipping");
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/qwen2.5-0.5b.forward.json");
    let oracle: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut backend = QwenGpu::new(GpuBackend::new().unwrap(), Quant::Auto);
    backend.kv_f16 = true;
    let mut model = Model::load(&dir, backend, Options { kv_tokens: 2048, slots: 2, snapshots: 0 }).unwrap();
    eprintln!("Qwen2.5-0.5B on {}", model.backend.name());
    for c in oracle["cases"].as_array().unwrap() {
        let ids: Vec<u32> = c["input_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let mut st = model.new_state().unwrap();
        let logits = model.forward(&mut st, &ids, false, false).unwrap().logits;
        model.free_state(st);
        let top = c["top_logits"].as_array().unwrap();
        assert_eq!(argmax(&logits) as u64, top[0]["id"].as_u64().unwrap(), "{}: the next token", c["text"]);
        let mut worst = 0f64;
        for t in top {
            let (id, v) = (t["id"].as_u64().unwrap() as usize, t["value"].as_f64().unwrap());
            assert!(logits[id].is_finite(), "{}: logit of token {id} is {}", c["text"], logits[id]);
            worst = worst.max((logits[id] as f64 - v).abs());
        }
        eprintln!("{}: worst error of the top 10 logits {worst:.3} (the top one {})", c["text"], top[0]["value"]);
        assert!(worst < 0.5, "{}: {worst}", c["text"]);
    }
}

/// The top `n` of `logits` as `(id, logit)`.
fn top(logits: &[f32], n: usize) -> Vec<(usize, f32)> {
    let mut v: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(n);
    v
}

/// `OPOKAY_PROMPT_IDS=1,2,3`: the logits of the last of these tokens, on the GPU and on the CPU
/// (a chat prompt whose first reply token the GPU gets wrong).
#[test]
#[ignore]
fn last_row_of_a_prompt() {
    let Some((mut g, mut c, _)) = models() else { return };
    let Ok(ids) = std::env::var("OPOKAY_PROMPT_IDS") else { return };
    let ids: Vec<u32> = ids.split(',').map(|s| s.trim().parse().unwrap()).collect();
    let (mut sg, mut sc) = (g.new_state().unwrap(), c.new_state().unwrap());
    let (fa, fb) = (g.forward(&mut sg, &ids, false, true).unwrap(), c.forward(&mut sc, &ids, false, true).unwrap());
    let line: String = fa
        .hidden
        .iter()
        .zip(&fb.hidden)
        .enumerate()
        .map(|(i, (x, y))| {
            let nan = x.iter().filter(|v| v.is_nan()).count();
            format!(" {i}:{:.1e}{}", rel(x, y), if nan > 0 { format!("(nan {nan})") } else { String::new() })
        })
        .collect();
    eprintln!("hidden rel err by layer:{line}");
    let h = fb.hidden[0].len() / ids.len();
    for layer in 1..fa.hidden.len().min(5) {
        let rows: Vec<String> = (0..ids.len())
            .filter(|&r| fa.hidden[layer][r * h..(r + 1) * h].iter().any(|v| v.is_nan()))
            .map(|r| {
                let m = fb.hidden[layer][r * h..(r + 1) * h].iter().fold(0f32, |m, v| m.max(v.abs()));
                format!("row {r} (token {}, cpu max |x| {m:.0})", ids[r])
            })
            .collect();
        let m = fb.hidden[layer].iter().fold(0f32, |m, v| m.max(v.abs()));
        eprintln!("layer {layer} input: nan rows {rows:?}; cpu max |x| over all rows {m:.0}");
    }
    let (a, b) = (fa.logits, fb.logits);
    eprintln!("rel err {:.2e}", rel(&a, &b));
    eprintln!("gpu top: {:?}", top(&a, 5));
    eprintln!("cpu top: {:?}", top(&b, 5));
}
