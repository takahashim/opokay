//! Qwen4 on the GPU against the f32 CPU reference, on `tests/golden/qwen4_tiny128` (a tiny model
//! of the real checkpoint's shapes whose DeltaNet heads are 128 wide, as the GPU's recurrence needs;
//! `tests/golden/gen_qwen4_tiny.py` with `LIN_DIM=128` writes it). Its indexer picks 2 groups of 4
//! positions, so attention is cut short from position 12 on. Needs a GPU.
//!
//! `cargo test --release -p opokay-gpu --test qwen4_vs_cpu -- --ignored --nocapture`

use std::path::PathBuf;

use opokay_core::{PAGE, PassMeta, Quant, TensorRef};
use opokay_gpu::{GemmKind, Gemv, GpuBackend, QwenGpu};
use opokay_model::{
    Backend, Config, Cpu, DeltaNetWeights, EmbeddingRows, HcWeights, IndexerWeights, Model, Options, Pass, PleWeights,
    Qkv, StoreSpec, argmax,
};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/qwen4_tiny128")
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().all(|v| v.is_finite()), "NaN or infinite values");
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn models() -> (Model<QwenGpu>, Model<Cpu>) {
    let mut gpu = GpuBackend::new().unwrap();
    gpu.set_gemm(GemmKind::F32);
    gpu.set_gemv(Gemv::F32);
    let opts = Options { kv_tokens: 1024, slots: 2, snapshots: 2 };
    let mut backend = QwenGpu::new(gpu, Quant::Auto);
    backend.kv_f16 = false;
    let g = Model::load(&dir(), backend, opts).unwrap();
    let c = Model::load(&dir(), Cpu::with_embedding(EmbeddingRows::LikeGpu), opts).unwrap();
    (g, c)
}

fn prompt(n: usize) -> Vec<u32> {
    (0..n).map(|i| (i * 7919 % 500) as u32 + 2).collect()
}

#[test]
#[ignore]
fn gpu_matches_cpu() {
    let (mut g, mut c) = models();
    // (the experts' integer GEMV rounds its inputs to int8, so the layers differ by about 1e-2 each; a tiny
    // random model amplifies that over layers. The operations alone, which match to 1e-6, are the tests below)
    let tol = 2e-2;
    let vocab = c.cfg.vocab_size;
    let mut ids = prompt(40);
    ids[17] = 1; // (a segment's end: the n-gram context restarts)
    let (mut sg, mut sc) = (g.new_state().unwrap(), c.new_state().unwrap());
    let fg = g.forward(&mut sg, &ids, true, true).unwrap();
    let fc = c.forward(&mut sc, &ids, true, true).unwrap();
    g.free_state(sg);
    c.free_state(sc);
    let mut worst = 0f64;
    for (i, (a, b)) in fg.hidden.iter().zip(&fc.hidden).enumerate() {
        let e = rel(a, b);
        eprintln!("layer {i}: {e:.2e}");
        if i == 0 {
            worst = e;
        }
    }
    let el = rel(&fg.logits, &fc.logits);
    let agree = fg.logits.chunks(vocab).zip(fc.logits.chunks(vocab)).filter(|(a, b)| argmax(a) == argmax(b)).count();
    eprintln!("logits rel err {el:.2e}, argmax agrees at {agree}/{}", ids.len());
    assert!(worst < tol && el < 0.5, "layer 0 {worst:.2e}, logits {el:.2e}");
    assert!(agree * 10 >= ids.len() * 8, "argmax agrees at only {agree}/{}", ids.len());
}

/// The same tokens in pieces (a long prompt in chunks, then single tokens: the DeltaNet, PLE and indexer
/// states carry over) give the CPU's logits.
#[test]
#[ignore]
fn pieces_match_cpu() {
    let (mut g, mut c) = models();
    let ids = prompt(150);
    for pieces in [vec![150], vec![13, 1, 1, 5, 20, 110], vec![1; 40]] {
        let (mut sg, mut sc) = (g.new_state().unwrap(), c.new_state().unwrap());
        let mut at = 0;
        for &n in &pieces {
            let a = g.forward(&mut sg, &ids[at..at + n], false, false).unwrap().logits;
            let b = c.forward(&mut sc, &ids[at..at + n], false, false).unwrap().logits;
            let e = rel(&a, &b);
            eprintln!("{pieces:?} piece {at}..{}: {e:.2e}", at + n);
            assert!(e < 5e-2, "{pieces:?} piece {at}..{}: {e:.2e}", at + n);
            at += n;
        }
        g.free_state(sg);
        c.free_state(sc);
    }
}

// ---- the operations one at a time, on the same inputs: matrices kept as they are (bf16), f32 kernels ----

struct Rng(u64);

impl Rng {
    fn f(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f(scale)).collect()
    }
    /// A matrix of values bf16 holds.
    fn mat(&mut self, rows: usize, cols: usize, scale: f32) -> TensorRef {
        let data: Vec<u16> = self.vec(rows * cols, scale).iter().map(|&v| opokay_core::bf16::f32_to_bf16(v)).collect();
        TensorRef::from_bf16(vec![rows, cols], data)
    }
}

/// A one-sequence pass of rows at positions `start..` with the given token ids.
fn pass(start: usize, ids: &[u32]) -> Pass {
    let n = ids.len();
    let pos: Vec<u32> = (start..start + n).map(|p| p as u32).collect();
    Pass {
        meta: PassMeta {
            ids: ids.to_vec(),
            kv_slot: pos.clone(),
            pos,
            pt_off: vec![0; n],
            pages: (0..(start + n).div_ceil(PAGE) as u32).collect(),
            ..PassMeta::default()
        },
        slot: vec![0; n],
        ckpt: false,
    }
}

/// `rows` rows (one per token id of the pass, < 512) of random values as a tensor of the backend.
fn input<B: Backend>(b: &mut B, rng: &mut Rng, cols: usize, scale: f32) -> B::Tensor {
    let table = TensorRef::from_f32(vec![512, cols], &rng.vec(512 * cols, scale));
    let w = b.load_lookup(&table).unwrap();
    b.lookup(&w)
}

fn tokens(n: usize, salt: usize) -> Vec<u32> {
    (0..n).map(|i| ((i + salt) * 7919 % 500) as u32 + 2).collect()
}

/// The hyper-connection operations on one pass; every value they give.
fn hc_ops<B: Backend>(b: &mut B, cfg: &Config) -> Vec<Vec<f32>> {
    let q = cfg.qwen4().unwrap();
    let (hc, h, low) = (q.hc, cfg.hidden_size, q.hc_lowrank);
    let mut rng = Rng(1);
    let w = HcWeights {
        norm: b.load_vector(&rng.vec(hc * h, 0.1)).unwrap(),
        down: b.load_matrix(&rng.mat(low, hc * h, 0.2)).unwrap(),
        up: b.load_matrix(&rng.mat(hc * h, low, 0.5)).unwrap(),
        inject: Some(b.load_matrix(&rng.mat(hc, hc * h, 0.3)).unwrap()),
        hc,
    };
    let last = HcWeights {
        norm: b.load_vector(&rng.vec(hc * h, 0.1)).unwrap(),
        down: b.load_matrix(&rng.mat(low, hc * h, 0.2)).unwrap(),
        up: b.load_matrix(&rng.mat(hc * h, low, 0.5)).unwrap(),
        inject: None,
        hc,
    };
    b.begin_pass(&pass(0, &tokens(37, 0)));
    let x = input(b, &mut rng, h, 1.0);
    let res = b.repeat_cols(&x, hc);
    let (mixed, inject) = b.hc_mix(&res, &w, cfg.rms_norm_eps);
    let inject = inject.unwrap();
    let out = b.hc_combine(&res, &mixed, &inject);
    let (head, none) = b.hc_mix(&out, &last, cfg.rms_norm_eps);
    assert!(none.is_none());
    [&res, &mixed, &inject, &out, &head].iter().map(|t| b.to_host(t)).collect()
}

/// The PLE layer over several passes of one sequence (the convolution and the n-gram history carry over).
fn ple_ops<B: Backend>(b: &mut B, cfg: &Config) -> Vec<Vec<f32>> {
    let q = cfg.qwen4().unwrap();
    let p = q.ple.clone().unwrap();
    let (hc, h) = (q.hc, cfg.hidden_size);
    let wide = hc * h;
    let mut rng = Rng(2);
    let table = TensorRef::from_f32(vec![p.rows(), p.row_dim()], &rng.vec(p.rows() * p.row_dim(), 1.0));
    let w = PleWeights {
        table: b.load_table(&table).unwrap(),
        key: b.load_matrix(&rng.mat(wide, p.embed_dim, 0.3)).unwrap(),
        value: b.load_matrix(&rng.mat(h, p.embed_dim, 0.3)).unwrap(),
        norm_key: b.load_vector(&rng.vec(wide, 0.1)).unwrap(),
        norm_query: b.load_vector(&rng.vec(wide, 0.1)).unwrap(),
        norm_conv: b.load_vector(&rng.vec(wide, 0.1)).unwrap(),
        conv: b.load_vector(&rng.vec(wide * p.conv_kernel, 0.4)).unwrap(),
    };
    let mut store = b.new_store(&StoreSpec::new(cfg.clone(), 2, 2)).unwrap();
    b.clear_slot(&mut store, 0);
    let mut outs = Vec::new();
    let mut at = 0;
    for (i, n) in [7usize, 1, 1, 5, 20, 1].into_iter().enumerate() {
        let mut ids = tokens(n, at);
        if n > 3 {
            ids[2] = p.eos; // (a segment's end)
        }
        b.begin_pass(&pass(at, &ids));
        let res = input(b, &mut Rng(10 + i as u64), wide, 1.0);
        let y = b.ple(&mut store, &w, &res, cfg.rms_norm_eps);
        outs.push(b.to_host(&y));
        at += n;
    }
    outs
}

/// The indexed attention over several passes of one sequence, past the point where the indexer cuts
/// the keys short (position 12 of the tiny model).
fn attention_ops<B: Backend>(b: &mut B, cfg: &Config) -> Vec<Vec<f32>> {
    attention_run(b, cfg, &[9, 1, 6, 30, 1, 1, 40, 1], 2)
}

/// [`attention_ops`] for a longer sequence of a model with a wide budget (1,200 positions: five
/// chunks of keys, so the splits of the decode passes have ranges of their own).
fn attention_long_ops<B: Backend>(b: &mut B, cfg: &Config) -> Vec<Vec<f32>> {
    let mut cfg = cfg.clone();
    if let opokay_model::Family::Qwen4(q) = &mut cfg.family {
        q.budget = 1200;
        q.ratio = 4;
    }
    attention_run(b, &cfg, &[700, 600, 1, 1, 5, 1, 16, 1, 40, 1], 1400usize.div_ceil(PAGE) + 1)
}

fn attention_run<B: Backend>(b: &mut B, cfg: &Config, lens: &[usize], pages: usize) -> Vec<Vec<f32>> {
    let q = cfg.qwen4().unwrap();
    let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let mut rng = Rng(3);
    let (qn, kn) = (b.load_vector(&rng.vec(hd, 0.1)).unwrap(), b.load_vector(&rng.vec(hd, 0.1)).unwrap());
    let idx = IndexerWeights {
        qk: b.load_matrix(&rng.mat((q.idx_heads + 1) * q.idx_dim, cfg.hidden_size, 0.1)).unwrap(),
        q_norm: b.load_vector(&rng.vec(q.idx_dim, 0.1)).unwrap(),
        k_norm: b.load_vector(&rng.vec(q.idx_dim, 0.1)).unwrap(),
    };
    let mut store = b.new_store(&StoreSpec::new(cfg.clone(), pages, 2)).unwrap();
    b.clear_slot(&mut store, 0);
    let mut outs = Vec::new();
    let mut at = 0;
    for (i, &n) in lens.iter().enumerate() {
        b.begin_pass(&pass(at, &tokens(n, at)));
        let mut r = Rng(20 + i as u64);
        let qt = input(b, &mut r, nh * 2 * hd, 1.0);
        let kt = input(b, &mut r, nkv * hd, 1.0);
        let vt = input(b, &mut r, nkv * hd, 1.0);
        let iqk = input(b, &mut r, (q.idx_heads + 1) * q.idx_dim, 1.0);
        let o =
            b.indexed_attention(&mut store, 0, &Qkv { q: &qt, k: &kt, v: &vt, norms: Some((&qn, &kn)) }, &idx, &iqk);
        outs.push(b.to_host(&o));
        at += n;
    }
    outs
}

/// The Gated DeltaNet (Qwen4 gates its norm with `sigmoid(z)`) over several passes of one sequence.
fn deltanet_ops<B: Backend>(b: &mut B, cfg: &Config) -> Vec<Vec<f32>> {
    let d = cfg.deltanet().unwrap();
    let nv = d.v_heads;
    let mut rng = Rng(4);
    let cd = d.conv_dim();
    let w = DeltaNetWeights {
        conv: b.load_vector(&rng.vec(cd * d.conv_kernel, 0.4)).unwrap(),
        a_neg: b.load_vector(&rng.vec(nv, 1.0).iter().map(|v| -v.abs() - 0.1).collect::<Vec<_>>()).unwrap(),
        dt_bias: b.load_vector(&rng.vec(nv, 1.0)).unwrap(),
        norm: b.load_vector(&rng.vec(d.v_dim, 1.0)).unwrap(),
        sigmoid_gate: true,
    };
    let mut store = b.new_store(&StoreSpec::new(cfg.clone(), 2, 2)).unwrap();
    b.clear_slot(&mut store, 0);
    let mut outs = Vec::new();
    let mut at = 0;
    for (i, n) in [9usize, 1, 6, 30, 1].into_iter().enumerate() {
        b.begin_pass(&pass(at, &tokens(n, at)));
        let mut r = Rng(30 + i as u64);
        let qkv = input(b, &mut r, cd, 1.0);
        let z = input(b, &mut r, nv * d.v_dim, 1.0);
        let ba = input(b, &mut r, 2 * nv, 1.0);
        let o = b.deltanet(&mut store, 0, &qkv, &z, &ba, &w);
        outs.push(b.to_host(&o));
        at += n;
    }
    outs
}

fn compare(
    what: &str,
    ops: impl Fn(&mut QwenGpu, &Config) -> Vec<Vec<f32>>,
    cpu: impl Fn(&mut Cpu, &Config) -> Vec<Vec<f32>>,
) {
    let cfg = Config::from_hf_dir(&dir()).unwrap();
    let mut gpu = GpuBackend::new().unwrap();
    gpu.set_gemm(GemmKind::F32);
    gpu.set_gemv(Gemv::F32);
    let mut backend = QwenGpu::new(gpu, Quant::Bf16);
    backend.kv_f16 = false;
    let (a, b) = (ops(&mut backend, &cfg), cpu(&mut Cpu::new(), &cfg));
    let mut worst = 0f64;
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let e = rel(x, y);
        eprintln!("{what} {i}: {e:.2e}");
        worst = worst.max(e);
    }
    assert!(worst < 1e-4, "{what}: {worst:.2e}");
}

#[test]
#[ignore]
fn hyper_connections_match_cpu() {
    compare("hc", hc_ops::<QwenGpu>, hc_ops::<Cpu>);
}

#[test]
#[ignore]
fn ple_matches_cpu() {
    compare("ple", ple_ops::<QwenGpu>, ple_ops::<Cpu>);
}

#[test]
#[ignore]
fn indexed_attention_matches_cpu() {
    compare("attention", attention_ops::<QwenGpu>, attention_ops::<Cpu>);
}

#[test]
#[ignore]
fn indexed_attention_long_matches_cpu() {
    compare("attention (long)", attention_long_ops::<QwenGpu>, attention_long_ops::<Cpu>);
}

#[test]
#[ignore]
fn deltanet_matches_cpu() {
    compare("deltanet", deltanet_ops::<QwenGpu>, deltanet_ops::<Cpu>);
}

/// A verified pass and a rollback to each kept length leave the state as feeding the tokens one at
/// a time does (the PLE layer's convolution and ids, the DeltaNet states, the KV).
fn rollback_matches_plain<B: opokay_model::Backend>(backend: B) {
    use opokay_model::{Options, argmax};
    let mut model = Model::load(&dir(), backend, Options { kv_tokens: 512, slots: 1, snapshots: 0 }).unwrap();
    let ids: Vec<u32> = (0..40).map(|i| (i * 7919 % 500) as u32 + 2).collect();
    let mut st = model.new_state().unwrap();
    let mut logits = model.forward(&mut st, &ids, false, false).unwrap().logits;
    let (mut toks, mut plain) = (vec![], vec![]);
    for _ in 0..7 {
        let t = argmax(&logits);
        toks.push(t);
        logits = model.forward(&mut st, &[t], false, false).unwrap().logits;
        plain.push(logits.clone());
    }
    model.free_state(st);
    let vocab = model.cfg.vocab_size;
    for keep in 1..7 {
        let mut st = model.new_state().unwrap();
        model.forward(&mut st, &ids, false, false).unwrap();
        let (rows, _) = model.verify(&mut st, &toks).unwrap();
        for j in 0..7 {
            let (a, b) = (&rows[j * vocab..(j + 1) * vocab], &plain[j]);
            assert!(
                a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-4 * y.abs().max(1.0)),
                "row {j} of the verified pass"
            );
        }
        model.rollback(&mut st, 7, keep);
        let l = model.forward(&mut st, &[toks[keep]], false, false).unwrap().logits;
        assert!(
            l.iter().zip(&plain[keep]).all(|(x, y)| (x - y).abs() <= 1e-4 * y.abs().max(1.0)),
            "the token fed after a rollback to {keep}"
        );
        model.free_state(st);
    }
}

#[test]
#[ignore]
fn rollback_matches_plain_on_gpu() {
    rollback_matches_plain(QwenGpu::new(GpuBackend::new().unwrap(), Quant::Auto));
}

/// A snapshot resumed by a later prompt continues as the sequence it was taken from does (the
/// KV pages, forked and copied on write, the DeltaNet and PLE states).
fn resume_matches_plain<B: opokay_model::Backend>(backend: B) {
    use opokay_model::{Options, argmax};
    let mut model = Model::load(&dir(), backend, Options { kv_tokens: 512, slots: 3, snapshots: 2 }).unwrap();
    let ids: Vec<u32> = (0..40).map(|i| (i * 7919 % 500) as u32 + 2).collect();
    let mut st = model.new_state().unwrap();
    let mut logits = model.forward(&mut st, &ids, false, false).unwrap().logits;
    let mut toks = ids.clone();
    for _ in 0..3 {
        let t = argmax(&logits);
        toks.push(t);
        logits = model.forward(&mut st, &[t], false, false).unwrap().logits;
    }
    assert!(model.snapshot(&st).unwrap());
    // the original goes on
    let next = argmax(&logits);
    let want = model.forward(&mut st, &[next], false, false).unwrap().logits;
    model.free_state(st);
    // a prompt that starts with the snapshot's tokens continues it
    let mut prompt = toks.clone();
    prompt.push(next);
    let mut st = model.resume(&prompt).unwrap();
    assert_eq!(st.pos, toks.len(), "resumed from the snapshot");
    let got = model.forward(&mut st, &[next], false, false).unwrap().logits;
    assert!(got.iter().zip(&want).all(|(x, y)| (x - y).abs() <= 1e-4 * y.abs().max(1.0)), "the resumed sequence");
    model.free_state(st);
}

#[test]
#[ignore]
fn resume_matches_plain_on_gpu() {
    resume_matches_plain(QwenGpu::new(GpuBackend::new().unwrap(), Quant::Auto));
}
