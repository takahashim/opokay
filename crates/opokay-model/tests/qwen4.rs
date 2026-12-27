//! Qwen4 against HF transformers (5.28.dev, f32, CPU): `tests/golden/qwen4_tiny` is a tiny model
//! of the real checkpoint's names and shapes (`tests/golden/gen_qwen4_tiny.py` writes it) and
//! `golden.json` its layers' outputs (every residual stream) and logits for 40 tokens, one of
//! which ends a segment. Its indexer picks 2 groups of 4 positions, so attention is cut short
//! from position 12 on.

use std::path::Path;

use opokay_model::{Config, Model};
use serde_json::Value;

fn dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/qwen4_tiny")
}

fn golden() -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir().join("golden.json")).unwrap()).unwrap()
}

fn floats(v: &Value) -> Vec<f32> {
    match v {
        Value::Array(a) => a.iter().flat_map(floats).collect(),
        v => vec![v.as_f64().unwrap() as f32],
    }
}

/// The largest difference, relative to the largest value of `want`.
fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(got.iter().all(|v| v.is_finite()), "NaN or infinite values");
    worst / scale
}

#[test]
fn config_of_the_tiny_model() {
    let cfg = Config::from_hf_dir(&dir()).unwrap();
    let q = cfg.qwen4().expect("Qwen4");
    assert_eq!((cfg.hidden_size, cfg.num_layers(), cfg.rotary_dim), (64, 4, 8));
    assert_eq!((q.hc, q.hc_lowrank, q.idx_heads, q.idx_dim, q.budget, q.ratio), (4, 16, 2, 16, 8, 4));
    assert!(q.sigmoid_gate && cfg.deltanet().is_some());
    let p = q.ple.as_ref().expect("a PLE layer");
    assert_eq!((p.layer, p.heads(), p.row_dim(), p.rows()), (1, 4, 8, 4062));
    // the constants HF derived from its configuration and stored with the weights (`layer_multipliers`,
    // `ngram_heads_offsets` and `ngram_heads_vocab_sizes` of the PLE layer)
    assert_eq!(p.multipliers, [4295158889763781, 17440218147737327, 1270917961434445]);
    assert_eq!(p.head_offsets, [0, 1009, 2022, 3041]);
    assert_eq!(p.head_vocab, [1009, 1013, 1019, 1021]);
}

#[test]
fn matches_hf() {
    let g = golden();
    let ids: Vec<u32> = g["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let mut model = Model::open(&dir()).unwrap();
    let mut st = model.new_state().unwrap();
    let f = model.forward(&mut st, &ids, true, true).unwrap();
    // (a trace holds each layer's output, then the mixed streams the output matrix reads)
    let layers = g["layers"].as_array().unwrap();
    assert_eq!(f.hidden.len(), layers.len() + 1);
    for (i, want) in layers.iter().enumerate() {
        let e = rel_err(&f.hidden[i], &floats(want));
        eprintln!("layer {i}: {e:.2e}");
        assert!(e < 1e-4, "layer {i} output differs by {e:.2e}");
    }
    let e = rel_err(&f.logits, &floats(&g["logits"]));
    eprintln!("logits: {e:.2e}");
    assert!(e < 1e-4, "logits differ by {e:.2e}");
}

/// The same tokens fed in pieces (what a prompt in chunks and then one token at a time does) give the
/// same logits: the DeltaNet and PLE states, the indexer's keys and the groups pooled from them
/// carry over.
#[test]
fn pieces_match_one_pass() {
    let g = golden();
    let ids: Vec<u32> = g["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let want = floats(&g["logits"]);
    let vocab = want.len() / ids.len();
    for pieces in [vec![40], vec![13, 1, 1, 5, 20], vec![1; 40], vec![3, 14, 2, 21]] {
        let mut model = Model::open(&dir()).unwrap();
        let mut st = model.new_state().unwrap();
        let mut got = Vec::new();
        let mut at = 0;
        for &n in &pieces {
            got.extend(model.forward(&mut st, &ids[at..at + n], true, false).unwrap().logits);
            at += n;
        }
        assert_eq!(at, ids.len());
        let e = rel_err(&got, &want);
        eprintln!("{pieces:?}: {e:.2e} ({} logits of {vocab})", got.len());
        assert!(e < 1e-4, "{pieces:?}: logits differ by {e:.2e}");
    }
}

/// The hash constants of the real model, as its GGUF file records them (`qwen4exp.ple.*` of
/// unsloth/Qwen4-35B-A3B-GGUF), derived from its configuration alone: the table's layout and
/// the multipliers do not depend on the weights.
#[test]
fn ple_constants_of_the_real_model() {
    // (layer 1, one PLE layer, 2048 wide, 3-grams of 8 heads, a kernel of 4; vocabulary 248,320,
    // 10,000,000 rows as the base of a head, seed 1234, the end of a segment 248,044)
    let p = opokay_model::Ple::derive(1, 0, 2048, 3, 8, 4, 248320, 10_000_000, 1234, 248044);
    assert_eq!(p.multipliers, [23703573157769, 20109073645365, 8052911324071]);
    assert_eq!(p.head_offsets[..4], [0, 10000019, 20000098, 30000201]);
    assert_eq!(p.head_vocab[..4], [10000019, 10000079, 10000103, 10000121]);
    assert_eq!((p.heads(), p.row_dim()), (16, 128));
    // (the table has 160,003,584 rows once padded to a multiple of 512)
    assert!(p.rows() <= 160_003_584 && p.rows() > 160_003_584 - 512, "{} rows", p.rows());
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
fn rollback_matches_plain_on_cpu() {
    rollback_matches_plain(opokay_model::Cpu::new());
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
fn resume_matches_plain_on_cpu() {
    resume_matches_plain(opokay_model::Cpu::new());
}

/// With the KV arena full, a prompt still resumes its snapshot: the other snapshots give way for the
/// page it needs, and with none left the snapshot becomes the sequence itself.
#[test]
fn resume_makes_room_in_a_full_arena() {
    use opokay_model::{Cpu, Options};
    let ids = |n: usize, by: usize| (0..n).map(|i| (i * by % 500) as u32 + 2).collect::<Vec<u32>>();
    let (a, b) = (ids(131, 7919), ids(131, 104729));
    // (a page is 128 tokens: `a`'s snapshot takes two pages, `b` two and its snapshot one more)
    for (pages, others) in [(5, true), (4, false)] {
        let opts = Options { kv_tokens: pages * 128, slots: 3, snapshots: 2 };
        let mut m = Model::load(&dir(), Cpu::new(), opts).unwrap();
        let mut st = m.new_state().unwrap();
        m.forward(&mut st, &a[..130], false, false).unwrap();
        assert!(m.snapshot(&st).unwrap());
        let want = m.forward(&mut st, &a[130..], false, false).unwrap().logits;
        m.free_state(st);
        let mut live = m.new_state().unwrap();
        m.forward(&mut live, &b[..130], false, false).unwrap();
        if others {
            assert!(m.snapshot(&live).unwrap());
        }
        let mut st = m.resume(&a).unwrap();
        assert_eq!(st.pos, 130);
        assert_eq!(m.forward(&mut st, &a[130..], false, false).unwrap().logits, want);
        m.free_state(st);
        m.free_state(live);
    }
}
