//! Inkling 2 Mini's CPU reference against HF transformers (main, f32, CPU): `tests/golden/inkling2_tiny` is a
//! tiny random model with every part of the real one (`tests/golden/gen_inkling2_tiny.py` writes it:
//! 8 layers in blocks of 2, the loop over layers 2..5 three times, a window of 8 and a relative extent of 16
//! under a 40-token prompt) and `golden.json` its layer visits' outputs and logits.

use std::path::Path;

use opokay_model::inkling2::Model;
use serde_json::Value;

fn dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/inkling2_tiny")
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
    assert!(got.iter().all(|v| v.is_finite()), "NaN or infinite values");
    got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
}

fn ids(g: &Value) -> Vec<u32> {
    g["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

#[test]
fn matches_hf() {
    let g = golden();
    let ids = ids(&g);
    let model = Model::open(&dir()).unwrap();
    assert_eq!(model.cfg.visits().len(), 16);
    let mut st = model.new_state();
    let mut trace = Vec::new();
    let logits = model.forward(&mut st, &ids, Some(&mut trace)).unwrap();
    let visits = g["visits"].as_array().unwrap();
    assert_eq!(trace.len(), visits.len());
    for (i, (got, want)) in trace.iter().zip(visits).enumerate() {
        let e = rel_err(got, &floats(want));
        eprintln!("visit {i}: {e:.2e}");
        // (f32 against f32 with different summation orders: 5e-7 at the first visit, growing smoothly
        // to 1.5e-5 at the last; a wrong formula would show as a step of orders of magnitude)
        assert!(e < 1e-4, "visit {i}: {e:.2e}");
    }
    let e = rel_err(&logits, &floats(&g["logits"]));
    eprintln!("logits: {e:.2e}");
    assert!(e < 1e-4, "logits: {e:.2e}");
}

/// The prompt in pieces (with the convolutions' histories and the keys carried over) gives the one-pass logits.
#[test]
fn pieces_match_one_pass() {
    let g = golden();
    let ids = ids(&g);
    let model = Model::open(&dir()).unwrap();
    let v = model.cfg.vocab_unpadded;
    let mut st = model.new_state();
    let whole = model.forward(&mut st, &ids, None).unwrap();
    let mut st = model.new_state();
    let mut got = Vec::new();
    let mut at = 0;
    for n in [7, 1, 12, 1, 1, 18] {
        got.extend(model.forward(&mut st, &ids[at..at + n], None).unwrap());
        at += n;
    }
    assert_eq!(at, ids.len());
    assert_eq!(got.len(), ids.len() * v);
    let e = rel_err(&got, &whole);
    eprintln!("pieces vs one pass: {e:.2e}");
    assert!(e < 1e-5, "{e:.2e}");
}
