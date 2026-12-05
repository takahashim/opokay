//! Compares the CPU reference with `tests/golden/logits_qwen35_0_8b.jsonl` (HF transformers,
//! f32). Slow in debug builds; run with
//! `cargo test --release -p opokay-model -- --ignored --nocapture`.
//!
//! `OPOKAY_QWEN35` selects the model: the HF checkpoint directory, or a GGUF file
//! (default: the Qwen/Qwen3.5-0.8B snapshot in the Hugging Face cache).
//! `OPOKAY_QWEN35_GOLDEN` selects another golden file (an absolute path).
//! `OPOKAY_QWEN35_LOSSY=1` is for quantized GGUF files: the logits then only have to agree
//! with HF's closely, not exactly.

use std::path::{Path, PathBuf};

use opokay_model::{Model, argmax};
use serde_json::Value;

fn model_path() -> PathBuf {
    match std::env::var("OPOKAY_QWEN35") {
        Ok(p) => PathBuf::from(p),
        Err(_) => opokay_core::hub::snapshot("Qwen/Qwen3.5-0.8B").expect("Qwen/Qwen3.5-0.8B in the HF cache"),
    }
}

fn cases() -> Vec<Value> {
    let golden = std::env::var("OPOKAY_QWEN35_GOLDEN")
        .map(PathBuf::from)
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/logits_qwen35_0_8b.jsonl"));
    std::fs::read_to_string(golden).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn lossy() -> bool {
    std::env::var("OPOKAY_QWEN35_LOSSY").is_ok_and(|v| v == "1")
}

fn rel(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs().max(1e-6)
}

#[test]
#[ignore]
fn matches_hf() {
    let mut model = Model::open(&model_path()).unwrap();
    let vocab = model.cfg.vocab_size;
    let mut worst_hidden = 0f64;
    for c in &cases() {
        let name = c["name"].as_str().unwrap();
        let ids = u32s(&c["ids"]);
        let mut st = model.new_state().unwrap();
        let f = model.forward(&mut st, &ids, true, true).unwrap();
        model.free_state(st);
        assert_eq!(f.rows, ids.len());
        let last = &f.logits[(ids.len() - 1) * vocab..];

        // Where do we first leave HF? (per-layer activation statistics, last position and total)
        let layers = c["layers"].as_array().unwrap();
        assert_eq!(layers.len(), f.hidden.len(), "{name}: number of hidden states");
        let h = model.cfg.hidden_size;
        let mut line = String::new();
        for (i, (want, got)) in layers.iter().zip(&f.hidden).enumerate() {
            let all_sq: f64 = got.iter().map(|&v| v as f64 * v as f64).sum();
            let tail = &got[got.len() - h..];
            let sq: f64 = tail.iter().map(|&v| v as f64 * v as f64).sum();
            let e = rel(all_sq, want["all_sq_sum"].as_f64().unwrap()).max(rel(sq, want["sq_sum"].as_f64().unwrap()));
            worst_hidden = worst_hidden.max(e);
            if i % 4 == 0 || i + 1 == layers.len() || e > 1e-3 {
                line += &format!(" {i}:{e:.1e}");
            }
        }
        eprintln!("{name}: hidden-state rel err by layer:{line}");

        // Logits.
        let top_ids = u32s(&c["top_ids"]);
        let top_vals = f64s(&c["top_logits"]);
        let max_err =
            top_ids.iter().zip(&top_vals).map(|(&i, &v)| (last[i as usize] as f64 - v).abs()).fold(0.0, f64::max);
        let sum: f64 = last.iter().map(|&v| v as f64).sum();
        let sq: f64 = last.iter().map(|&v| v as f64 * v as f64).sum();
        eprintln!(
            "{name}: top20 max abs err {max_err:.2e}, logits sum rel err {:.1e}, sq rel err {:.1e}",
            rel(sum, c["logits_sum"].as_f64().unwrap()),
            rel(sq, c["logits_sq_sum"].as_f64().unwrap())
        );

        // argmax at every position.
        let want_arg = u32s(&c["argmax_all"]);
        let got_arg: Vec<u32> = f.logits.chunks(vocab).map(argmax).collect();
        let wrong: Vec<usize> = (0..want_arg.len()).filter(|&i| want_arg[i] != got_arg[i]).collect();
        eprintln!(
            "{name}: argmax differs at {} of {} positions {:?}",
            wrong.len(),
            want_arg.len(),
            &wrong[..wrong.len().min(8)]
        );

        // Greedy continuation (prefill, then one token per call).
        let want = u32s(&c["greedy"]);
        let got = model.generate(&ids, want.len()).unwrap();
        let agree = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
        eprintln!("{name}: greedy agrees for {agree}/{} tokens", want.len());

        if lossy() {
            let agree = want_arg.len() - wrong.len();
            assert!(
                agree * 10 >= want_arg.len() * 9,
                "{name}: argmax agrees at only {agree}/{} positions",
                want_arg.len()
            );
            assert_eq!(*got_arg.last().unwrap(), top_ids[0], "{name}: next token");
            // Q8_0 weights (and a quantized, tied output matrix) move logits of size ~20 by a few percent.
            assert!(max_err < 0.05 * top_vals[0].abs(), "{name}: top-20 logits err {max_err}");
        } else {
            assert!(max_err < 1e-3, "{name}: top-20 logits err {max_err}");
            assert!(wrong.is_empty(), "{name}: argmax differs");
            assert_eq!(got, want, "{name}: greedy output differs");
        }
    }
    assert!(worst_hidden < if lossy() { 3e-2 } else { 1e-4 }, "hidden-state error {worst_hidden}");
}

/// Feeding a sequence in pieces gives the same logits as in one call (the state carries over).
#[test]
#[ignore]
fn pieces_equal_whole() {
    let mut model = Model::open(&model_path()).unwrap();
    let c = cases().into_iter().find(|c| c["name"] == "long_en").unwrap();
    let ids = u32s(&c["ids"]);
    let whole = {
        let mut st = model.new_state().unwrap();
        let f = model.forward(&mut st, &ids, false, false).unwrap();
        model.free_state(st);
        f.logits
    };
    // 1 token, 100 tokens (more than a conv window, and not a multiple of anything), the rest.
    let mut st = model.new_state().unwrap();
    let cuts = [1, 101, ids.len()];
    let mut from = 0;
    let mut last = Vec::new();
    for &to in &cuts {
        last = model.forward(&mut st, &ids[from..to], false, false).unwrap().logits;
        from = to;
    }
    assert_eq!(st.pos, ids.len());
    let err = opokay_core::testing::max_abs_diff(&whole, &last);
    eprintln!("pieces vs whole: max abs logit diff {err:.2e}");
    assert!(err < 1e-3);
}

/// A GGUF file keeps the value heads in tiled order (llama.cpp's converter reorders them when
/// there are more value heads than key heads). Reading them as grouped must be far worse.
#[test]
#[ignore]
fn gguf_value_heads_are_tiled() {
    use opokay_model::VOrder;
    let mut model = Model::open(&model_path()).unwrap();
    let d = model.cfg.deltanet().expect("a Qwen3.5 model");
    if d.v_heads == d.k_heads || d.v_order != VOrder::Tiled {
        eprintln!("skipped: needs a GGUF model with more value heads than key heads");
        return;
    }
    let c = cases().into_iter().find(|c| c["name"] == "ja_chat").unwrap();
    let ids = u32s(&c["ids"]);
    let want = f64s(&c["top_logits"]);
    let top = u32s(&c["top_ids"]);
    let err = |model: &mut Model<_>| {
        let mut st = model.new_state().unwrap();
        let f = model.forward(&mut st, &ids, false, false).unwrap();
        model.free_state(st);
        top.iter().zip(&want).map(|(&i, &v)| (f.logits[i as usize] as f64 - v).abs()).fold(0.0, f64::max)
    };
    let tiled = err(&mut model);
    model.set_v_order(VOrder::Grouped).unwrap();
    let grouped = err(&mut model);
    eprintln!("top-20 max abs err: tiled {tiled:.2e}, grouped {grouped:.2e}");
    assert!(grouped > 10.0 * tiled, "the order should matter a lot");
}
