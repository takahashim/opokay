//! Qwen2 (Qwen2.5-0.5B) against HF transformers: `tests/golden/qwen2.5-0.5b.forward.json` is
//! torobi's oracle (transformers 5.16.1, f32, CPU): for two inputs, the final-normed hidden state of
//! every position and the 10 largest logits of the last one.
//!
//! The model is Qwen/Qwen2.5-0.5B in the Hugging Face cache (`hf download Qwen/Qwen2.5-0.5B`); without
//! it the tests skip, unless `OPOKAY_REQUIRE_GOLDEN=1`.

use std::path::{Path, PathBuf};

use opokay_core::hub;
use opokay_model::{Config, Format, Message, Model, Tokenizer};
use serde_json::Value;

fn snapshot(repo: &str, file: &str) -> Option<PathBuf> {
    match hub::snapshot(repo) {
        Ok(p) if p.join(file).exists() => Some(p),
        _ if std::env::var("OPOKAY_REQUIRE_GOLDEN").is_ok_and(|v| v == "1") => panic!("{repo} is required"),
        _ => {
            eprintln!("skipped: {repo} ({file}) is not in the Hugging Face cache");
            None
        }
    }
}

fn oracle() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/qwen2.5-0.5b.forward.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn config_of_qwen2_5_0_5b() {
    let Some(dir) = snapshot("Qwen/Qwen2.5-0.5B", "config.json") else { return };
    let cfg = Config::from_hf_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    assert!(cfg.qwen2 && cfg.tie_embeddings && cfg.gemma.is_none() && cfg.moe.is_none());
    assert_eq!((cfg.hidden_size, cfg.num_layers(), cfg.num_heads, cfg.num_kv_heads), (896, 24, 14, 2));
    assert_eq!((cfg.head_dim, cfg.rotary_dim, cfg.intermediate_size, cfg.vocab_size), (64, 64, 4864, 151936));
    assert_eq!((cfg.rope_theta, cfg.rms_norm_eps), (1e6, 1e-6));
    assert!(matches!(Format::of(&cfg), Format::Qwen2 { system: Some(_) }));
}

#[test]
fn sliding_window_is_refused() {
    let text = r#"{"model_type": "qwen2", "use_sliding_window": true, "hidden_size": 64, "num_attention_heads": 4,
        "num_key_value_heads": 2, "num_hidden_layers": 2, "intermediate_size": 128, "vocab_size": 100,
        "rope_theta": 10000.0}"#;
    let e = Config::from_hf_json(text).unwrap_err().to_string();
    assert!(e.contains("use_sliding_window"), "{e}");
    let ok = text.replace("true", "false");
    assert!(Config::from_hf_json(&ok).is_ok());
}

fn ids_of(c: &Value) -> Vec<u32> {
    c["input_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

/// The oracle's inputs encode to the same ids (and so the tokenizer needs no change for Qwen2.5).
/// (The oracle keeps the first 8 tokens of an input: its ids are the start of the encoding.)
#[test]
fn tokenizer_matches_oracle() {
    let Some(dir) = snapshot("Qwen/Qwen2.5-0.5B", "tokenizer.json") else { return };
    let tok = Tokenizer::from_hf_json(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
    for c in oracle()["cases"].as_array().unwrap() {
        let ids = ids_of(c);
        assert_eq!(tok.encode(c["text"].as_str().unwrap())[..ids.len()], ids[..]);
    }
}

#[test]
#[ignore]
fn matches_hf() {
    let Some(dir) = snapshot("Qwen/Qwen2.5-0.5B", "model.safetensors") else { return };
    let mut model = Model::open(&dir).unwrap();
    let hidden_size = model.cfg.hidden_size;
    let (mut worst_hidden, mut worst_logit) = (0f64, 0f64);
    for c in oracle()["cases"].as_array().unwrap() {
        let ids = ids_of(c);
        let mut st = model.new_state().unwrap();
        let f = model.forward(&mut st, &ids, false, true).unwrap();
        model.free_state(st);
        let got = f.hidden.last().unwrap();
        assert_eq!(got.len(), ids.len() * hidden_size);
        let want: Vec<f64> = c["hidden"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| r.as_array().unwrap().iter())
            .map(|v| v.as_f64().unwrap())
            .collect();
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        // (`f64::max` below drops a NaN)
        assert!(got.iter().all(|g| g.is_finite()), "{:?}: values not finite", c["text"].as_str().unwrap());
        let err = got.iter().zip(&want).fold(0f64, |m, (&g, &w)| m.max((g as f64 - w).abs())) / scale;
        eprintln!("{:?}: hidden error {err:.2e} (of {scale:.1})", c["text"].as_str().unwrap());
        worst_hidden = worst_hidden.max(err);

        let logits = &f.logits[f.logits.len() - model.cfg.vocab_size..];
        for (rank, t) in c["top_logits"].as_array().unwrap().iter().enumerate() {
            let (id, value) = (t["id"].as_u64().unwrap() as usize, t["value"].as_f64().unwrap());
            let e = (logits[id] as f64 - value).abs();
            worst_logit = worst_logit.max(e);
            assert!(e < 1e-2, "{:?}: logit of rank {rank} (token {id}): {} against {value}", c["text"], logits[id]);
        }
        let best = opokay_model::argmax(logits) as u64;
        assert_eq!(best, c["top_logits"][0]["id"].as_u64().unwrap(), "{:?}: the next token", c["text"]);
    }
    eprintln!("worst hidden error {worst_hidden:.2e}, worst top-10 logit error {worst_logit:.2e}");
    assert!(worst_hidden < 1e-4, "hidden-state error {worst_hidden}");
}

/// The ChatML template of Qwen2.5-Instruct, as HF renders it (`tests/golden/qwen2_chat.jsonl`).
#[test]
fn chat_template_matches_hf() {
    let Some(dir) = snapshot("Qwen/Qwen2.5-0.5B-Instruct", "tokenizer.json") else { return };
    let tok = Tokenizer::from_hf_json(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
    // (the default system prompt comes from the checkpoint's own template)
    let cfg = Config::from_hf_dir(&dir).unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/qwen2_chat.jsonl");
    let mut n = 0;
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let c: Value = serde_json::from_str(line).unwrap();
        let messages: Vec<Message> = c["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| {
                let content = m["content"].as_str().unwrap();
                match m["role"].as_str().unwrap() {
                    "system" => Message::system(content),
                    "user" => Message::user(content),
                    _ => Message::assistant(content),
                }
            })
            .collect();
        let opts = opokay_model::ChatOptions {
            format: Format::of(&cfg),
            add_generation_prompt: c["add_generation_prompt"].as_bool().unwrap(),
            ..Default::default()
        };
        let text = opokay_model::chat::render(&messages, &opts).unwrap();
        assert_eq!(text, c["text"].as_str().unwrap(), "{:?}", c["messages"]);
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(tok.encode(&text), want);
        n += 1;
    }
    assert!(n >= 6, "{n} conversations");
}

/// Texts (Japanese, code, runs of spaces and newlines, `<|im_start|>` in the middle, Unicode of
/// every kind) encode and decode as HF's tokenizers do (`tests/golden/qwen2_tokenizer.jsonl`, made
/// by `gen_tokenizer_qwen35.py` over Qwen2.5's `tokenizer.json`): the `tokenize` of the worker.
#[test]
fn encodes_like_hf() {
    let Some(dir) = snapshot("Qwen/Qwen2.5-0.5B", "tokenizer.json") else { return };
    let tok = Tokenizer::from_hf_json(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/qwen2_tokenizer.jsonl");
    let mut n = 0;
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let c: Value = serde_json::from_str(line).unwrap();
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let got = tok.encode(text);
        assert_eq!(got, want, "encode {:?}", &text[..text.len().min(60)]);
        assert_eq!(tok.decode(&got, false), c["decoded"].as_str().unwrap());
        n += 1;
    }
    assert!(n > 30, "{n} texts");
}
