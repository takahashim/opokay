//! The tokenizer and the chat template against HF's (`tests/golden/qwen35_tokenizer_*.jsonl`).
//!
//! They need the Qwen/Qwen3.8-27B tokenizer files (and Qwen/Qwen3.5-0.8B for the 3.5 file) in the
//! Hugging Face cache: `hf download Qwen/Qwen3.8-27B --include tokenizer.json` (and the other
//! small files). Without them the tests skip, unless `OPOKAY_REQUIRE_GOLDEN=1`.

use std::path::{Path, PathBuf};

use opokay_model::chat::{ChatOptions, Effort, Message, Role, render};
use opokay_model::{StreamDecoder, Tokenizer};
use serde_json::Value;

fn snapshot(repo: &str) -> Option<PathBuf> {
    match opokay_core::hub::snapshot(repo) {
        Ok(p) if p.join("tokenizer.json").exists() => Some(p),
        _ if opokay_core::testing::models_required() => panic!("{repo} tokenizer is required"),
        _ => {
            eprintln!("skipped: {repo} tokenizer.json is not in the Hugging Face cache");
            None
        }
    }
}

fn cases(file: &str) -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden").join(file);
    std::fs::read_to_string(path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

fn check_encode(tok: &Tokenizer, golden: &str) {
    let mut n = 0;
    for c in cases(golden).iter().filter(|c| c["kind"] == "encode") {
        let text = c["text"].as_str().unwrap();
        let want = u32s(&c["ids"]);
        let got = tok.encode(text);
        assert_eq!(got, want, "encode {:?}", &text[..text.len().min(60)]);
        assert_eq!(
            tok.decode(&got, false),
            c["decoded"].as_str().unwrap(),
            "decode of {:?}",
            &text[..text.len().min(60)]
        );
        // Streaming gives the same text as decoding all at once.
        let mut d = StreamDecoder::new();
        let streamed: String = got.iter().map(|&i| d.push(tok, i, false)).collect::<String>() + &d.finish();
        assert_eq!(streamed, tok.decode(&got, false));
        n += 1;
    }
    eprintln!("{golden}: {n} texts encode and decode like HF");
    assert!(n > 20);
}

#[test]
fn encodes_like_hf_3_8() {
    if let Some(dir) = snapshot("Qwen/Qwen3.8-27B") {
        let tok = Tokenizer::from_hf_json(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
        check_encode(&tok, "qwen35_tokenizer_3_8.jsonl");
    }
}

#[test]
fn encodes_like_hf_3_5() {
    if let Some(dir) = snapshot("Qwen/Qwen3.5-0.8B") {
        let tok = Tokenizer::from_hf_json(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
        check_encode(&tok, "qwen35_tokenizer_3_5.jsonl");
    }
}

/// The tokenizer inside a GGUF file (merges and token types as llama.cpp's converter wrote them).
#[test]
fn gguf_tokenizer_encodes_like_hf() {
    let Some(dir) = std::env::var("OPOKAY_QWEN35_GGUF").ok().map(PathBuf::from).or_else(|| {
        let snaps = opokay_core::hub::snapshot("unsloth/Qwen3.5-0.8B-GGUF").ok()?;
        Some(snaps.join("Qwen3.5-0.8B-BF16.gguf")).filter(|p| p.exists())
    }) else {
        eprintln!("skipped: no Qwen3.5 GGUF file (set OPOKAY_QWEN35_GGUF)");
        return;
    };
    let g = opokay_core::gguf::Gguf::open(&dir).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    check_encode(&tok, "qwen35_tokenizer_3_5.jsonl");
}

/// LLM-jp-4.2's (Unigram), from the `t5` metadata of its GGUF file, or from the `tokenizer.json`
/// `OPOKAY_LLMJP4_TOKENIZER` names.
#[test]
fn llmjp4_encodes_like_hf() {
    let json = std::env::var("OPOKAY_LLMJP4_TOKENIZER").ok();
    if let Some(p) = &json {
        check_encode(&Tokenizer::from_hf_json(&std::fs::read_to_string(p).unwrap()).unwrap(), "llmjp4_tokenizer.jsonl");
    }
    let gguf = opokay_core::hub::snapshot("llm-jp/llm-jp-4.2-8b-thinking-GGUF")
        .map(|d| d.join("llm-jp-4.2-8b-thinking-Q4_K_M.gguf"))
        .ok()
        .filter(|p| p.exists());
    match gguf {
        Some(p) => {
            let g = opokay_core::gguf::Gguf::open(&p).unwrap();
            check_encode(&Tokenizer::from_gguf(&g).unwrap(), "llmjp4_tokenizer.jsonl");
        }
        None if json.is_none() => eprintln!("skipped: no LLM-jp-4.2 GGUF file in the Hugging Face cache"),
        None => {}
    }
}

fn message(v: &Value) -> Message {
    let content = v["content"].as_str().unwrap();
    match v["role"].as_str().unwrap() {
        "system" => Message::system(content),
        "user" => Message::user(content),
        "assistant" => {
            let m = Message::assistant(content);
            match v.get("reasoning_content").and_then(Value::as_str) {
                Some(r) => m.with_reasoning(r),
                None => m,
            }
        }
        r => panic!("role {r}"),
    }
}

#[test]
fn chat_template_matches_hf() {
    let Some(dir) = snapshot("Qwen/Qwen3.8-27B") else { return };
    let tok = Tokenizer::from_hf_json(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
    let mut n = 0;
    for c in cases("qwen35_tokenizer_3_8.jsonl").iter().filter(|c| c["kind"] == "chat") {
        let messages: Vec<Message> = c["messages"].as_array().unwrap().iter().map(message).collect();
        let k = &c["kwargs"];
        let mut o = ChatOptions::default();
        if let Some(b) = k.get("enable_thinking").and_then(Value::as_bool) {
            o.enable_thinking = b;
        }
        if let Some(b) = k.get("preserve_thinking").and_then(Value::as_bool) {
            o.preserve_thinking = b;
        }
        if let Some(b) = k.get("add_generation_prompt").and_then(Value::as_bool) {
            o.add_generation_prompt = b;
        }
        if let Some(e) = k.get("reasoning_effort").and_then(Value::as_str) {
            o.effort = e.parse::<Effort>().unwrap();
        }
        let text = render(&messages, &o).unwrap();
        assert_eq!(
            text,
            c["text"].as_str().unwrap(),
            "template for {k} with {} messages (last: {:?})",
            messages.len(),
            messages.last().map(|m| m.role == Role::Assistant)
        );
        assert_eq!(tok.encode(&text), u32s(&c["ids"]));
        n += 1;
    }
    eprintln!("{n} conversations render like HF");
    assert!(n >= 10);
}
