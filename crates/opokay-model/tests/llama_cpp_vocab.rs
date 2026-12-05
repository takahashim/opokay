//! The tokenizer against llama.cpp's own test data: `models/ggml-vocab-NAME.gguf` of a llama.cpp
//! checkout is a vocabulary with no weights, and `.inp` / `.out` beside it hold the texts
//! (`__ggml_vocab_test__` between them) and the token ids the reference tokenizer gives them
//! (`tests/test-tokenizer-0.cpp`: no BOS, special tokens in the text read as text).
//!
//! `OPOKAY_LLAMA_CPP_MODELS=~/git/llama.cpp/models cargo test --release -p opokay-model --test
//! llama_cpp_vocab -- --ignored --nocapture`. `OPOKAY_VOCABS=llama-bpe,qwen2` names the vocabularies
//! (those two by default).

use std::path::PathBuf;

use opokay_core::gguf::Gguf;
use opokay_model::{ChatOptions, Config, Format, Message, Tokenizer};

/// The texts of a `.inp` and the ids of a `.out`, one list per text.
fn cases(base: &str) -> (Vec<String>, Vec<Vec<u32>>) {
    let inp = std::fs::read_to_string(format!("{base}.inp")).unwrap();
    let out = std::fs::read_to_string(format!("{base}.out")).unwrap();
    let mut texts: Vec<String> = inp.split("\n__ggml_vocab_test__\n").map(str::to_string).collect();
    let mut ids: Vec<Vec<u32>> =
        out.split('\n').map(|l| l.split_whitespace().map(|t| t.parse().unwrap()).collect()).collect();
    // (the file ends with a newline after its last separator)
    assert_eq!(texts.pop().as_deref(), Some(""));
    assert_eq!(ids.pop(), Some(vec![]));
    assert_eq!(texts.len(), ids.len(), "{base}: texts and outputs differ in number");
    (texts, ids)
}

#[test]
#[ignore]
fn matches_llama_cpps_vocab_tests() {
    let Some(dir) = std::env::var_os("OPOKAY_LLAMA_CPP_MODELS").map(PathBuf::from) else {
        panic!("OPOKAY_LLAMA_CPP_MODELS names llama.cpp's models directory");
    };
    let names = std::env::var("OPOKAY_VOCABS").unwrap_or_else(|_| "llama-bpe,qwen2".into());
    let mut failed = 0;
    for name in names.split(',') {
        let base = dir.join(format!("ggml-vocab-{name}.gguf")).to_string_lossy().into_owned();
        let tok = Tokenizer::from_gguf(&Gguf::open(base.as_ref()).unwrap()).unwrap();
        let (texts, ids) = cases(&base);
        let mut bad = 0;
        for (text, want) in texts.iter().zip(&ids) {
            let got = tok.encode(text);
            if &got != want {
                bad += 1;
                println!("{name}: {text:?}\n  llama.cpp {want:?}\n  opokay    {got:?}");
            }
        }
        println!("{name}: {} of {} texts differ", bad, texts.len());
        failed += bad;
    }
    assert_eq!(failed, 0);
}

/// Token ids for a corpus, to compare with another tokenizer's outside: `OPOKAY_CORPUS` is a JSON
/// list of texts, `OPOKAY_TOKENIZER_JSON` a `tokenizer.json`, `OPOKAY_VOCAB_GGUF` a vocabulary
/// GGUF; `OPOKAY_IDS_OUT` gets `{"json": [[ids]..], "gguf": [[ids]..]}`.
#[test]
#[ignore]
fn dump_ids_of_a_corpus() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"));
    let texts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(var("OPOKAY_CORPUS")).unwrap()).unwrap();
    let from_json = Tokenizer::from_hf_json(&std::fs::read_to_string(var("OPOKAY_TOKENIZER_JSON")).unwrap()).unwrap();
    let from_gguf = Tokenizer::from_gguf(&Gguf::open(var("OPOKAY_VOCAB_GGUF").as_ref()).unwrap()).unwrap();
    let ids = |t: &Tokenizer| texts.iter().map(|s| t.encode(s)).collect::<Vec<_>>();
    let out = serde_json::json!({ "json": ids(&from_json), "gguf": ids(&from_gguf) });
    std::fs::write(var("OPOKAY_IDS_OUT"), out.to_string()).unwrap();
}

/// The prompts a checkpoint's chat format makes, to compare with HF's `apply_chat_template`
/// outside: `OPOKAY_CONVERSATIONS` is a JSON list of conversations (lists of `{role, content}`),
/// `OPOKAY_MODEL_DIR` the checkpoint, `OPOKAY_TODAY` the date a Llama 3.1+ template says;
/// `OPOKAY_RENDERS_OUT` gets the list of prompts (with the assistant's turn to come).
#[test]
#[ignore]
fn dump_chat_renders() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"));
    let conversations: Vec<Vec<serde_json::Value>> =
        serde_json::from_str(&std::fs::read_to_string(var("OPOKAY_CONVERSATIONS")).unwrap()).unwrap();
    let cfg = Config::from_hf_dir(var("OPOKAY_MODEL_DIR").as_ref()).unwrap();
    let opts = ChatOptions { format: Format::of(&cfg), today: Some(var("OPOKAY_TODAY")), ..Default::default() };
    let prompts: Vec<String> = conversations
        .iter()
        .map(|c| {
            let messages: Vec<Message> = c
                .iter()
                .map(|m| {
                    let text = m["content"].as_str().unwrap();
                    match m["role"].as_str().unwrap() {
                        "system" => Message::system(text),
                        "user" => Message::user(text),
                        _ => Message::assistant(text),
                    }
                })
                .collect();
            opokay_model::chat::render(&messages, &opts).unwrap()
        })
        .collect();
    std::fs::write(var("OPOKAY_RENDERS_OUT"), serde_json::to_string(&prompts).unwrap()).unwrap();
}
