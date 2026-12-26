//! The tokenizers: Qwen's byte-level BPE, read from an HF `tokenizer.json` or from GGUF
//! metadata, Gemma 4's SentencePiece-style BPE (GGUF `gemma4`) and LLM-jp-4's Unigram model
//! (`tokenizer.json`, GGUF `t5`).
//!
//! Encoding: split the text on the added tokens (`<|im_start|>`, `<think>`, ...), then
//! - byte-level: normalize the rest to NFC, cut it into pieces with the pre-tokenizer's regular
//!   expression, map each piece's bytes to the byte-level alphabet and merge pairs by rank;
//! - SentencePiece-style: spaces become `▁`, the text is cut only into runs of newlines and of
//!   other characters, and a run's characters (bytes, `<0xXX>`, for one the vocabulary lacks)
//!   are merged by rank; a run of newlines that is a token is that token;
//! - Unigram: a `▁` goes in front, spaces become `▁`, and the text is cut into the tokens whose
//!   scores add up to the most (a character the vocabulary lacks becomes its bytes).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use anyhow::{Context, Result, bail, ensure};
use fancy_regex::Regex;
use opokay_core::gguf::{Gguf, Value as Meta};
use serde_json::Value;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

/// Qwen3.5's pre-tokenizer pattern (its `tokenizer.json`, and llama.cpp's `qwen35`): a letter's
/// combining marks stay with it.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen2's (Qwen2.5's `tokenizer.json`, and llama.cpp's `qwen2`): Qwen3.5's without `\p{M}`, so
/// a combining mark that NFC leaves apart (Thai vowels, Arabic harakat) is a piece of its own.
const QWEN2_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Llama 3's (`tokenizer.json`, and llama.cpp's `llama-bpe`): Qwen2's, except that a number is
/// one to three digits, not one.
const LLAMA_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Inkling 2's (llama.cpp's `inkling2`, which is its GPT-4o pre-tokenizer): case-aware words (an upper-case
/// run, then a lower-case one, each with its contraction), digits in threes, and `/` allowed after the
/// punctuation's newlines.
const INKLING2_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// A token that is matched in the text as it is, before anything else.
#[derive(Debug, Clone)]
pub struct AddedToken {
    pub content: String,
    pub id: u32,
    /// `<|im_end|>` and the like; dropped by `decode(.., skip_special = true)`.
    pub special: bool,
}

#[derive(Default)]
struct PairHasher(u64);

impl Hasher for PairHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (x ^ (x >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type PairMap = HashMap<u64, (u32, u32), BuildHasherDefault<PairHasher>>;

fn pair(l: u32, r: u32) -> u64 {
    (l as u64) << 32 | r as u64
}

/// How a tokenizer turns text into the symbols it merges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    ByteLevel,
    SentencePiece,
    Unigram,
}

/// The tokens of a Unigram model by their text, as a trie over bytes, with their scores.
struct Unigram {
    /// `(node, byte) -> node`; the root is 0.
    next: HashMap<u64, u32, BuildHasherDefault<PairHasher>>,
    /// The token a node ends, if any, and its score.
    ends: Vec<Option<(u32, f64)>>,
    /// The score of a character that is no token: the lowest of the vocabulary's less 10, as in
    /// SentencePiece and HF's `tokenizers`.
    unk_score: f64,
}

impl Unigram {
    fn new(vocab: &[(String, u32, f64)]) -> Self {
        let mut u = Unigram { next: HashMap::default(), ends: vec![None], unk_score: 0.0 };
        for (text, id, score) in vocab {
            let mut node = 0u32;
            for &b in text.as_bytes() {
                let fresh = u.ends.len() as u32;
                node = *u.next.entry(pair(node, b as u32)).or_insert(fresh);
                if node == fresh {
                    u.ends.push(None);
                }
            }
            u.ends[node as usize] = Some((*id, *score));
        }
        u.unk_score = vocab.iter().map(|v| v.2).fold(f64::INFINITY, f64::min) - 10.0;
        u
    }

    /// The best cut of `text`: each piece's end and its token (`None`: a character that is none).
    /// Of two cuts with the same score, the one found first (the longer last piece) stays, as in
    /// HF's `tokenizers`.
    fn cut(&self, text: &str) -> Vec<(usize, Option<u32>)> {
        #[derive(Clone, Copy)]
        struct Best {
            score: f64,
            start: usize,
            id: Option<u32>,
        }
        let bytes = text.as_bytes();
        let mut best = vec![Best { score: f64::NEG_INFINITY, start: 0, id: None }; bytes.len() + 1];
        best[0].score = 0.0;
        for (at, c) in text.char_indices() {
            let here = best[at].score;
            let mut offer = |end: usize, score: f64, id: Option<u32>| {
                if here + score > best[end].score {
                    best[end] = Best { score: here + score, start: at, id };
                }
            };
            let (mut node, mut whole_char) = (0u32, false);
            for (i, &b) in bytes[at..].iter().enumerate() {
                let Some(&n) = self.next.get(&pair(node, b as u32)) else { break };
                node = n;
                if let Some((id, score)) = self.ends[n as usize] {
                    offer(at + i + 1, score, Some(id));
                    whole_char |= i + 1 == c.len_utf8();
                }
            }
            if !whole_char {
                offer(at + c.len_utf8(), self.unk_score, None);
            }
        }
        let mut cuts = Vec::new();
        let mut end = bytes.len();
        while end > 0 {
            cuts.push((end, best[end].id));
            end = best[end].start;
        }
        cuts.reverse();
        cuts
    }
}

pub struct Tokenizer {
    kind: Kind,
    /// The id of the single-byte token of each byte (`<0xXX>` for SentencePiece).
    byte_ids: [u32; 256],
    /// A character's token (SentencePiece).
    char_ids: HashMap<String, u32>,
    /// `(left, right) -> (rank, merged)`
    merges: PairMap,
    /// The bytes each id stands for (empty for unused ids).
    bytes: Vec<Vec<u8>>,
    added: Vec<AddedToken>,
    is_special: Vec<bool>,
    re: Regex,
    /// The text is normalized to NFC first (Qwen's `tokenizer.json` says so; Llama 3's has no
    /// normalizer, and llama.cpp's BPE does not normalize either).
    nfc: bool,
    /// With `ignore_merges` (Llama 3's `tokenizer.json`, llama.cpp's `llama-bpe`): the id of each
    /// token by its bytes. A piece that is a token as it is, is that token whether or not the
    /// merges would make it (588 of Llama 3.2's 128,000 tokens are not).
    whole: Option<HashMap<Vec<u8>, u32>>,
    unigram: Option<Unigram>,
    /// The tokens a text starts anew after, without the space its first token stands for
    /// (Unigram: the Harmony markers, as LLM-jp-4's own tokenizer class decodes them).
    restarts: Vec<u32>,
}

/// The markers of the Harmony chat format (LLM-jp-4's `llmjp4_tokenizer.py`).
const HARMONY_TOKENS: [&str; 7] =
    ["<|start|>", "<|message|>", "<|channel|>", "<|constrain|>", "<|end|>", "<|return|>", "<|call|>"];

/// GPT-2's byte -> printable character table.
fn byte_chars() -> [char; 256] {
    let mut keep = Vec::new();
    keep.extend(33u32..=126);
    keep.extend(161..=172);
    keep.extend(174..=255);
    let mut table = ['\0'; 256];
    let mut extra = 0;
    for b in 0u32..256 {
        table[b as usize] = if keep.contains(&b) {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap()
        };
    }
    table
}

/// What a byte-level tokenizer does besides its merges.
#[derive(Clone, Copy)]
struct ByteLevelOpts {
    nfc: bool,
    ignore_merges: bool,
}

/// Whether a `tokenizer.json`'s `normalizer` normalizes to NFC (alone or in a `Sequence`).
pub fn normalizes_to_nfc(normalizer: &Value) -> bool {
    match normalizer.get("type").and_then(Value::as_str) {
        Some("NFC") => true,
        Some("Sequence") => {
            normalizer.get("normalizers").and_then(Value::as_array).is_some_and(|l| l.iter().any(normalizes_to_nfc))
        }
        _ => false,
    }
}

impl Tokenizer {
    /// From the model's vocabulary (`token -> id`, in the byte-level alphabet), the merges
    /// (`left right`, best first) and the added tokens, splitting as Qwen3.5 does.
    pub fn new(vocab: &[(String, u32)], merges: &[(String, String)], added: Vec<AddedToken>) -> Result<Self> {
        Self::byte_level(vocab, merges, added, PATTERN, ByteLevelOpts { nfc: true, ignore_merges: false })
    }

    /// [`Tokenizer::new`] with the pre-tokenizer's regular expression `pattern`.
    fn byte_level(
        vocab: &[(String, u32)],
        merges: &[(String, String)],
        added: Vec<AddedToken>,
        pattern: &str,
        opts: ByteLevelOpts,
    ) -> Result<Self> {
        let chars = byte_chars();
        let char_byte: HashMap<char, u8> = chars.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let size =
            vocab.iter().map(|v| v.1).chain(added.iter().map(|a| a.id)).max().context("empty vocabulary")? as usize + 1;
        let by_str: HashMap<&str, u32> = vocab.iter().map(|(t, i)| (t.as_str(), *i)).collect();
        let mut bytes = vec![Vec::new(); size];
        for (tok, id) in vocab {
            bytes[*id as usize] = tok
                .chars()
                .map(|c| {
                    char_byte
                        .get(&c)
                        .copied()
                        .with_context(|| format!("token {tok:?} has a character outside the byte alphabet"))
                })
                .collect::<Result<_>>()?;
        }
        let mut is_special = vec![false; size];
        for a in &added {
            bytes[a.id as usize] = a.content.as_bytes().to_vec();
            is_special[a.id as usize] = a.special;
        }
        let mut byte_ids = [0u32; 256];
        for (b, &c) in chars.iter().enumerate() {
            let mut buf = [0u8; 4];
            byte_ids[b] = *by_str.get(&*c.encode_utf8(&mut buf)).with_context(|| format!("no token for byte {b}"))?;
        }
        let mut map = PairMap::default();
        let mut joined = String::new();
        for (rank, (l, r)) in merges.iter().enumerate() {
            joined.clear();
            joined.push_str(l);
            joined.push_str(r);
            let (Some(&li), Some(&ri), Some(&mi)) =
                (by_str.get(l.as_str()), by_str.get(r.as_str()), by_str.get(joined.as_str()))
            else {
                bail!("merge {rank} ({l:?} {r:?}) is not made of vocabulary tokens");
            };
            map.entry(pair(li, ri)).or_insert((rank as u32, mi));
        }
        let re = Regex::new(pattern).with_context(|| format!("pre-tokenizer pattern {pattern:?}"))?;
        let whole =
            opts.ignore_merges.then(|| vocab.iter().map(|(_, id)| (bytes[*id as usize].clone(), *id)).collect());
        Ok(Tokenizer {
            kind: Kind::ByteLevel,
            byte_ids,
            char_ids: HashMap::new(),
            merges: map,
            bytes,
            added,
            is_special,
            re,
            nfc: opts.nfc,
            whole,
            unigram: None,
            restarts: Vec::new(),
        })
    }

    /// A SentencePiece-style BPE (Gemma 4) from its vocabulary (`token -> id`, spaces as `▁`),
    /// its byte tokens (`<0xXX>`), the merges (best first) and the added tokens.
    pub fn new_sentencepiece(
        vocab: &[(String, u32)],
        byte_tokens: &[(String, u32)],
        merges: &[(String, String)],
        added: Vec<AddedToken>,
    ) -> Result<Self> {
        let size = vocab
            .iter()
            .chain(byte_tokens)
            .map(|v| v.1)
            .chain(added.iter().map(|a| a.id))
            .max()
            .context("empty vocabulary")? as usize
            + 1;
        let by_str: HashMap<String, u32> = vocab.iter().cloned().collect();
        let mut bytes = vec![Vec::new(); size];
        for (tok, id) in vocab {
            bytes[*id as usize] = tok.replace('▁', " ").into_bytes();
        }
        let mut byte_ids = [u32::MAX; 256];
        for (tok, id) in byte_tokens {
            let b = tok
                .strip_prefix("<0x")
                .and_then(|t| t.strip_suffix('>'))
                .and_then(|h| u8::from_str_radix(h, 16).ok())
                .with_context(|| format!("byte token {tok:?}"))?;
            byte_ids[b as usize] = *id;
            bytes[*id as usize] = vec![b];
        }
        ensure!(byte_ids.iter().all(|&i| i != u32::MAX), "the vocabulary lacks some byte tokens");
        let mut is_special = vec![false; size];
        for a in &added {
            bytes[a.id as usize] = a.content.as_bytes().to_vec();
            is_special[a.id as usize] = a.special;
        }
        let mut map = PairMap::default();
        for (rank, (l, r)) in merges.iter().enumerate() {
            let joined = format!("{l}{r}");
            let (Some(&li), Some(&ri), Some(&mi)) = (by_str.get(l), by_str.get(r), by_str.get(&joined)) else {
                continue;
            };
            map.entry(pair(li, ri)).or_insert((rank as u32, mi));
        }
        let char_ids = by_str.into_iter().filter(|(t, _)| t.chars().count() == 1 || t.starts_with('\n')).collect();
        let re = Regex::new(PATTERN).context("pre-tokenizer pattern")?;
        Ok(Tokenizer {
            kind: Kind::SentencePiece,
            byte_ids,
            char_ids,
            merges: map,
            bytes,
            added,
            is_special,
            re,
            nfc: false,
            whole: None,
            unigram: None,
            restarts: Vec::new(),
        })
    }

    /// A Unigram model with byte fallback (LLM-jp-4) from its tokens with their scores (spaces as
    /// `▁`, the byte tokens `<0xXX>` among them) and the added tokens.
    pub fn new_unigram(vocab: &[(String, u32, f64)], added: Vec<AddedToken>) -> Result<Self> {
        let is_byte = |t: &str| t.len() == 6 && t.starts_with("<0x") && t.ends_with('>');
        let plain: Vec<(String, u32)> = vocab.iter().map(|(t, id, _)| (t.clone(), *id)).collect();
        let (byte_tokens, plain): (Vec<_>, Vec<_>) = plain.into_iter().partition(|(t, _)| is_byte(t));
        let restarts = added.iter().filter(|a| HARMONY_TOKENS.contains(&a.content.as_str())).map(|a| a.id).collect();
        // (the ids' bytes and the byte tokens are the SentencePiece-style tokenizer's)
        let base = Self::new_sentencepiece(&plain, &byte_tokens, &[], added)?;
        Ok(Tokenizer {
            kind: Kind::Unigram,
            char_ids: HashMap::new(),
            unigram: Some(Unigram::new(vocab)),
            restarts,
            ..base
        })
    }

    /// From the text of an HF `tokenizer.json`: a BPE model with the byte-level pre-tokenizer,
    /// split with the regular expression its pre-tokenizer names (Qwen3.5's when it names none), or
    /// LLM-jp-4's Unigram model.
    pub fn from_hf_json(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text).context("parsing tokenizer.json")?;
        let model = root.get("model").context("tokenizer.json: model missing")?;
        let kind = model.get("type").and_then(Value::as_str);
        if kind == Some("Unigram") {
            return Self::from_hf_unigram(&root);
        }
        ensure!(kind == Some("BPE"), "tokenizer.json: a {kind:?} model is not supported (expected BPE or Unigram)");
        let vocab: Vec<(String, u32)> = model
            .get("vocab")
            .and_then(Value::as_object)
            .context("tokenizer.json: vocab missing")?
            .iter()
            .map(|(t, i)| Ok((t.clone(), i.as_u64().context("vocab id")? as u32)))
            .collect::<Result<_>>()?;
        let merges = model
            .get("merges")
            .and_then(Value::as_array)
            .context("tokenizer.json: merges missing")?
            .iter()
            .map(|m| match m {
                Value::String(s) => {
                    s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).context("merge without a space")
                }
                Value::Array(a) if a.len() == 2 => {
                    Ok((a[0].as_str().context("merge")?.to_string(), a[1].as_str().context("merge")?.to_string()))
                }
                _ => bail!("unexpected merge entry {m}"),
            })
            .collect::<Result<Vec<_>>>()?;
        let added = hf_added_tokens(&root)?;
        let pattern = split_pattern(&root["pre_tokenizer"])?.unwrap_or(PATTERN);
        let opts = ByteLevelOpts {
            nfc: root.get("normalizer").is_some_and(normalizes_to_nfc),
            ignore_merges: model.get("ignore_merges").and_then(Value::as_bool).unwrap_or(false),
        };
        Self::byte_level(&vocab, &merges, added, pattern, opts)
    }

    /// The Unigram model of a `tokenizer.json` with LLM-jp-4's normalizer (a `▁` in front, spaces
    /// as `▁`), byte fallback and no pre-tokenizer; one that does anything else is refused.
    fn from_hf_unigram(root: &Value) -> Result<Self> {
        let model = &root["model"];
        ensure!(model["byte_fallback"] == true, "tokenizer.json: a Unigram model without byte_fallback");
        ensure!(root["pre_tokenizer"].is_null(), "tokenizer.json: a Unigram model with a pre-tokenizer");
        let replace =
            |re: &str, to: &str| serde_json::json!({"type": "Replace", "pattern": {"Regex": re}, "content": to});
        let normalizer = serde_json::json!({
            "type": "Sequence", "normalizers": [replace(r"(?<!\n)^", "▁"), replace(" ", "▁")],
        });
        ensure!(
            root["normalizer"] == normalizer,
            "tokenizer.json: a Unigram model with another normalizer than LLM-jp-4's"
        );
        let vocab: Vec<(String, u32, f64)> = model["vocab"]
            .as_array()
            .context("tokenizer.json: vocab missing")?
            .iter()
            .enumerate()
            .map(|(id, e)| {
                Ok((e[0].as_str().context("vocab token")?.into(), id as u32, e[1].as_f64().context("score")?))
            })
            .collect::<Result<_>>()?;
        Self::new_unigram(&vocab, hf_added_tokens(root)?)
    }

    /// llama.cpp's `t5` (Unigram) model of a GGUF file, as LLM-jp-4's: a space in front, the
    /// others kept, no character map. The scores of the byte and control tokens are not the
    /// `tokenizer.json`'s there (0), which the byte tokens get back.
    fn from_gguf_unigram(g: &Gguf) -> Result<Self> {
        let flag = |k: &str| matches!(g.meta.get(&format!("tokenizer.ggml.{k}")), Some(Meta::Bool(true)));
        ensure!(
            flag("add_space_prefix")
                && !flag("remove_extra_whitespaces")
                && !flag("treat_whitespace_as_suffix")
                && !flag("normalizer.nfc")
                && !g.meta.contains_key("tokenizer.ggml.precompiled_charsmap"),
            "GGUF tokenizer \"t5\" with another normalization than LLM-jp-4's is not supported"
        );
        let scores = gguf_array(g, "tokenizer.ggml.scores")?;
        let GgufVocab { vocab, added, bytes } = GgufVocab::read(g)?;
        let vocab: Vec<(String, u32, f64)> = vocab
            .into_iter()
            .map(|(t, id)| {
                let score = scores.get(id as usize).and_then(Meta::as_f64).context("GGUF token score")?;
                Ok((t, id, score))
            })
            .chain(bytes.into_iter().map(|(t, id)| Ok((t, id, 0.0))))
            .collect::<Result<_>>()?;
        Self::new_unigram(&vocab, added)
    }

    /// From the `tokenizer.ggml.*` metadata of a GGUF file (llama.cpp's `gpt2` model with the
    /// `qwen35`, `qwen2` or `llama-bpe` pre-tokenizer). Token types: 1 normal, 3 control and 4
    /// user-defined (both added tokens), 5 unused padding.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let model = g.meta.get("tokenizer.ggml.model").and_then(Meta::as_str).unwrap_or("");
        if model == "gemma4" {
            return Self::from_gguf_gemma4(g);
        }
        if model == "t5" {
            return Self::from_gguf_unigram(g);
        }
        ensure!(model == "gpt2", "GGUF tokenizer {model:?} is not supported (expected gpt2, gemma4 or t5)");
        let pre = g.meta.get("tokenizer.ggml.pre").and_then(Meta::as_str).unwrap_or("");
        let arch = g.meta.get("general.architecture").and_then(Meta::as_str);
        let pattern = match pre {
            // (Qwen4's `pretokenize_regex` is Qwen3.5's)
            "qwen35" | "qwen4" => PATTERN,
            "qwen2" => QWEN2_PATTERN,
            "llama-bpe" => LLAMA_PATTERN,
            "inkling2" => INKLING2_PATTERN,
            // (a file from before llama.cpp wrote `pre`, spring 2024: Qwen1.5's. llama.cpp then
            // splits as GPT-2 does and warns; this splits as the model's own tokenizer does)
            "" if arch == Some("qwen2") => QWEN2_PATTERN,
            _ => bail!(
                "GGUF pre-tokenizer {pre:?} is not supported (expected qwen35, qwen4, qwen2, llama-bpe or inkling2)"
            ),
        };
        let GgufVocab { vocab, added, .. } = GgufVocab::read(g)?;
        let merges = gguf_array(g, "tokenizer.ggml.merges")?
            .iter()
            .map(|m| {
                m.as_str()
                    .and_then(|s| s.split_once(' '))
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .context("GGUF merge entry")
            })
            .collect::<Result<Vec<_>>>()?;
        // (llama.cpp's `ignore_merges` is on for Llama 3's pre-tokenizer. The NFC is the file's to
        // say; a file that does not, such as llama.cpp's own for a Qwen, is normalized as the model's
        // `tokenizer.json` does, and Llama 3's, whose has no normalizer, is not)
        let opts = ByteLevelOpts {
            nfc: match g.meta.get("tokenizer.ggml.normalizer.nfc") {
                Some(Meta::Bool(b)) => *b,
                _ => pre != "llama-bpe" && pre != "inkling2",
            },
            ignore_merges: pre == "llama-bpe" || pre == "inkling2",
        };
        Self::byte_level(&vocab, &merges, added, pattern, opts)
    }

    /// Gemma 4's (`tokenizer.ggml.model` `gemma4`): token types 1 normal, 3 control and 4
    /// user-defined (added tokens), 6 bytes; a merge is `left right`, cut at the first space
    /// after its first character (as llama.cpp does).
    fn from_gguf_gemma4(g: &Gguf) -> Result<Self> {
        let GgufVocab { vocab, added, bytes: byte_tokens } = GgufVocab::read(g)?;
        let merges = gguf_array(g, "tokenizer.ggml.merges")?
            .iter()
            .map(|m| {
                let s = m.as_str().context("GGUF merge entry")?;
                let first = s.chars().next().map_or(0, char::len_utf8);
                let sp = s[first..].find(' ').context("merge without a space")? + first;
                Ok((s[..sp].to_string(), s[sp + 1..].to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new_sentencepiece(&vocab, &byte_tokens, &merges, added)
    }

    pub fn added_tokens(&self) -> &[AddedToken] {
        &self.added
    }

    /// The id of an added token (`<|im_end|>`).
    pub fn token_id(&self, content: &str) -> Option<u32> {
        self.added.iter().find(|a| a.content == content).map(|a| a.id)
    }

    /// Size of the id space (largest id + 1).
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Token ids of `text`. Added tokens in the text become their ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut from = 0;
        for (start, end, id) in self.find_added(text) {
            self.encode_plain(&text[from..start], &mut ids);
            ids.push(id);
            from = end;
        }
        self.encode_plain(&text[from..], &mut ids);
        ids
    }

    /// Leftmost-longest occurrences of the added tokens: `(start, end, id)`.
    fn find_added(&self, text: &str) -> Vec<(usize, usize, u32)> {
        let mut all: Vec<(usize, usize, u32)> = Vec::new();
        for a in &self.added {
            all.extend(text.match_indices(&a.content).map(|(s, m)| (s, s + m.len(), a.id)));
        }
        all.sort_by_key(|&(s, e, _)| (s, Reverse(e)));
        let mut out: Vec<(usize, usize, u32)> = Vec::new();
        for m in all {
            if out.last().is_none_or(|l| m.0 >= l.1) {
                out.push(m);
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if self.kind == Kind::SentencePiece {
            return self.encode_sentencepiece(text, out);
        }
        if let Some(u) = &self.unigram {
            let text = format!("▁{}", text.replace(' ', "▁"));
            let mut from = 0;
            for (end, id) in u.cut(&text) {
                match id {
                    Some(id) => out.push(id),
                    None => out.extend(text.as_bytes()[from..end].iter().map(|&b| self.byte_ids[b as usize])),
                }
                from = end;
            }
            return;
        }
        let owned;
        let text = if !self.nfc || is_nfc_quick(text.chars()) == IsNormalized::Yes {
            text
        } else {
            owned = text.nfc().collect::<String>();
            &owned
        };
        let mut last = 0;
        // "Isolated" split: every match is a piece, and so is whatever lies between matches.
        for m in self.re.find_iter(text) {
            let Ok(m) = m else { continue };
            if m.start() > last {
                self.encode_piece(&text[last..m.start()], out);
            }
            self.encode_piece(m.as_str(), out);
            last = m.end();
        }
        if last < text.len() {
            self.encode_piece(&text[last..], out);
        }
    }

    /// SentencePiece-style: spaces as `▁`, runs of newlines and of other characters, each run's
    /// characters merged (a run of newlines that is a token as it is).
    fn encode_sentencepiece(&self, text: &str, out: &mut Vec<u32>) {
        let text = text.replace(' ', "▁");
        let mut rest = text.as_str();
        while !rest.is_empty() {
            let nl = rest.starts_with('\n');
            let end = rest.find(|c: char| (c == '\n') != nl).unwrap_or(rest.len());
            let (run, tail) = rest.split_at(end);
            rest = tail;
            if nl && let Some(&id) = self.char_ids.get(run) {
                out.push(id);
                continue;
            }
            let mut ids = Vec::with_capacity(run.len());
            let mut buf = [0u8; 4];
            for c in run.chars() {
                match self.char_ids.get(&*c.encode_utf8(&mut buf)) {
                    Some(&id) => ids.push(id),
                    None => ids.extend(c.encode_utf8(&mut buf).bytes().map(|b| self.byte_ids[b as usize])),
                }
            }
            self.merge(&mut ids);
            out.extend(ids);
        }
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.whole.as_ref().and_then(|w| w.get(piece.as_bytes())) {
            out.push(id);
            return;
        }
        let mut ids: Vec<u32> = piece.bytes().map(|b| self.byte_ids[b as usize]).collect();
        self.merge(&mut ids);
        out.extend(ids);
    }

    /// Merges the pair of the lowest rank (the leftmost on a tie) until none is left.
    fn merge(&self, ids: &mut Vec<u32>) {
        let n = ids.len();
        if n < 2 {
            return;
        }
        let mut next: Vec<i32> = (1..=n as i32).collect();
        next[n - 1] = -1;
        let mut prev: Vec<i32> = (-1..n as i32 - 1).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Reverse<(u32, usize, u32, u32)>>, pos: usize, l: u32, r: u32| {
            if let Some(&(rank, _)) = self.merges.get(&pair(l, r)) {
                heap.push(Reverse((rank, pos, l, r)));
            }
        };
        for i in 0..n - 1 {
            push(&mut heap, i, ids[i], ids[i + 1]);
        }
        while let Some(Reverse((_, pos, l, r))) = heap.pop() {
            let nx = next[pos];
            if !alive[pos] || ids[pos] != l || nx < 0 || ids[nx as usize] != r {
                continue;
            }
            let nx = nx as usize;
            ids[pos] = self.merges[&pair(l, r)].1;
            alive[nx] = false;
            next[pos] = next[nx];
            if next[nx] >= 0 {
                prev[next[nx] as usize] = pos as i32;
            }
            if prev[pos] >= 0 {
                let p = prev[pos] as usize;
                push(&mut heap, p, ids[p], ids[pos]);
            }
            if next[pos] >= 0 {
                let q = next[pos] as usize;
                push(&mut heap, pos, ids[pos], ids[q]);
            }
        }
        let mut k = 0;
        for i in 0..n {
            if alive[i] {
                ids[k] = ids[i];
                k += 1;
            }
        }
        ids.truncate(k);
    }

    /// The bytes of `ids`. Ids that are not tokens are skipped; special tokens too when
    /// `skip_special` is set. (A Unigram text's first space, the one encoding put there, is not
    /// given back.)
    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let (mut out, mut started) = (Vec::new(), false);
        for &id in ids {
            self.decode_one(id, skip_special, &mut started, &mut out);
        }
        out
    }

    /// Adds the bytes of `id` to `out`. `started`: whether the text the token belongs to has begun
    /// (a Unigram text begins at the start and after each Harmony marker).
    fn decode_one(&self, id: u32, skip_special: bool, started: &mut bool, out: &mut Vec<u8>) {
        let i = id as usize;
        if i < self.bytes.len() && !(skip_special && self.is_special[i]) {
            let b = self.bytes[i].as_slice();
            let first = self.kind == Kind::Unigram && !*started;
            out.extend_from_slice(if first { b.strip_prefix(b" ").unwrap_or(b) } else { b });
            *started |= !b.is_empty();
        }
        if self.restarts.contains(&id) {
            *started = false;
        }
    }

    /// The text of `ids`; bytes that are not valid UTF-8 become U+FFFD.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_special)).into_owned()
    }
}

/// Turns a stream of token ids into text, holding back the bytes of a character that a later
/// token completes.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
    started: bool,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// The text this token completes (possibly empty).
    pub fn push(&mut self, tok: &Tokenizer, id: u32, skip_special: bool) -> String {
        tok.decode_one(id, skip_special, &mut self.started, &mut self.pending);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            // An incomplete character at the end waits; anything else is invalid for good.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.pending.len(),
        };
        let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        out
    }

    /// What is left at the end of the stream.
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

/// The `added_tokens` of a `tokenizer.json`.
fn hf_added_tokens(root: &Value) -> Result<Vec<AddedToken>> {
    root["added_tokens"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| {
            Ok(AddedToken {
                content: t["content"].as_str().context("added token content")?.to_string(),
                id: t["id"].as_u64().context("added token id")? as u32,
                special: t["special"].as_bool().unwrap_or(false),
            })
        })
        .collect()
}

/// The regular expression of a `tokenizer.json` pre-tokenizer's `Split` (on its own, or in a
/// `Sequence`).
fn split_pattern(pre: &Value) -> Result<Option<&str>> {
    match pre["type"].as_str() {
        Some("Split") => {
            // (what the pieces are: the matches, each one a piece; HF's other behaviours also
            // keep or join what is between them)
            ensure!(
                pre["behavior"] == "Isolated" && pre["invert"] != true,
                "tokenizer.json: a Split with behavior {} and invert {} is not supported",
                pre["behavior"],
                pre["invert"]
            );
            pre["pattern"]["Regex"].as_str().map(Some).context("tokenizer.json: a Split without a Regex")
        }
        Some("Sequence") => {
            for p in pre["pretokenizers"].as_array().into_iter().flatten() {
                if let Some(re) = split_pattern(p)? {
                    return Ok(Some(re));
                }
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// An array of a GGUF file's metadata.
fn gguf_array<'a>(g: &'a Gguf, k: &str) -> Result<&'a [Meta]> {
    match g.meta.get(k) {
        Some(Meta::Array(v)) => Ok(v),
        _ => bail!("GGUF metadata {k} missing"),
    }
}

/// A GGUF file's tokens by type (`tokenizer.ggml.token_type`): 1 normal, 3 control and 4
/// user-defined (added tokens, special or not), 6 bytes; the others (2 unknown, 5 unused) are
/// left out.
struct GgufVocab {
    vocab: Vec<(String, u32)>,
    added: Vec<AddedToken>,
    bytes: Vec<(String, u32)>,
}

impl GgufVocab {
    fn read(g: &Gguf) -> Result<Self> {
        let (tokens, types) = (gguf_array(g, "tokenizer.ggml.tokens")?, gguf_array(g, "tokenizer.ggml.token_type")?);
        ensure!(tokens.len() == types.len(), "GGUF token and type arrays differ in length");
        let mut v = GgufVocab { vocab: Vec::new(), added: Vec::new(), bytes: Vec::new() };
        for (id, (t, ty)) in tokens.iter().zip(types).enumerate() {
            let (s, id) = (t.as_str().unwrap_or_default().to_string(), id as u32);
            match ty.as_f64().unwrap_or(1.0) as i32 {
                1 => v.vocab.push((s, id)),
                3 => v.added.push(AddedToken { content: s, id, special: true }),
                4 => v.added.push(AddedToken { content: s, id, special: false }),
                6 => v.bytes.push((s, id)),
                _ => {}
            }
        }
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_alphabet_is_gpt2s() {
        let t = byte_chars();
        assert_eq!(t[b'A' as usize], 'A');
        assert_eq!(t[b' ' as usize], 'Ġ');
        assert_eq!(t[b'\n' as usize], 'Ċ');
        assert_eq!(t[0], 'Ā');
        // The soft hyphen is the one printable byte outside the identity ranges: the 67th byte that is
        // not in them (0..=32 and 127..=160 come before), so it gets 256 + 67 = U+0143.
        assert_eq!(t[0xad], 'Ń');
        let distinct: std::collections::HashSet<_> = t.iter().collect();
        assert_eq!(distinct.len(), 256);
    }

    /// A tiny vocabulary: bytes, "ab" and "abc" merged in that order.
    fn tiny() -> Tokenizer {
        let chars = byte_chars();
        let mut vocab: Vec<(String, u32)> = chars.iter().enumerate().map(|(b, c)| (c.to_string(), b as u32)).collect();
        vocab.push(("ab".into(), 256));
        vocab.push(("abc".into(), 257));
        vocab.push(("bc".into(), 258));
        let merges = [("a".to_string(), "b".to_string()), ("ab".into(), "c".into()), ("b".into(), "c".into())];
        Tokenizer::new(&vocab, &merges, vec![AddedToken { content: "<s>".into(), id: 259, special: true }]).unwrap()
    }

    #[test]
    fn merges_by_rank_and_added_tokens() {
        let t = tiny();
        // "abc": ab (rank 0) first, then abc; "bc" (rank 2) never gets its turn.
        assert_eq!(t.encode("abc"), vec![257]);
        assert_eq!(t.encode("a<s>bc"), vec![b'a' as u32, 259, 258]);
        assert_eq!(t.decode(&[257, 259, 258], false), "abc<s>bc");
        assert_eq!(t.decode(&[257, 259, 258], true), "abcbc");
    }

    fn pieces<'a>(t: &Tokenizer, text: &'a str) -> Vec<&'a str> {
        t.re.find_iter(text).map(|m| m.unwrap().as_str()).collect()
    }

    /// Qwen2 cuts a combining mark that NFC leaves apart from the letter before it; Qwen3.5
    /// keeps them together. Which one a tokenizer is comes from its `tokenizer.json` (or GGUF's `pre`).
    #[test]
    fn qwen2_splits_off_combining_marks() {
        let vocab: serde_json::Map<String, Value> =
            byte_chars().iter().enumerate().map(|(b, c)| (c.to_string(), Value::from(b))).collect();
        let json = |pre: Value| {
            serde_json::json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "pre_tokenizer": pre})
                .to_string()
        };
        let split = |re: &str| serde_json::json!({"type": "Split", "pattern": {"Regex": re}, "behavior": "Isolated", "invert": false});
        let byte_level = serde_json::json!({"type": "ByteLevel"});
        // (ba with a fatha, then ra with a sukun)
        let text = "\u{628}\u{64e}\u{631}\u{652}";
        let qwen2 = Tokenizer::from_hf_json(&json(
            serde_json::json!({"type": "Sequence", "pretokenizers": [split(QWEN2_PATTERN), byte_level]}),
        ))
        .unwrap();
        // (a mark goes with the letters after it, as any other non-letter does)
        assert_eq!(pieces(&qwen2, text), ["\u{628}", "\u{64e}\u{631}", "\u{652}"]);
        let qwen35 = Tokenizer::from_hf_json(&json(split(PATTERN))).unwrap();
        assert_eq!(pieces(&qwen35, text), [text]);
        // (none named: Qwen3.5's)
        let unnamed = Tokenizer::from_hf_json(&json(byte_level)).unwrap();
        assert_eq!(pieces(&unnamed, text), [text]);
        // (a Split that keeps what is between the matches would make other pieces)
        let mut merged = split(QWEN2_PATTERN);
        merged["behavior"] = "MergedWithPrevious".into();
        assert!(Tokenizer::from_hf_json(&json(merged)).is_err());
        let mut inverted = split(QWEN2_PATTERN);
        inverted["invert"] = true.into();
        assert!(Tokenizer::from_hf_json(&json(inverted)).is_err());
    }

    /// The same from a GGUF: its `pre` names the pattern (none: Qwen2's for a `qwen2` file).
    #[test]
    fn gguf_pre_names_the_split() {
        let gguf = |arch: &str, pre: Option<&str>| {
            let strs = |v: Vec<String>| Meta::Array(v.into_iter().map(Meta::Str).collect());
            let mut meta = HashMap::from([
                ("general.architecture".to_string(), Meta::Str(arch.into())),
                ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
                (
                    "tokenizer.ggml.tokens".to_string(),
                    strs(byte_chars().iter().map(char::to_string).chain(["xyz".to_string()]).collect()),
                ),
                ("tokenizer.ggml.token_type".to_string(), Meta::Array(vec![Meta::Int(1); 257])),
                ("tokenizer.ggml.merges".to_string(), strs(vec![])),
            ]);
            if let Some(p) = pre {
                meta.insert("tokenizer.ggml.pre".into(), Meta::Str(p.into()));
            }
            Tokenizer::from_gguf(&Gguf { meta, tensors: vec![] })
        };
        let text = "\u{628}\u{64e}\u{631}\u{652}";
        let qwen2_pieces = ["\u{628}", "\u{64e}\u{631}", "\u{652}"];
        assert_eq!(pieces(&gguf("qwen2", Some("qwen2")).unwrap(), text), qwen2_pieces);
        assert_eq!(pieces(&gguf("qwen35", Some("qwen35")).unwrap(), text), [text]);
        assert_eq!(pieces(&gguf("qwen2", None).unwrap(), text), qwen2_pieces);
        assert!(gguf("qwen35", None).is_err());
        assert!(gguf("qwen2", Some("gpt2")).is_err());
        // (llama-bpe: a number is one to three digits, where qwen2's is one)
        assert_eq!(pieces(&gguf("llama", Some("llama-bpe")).unwrap(), "1234"), ["123", "4"]);
        assert_eq!(pieces(&gguf("qwen2", Some("qwen2")).unwrap(), "1234"), ["1", "2", "3", "4"]);
        // (llama-bpe takes a piece that is a token as it is, though no merge makes it; qwen2 merges)
        assert_eq!(gguf("llama", Some("llama-bpe")).unwrap().encode("xyz"), [256]);
        assert_eq!(gguf("qwen2", Some("qwen2")).unwrap().encode("xyz").len(), 3);
        // (U+095C is U+0921 U+093C under NFC: 3 bytes as it is, 6 normalized. llama-bpe's reference
        // tokenizers do not normalize, qwen2's HF one does)
        assert_eq!(gguf("llama", Some("llama-bpe")).unwrap().encode("\u{95c}").len(), 3);
        assert_eq!(gguf("qwen2", Some("qwen2")).unwrap().encode("\u{95c}").len(), 6);
    }

    /// A `tokenizer.json` normalizes to NFC when its `normalizer` says so.
    #[test]
    fn nfc_is_the_normalizers_to_say() {
        let vocab: serde_json::Map<String, Value> =
            byte_chars().iter().enumerate().map(|(b, c)| (c.to_string(), Value::from(b))).collect();
        let json = |normalizer: Value| {
            serde_json::json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "normalizer": normalizer})
                .to_string()
        };
        let len = |n: Value| Tokenizer::from_hf_json(&json(n)).unwrap().encode("\u{95c}").len();
        assert_eq!(len(Value::Null), 3);
        assert_eq!(len(serde_json::json!({"type": "NFC"})), 6);
        assert_eq!(
            len(serde_json::json!({"type": "Sequence", "normalizers": [{"type": "Lowercase"}, {"type": "NFC"}]})),
            6
        );
        assert_eq!(len(serde_json::json!({"type": "Lowercase"})), 3);
    }

    /// `ignore_merges` of a `tokenizer.json`: a piece that is a token is that token.
    #[test]
    fn ignore_merges_takes_a_piece_that_is_a_token() {
        let mut vocab: serde_json::Map<String, Value> =
            byte_chars().iter().enumerate().map(|(b, c)| (c.to_string(), Value::from(b))).collect();
        vocab.insert("xyz".into(), 256.into());
        let json = |ignore: bool| {
            serde_json::json!({"model": {"type": "BPE", "vocab": vocab, "merges": [], "ignore_merges": ignore}})
                .to_string()
        };
        assert_eq!(Tokenizer::from_hf_json(&json(true)).unwrap().encode("xyz"), [256]);
        assert_eq!(Tokenizer::from_hf_json(&json(false)).unwrap().encode("xyz").len(), 3);
        // (a token among others in the text is still found by the pieces' split)
        assert_eq!(Tokenizer::from_hf_json(&json(true)).unwrap().encode("xyz xyz").len(), 1 + 4);
    }

    /// A Unigram vocabulary: the byte tokens (0 to 255), a few words, `<|message|>`.
    fn tiny_unigram() -> Tokenizer {
        let mut vocab: Vec<(String, u32, f64)> = (0..256).map(|b| (format!("<0x{b:02X}>"), b, 0.0)).collect();
        for (t, score) in [("▁", -3.0), ("a", -4.0), ("b", -4.0), ("ab", -5.0), ("▁a", -5.0), ("▁ab", -9.0)] {
            vocab.push((t.into(), vocab.len() as u32, score));
        }
        let added = vec![AddedToken { content: "<|message|>".into(), id: 262, special: true }];
        Tokenizer::new_unigram(&vocab, added).unwrap()
    }

    #[test]
    fn unigram_takes_the_best_cut() {
        let t = tiny_unigram();
        let (sp, b, ab, sp_a) = (256, 258, 259, 260);
        // ("▁ab": ▁ + ab = -8 beats ▁ab = -9 and ▁a + b = -9)
        assert_eq!(t.encode("ab"), [sp, ab]);
        // (every text between added tokens gets its `▁`)
        assert_eq!(t.encode("a<|message|>a b"), [sp_a, 262, sp_a, sp, b]);
        // (no token for a newline or あ: their bytes)
        assert_eq!(t.encode("\nあ"), [sp, 0x0a, 0xe3, 0x81, 0x82]);
        assert_eq!(t.encode(""), [0u32; 0]);
    }

    #[test]
    fn unigram_decodes_without_the_space_in_front() {
        let t = tiny_unigram();
        for text in ["ab a", " a", "a<|message|>a b", "a<|message|> a<|message|>", "\nあ b"] {
            let ids = t.encode(text);
            assert_eq!(t.decode(&ids, false), text);
            let mut d = StreamDecoder::new();
            let streamed: String = ids.iter().map(|&i| d.push(&t, i, false)).collect();
            assert_eq!(streamed + &d.finish(), text);
        }
    }

    #[test]
    fn stream_decoder_waits_for_whole_characters() {
        let t = tiny();
        let mut d = StreamDecoder::new();
        // "あ" is E3 81 82, one byte per token.
        let ids: Vec<u32> = "あ".bytes().map(|b| t.byte_ids[b as usize]).collect();
        assert_eq!(d.push(&t, ids[0], false), "");
        assert_eq!(d.push(&t, ids[1], false), "");
        assert_eq!(d.push(&t, ids[2], false), "あ");
        assert_eq!(d.finish(), "");
        assert_eq!(d.push(&t, ids[0], false), "");
        assert_eq!(d.finish(), "\u{fffd}");
    }
}
