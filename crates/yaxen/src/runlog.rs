//! `--log FILE.jsonl` of `summarize` and `review`: a line of JSON per reply the model gives
//! (what was asked, the tokens in and out, the time to the first token and in all), each with
//! the run's settings, appended to the file. For comparing models and settings over many
//! documents: where the time goes (reading or writing) and how fast each is.

use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::{Map, Value, json};

use crate::LoadArgs;

/// The log of a run: the file and the fields every line carries.
pub struct RunLog {
    file: std::fs::File,
    base: Map<String, Value>,
}

/// What one reply took.
pub struct Reply<'a> {
    /// The call: `whole`, `part`, `group`, ...
    pub kind: &'a str,
    /// The part's label, if any.
    pub label: &'a str,
    pub prompt_tokens: usize,
    /// Of those, the tokens taken from a snapshot (not read).
    pub reused: usize,
    /// Tokens generated (with the thinking, if any).
    pub output_tokens: usize,
    /// Characters of the reply (without the thinking).
    pub chars: usize,
    /// Seconds to the first token (reading the prompt, then one step) and in all.
    pub first_s: f64,
    pub total_s: f64,
    /// Replies asked for together (`--parallel`): the times run from their submission.
    pub together: usize,
}

impl RunLog {
    /// Opens `path` for appending, with the run's fields: the command, the document, the
    /// model and the settings (`settings`: the command's own).
    pub fn open(path: &Path, command: &str, doc: &Path, load: &LoadArgs, settings: Value) -> Result<Self> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("opening the log {}", path.display()))?;
        let name =
            |p: &Path| p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned());
        let mut base = Map::new();
        base.insert("command".into(), json!(command));
        base.insert("document".into(), json!(name(doc)));
        base.insert("model".into(), json!(name(&load.model)));
        base.insert("mtp".into(), json!(load.mtp.is_some()));
        base.insert("device".into(), json!(if load.cpu { "cpu" } else { "gpu" }));
        if let Value::Object(m) = settings {
            base.extend(m);
        }
        Ok(RunLog { file, base })
    }

    /// Appends the line of `r`.
    pub fn record(&mut self, r: &Reply) -> Result<()> {
        let mut m = self.base.clone();
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let decode_s = (r.total_s - r.first_s).max(0.0);
        m.insert("time".into(), json!(now));
        m.insert("kind".into(), json!(r.kind));
        m.insert("label".into(), json!(r.label));
        m.insert("prompt_tokens".into(), json!(r.prompt_tokens));
        m.insert("reused_tokens".into(), json!(r.reused));
        m.insert("output_tokens".into(), json!(r.output_tokens));
        m.insert("chars".into(), json!(r.chars));
        m.insert("first_token_s".into(), json!(round3(r.first_s)));
        m.insert("total_s".into(), json!(round3(r.total_s)));
        m.insert("together".into(), json!(r.together));
        // (reading: the prompt read (not reused) over the time to the first token; writing: the other tokens over
        // the rest)
        m.insert("prefill_tok_s".into(), json!(round3((r.prompt_tokens - r.reused) as f64 / r.first_s.max(1e-9))));
        if r.output_tokens > 1 && decode_s > 0.0 {
            m.insert("decode_tok_s".into(), json!(round3((r.output_tokens - 1) as f64 / decode_s)));
        }
        writeln!(self.file, "{}", Value::Object(m)).context("writing the log")?;
        self.file.flush().context("writing the log")
    }
}

/// `v` as JSON without f32's tail in decimal (0.7, not 0.699999988).
pub fn f32_value(v: f32) -> Value {
    json!(v.to_string().parse::<f64>().unwrap_or(v as f64))
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
