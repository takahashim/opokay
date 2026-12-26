//! The Qwen3.8 chat template, for the messages the model is used with here: system, user and
//! assistant turns (with their reasoning). Tool calls and images are not supported.
//!
//! This follows `chat_template.jinja` of Qwen/Qwen3.8-27B; the golden test renders the same
//! conversations through HF's template and compares.

use anyhow::{Result, bail};

use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// An assistant turn's thinking (`reasoning_content`).
    pub reasoning: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Message { role: Role::System, content: content.into(), reasoning: None }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Message { role: Role::User, content: content.into(), reasoning: None }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Message { role: Role::Assistant, content: content.into(), reasoning: None }
    }

    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = Some(reasoning.into());
        self
    }
}

/// How much the model is asked to think (only when thinking is enabled).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    /// None asked: the model's own default (Qwen3.5: the `xhigh` instruction; Qwen4: `high`;
    /// LLM-jp-4: `medium`).
    Auto,
    XHigh,
    /// Qwen's default ([`Effort::Auto`]); LLM-jp-4's most.
    High,
    Medium,
    Low,
}

impl std::str::FromStr for Effort {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "xhigh" => Ok(Effort::XHigh),
            "high" => Ok(Effort::High),
            "medium" => Ok(Effort::Medium),
            "low" => Ok(Effort::Low),
            _ => bail!("unknown reasoning effort {s:?} (expected xhigh, high, medium or low)"),
        }
    }
}

/// Which model's chat format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    /// Qwen3.5 / Qwen3.8 (`<|im_start|>`, `<think>`).
    #[default]
    Qwen,
    /// Qwen4 (`<|im_start|>`, `<think>`, a system turn that says the reasoning effort first, every
    /// assistant turn with its `<think>..</think>`).
    Qwen4,
    /// Gemma 4 (`<|turn>`, `<|channel>thought`). `empty_thought`: the model's turn opens with
    /// an empty thought channel when thinking is off, as its template has it
    /// ([`gemma4_empty_thought`]).
    Gemma4 { empty_thought: bool },
    /// Qwen2 / Qwen2.5 (ChatML, no `<think>`). `system` is what the template puts in a system turn
    /// when the conversation has none (`None`: no system turn); it is read from the checkpoint's
    /// template once and kept for the life of the process (`Config::from_hf_dir`).
    Qwen2 { system: Option<&'static str> },
    /// Llama 3 (`<|begin_of_text|>`, a header per turn, `<|eot_id|>`), no thinking. `knowledge` is
    /// the date after `Cutting Knowledge Date:` in the checkpoint's template, which from Llama 3.1
    /// on opens every conversation with a system turn saying it and today's date (`None`: Llama
    /// 3's own template, with no such turn); it is read once and kept for the life of the process
    /// (`Config::from_hf_dir`).
    ///
    /// `default_system` is for the Swallow kind of template (a Llama 3.1 continued in Japanese,
    /// [`llama_default_system`]): no knowledge turn, a system turn always (the conversation's, or
    /// this one), and `<|begin_of_text|>` once more before the first message after it.
    Llama { knowledge: Option<&'static str>, default_system: Option<&'static str> },
    /// LLM-jp-4 (a Llama with OpenAI's Harmony format: `<|start|>role<|channel|>analysis<|message|>`).
    Harmony(Harmony),
}

/// What a Harmony template says of the model in the system turn it opens every conversation with
/// ([`harmony`] reads it from the checkpoint's template).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Harmony {
    /// `You are LLM-jp-4, a large language model trained by LLM-jp.`
    pub identity: &'static str,
    /// The date after `Knowledge cutoff:`.
    pub knowledge: &'static str,
}

impl Format {
    /// The format of the model `cfg` describes.
    pub fn of(cfg: &crate::Config) -> Self {
        match &cfg.family {
            crate::Family::Gemma4(g) => Format::Gemma4 { empty_thought: g.empty_thought },
            crate::Family::Qwen2 { system } => Format::Qwen2 { system: *system },
            crate::Family::Qwen35(_) => Format::Qwen,
            crate::Family::Qwen4(_) => Format::Qwen4,
            crate::Family::Llama { harmony: Some(h), .. } => Format::Harmony(*h),
            crate::Family::Llama { knowledge, default_system, .. } => {
                Format::Llama { knowledge: *knowledge, default_system: *default_system }
            }
        }
    }

    /// Its name, as a program reading the worker's `ready` sees it.
    pub fn name(self) -> &'static str {
        match self {
            Format::Qwen => "qwen",
            Format::Qwen4 => "qwen4",
            Format::Gemma4 { .. } => "gemma4",
            Format::Qwen2 { .. } => "qwen2",
            Format::Llama { .. } => "llama",
            Format::Harmony(_) => "harmony",
        }
    }

    /// The tokens that end a reply.
    pub fn stop_tokens(self) -> &'static [&'static str] {
        match self {
            Format::Qwen | Format::Qwen4 | Format::Qwen2 { .. } => &["<|im_end|>", "<|endoftext|>"],
            Format::Gemma4 { .. } => &["<turn|>", "<eos>"],
            Format::Llama { .. } => &["<|eot_id|>", "<|end_of_text|>"],
            // (not `<|end|>`, which ends the thinking's message: the answer's follows)
            Format::Harmony(_) => &["<|return|>", "<|call|>", "<|endoftext|>"],
        }
    }

    /// Whether the text of a reply is read without the special tokens (not Harmony's, whose
    /// thinking and answer are told apart by them).
    pub fn skip_special(self) -> bool {
        !matches!(self, Format::Harmony(_))
    }

    /// The thinking (if any) and the answer of a reply's tokens ([`Format::split_reasoning`]).
    pub fn read_reply(self, tok: &Tokenizer, ids: &[u32]) -> (Option<String>, String) {
        self.split_reasoning(&tok.decode(ids, self.skip_special()))
    }

    /// A reply's thinking (if it has one) and answer, both trimmed.
    pub fn split_reasoning(self, text: &str) -> (Option<String>, String) {
        // (the markers the thinking may open with, in order, and the one it ends with)
        let (open, end): (&[&str], _) = match self {
            // (no thinking: a `</think>` in the text is the text's)
            Format::Qwen2 { .. } | Format::Llama { .. } => return (None, text.trim().to_string()),
            // (the prompt ends with `<think>`)
            Format::Qwen | Format::Qwen4 => (&[], "</think>"),
            Format::Gemma4 { .. } => (&["<|channel>", "thought"], "<channel|>"),
            Format::Harmony(_) => return split_harmony(text),
        };
        match text.split_once(end) {
            Some((r, c)) => {
                let r = open.iter().fold(r.trim_start(), |r, m| r.strip_prefix(m).unwrap_or(r));
                (Some(r.trim().to_string()), c.trim().to_string())
            }
            None => (None, text.trim().to_string()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatOptions {
    /// The model's format ([`Format::of`]).
    pub format: Format,
    pub enable_thinking: bool,
    pub effort: Effort,
    /// Keep the thinking of earlier turns (otherwise only that of the turns after the last user message).
    pub preserve_thinking: bool,
    /// End with the start of the assistant's turn.
    pub add_generation_prompt: bool,
    /// Today's date as the template says it (Llama 3.1's: `05 Dec 2026`; LLM-jp-4's: `2026-12-05`);
    /// `None`: the date by the clock, in UTC.
    pub today: Option<String>,
}

impl Default for ChatOptions {
    fn default() -> Self {
        ChatOptions {
            format: Format::Qwen,
            enable_thinking: true,
            effort: Effort::Auto,
            preserve_thinking: true,
            add_generation_prompt: true,
            today: None,
        }
    }
}

const XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

/// Python's `str.strip()` (what Jinja's `trim` does): Unicode whitespace plus U+001C..U+001F.
fn trim(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// The prompt text for `messages`.
pub fn render(messages: &[Message], opts: &ChatOptions) -> Result<String> {
    if messages.is_empty() {
        bail!("No messages provided.");
    }
    match opts.format {
        Format::Gemma4 { empty_thought } => return render_gemma4(messages, opts, empty_thought),
        Format::Qwen2 { system } => return Ok(render_qwen2(messages, opts, system)),
        Format::Llama { knowledge, default_system } => {
            return Ok(render_llama(messages, opts, knowledge, default_system));
        }
        Format::Qwen4 => return Ok(render_qwen4(messages, opts)),
        Format::Harmony(h) => return render_harmony(messages, opts, h),
        Format::Qwen => {}
    }
    let instructions = match (opts.enable_thinking, opts.effort) {
        (true, Effort::XHigh | Effort::High | Effort::Auto) => XHIGH,
        (true, Effort::Low) => LOW,
        _ => "",
    };
    let mut out = String::new();
    let system = messages[0].role == Role::System;
    let system_content = if system { trim(&messages[0].content) } else { "" };
    if !system_content.is_empty() {
        out += "<|im_start|>system\n";
        if !instructions.is_empty() {
            out += instructions;
            out += "\n\n";
        }
        out += system_content;
        out += "<|im_end|>\n";
    } else if !instructions.is_empty() {
        out += "<|im_start|>system\n";
        out += instructions;
        out += "<|im_end|>\n";
    }
    // The last user message that is not a tool response.
    let last_query = messages.iter().rposition(|m| {
        m.role == Role::User && {
            let c = trim(&m.content);
            !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
        }
    });
    let Some(last_query) = last_query else { bail!("No user query found in messages.") };
    for (i, m) in messages.iter().enumerate() {
        let content = trim(&m.content);
        match m.role {
            Role::System => {
                if i != 0 {
                    bail!("System message must be at the beginning.");
                }
            }
            Role::User => {
                out += "<|im_start|>user\n";
                out += content;
                out += "<|im_end|>\n";
            }
            Role::Assistant => {
                out += "<|im_start|>assistant\n";
                if opts.preserve_thinking || i > last_query {
                    out += "<think>\n";
                    out += trim(m.reasoning.as_deref().unwrap_or(""));
                    out += "\n</think>\n\n";
                }
                out += content;
                out += "<|im_end|>\n";
            }
        }
    }
    if opts.add_generation_prompt {
        out += "<|im_start|>assistant\n";
        out += if opts.enable_thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" };
    }
    Ok(out)
}

/// Qwen4's template (its `chat_template` without tools, tool calls and media): a system turn that
/// says the reasoning effort (`off` without thinking) comes first, then every message as it is
/// (the reasoning and the content of an assistant turn trimmed, the reasoning of the turns before
/// the last user message left out unless `preserve_thinking`), and the assistant's turn to come
/// open at its thinking (closed when the effort is off).
fn render_qwen4(messages: &[Message], opts: &ChatOptions) -> String {
    let effort = match (opts.enable_thinking, opts.effort) {
        (false, _) => "off",
        (true, Effort::XHigh) => "xhigh",
        (true, Effort::Medium | Effort::High | Effort::Auto) => "high",
        (true, Effort::Low) => "low",
    };
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n");
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    for (i, m) in messages.iter().enumerate() {
        match m.role {
            Role::System => out += &format!("<|im_start|>system\n{}<|im_end|>\n", m.content),
            Role::User => out += &format!("<|im_start|>user\n{}<|im_end|>\n", m.content),
            Role::Assistant => {
                let reasoning = if !opts.preserve_thinking && last_user.is_some_and(|l| i < l) {
                    ""
                } else {
                    trim(m.reasoning.as_deref().unwrap_or(""))
                };
                out += &format!("<|im_start|>assistant\n<think>{reasoning}</think>{}<|im_end|>\n", trim(&m.content));
            }
        }
    }
    if opts.add_generation_prompt {
        out += "<|im_start|>assistant\n<think>";
        if effort == "off" {
            out += "</think>";
        }
    }
    out
}

/// The system prompt Qwen2.5's template puts first when the conversation has none (what a
/// checkpoint with no template of its own, such as a merged fine-tune, gets).
pub const QWEN2_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// The system prompt a Qwen2-family `chat_template` puts first when the conversation has none: the
/// text of a `'<|im_start|>system\n...<|im_end|>\n'` literal (not the one that continues with the
/// message's content). `None` when the template has no such literal. The text lives as long as
/// the program (as a [`Config`](crate::config::Config) holds it); loading the same text again reuses it.
pub fn qwen2_default_system(template: &str) -> Option<&'static str> {
    const OPEN: &str = "<|im_start|>system\\n";
    const CLOSE: &str = "<|im_end|>\\n";
    let text = template.match_indices(OPEN).find_map(|(at, _)| {
        let rest = &template[at + OPEN.len()..];
        let text = &rest[..rest.find(CLOSE)?];
        // (a quote ends the literal: that one goes on with `+ messages[0]['content']`)
        (!text.contains(['\'', '"'])).then(|| text.replace("\\n", "\n"))
    })?;
    if text == QWEN2_SYSTEM {
        return Some(QWEN2_SYSTEM);
    }
    Some(keep(text))
}

/// `text` for the life of the program; the same text again is the one kept before.
fn keep(text: String) -> &'static str {
    static KEPT: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&s) = kept.iter().find(|&&s| s == text) {
        return s;
    }
    let s: &'static str = Box::leak(text.into_boxed_str());
    kept.push(s);
    s
}

/// The date a Llama `chat_template` gives as the model's knowledge (`"Cutting Knowledge Date:
/// December 2023\n"` in Llama 3.1's); `None` when the template has no such text, as Llama 3's.
pub fn llama_knowledge_date(template: &str) -> Option<&'static str> {
    const OPEN: &str = "Cutting Knowledge Date: ";
    let rest = &template[template.find(OPEN)? + OPEN.len()..];
    // (the literal ends at its newline, written `\n`, or at its quote)
    let end = rest.find(['\\', '"', '\'', '\n'])?;
    let date = rest[..end].trim();
    (!date.is_empty()).then(|| keep(date.to_string()))
}

/// The default system prompt of a Swallow-kind Llama template: `{% set system_message = '…'|trim %}`
/// for a conversation with no system message, in a template that also puts the BOS before its
/// first message (`bos_token + content`); `None` for the others (Llama 3's and 3.1's).
pub fn llama_default_system(template: &str) -> Option<&'static str> {
    if !template.contains("bos_token + content") {
        return None;
    }
    const SET: &str = "system_message = ";
    template.match_indices(SET).find_map(|(at, _)| {
        let rest = &template[at + SET.len()..];
        let q = rest.chars().next().filter(|c| matches!(c, '\'' | '"'))?;
        let body = &rest[1..];
        let text = &body[..body.find(q)?];
        (!text.trim().is_empty()).then(|| keep(text.to_string()))
    })
}

/// A Qwen2-family template (its `chat_template` without tools): ChatML, a system turn first (the
/// `default` one when there is no system message), every message as it is (not trimmed), no
/// thinking. A system message after the first is a turn like the others.
fn render_qwen2(messages: &[Message], opts: &ChatOptions, default: Option<&str>) -> String {
    let mut out = String::new();
    let rest = match messages.split_first() {
        Some((m, rest)) if m.role == Role::System => {
            out += &format!("<|im_start|>system\n{}<|im_end|>\n", m.content);
            rest
        }
        _ => {
            if let Some(s) = default {
                out += &format!("<|im_start|>system\n{s}<|im_end|>\n");
            }
            messages
        }
    };
    for m in rest {
        let role = match m.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        out += &format!("<|im_start|>{role}\n{}<|im_end|>\n", m.content);
    }
    if opts.add_generation_prompt {
        out += "<|im_start|>assistant\n";
    }
    out
}

/// A Llama 3 template (its `chat_template` without tools): every message trimmed, a header per
/// turn. From 3.1 on (`knowledge`), the first message, if a system one, is not a turn of its own
/// but follows `Cutting Knowledge Date` and `Today Date` in a system turn that every conversation
/// begins with.
fn render_llama(
    messages: &[Message],
    opts: &ChatOptions,
    knowledge: Option<&str>,
    default_system: Option<&str>,
) -> String {
    let mut out = String::from("<|begin_of_text|>");
    if let Some(default) = default_system {
        // (Swallow's: the system turn is the first message's or the default, and the first
        // message after it starts with the BOS again, as its template writes it)
        let (system, rest) = match messages.split_first() {
            Some((m, rest)) if m.role == Role::System => (trim(&m.content), rest),
            _ => (trim(default), messages),
        };
        out += &format!("<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>");
        for (i, m) in rest.iter().enumerate() {
            if i == 0 {
                out += "<|begin_of_text|>";
            }
            out += &llama_turn(m);
        }
        if opts.add_generation_prompt {
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        }
        return out;
    }
    let rest = match knowledge {
        None => messages,
        Some(knowledge) => {
            let (system, rest) = match messages.split_first() {
                Some((m, rest)) if m.role == Role::System => (trim(&m.content), rest),
                _ => ("", messages),
            };
            let today = opts.today.clone().unwrap_or_else(today);
            out += &format!(
                "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: {knowledge}\nToday Date: {today}\n\n{system}<|eot_id|>"
            );
            rest
        }
    };
    for m in rest {
        out += &llama_turn(m);
    }
    if opts.add_generation_prompt {
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    out
}

fn llama_turn(m: &Message) -> String {
    let role = match m.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    format!("<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>", trim(&m.content))
}

/// What a Harmony `chat_template` calls the model and its knowledge's date (the defaults of its
/// `model_identity` and `knowledge_cutoff`); `None` for a template of another format.
pub fn harmony(template: &str) -> Option<Harmony> {
    if !template.contains("<|start|>system<|message|>") {
        return None;
    }
    let default = |name: &str| {
        let open = format!("set {name} = \"");
        let rest = &template[template.find(&open)? + open.len()..];
        Some(keep(rest[..rest.find('"')?].to_string()))
    };
    Some(Harmony { identity: default("model_identity")?, knowledge: default("knowledge_cutoff")? })
}

/// LLM-jp-4's template (its `chat_template` without tools): a system turn with the model's name,
/// the dates and the reasoning effort; the conversation's own system message in a `developer` turn;
/// every message as it is, without the thinking of earlier turns (its `reasoning_history` at
/// `toolloop`, with no tool calls). The template has no way not to think: without thinking the
/// effort is `low` and the reply opens after an empty `analysis` message, at its answer (opened
/// there with no `analysis` before it, the model does not end its answer, HISTORY 8.139).
fn render_harmony(messages: &[Message], opts: &ChatOptions, h: Harmony) -> Result<String> {
    let effort = match (opts.enable_thinking, opts.effort) {
        (false, _) | (true, Effort::Low) => "low",
        (true, Effort::Auto | Effort::Medium) => "medium",
        (true, Effort::High | Effort::XHigh) => "high",
    };
    let today = opts.today.clone().unwrap_or_else(|| {
        let (year, month, day) = civil_of_day(days_since_epoch());
        format!("{year:04}-{month:02}-{day:02}")
    });
    let mut out = format!(
        "<|start|>system<|message|>{}\nKnowledge cutoff: {}\nCurrent date: {today}\n\nReasoning: {effort}\n\n\
         # Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>",
        h.identity, h.knowledge
    );
    let rest = match messages.split_first() {
        Some((m, rest)) if m.role == Role::System => {
            if !m.content.is_empty() {
                out += &format!("<|start|>developer<|message|># Instructions\n\n{}\n\n<|end|>", m.content);
            }
            rest
        }
        _ => messages,
    };
    for (i, m) in rest.iter().enumerate() {
        match m.role {
            // (the template leaves it out without a word)
            Role::System => bail!("System message must be at the beginning."),
            Role::User => out += &format!("<|start|>user<|message|>{}<|end|>", m.content),
            Role::Assistant => {
                let last = i + 1 == rest.len() && !opts.add_generation_prompt;
                if let Some(r) = m.reasoning.as_ref().filter(|_| last) {
                    out += &format!("<|start|>assistant<|channel|>analysis<|message|>{r}<|end|>");
                }
                let end = if last { "<|return|>" } else { "<|end|>" };
                out += &format!("<|start|>assistant<|channel|>final<|message|>{}{end}", m.content);
            }
        }
    }
    if opts.add_generation_prompt {
        out += "<|start|>assistant";
        if !opts.enable_thinking {
            out += "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>";
        }
    }
    Ok(out)
}

/// The thinking (the `analysis` messages) and the answer (the others) of a Harmony reply, whose
/// text goes on from `<|start|>assistant`, or from inside its answer when the prompt opened it.
fn split_harmony(text: &str) -> (Option<String>, String) {
    let (mut thinking, mut answer) = (Vec::new(), Vec::new());
    for (i, message) in text.split("<|start|>").enumerate() {
        // (no `<|message|>`: cut short in its header, or the answer the prompt opened)
        let in_header = i > 0 || message.contains("<|channel|>");
        let (header, body) =
            message.split_once("<|message|>").unwrap_or(if in_header { (message, "") } else { ("", message) });
        let body = ["<|end|>", "<|return|>", "<|call|>"].iter().fold(body, |b, end| b.split(end).next().unwrap_or(b));
        let part = if harmony_thinks(header) { &mut thinking } else { &mut answer };
        if !body.trim().is_empty() {
            part.push(body.trim());
        }
    }
    ((!thinking.is_empty()).then(|| thinking.join("\n\n")), answer.join("\n\n"))
}

/// Whether the message a Harmony header (`assistant<|channel|>analysis`) opens is thinking.
pub fn harmony_thinks(header: &str) -> bool {
    header.rsplit("<|channel|>").next().is_some_and(|c| c.trim_start().starts_with("analysis"))
}

/// The day by the clock in UTC, counted from 1970-01-01.
fn days_since_epoch() -> i64 {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    (secs / 86_400) as i64
}

/// The date by the clock in UTC, as `strftime("%d %b %Y")`.
fn today() -> String {
    date_of_day(days_since_epoch())
}

/// The Gregorian date of a day counted from 1970-01-01, as `%d %b %Y`.
fn date_of_day(days: i64) -> String {
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let (year, month, day) = civil_of_day(days);
    format!("{day:02} {} {year}", MONTHS[month as usize - 1])
}

/// The Gregorian year, month and day of a day counted from 1970-01-01.
fn civil_of_day(days: i64) -> (i64, i64, i64) {
    // (Howard Hinnant's civil_from_days)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

/// Gemma 4's template (its `chat_template` without tools and media): `<bos>`, a system turn
/// when there is a system message or thinking (`<|think|>` first), the turns, and the model's
/// turn to come, with an empty thought channel when not thinking and `empty_thought`. A model
/// turn after the last user turn shows its thinking (as `<|channel>thought\n..<channel|>`).
fn render_gemma4(messages: &[Message], opts: &ChatOptions, empty_thought: bool) -> Result<String> {
    let mut out = String::from("<bos>");
    let (system, rest) = match messages.split_first() {
        Some((m, rest)) if m.role == Role::System => (Some(m.content.trim()), rest),
        _ => (None, messages),
    };
    if opts.enable_thinking || system.is_some() {
        out += "<|turn>system\n";
        if opts.enable_thinking {
            out += "<|think|>\n";
        }
        out += system.unwrap_or("");
        out += "<turn|>\n";
    }
    let last_user = rest.iter().rposition(|m| m.role == Role::User);
    if last_user.is_none() {
        bail!("No user query found in messages.");
    }
    for (i, m) in rest.iter().enumerate() {
        match m.role {
            Role::System => bail!("System message must be at the beginning."),
            Role::User => {
                out += "<|turn>user\n";
                out += m.content.trim();
                out += "<turn|>\n";
            }
            Role::Assistant => {
                out += "<|turn>model\n";
                if let Some(r) = m.reasoning.as_deref().filter(|r| !r.is_empty() && Some(i) > last_user) {
                    out += "<|channel>thought\n";
                    out += r;
                    out += "\n<channel|>";
                }
                out += &opts.format.split_reasoning(&m.content).1;
                out += "<turn|>\n";
            }
        }
    }
    if opts.add_generation_prompt {
        out += "<|turn>model\n";
        if !opts.enable_thinking && empty_thought {
            out += "<|channel>thought\n<channel|>";
        }
    }
    Ok(out)
}

/// Whether a Gemma 4 chat template opens the model's turn with an empty thought channel when
/// thinking is off: 26B-A4B's has `'<|channel>thought\n<channel|>'` in its generation prompt,
/// E4B's (the same template otherwise) does not.
pub fn gemma4_empty_thought(template: &str) -> bool {
    template.contains(r"'<|channel>thought\n<channel|>'")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_turns() {
        let format = Format::Gemma4 { empty_thought: true };
        let opts = ChatOptions { format, enable_thinking: false, ..Default::default() };
        let m =
            [Message::system(" You help. "), Message::user("Hi "), Message::assistant("Hello"), Message::user("Bye")];
        assert_eq!(
            render(&m, &opts).unwrap(),
            "<bos><|turn>system\nYou help.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello<turn|>\n\
             <|turn>user\nBye<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
        let think = ChatOptions { enable_thinking: true, ..opts.clone() };
        assert_eq!(
            render(&m[1..2], &think).unwrap(),
            "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            format.split_reasoning("<|channel>thought\nhmm\n<channel|>Yes."),
            (Some("hmm".to_string()), "Yes.".to_string())
        );
        // E4B's template: no empty thought channel.
        let e4b = ChatOptions { format: Format::Gemma4 { empty_thought: false }, ..opts.clone() };
        assert_eq!(render(&m[1..2], &e4b).unwrap(), "<bos><|turn>user\nHi<turn|>\n<|turn>model\n");
        assert!(gemma4_empty_thought(
            r"{{- '<|turn>model\n' -}}{%- if not enable_thinking -%}{{- '<|channel>thought\n<channel|>' -}}"
        ));
        assert!(!gemma4_empty_thought(
            r"{{- '<|channel>thought\n' + thinking_text + '\n<channel|>' -}}{{- '<|turn>model\n' -}}"
        ));
    }

    #[test]
    fn qwen2_turns() {
        let opts = ChatOptions { format: Format::Qwen2 { system: Some(QWEN2_SYSTEM) }, ..Default::default() };
        assert_eq!(
            render(&[Message::user("Hi ")], &opts).unwrap(),
            format!(
                "<|im_start|>system\n{QWEN2_SYSTEM}<|im_end|>\n<|im_start|>user\nHi <|im_end|>\n<|im_start|>assistant\n"
            )
        );
        let m = [Message::system("Be brief."), Message::user("Hi"), Message::assistant("Hello"), Message::user("Bye")];
        assert_eq!(
            render(&m, &ChatOptions { add_generation_prompt: false, ..opts.clone() }).unwrap(),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHello<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n"
        );
    }

    #[test]
    fn llama3_turns_are_trimmed() {
        let opts =
            ChatOptions { format: Format::Llama { knowledge: None, default_system: None }, ..Default::default() };
        let m =
            [Message::system(" Be brief.\n"), Message::user("Hi"), Message::assistant("Hello"), Message::user("Bye")];
        assert_eq!(
            render(&m, &opts).unwrap(),
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        // (no system turn is made up)
        assert_eq!(
            render(&[Message::user("Hi ")], &opts).unwrap(),
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        assert_eq!(opts.format.split_reasoning("a </think> b"), (None, "a </think> b".to_string()));
        assert_eq!(opts.format.stop_tokens(), ["<|eot_id|>", "<|end_of_text|>"]);
    }

    #[test]
    fn llama31_opens_with_the_knowledge_and_the_date() {
        let opts = ChatOptions {
            format: Format::Llama { knowledge: Some("December 2023"), default_system: None },
            today: Some("05 Dec 2026".into()),
            ..Default::default()
        };
        let head = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n\
                    Cutting Knowledge Date: December 2023\nToday Date: 05 Dec 2026\n\n";
        assert_eq!(
            render(&[Message::user("Hi")], &opts).unwrap(),
            format!(
                "{head}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
                 <|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        );
        // (a system message goes after the date, and is not a turn of its own)
        let m = [Message::system(" Be brief. "), Message::user("Hi"), Message::assistant("Hello")];
        assert_eq!(
            render(&m, &ChatOptions { add_generation_prompt: false, ..opts.clone() }).unwrap(),
            format!(
                "{head}Be brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
                 <|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|>"
            )
        );
    }

    #[test]
    fn the_knowledge_date_of_a_llama_template() {
        // (Llama 3.1's: a Jinja string literal, its newline written `\n`)
        let t = r#"{{- "Cutting Knowledge Date: December 2023\n" }}{{- "Today Date: " + date_string + "\n\n" }}"#;
        assert_eq!(llama_knowledge_date(t), Some("December 2023"));
        assert_eq!(llama_knowledge_date(r#"{{ '<|start_header_id|>' + message['role'] }}"#), None);
    }

    #[test]
    fn swallow_always_opens_with_a_system_turn_and_repeats_the_bos() {
        // (Llama-3.1-Swallow-8B-Instruct-v0.5's template, the part that matters)
        let t = r#"{{- bos_token }}{%- if messages[0]['role'] == 'system' %}{%- set system_message = messages[0]['content']|trim %}{%- else %}{%- set system_message = 'あなたは誠実で優秀な日本人のアシスタントです。'|trim %}{%- endif %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}"#;
        let default = llama_default_system(t).unwrap();
        assert_eq!(default, "あなたは誠実で優秀な日本人のアシスタントです。");
        assert_eq!(llama_default_system(&t.replace("bos_token + content", "content")), None);
        let opts = ChatOptions {
            format: Format::Llama { knowledge: None, default_system: Some(default) },
            ..Default::default()
        };
        let head = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n";
        assert_eq!(
            render(&[Message::user(" Hi ")], &opts).unwrap(),
            format!(
                "{head}{default}<|eot_id|><|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
                 <|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        );
        let m =
            [Message::system(" Be brief. "), Message::user("Hi"), Message::assistant("Hello"), Message::user("Bye")];
        assert_eq!(
            render(&m, &opts).unwrap(),
            format!(
                "{head}Be brief.<|eot_id|><|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
                 <|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|>\
                 <|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>\
                 <|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        );
    }

    #[test]
    fn days_are_dates() {
        assert_eq!(date_of_day(0), "01 Jan 1970");
        assert_eq!(date_of_day(19_782), "29 Feb 2024");
        assert_eq!(date_of_day(20_427), "05 Dec 2025");
    }

    #[test]
    fn qwen2_without_a_default_system_or_thinking() {
        let opts = ChatOptions { format: Format::Qwen2 { system: None }, ..Default::default() };
        assert_eq!(
            render(&[Message::user("Hi")], &opts).unwrap(),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(opts.format.split_reasoning("a </think> b"), (None, "a </think> b".to_string()));
    }

    #[test]
    fn qwen_thinking_keeps_its_first_word() {
        assert_eq!(
            Format::Qwen.split_reasoning("thoughtful steps\n</think>\n\nYes."),
            (Some("thoughtful steps".to_string()), "Yes.".to_string())
        );
    }

    #[test]
    fn default_system_of_a_template() {
        let qwen25 = r#"{%- else %}{{- '<|im_start|>system\nYou are Qwen. Be kind.<|im_end|>\n' }}{%- endif %}"#;
        let with_content = r#"{{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}"#;
        let kind = qwen2_default_system(qwen25).unwrap();
        assert_eq!(kind, "You are Qwen. Be kind.");
        // (the same text again is the same string, not one more leaked)
        assert!(std::ptr::eq(qwen2_default_system(&format!("{with_content}{qwen25}")).unwrap(), kind));
        assert_eq!(qwen2_default_system(with_content), None);
        assert_eq!(qwen2_default_system(""), None);
    }

    #[test]
    fn plain_conversation() {
        let o = ChatOptions { enable_thinking: false, ..Default::default() };
        let t = render(&[Message::system(" Be brief. "), Message::user("Hi\n")], &o).unwrap();
        assert_eq!(
            t,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn needs_a_user_message() {
        assert!(render(&[Message::system("x")], &ChatOptions::default()).is_err());
        assert!(render(&[], &ChatOptions::default()).is_err());
    }

    #[test]
    fn python_strip() {
        assert_eq!(trim("\u{1f} a \u{3000}\n"), "a");
    }

    /// Qwen4's template as HF renders it (`tests/golden/qwen4_chat.jsonl`, `gen_chat_qwen4.py`).
    #[test]
    fn qwen4_template_matches_hf() {
        let golden = include_str!("../../../tests/golden/qwen4_chat.jsonl");
        let mut n = 0;
        for line in golden.lines() {
            let c: serde_json::Value = serde_json::from_str(line).unwrap();
            let messages: Vec<Message> = c["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    let content = m["content"].as_str().unwrap();
                    match m["role"].as_str().unwrap() {
                        "system" => Message::system(content),
                        "user" => Message::user(content),
                        _ => {
                            let a = Message::assistant(content);
                            match m["reasoning_content"].as_str() {
                                Some(r) => a.with_reasoning(r),
                                None => a,
                            }
                        }
                    }
                })
                .collect();
            // (no effort given: `high`; `off` or enable_thinking false: not thinking)
            let effort = c["effort"].as_str().unwrap_or("high");
            let opts = ChatOptions {
                format: Format::Qwen4,
                enable_thinking: c["enable_thinking"].as_bool().unwrap_or(true) && effort != "off",
                effort: if effort == "off" { Effort::Auto } else { effort.parse().unwrap() },
                preserve_thinking: c["preserve_thinking"].as_bool().unwrap(),
                add_generation_prompt: c["add_generation_prompt"].as_bool().unwrap(),
                today: None,
            };
            assert_eq!(render(&messages, &opts).unwrap(), c["text"].as_str().unwrap(), "{}", c["messages"]);
            n += 1;
        }
        assert_eq!(n, 16);
    }

    /// Llama-3.1-Swallow-8B-Instruct-v0.5's template as jinja2 renders it
    /// (`tests/golden/swallow_chat.jsonl`, `gen_chat_swallow.py`), with the default system prompt read
    /// from the template (`swallow_template.jinja`) as a checkpoint's load does.
    #[test]
    fn swallow_template_matches_jinja() {
        let template = include_str!("../../../tests/golden/swallow_template.jinja");
        let default_system = llama_default_system(template).expect("the default system prompt of the template");
        assert_eq!(llama_knowledge_date(template), None);
        let golden = include_str!("../../../tests/golden/swallow_chat.jsonl");
        let mut n = 0;
        for line in golden.lines() {
            let c: serde_json::Value = serde_json::from_str(line).unwrap();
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
            let opts = ChatOptions {
                format: Format::Llama { knowledge: None, default_system: Some(default_system) },
                add_generation_prompt: c["add_generation_prompt"].as_bool().unwrap(),
                ..Default::default()
            };
            assert_eq!(render(&messages, &opts).unwrap(), c["text"].as_str().unwrap(), "{}", c["messages"]);
            n += 1;
        }
        assert_eq!(n, 8);
    }

    #[test]
    fn harmony_replies_split_by_channel() {
        let f = Format::Harmony(Harmony { identity: "", knowledge: "" });
        let split = |t: &str| {
            let (r, c) = f.split_reasoning(t);
            (r.unwrap_or_default(), c)
        };
        let s = |a: &str, b: &str| (a.to_string(), b.to_string());
        let think = "<|channel|>analysis<|message|>hmm<|end|><|start|>assistant";
        assert_eq!(split(&format!("{think}<|channel|>final<|message|>Yes.")), s("hmm", "Yes."));
        // (the prompt opened the answer)
        assert_eq!(split("Yes."), s("", "Yes."));
        // (cut short: in the thinking, and in the header of the answer)
        assert_eq!(split("<|channel|>analysis<|message|>hm"), s("hm", ""));
        assert_eq!(split(&format!("{think}<|channel|>fin")), s("hmm", ""));
        assert_eq!(split(think), s("hmm", ""));
    }

    #[test]
    fn harmony_without_thinking_opens_the_answer() {
        let format = Format::Harmony(Harmony { identity: "I.", knowledge: "2025-12" });
        let opts = ChatOptions { format, enable_thinking: false, effort: Effort::High, ..Default::default() };
        let text = render(&[Message::user("Hi")], &opts).unwrap();
        assert!(text.contains("\n\nReasoning: low\n\n"));
        assert!(text.ends_with(
            "<|start|>user<|message|>Hi<|end|><|start|>assistant<|channel|>analysis<|message|><|end|>\
             <|start|>assistant<|channel|>final<|message|>"
        ));
    }

    /// LLM-jp-4.2-8b-thinking's template as jinja2 renders it on 2026-12-05
    /// (`tests/golden/llmjp4_chat.jsonl`, `gen_chat_llmjp4.py`), the model's name and knowledge date
    /// read from the template (`llmjp4_template.jinja`) as a checkpoint's load does.
    #[test]
    fn harmony_template_matches_jinja() {
        let h = harmony(include_str!("../../../tests/golden/llmjp4_template.jinja")).expect("a Harmony template");
        assert_eq!(h.knowledge, "2025-12");
        assert_eq!(harmony(include_str!("../../../tests/golden/llama31_template.jinja")), None);
        let mut n = 0;
        for line in include_str!("../../../tests/golden/llmjp4_chat.jsonl").lines() {
            let c: serde_json::Value = serde_json::from_str(line).unwrap();
            let messages: Vec<Message> = c["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    let content = m["content"].as_str().unwrap();
                    match m["role"].as_str().unwrap() {
                        "system" => Message::system(content),
                        "user" => Message::user(content),
                        _ => {
                            Message { reasoning: m["thinking"].as_str().map(Into::into), ..Message::assistant(content) }
                        }
                    }
                })
                .collect();
            let opts = ChatOptions {
                format: Format::Harmony(h),
                effort: c["effort"].as_str().map_or(Effort::Auto, |e| e.parse().unwrap()),
                add_generation_prompt: c["add_generation_prompt"].as_bool().unwrap(),
                today: Some("2026-12-05".into()),
                ..Default::default()
            };
            assert_eq!(render(&messages, &opts).unwrap(), c["text"].as_str().unwrap(), "{}", c["messages"]);
            n += 1;
        }
        assert_eq!(n, 11);
    }

    /// Llama 3.1 8B Instruct's template as jinja2 renders it with `date_string` fixed
    /// (`tests/golden/llama31_chat.jsonl`, `gen_chat_llama31.py`), the knowledge date read from the
    /// template (`llama31_template.jinja`) as a checkpoint's load does.
    #[test]
    fn llama31_template_matches_jinja() {
        let template = include_str!("../../../tests/golden/llama31_template.jinja");
        let knowledge = llama_knowledge_date(template).expect("the knowledge date of the template");
        assert_eq!(knowledge, "December 2023");
        assert_eq!(llama_default_system(template), None);
        let golden = include_str!("../../../tests/golden/llama31_chat.jsonl");
        let mut n = 0;
        for line in golden.lines() {
            let c: serde_json::Value = serde_json::from_str(line).unwrap();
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
            let opts = ChatOptions {
                format: Format::Llama { knowledge: Some(knowledge), default_system: None },
                add_generation_prompt: c["add_generation_prompt"].as_bool().unwrap(),
                today: Some("05 Dec 2026".into()),
                ..Default::default()
            };
            assert_eq!(render(&messages, &opts).unwrap(), c["text"].as_str().unwrap(), "{}", c["messages"]);
            n += 1;
        }
        assert_eq!(n, 8);
    }
}
