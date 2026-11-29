//! The Qwen3.8 chat template, for the messages the model is used with here: system, user and
//! assistant turns (with their reasoning). Tool calls and images are not supported.
//!
//! This follows `chat_template.jinja` of Qwen/Qwen3.8-27B; the golden test renders the same
//! conversations through HF's template and compares.

use anyhow::{Result, bail};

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
    XHigh,
    Medium,
    Low,
}

impl std::str::FromStr for Effort {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "xhigh" => Ok(Effort::XHigh),
            "medium" => Ok(Effort::Medium),
            "low" => Ok(Effort::Low),
            _ => bail!("unknown reasoning effort {s:?} (expected xhigh, medium or low)"),
        }
    }
}

/// Which model's chat format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    /// Qwen3.5 / Qwen3.8 (`<|im_start|>`, `<think>`).
    #[default]
    Qwen,
    /// Gemma 4 (`<|turn>`, `<|channel>thought`).
    Gemma4,
    /// Qwen2 / Qwen2.5 (ChatML, no `<think>`; a default system prompt when there is none).
    Qwen2,
}

impl Format {
    /// The format of the model `cfg` describes.
    pub fn of(cfg: &crate::Config) -> Self {
        if cfg.gemma.is_some() {
            Format::Gemma4
        } else if cfg.qwen2 {
            Format::Qwen2
        } else {
            Format::Qwen
        }
    }

    /// The tokens that end a reply.
    pub fn stop_tokens(self) -> &'static [&'static str] {
        match self {
            Format::Qwen | Format::Qwen2 => &["<|im_end|>", "<|endoftext|>"],
            Format::Gemma4 => &["<turn|>", "<eos>"],
        }
    }

    /// A reply's thinking (if it has one) and answer, both trimmed.
    pub fn split_reasoning(self, text: &str) -> (Option<String>, String) {
        let end = match self {
            Format::Qwen | Format::Qwen2 => "</think>",
            Format::Gemma4 => "<channel|>",
        };
        match text.split_once(end) {
            Some((r, c)) => {
                let r = r.trim_start().strip_prefix("<|channel>").unwrap_or(r.trim_start());
                let r = r.strip_prefix("thought").unwrap_or(r);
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
}

impl Default for ChatOptions {
    fn default() -> Self {
        ChatOptions {
            format: Format::Qwen,
            enable_thinking: true,
            effort: Effort::XHigh,
            preserve_thinking: true,
            add_generation_prompt: true,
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
        Format::Gemma4 => return render_gemma4(messages, opts),
        Format::Qwen2 => return Ok(render_qwen2(messages, opts)),
        Format::Qwen => {}
    }
    let instructions = match (opts.enable_thinking, opts.effort) {
        (true, Effort::XHigh) => XHIGH,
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

/// The system prompt Qwen2.5's template puts first when the conversation has none.
const QWEN2_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// Qwen2.5's template (its `chat_template` without tools): ChatML, a system turn first (the
/// default one when there is no system message), every message as it is (not trimmed), no
/// thinking. A system message after the first is a turn like the others.
fn render_qwen2(messages: &[Message], opts: &ChatOptions) -> String {
    let mut out = String::new();
    let rest = match messages.split_first() {
        Some((m, rest)) if m.role == Role::System => {
            out += &format!("<|im_start|>system\n{}<|im_end|>\n", m.content);
            rest
        }
        _ => {
            out += &format!("<|im_start|>system\n{QWEN2_SYSTEM}<|im_end|>\n");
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

/// Gemma 4's template (its `chat_template` without tools and media): `<bos>`, a system turn
/// when there is a system message or thinking (`<|think|>` first), the turns, and the model's
/// turn to come, with an empty thought channel when not thinking. A model turn after the
/// last user turn shows its thinking (as `<|channel>thought\n..<channel|>`).
fn render_gemma4(messages: &[Message], opts: &ChatOptions) -> Result<String> {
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
                out += &Format::Gemma4.split_reasoning(&m.content).1;
                out += "<turn|>\n";
            }
        }
    }
    if opts.add_generation_prompt {
        out += "<|turn>model\n";
        if !opts.enable_thinking {
            out += "<|channel>thought\n<channel|>";
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_turns() {
        let opts = ChatOptions { format: Format::Gemma4, enable_thinking: false, ..Default::default() };
        let m =
            [Message::system(" You help. "), Message::user("Hi "), Message::assistant("Hello"), Message::user("Bye")];
        assert_eq!(
            render(&m, &opts).unwrap(),
            "<bos><|turn>system\nYou help.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello<turn|>\n\
             <|turn>user\nBye<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
        let think = ChatOptions { enable_thinking: true, ..opts };
        assert_eq!(
            render(&m[1..2], &think).unwrap(),
            "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            Format::Gemma4.split_reasoning("<|channel>thought\nhmm\n<channel|>Yes."),
            (Some("hmm".to_string()), "Yes.".to_string())
        );
    }

    #[test]
    fn qwen2_turns() {
        let opts = ChatOptions { format: Format::Qwen2, ..Default::default() };
        assert_eq!(
            render(&[Message::user("Hi ")], &opts).unwrap(),
            format!(
                "<|im_start|>system\n{QWEN2_SYSTEM}<|im_end|>\n<|im_start|>user\nHi <|im_end|>\n<|im_start|>assistant\n"
            )
        );
        let m = [Message::system("Be brief."), Message::user("Hi"), Message::assistant("Hello"), Message::user("Bye")];
        assert_eq!(
            render(&m, &ChatOptions { add_generation_prompt: false, ..opts }).unwrap(),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHello<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n"
        );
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
}
