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

#[derive(Debug, Clone)]
pub struct ChatOptions {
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

#[cfg(test)]
mod tests {
    use super::*;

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
