//! The qwen35 architecture (Qwen3.5, Qwen3.8): a hybrid of Gated DeltaNet (linear attention)
//! layers and gated full-attention layers. The forward pass ([`Model`]) runs on any backend
//! that implements [`QwenOps`] and [`GemmaOps`] ([`Backend`]); [`Cpu`] is the f32 CPU reference that the GPU is checked
//! against. It also has what is needed to talk to the model: the tokenizer, the chat template
//! and the sampler.

pub mod backend;
pub mod chat;
pub mod config;
pub mod cpu;
pub mod drafts;
pub mod engine;
pub mod model;
pub mod ops;
pub mod repl;
pub mod sampler;
pub mod tokenizer;

pub use backend::{Act, AttnSpec, Backend, DeltaNetWeights, GemmaOps, MAX_CHECKPOINTS, MoeWeights, Pass, QwenOps};
pub use chat::{ChatOptions, Effort, Format, Message, Role};
pub use config::{Config, DeltaNet, Family, Gemma4, LayerKind, Moe, VOrder};
pub use cpu::{Cpu, EmbeddingRows};
pub use model::{Forward, Model, Options, Pending, SPEC_SEQS, SpecRound, Speculate, State, argmax};
pub use sampler::{Draft, Sampler, SamplerConfig};
pub use tokenizer::{AddedToken, StreamDecoder, Tokenizer};
