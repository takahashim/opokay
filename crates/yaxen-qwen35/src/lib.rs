//! The qwen35 architecture (Qwen3.5, Qwen3.8): a hybrid of Gated DeltaNet (linear attention)
//! layers and gated full-attention layers. This crate is the f32 CPU reference that the GPU
//! implementation will be checked against; it does not use the `Backend` trait yet. It also has
//! what is needed to talk to the model: the tokenizer, the chat template and the sampler.

pub mod chat;
pub mod config;
pub mod model;
pub mod ops;
pub mod sampler;
pub mod tokenizer;

pub use chat::{ChatOptions, Effort, Message, Role};
pub use config::{Config, LayerKind, VOrder};
pub use model::{Forward, Model, State, argmax};
pub use sampler::{Sampler, SamplerConfig};
pub use tokenizer::{AddedToken, StreamDecoder, Tokenizer};
