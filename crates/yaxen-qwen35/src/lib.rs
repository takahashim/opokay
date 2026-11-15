//! The qwen35 architecture (Qwen3.5, Qwen3.8): a hybrid of Gated DeltaNet (linear attention)
//! layers and gated full-attention layers. This crate is the f32 CPU reference that the GPU
//! implementation will be checked against; it does not use the `Backend` trait yet.

pub mod config;
pub mod model;
pub mod ops;

pub use config::{Config, LayerKind, VOrder};
pub use model::{Forward, Model, State, argmax};
