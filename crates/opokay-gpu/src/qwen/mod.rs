//! The model layers on the GPU: Qwen3.5's, for which the module is named, and those of Qwen2,
//! Llama, Gemma 4 and Qwen4.
//!
//! The kernels' sources (`shaders`) are built everywhere, so that the kernel tests see them;
//! the backend (`gpu`) is native only: `QwenOps::to_host` reads back synchronously, which a
//! browser cannot.

#[cfg(not(target_arch = "wasm32"))]
mod attention;
#[cfg(not(target_arch = "wasm32"))]
mod gemma;
#[cfg(not(target_arch = "wasm32"))]
mod gpu;
pub(crate) mod kernels;
mod key_split;
#[cfg(not(target_arch = "wasm32"))]
mod qwen4;
pub mod shaders;
pub mod shaders_gemma;
pub mod shaders_q4;
#[cfg(not(target_arch = "wasm32"))]
mod store;

#[cfg(not(target_arch = "wasm32"))]
pub use gpu::QwenGpu;
#[cfg(not(target_arch = "wasm32"))]
pub use store::QwenStore;
