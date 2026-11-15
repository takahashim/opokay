# yaxen

A small LLM inference engine in Rust, with its own model code, tokenizer and GPU kernels
(WGSL through wgpu on Vulkan or Metal). It does not use llama.cpp or Python.

yaxen started as a fork of [yaxus](https://github.com/takahashim/yaxus), a PLaMo 3
translation server. It keeps yaxus's GGUF loading, quantized GPU kernels and paged KV cache,
and drops PLaMo (its model, tokenizer, CPU backend and engine) and everything specific to
translation. The first target
is `Qwen/Qwen3.8-27B` (architecture `qwen35`: Gated DeltaNet + gated attention) at Q4_K_M,
on an integrated GPU (Radeon 780M, 60 GiB shared memory).

**Status:** `yaxen-qwen35` runs Qwen3.5 on the CPU in f32 and matches HF transformers (see
[DESIGN.md](DESIGN.md) §6). The GPU path is being built (§8); there is no command-line tool or server
yet. yaxus's own design notes and measurement log are kept, unedited, in [docs/from-yaxus](docs/from-yaxus).

## Crates

- `yaxen-model`: GGUF and safetensors files, the ggml and yaxen quantization formats, and the paged
  KV cache.
- `yaxen-backend-gpu`: wgpu (Vulkan, Metal) kernels: quantized matrix products, norms, embedding,
  argmax and attention over the paged KV cache.
- `yaxen-qwen35`: the qwen35 architecture (Gated DeltaNet + gated attention), an f32 CPU reference
  that reads HF checkpoints and GGUF files, with the Qwen tokenizer, chat template and sampler.
  `cargo run --release -p yaxen-qwen35 --example chat -- MODEL` talks to a small model.

## License

MIT OR Apache-2.0. Test data under `tests/golden` was generated with Qwen models (Apache-2.0);
see [tests/README.md](tests/README.md).
