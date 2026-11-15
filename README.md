# yaxen

A small LLM inference engine in Rust, with its own model code, tokenizer and GPU kernels
(WGSL through wgpu on Vulkan or Metal). It does not use llama.cpp or Python.

yaxen started as a fork of [yaxus](https://github.com/takahashim/yaxus), a PLaMo 3
translation server. It keeps yaxus's engine (GGUF loading, quantized GPU kernels, paged KV
cache, batching scheduler) and drops everything specific to translation. The first target
is `Qwen/Qwen3.8-27B` (architecture `qwen35`: Gated DeltaNet + gated attention) at Q4_K_M,
on an integrated GPU (Radeon 780M, 60 GiB shared memory).

**Status:** `yaxen-qwen35` runs Qwen3.5 on the CPU in f32 and matches HF transformers (see
[DESIGN.md](DESIGN.md) §4). There is no command-line tool, GPU path or server for it yet. The rest is
yaxus's engine as of its commit `40f245b`, with the translation crates removed and the remaining crates
renamed. yaxus's own design notes and measurement log are kept, unedited,
in [docs/from-yaxus](docs/from-yaxus).

## Crates

- `yaxen-model`: config, GGUF/ggml/quantization, weights, paged KV, and the `Engine`.
- `yaxen-backend-cpu`: the CPU reference that the GPU kernels are tested against.
- `yaxen-backend-gpu`: wgpu (Vulkan, Metal) kernels.
- `yaxen-tokenizer`: the PLaMo tokenizer, to be joined by a byte-level BPE for Qwen.
- `yaxen-qwen35`: the qwen35 architecture (Gated DeltaNet + gated attention), an f32 CPU reference
  that reads HF checkpoints and GGUF files, with the Qwen tokenizer, chat template and sampler.
  It does not use `Backend` yet. `cargo run --release -p yaxen-qwen35 --example chat -- MODEL`
  talks to a small model.

## License

MIT OR Apache-2.0. Test data under `tests/golden` was generated with PLaMo models and is
subject to the PLaMo Community License; see [tests/README.md](tests/README.md).
