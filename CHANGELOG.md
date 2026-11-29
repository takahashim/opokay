# Changelog

What changed, for somebody deciding whether to upgrade.

## Unreleased

## 0.1.0 - 2026-11-30

The first release: a small LLM inference engine in Rust, with its own model code, tokenizer and
GPU kernels (WGSL through wgpu, on Metal and Vulkan). It uses neither llama.cpp nor Python.

### Running models

- `opokay chat` and `opokay serve` (an OpenAI-compatible `/v1/chat/completions`, streaming,
  several requests at once, a conversation's previous turn reused) run Qwen3.5 / Qwen3.8 and
  Gemma 4 models from GGUF files.
- Qwen2 and Qwen2.5 models run from a Hugging Face checkpoint directory or a GGUF file, on Metal
  (Apple Silicon) and Vulkan.
- `opokay chat HF_DIR --lora ADAPTER_DIR` applies a PEFT LoRA adapter as the model loads, with no
  merged copy written (a 0.5B model loads in 3.7 s against 15.3 s for merging first).
- `opokay summarize`, `opokay review` and `opokay ocr` read PDF, EPUB and text files.

### Converting

- `opokay convert HF_DIR -o MODEL.gguf [--outtype f16|bf16|q8_0|f32]` writes a Qwen2 / Qwen2.5
  checkpoint as one GGUF file with no Python. The tensors are byte for byte what llama.cpp's
  converter writes for f32, f16, bf16 and Q8_0. The K-quant types are not written.

### From Ruby

- `opokay worker` answers JSON requests on stdin (`tokenize`, `render`, `generate`) for the
  `opokay` gem in `ruby/`, which also provides `opokay-summarize` and `opokay-review`. The gem
  finds the binary through `OPOKAY_BIN`, then `PATH`.

### Known limitations

- Binaries are built for Apple Silicon only. Linux builds from source.
- On GitHub's macOS runners the GPU is a virtual one that cannot run some kernels, so Metal is
  tested there only in part.
