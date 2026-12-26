# opokay

A small LLM inference engine in Rust, with its own model code, tokenizer and GPU kernels
(WGSL through wgpu on Vulkan or Metal). It does not use llama.cpp or Python.

opokay started as a fork of [yaxus](https://github.com/takahashim/yaxus), a PLaMo 3
translation server. It keeps yaxus's GGUF loading, quantized GPU kernels and paged KV cache,
and drops PLaMo (its model, tokenizer, CPU backend and engine) and everything specific to
translation. The first target
is `Qwen/Qwen3.8-27B` (architecture `qwen35`: Gated DeltaNet + gated attention) at Q4_K_M,
on an integrated GPU (Radeon 780M, 60 GiB shared memory).

**Status:** Qwen3.5 / Qwen3.8 models run on the GPU and match the f32 CPU reference, which matches HF
transformers (see [DESIGN.md](DESIGN.md); the record of how it got there is [HISTORY.md](HISTORY.md)). On a Radeon 780M, Qwen3.8-27B at Q4_K_M decodes at
4.7 tok/s and prefills at 92 tok/s (llama.cpp: 4.53 and 86.6), with the same greedy output and
perplexity. Qwen2 / Qwen2.5 models run on Metal and Vulkan from a Hugging Face directory or a GGUF
file, and `convert` and `--lora` work on them; Llama 3.x runs from either too, and `convert` writes it (no `--lora`). LLM-jp-4.2-8b-thinking runs from its GGUF file, and with its EAGLE-3 draft model (`--mtp DIR`) it decodes 1.5 to 2 times as fast. yaxus's own design notes and measurement log are
kept, unedited, in [docs/from-yaxus](docs/from-yaxus).

## Install

Builds for Apple Silicon (`opokay-<version>-aarch64-apple-darwin.tar.gz`) and for x86_64 Linux
(`opokay-<version>-x86_64-unknown-linux-gnu.tar.gz`), each with its `.sha256`, are attached to each
[release](https://github.com/takahashim/opokay/releases). Elsewhere, or for the latest `main`,
build it: `cargo build --release -p opokay`.

From Ruby, `gem "opokay"` (the gem in `ruby/`): on Apple Silicon and x86_64 Linux it carries the
binary of its own version, so nothing else is installed. Elsewhere the gem has no binary, and
looks for one in `$OPOKAY_BIN`, then on `PATH`; `$OPOKAY_BIN` also overrides the one carried.

The Linux build needs a CPU with AVX2, FMA and F16C (Intel since Haswell, AMD since Zen), a
glibc of 2.35 or later, and a Vulkan 1.3 driver (Mesa's RADV on Radeon). It runs on any Vulkan
GPU, but it has been checked only on a Radeon 780M (RADV); NVIDIA and Intel GPUs are untested, and
a GPU without subgroups of 32 lanes or matrix cores takes slower kernels. The line printed when a
model loads says which the GPU has, e.g. `Vulkan: AMD Radeon 780M Graphics (RADV PHOENIX) (f16,
subgroups, matrix cores 16x16)`. A software adapter such as llvmpipe is refused unless
`OPOKAY_SOFTWARE_GPU=1`.

## Usage

```sh
cargo build --release -p opokay
opokay chat MODEL.gguf [--think] [--greedy] [-n N] ["a question"]   # turns from stdin without a question
opokay serve MODEL.gguf [--addr 127.0.0.1:8080]                     # OpenAI-compatible /v1/chat/completions
opokay convert HF_DIR -o MODEL.gguf [--outtype f16|bf16|q8_0|q4_k_m|q4_k_s|q5_k_m|q5_k_s|q4_k|q5_k|q6_k|f32] [--imatrix FILE]   # a Qwen2 / Qwen2.5 or Llama checkpoint as one GGUF file, without Python
opokay chat HF_DIR --lora ADAPTER_DIR ["a question"]               # a Qwen2 / Qwen2.5 model with a LoRA adapter applied as it loads (no merged copy)
opokay summarize MODEL.gguf BOOK.epub [-o SUMMARY.md]               # a summary of a PDF, EPUB or text file
opokay review MODEL.gguf ARTICLE.md [--prompt PROMPT.md] [-o OUT.md] # a reading with a prompt of one's own
```

`summarize` reads a PDF's text with poppler's `pdftotext` (a scanned PDF needs OCR first; its text
output can be summarized), an EPUB's chapters in reading order, or a UTF-8 text file. It summarizes
the document in parts of `--part-tokens` (12000), then the whole from the parts' summaries; `--dry-run`
shows the parts without loading the model. `review` reads the same files with a prompt of one's own as
the system prompt (by default, a first reading of a technical article for its editor, in Japanese:
`crates/opokay/src/review_prompt.md`); a document longer than `--part-tokens` (by default `auto`: the
whole up to 64000 tokens, a longer one in parts of 16000) is read in parts, each giving notes under the
prompt's headings, and the notes give the output. Without `--kv-tokens`, both commands size the KV
cache from the documents' longest prompt (and how many run side by side).

The server takes `messages`, `stream`, `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`,
`presence_penalty`, `seed` and `reasoning_effort` (`none` turns thinking off), returns the thinking as
`reasoning_content`, runs several requests at once, and reuses the state of a conversation's previous
turn (`usage.prompt_tokens_details.cached_tokens`). Tools and images are not supported: a request that offers `tools` is refused with a 400.

## Crates

- `opokay-core`: GGUF and safetensors files, the ggml and opokay quantization formats, and the paged
  KV cache.
- `opokay-gpu`: wgpu (Vulkan, Metal) kernels: quantized matrix products, norms, embedding,
  argmax and attention over the paged KV cache.
- `opokay-model`: the qwen35 architecture (Gated DeltaNet + gated attention): the forward pass over
  any backend (`QwenOps`), the f32 CPU reference, the Qwen tokenizer, chat template and sampler, state
  snapshots and the engine that runs many generations.
- `opokay`: the `opokay` command (`chat`, `serve`, `summarize`, `review`).

## License

MIT OR Apache-2.0. Test data under `tests/golden` was generated with Qwen models (Apache-2.0);
see [tests/README.md](tests/README.md).
