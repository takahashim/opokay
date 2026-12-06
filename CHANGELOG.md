# Changelog

What changed, for somebody deciding whether to upgrade.

## Unreleased

- `opokay serve` refuses a request that offers `tools` (or the older `functions`) with a 400, as
  it does a message of role `tool`. It used to ignore them and answer in plain text, as if no
  tool had been offered. `tools: []` and `null` are still taken as none.

## 0.1.3 - 2026-12-06

- Llama 3 checkpoints load and run, from a Hugging Face directory or a GGUF file, and
  `convert` writes them as it writes Qwen2: the llama3 rope scaling (from the file's
  `rope_freqs` tensor, as llama.cpp writes it), tied embeddings, the llama-bpe tokenizer and
  the Llama 3 chat template, stopping at `<|eot_id|>`. A GGUF file's q and k rows are put
  back in the checkpoint's order as they are read (llama.cpp permutes them for its rope).
  GGUF files with a SentencePiece tokenizer (Llama 2) are not read.
- Gemma 4 E4B (Google's QAT Q4_0 GGUF, 5.15 GB) loads and runs on the CPU and the GPU: its
  layers without experts, its per-layer inputs and the layers that share another layer's keys
  and values. Its greedy output is llama.cpp's, word for word. On an M2 it processes prompts as
  faster than llama.cpp (512 tokens: about 545 tok/s against 535; 4,096 tokens: 535 against 455)
  and generates at 24 tok/s (llama.cpp: 27). Its last layer with keys and values of its own
  computes only those for the rows whose logits are not asked for.
- On Apple GPUs, long prompts are processed about twice as fast (Qwen3.5-0.8B, 16,384 tokens:
  580 to 1,190 tok/s on an M2): the attention of prompt processing runs on Metal's matrix
  instructions.
- On Apple GPUs, the matrix products of prompt processing round the weights and the activations
  to half precision, as llama.cpp does: 6 to 11% faster (`--gemm coop` keeps single precision).
- On Apple GPUs, the matrix product of a gate/up matrix in prompt processing stores
  `act(gate) * up` itself (Gemma 4 E4B: 1 to 3% faster prompts).
- On Apple GPUs, the exact logits of the two-stage output's candidates are computed on the GPU
  from the output matrix it holds (Gemma 4 E4B: about 2 ms less a token), and are then the
  same bits as the full output's.
- On Apple GPUs, Gemma 4's attention of generation runs as one kernel that does not split the
  keys (Gemma 4 E4B: its attention takes about 0.9 ms a token instead of 3 to 4.7 at short
  contexts).
- Models without an MTP head (Gemma 4, Qwen3.5 without `--mtp`) decode speculatively with drafts
  from the context when one sequence generates: the tokens that followed the last three earlier
  are verified in one pass when, by the times the engine's passes took, they promise more tokens
  a second (Gemma 4 E4B on an M2: rewriting code 1.5 to 2.6 times as fast, chat and summaries
  within a few percent). Greedy output is the same and sampled output is distributed the same;
  `--drafts 0` turns it off.
- Gemma 4's GELU no longer turns into NaN on Metal for large activations.
- A Qwen3.5 reply's thinking that begins with "thought" (as "thoughtful") keeps that word.
- Gemma 4 26B-A4B no longer gives NaN logits (and a `<pad>` first token) for some prompts: its
  dense `ffn_down`, whose K is not a multiple of four blocks, read stale activation sums past K
  in the integer matrix product of prompt processing.
- `opokay serve` with a Gemma 4 E4B reply and thinking on no longer sends the whole answer as
  `reasoning_content` with an empty `content`: a reply that opens no thought channel is the
  answer (26B-A4B's reply is still read as thinking from the start).
- `summarize` (and the Ruby `opokay-summarize`) asks for Markdown bullets, each line starting
  with `* `, in the summaries of the parts, of the groups and of the whole.

## 0.1.2 - 2026-12-02

- The worker's reply to a `prompt` (not `messages`) is the text that follows the prompt as it was
  generated, as Transformers decodes it: its first space and its last newline are no longer
  trimmed away, and a `</think>` in it is no longer taken for the end of a thinking. It is the
  text of the `delta` events put together. A reply to `messages` is trimmed as before.

## 0.1.1 - 2026-12-02

- Qwen2 and Qwen2.5 GGUF files (`opokay convert`'s, or llama.cpp's converter's) load and run.
  0.1.0 said they did, but it read only the checkpoint directories, and refused such a file
  (`GGUF pre-tokenizer "qwen2" is not supported`).
- Qwen2 and Qwen2.5 text with combining marks that stay apart after NFC (Thai, Arabic with its
  vowel marks) is tokenized as the model's own tokenizer does. It was split as Qwen3.5 splits it,
  which keeps a mark with the letter before it, and so gave other ids (fewer of them).
- Prompt processing (prefill) is faster for IQ4_XS, Q8_0 and Q4_0 matrices whose rows are a
  multiple of 512 bytes: about 1.24x for Qwen3.5-9B IQ4_XS (now faster than Q4_K_S), 1.09x for
  Qwen3.5-35B-A3B Q4_K_M (its Q8_0 projections). Such matrices take 128 bytes more per row of GPU
  memory. Outputs are unchanged, bit for bit.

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
  `opokay` gem in `ruby/`, which also provides `opokay-summarize` and `opokay-review`.
- The gem is released with the binaries: on Apple Silicon (`arm64-darwin`) and x86_64 Linux
  (`x86_64-linux-gnu`) it carries the `opokay` binary of the same version, and elsewhere it has
  none. `Opokay::Worker.bin` takes `OPOKAY_BIN`, then the binary the gem carries (when it runs on
  the machine), then `opokay` on `PATH`.

### Binaries

- Releases carry builds for Apple Silicon and for x86_64 Linux (glibc 2.35 or later, a CPU with
  AVX2, FMA and F16C). The Linux build runs on Vulkan; only the Radeon 780M (RADV) has been
  checked.
- The line printed when a model loads lists which of f16, subgroups and matrix cores the GPU
  offers, so a report of a slow run says which kernels it took.

### Known limitations

- On GitHub's macOS runners the GPU is a virtual one that cannot run some kernels, so Metal is
  tested there only in part.
