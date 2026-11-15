# Test data

## Outputs of PLaMo models

Some files here were generated with PLaMo 3 Translate models by Preferred Networks,
Inc. They are outputs ("生成物") under the
[PLaMo Community License](https://plamo.preferredai.jp/info/plamo-community-license-en).

- `golden/tokenizer.jsonl`: token ids and decoded texts from the PLaMo tokenizer, made by
  `golden/gen_tokenizer.py`.
- `golden/logits_0_8b.jsonl`, `golden/logits_2b.jsonl`, `golden/logits_8b.jsonl`: top
  logits and greedy outputs of pfnet/plamo-3-translate-0.8b, -2b and -8b on a few prompts,
  made by `golden/gen_logits.py`.

## Outputs of Qwen models

- `golden/logits_qwen35_0_8b.jsonl`: logits, per-layer hidden-state statistics and greedy outputs of
  Qwen/Qwen3.5-0.8B (Apache-2.0, architecture `qwen35`) on four prompts, made in float32 on CPU by
  `golden/gen_logits_qwen35.py` with transformers 5.23 and torch 2.15. `flash-linear-attention` was not
  installed, so the Gated DeltaNet layers ran transformers' PyTorch reference.
- `golden/qwen35_tokenizer_3_8.jsonl`, `golden/qwen35_tokenizer_3_5.jsonl`: token ids and decoded texts of the
  Qwen3.8-27B and Qwen3.5-0.8B tokenizers (the first file also has the chat-template renderings of 16
  conversations), made by `golden/gen_tokenizer_qwen35.py`. `golden/fuzz_tokenizer_qwen35.py` compares
  the tokenizers on random strings.
- `golden/logits_qwen35_4b.jsonl`: the same for Qwen/Qwen3.5-4B, which has 16 key and 32 value heads in
  its Gated DeltaNet layers (0.8B has 16 and 16), so it checks the order of the value heads.

**Notice:** a model trained using these outputs is subject to the PLaMo Community License
(section 5).

## Other text

- **`golden/corpus/`:** excerpts of public-domain works, used as input text. The sources
  are in [golden/corpus/SOURCES.md](golden/corpus/SOURCES.md).
