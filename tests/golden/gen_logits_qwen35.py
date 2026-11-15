"""Golden data for the qwen35 architecture (Qwen3.5 / Qwen3.8), made with HF transformers.

Usage:
    python gen_logits_qwen35.py MODEL_DIR > logits_qwen35_0_8b.jsonl

Runs the language model in float32 on CPU. Without `flash-linear-attention` installed, the Gated
DeltaNet layers use transformers' PyTorch fallback (the chunked reference), which is what we compare
against. Each line is one case:
    name, ids,
    top_ids, top_logits          top 20 of the last position's logits
    logits_sum, logits_sq_sum    over the vocabulary, last position
    argmax_all                   argmax of the logits at every position (prefill over the whole sequence)
    layers                       one entry per hidden state (embedding output, each layer, final norm):
                                 {sum, sq_sum, head} for the last position (head = first 8 values)
                                 and all_sq_sum (over all positions)
    greedy, greedy_text          greedy continuation (HF's cached path: the decode kernels)
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = sys.argv[1]
max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 32
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
model.eval()
print(f"# {type(model).__name__}, transformers-config layers={model.config.get_text_config().num_hidden_layers}", file=sys.stderr)

corpus = Path(__file__).parent / "corpus"
alice = (corpus / "en_alice.txt").read_text()
wagahai = (corpus / "ja_wagahai.txt").read_text()


def chat(user):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": user}], add_generation_prompt=True, tokenize=True, enable_thinking=False
    )
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


CASES = [
    ("plain_short", tok("The capital of France is")["input_ids"]),
    ("ja_chat", chat("東京の特徴を三つ、簡潔に挙げてください。")),
    # Longer than one chunk of the chunked DeltaNet prefill (64) and than the conv window, so the state
    # carried across chunks is exercised.
    ("long_en", tok(alice[:1500])["input_ids"]),
    ("long_ja", tok(wagahai[:600])["input_ids"]),
]


def stats(h):
    last = h[0, -1].float()
    return {
        "sum": last.sum().item(),
        "sq_sum": (last * last).sum().item(),
        "head": last[:8].tolist(),
        "all_sq_sum": (h.float() ** 2).sum().item(),
    }


with torch.no_grad():
    for name, ids in CASES:
        x = torch.tensor([ids])
        out = model(x, output_hidden_states=True)
        logits = out.logits[0].float()
        last = logits[-1]
        top = torch.topk(last, 20)
        gen = model.generate(x, max_new_tokens=max_new, do_sample=False)
        greedy = gen[0, len(ids):].tolist()
        print(
            json.dumps(
                {
                    "name": name,
                    "ids": ids,
                    "top_ids": top.indices.tolist(),
                    "top_logits": top.values.tolist(),
                    "logits_sum": last.sum().item(),
                    "logits_sq_sum": (last * last).sum().item(),
                    "argmax_all": logits.argmax(-1).tolist(),
                    "layers": [stats(h) for h in out.hidden_states],
                    "greedy": greedy,
                    "greedy_text": tok.decode(greedy),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        print(f"# {name}: {len(ids)} tokens", file=sys.stderr)
