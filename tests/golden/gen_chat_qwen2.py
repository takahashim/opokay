"""Golden chat renderings for Qwen2 / Qwen2.5-Instruct, made with HF transformers.

Usage:
    python gen_chat_qwen2.py MODEL_DIR > qwen2_chat.jsonl

MODEL_DIR holds tokenizer.json and tokenizer_config.json of Qwen/Qwen2.5-0.5B-Instruct (its chat
template). Each line: {"messages", "add_generation_prompt", "text", "ids"}.
"""

import json
import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
U = lambda c: {"role": "user", "content": c}
A = lambda c: {"role": "assistant", "content": c}
S = lambda c: {"role": "system", "content": c}
CASES = [
    ([U("Hello")], True),
    ([S("You are a helpful assistant.")] + [U("Hello")], True),
    ([S("日本語で答えてください。"), U("こんにちは")], True),
    ([U("東京の特徴を三つ、簡潔に挙げてください。")], True),
    ([U("Q1"), A("A1"), U("Q2")], True),
    ([S("Be brief."), U("Q1"), A("A1"), U("Q2"), A("A2"), U("Q3")], True),
    ([U("Q1"), A("A1")], False),
    ([U("x")], False),
    ([U("  padded  \n"), A("  reply \n"), U("next\n\n")], True),
    ([S(""), U("empty system")], True),
    ([U("a"), S("late system"), U("b")], True),
]
for messages, gen in CASES:
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    print(json.dumps({"messages": messages, "add_generation_prompt": gen, "text": text, "ids": ids}, ensure_ascii=False))
