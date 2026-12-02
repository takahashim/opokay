"""Golden data for the Qwen3.5 / Qwen3.8 tokenizer and chat template, made with HF transformers.

Usage:
    python gen_tokenizer_qwen35.py MODEL_DIR [--chat] > qwen35_tokenizer_3_8.jsonl

MODEL_DIR holds tokenizer.json (and chat_template.jinja). Each line is one case:
    {"kind": "encode", "text", "ids", "decoded"}   decoded = tok.decode(ids) with special tokens kept
    {"kind": "chat", "messages", "kwargs", "text", "ids"}   with --chat: apply_chat_template
"""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

model_dir = sys.argv[1]
chat = "--chat" in sys.argv
tok = AutoTokenizer.from_pretrained(model_dir)
corpus = Path(__file__).parent / "corpus"

TEXTS = [
    "",
    " ",
    "Hello, world!",
    "Hello",
    " leading space and trailing  ",
    "a   b    c\t\td\n\ne",
    "\n\n\nx",
    "line1\r\nline2\r\n\r\nline3",
    "12345 and 3.14159 and 1,000,000",
    "I'm sure we'll go, don't you think? THEY'VE said it's 'fine'.",
    "!!!??? ... --- ===",
    "吾輩は猫である。名前はまだ無い。",
    "どこで生れたかとんと見当がつかぬ。",
    "é and が (decomposed forms)",
    "ＡＢＣ１２３ ｱｲｳ",
    "😀👍🏽 family 👨‍👩‍👧 flag 🇯🇵",
    "Привет, мир! Это тест.",
    "مرحبا بالعالم",
    "안녕하세요 세계",
    "def f(x):\n    return x * 2  # double\n\n\nprint(f(21))\n",
    "https://example.com/path?q=1&r=%E3%81%82#frag",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
    "<think>\nhm\n</think>\n\nok",
    "a<|endoftext|>b<tool_call>c</tool_call>",
    "\x00\x01\x1f control",
    " " * 300 + "x",
    "x" * 500,
    "​　 ideographic space nbsp",
    "ab́́c",
    # combining marks that NFC leaves apart: Qwen2 splits them off the letter before, Qwen3.5 not
    "ภาษาไทยเป็นภาษาที่สวยงาม",
    "مَرْحَبًا بِكُمْ فِي الْعَالَمِ",
    "हिन्दी में लिखा गया पाठ",
]
for f in sorted(corpus.glob("*.txt")):
    TEXTS.append(f.read_text()[:700])

for text in TEXTS:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    print(json.dumps({"kind": "encode", "text": text, "ids": ids, "decoded": tok.decode(ids)}, ensure_ascii=False))

if chat:
    U = lambda c: {"role": "user", "content": c}
    A = lambda c, r=None: {"role": "assistant", "content": c, **({"reasoning_content": r} if r is not None else {})}
    S = lambda c: {"role": "system", "content": c}
    CASES = [
        ([U("Hello")], {}),
        ([S("You are a helpful assistant."), U("Hello")], {}),
        ([U("東京の特徴を三つ、簡潔に挙げてください。")], {"enable_thinking": False}),
        ([S("日本語で答えてください。"), U("こんにちは")], {"enable_thinking": False}),
        ([U("Hi")], {"reasoning_effort": "medium"}),
        ([S("Be brief."), U("Hi")], {"reasoning_effort": "low"}),
        ([U("Q1"), A("A1", "think1"), U("Q2")], {}),
        ([U("Q1"), A("A1", "think1"), U("Q2")], {"preserve_thinking": False}),
        ([U("Q1"), A("A1", "think1"), U("Q2"), A("A2", "think2"), U("Q3")], {"preserve_thinking": False}),
        ([U("Q1"), A("A1")], {"add_generation_prompt": False}),
        ([U("Q1"), A("A1", "t1"), U("Q2"), A("A2", "t2")], {"add_generation_prompt": False, "preserve_thinking": False}),
        ([U("  padded  \n"), A("  reply \n", "  why \n"), U("next\n\n")], {}),
        ([S(""), U("empty system")], {}),
        ([S("  "), U("blank system")], {"enable_thinking": False}),
        ([U("x")], {"add_generation_prompt": False}),
        ([U("Q"), A("A", "R")], {"enable_thinking": False}),
    ]
    for messages, kwargs in CASES:
        gen = kwargs.get("add_generation_prompt", True)
        kw = {k: v for k, v in kwargs.items() if k != "add_generation_prompt"}
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen, **kw)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        print(json.dumps({"kind": "chat", "messages": messages, "kwargs": kwargs, "text": text, "ids": ids}, ensure_ascii=False))
