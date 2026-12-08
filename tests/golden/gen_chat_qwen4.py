"""Golden chat renderings for Qwen4, made with HF transformers (main).

Usage:
    python gen_chat_qwen4.py TOKENIZER_DIR TEMPLATE.jinja > qwen4_chat.jsonl

TEMPLATE.jinja is Qwen4's chat template (the GGUF's `tokenizer.chat_template`, or the checkpoint's
`chat_template.jinja`); TOKENIZER_DIR is any tokenizer to host it (the text does not depend on it; Qwen3.5's
was used). Each line: {"messages", "add_generation_prompt", "enable_thinking", "effort",
"preserve_thinking", "text"} (`effort`: the reasoning_effort given, or null).
"""

import json
import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
template = open(sys.argv[2]).read()
U = lambda c: {"role": "user", "content": c}
A = lambda c, r=None: {"role": "assistant", "content": c, **({"reasoning_content": r} if r is not None else {})}
S = lambda c: {"role": "system", "content": c}
# (messages, add_generation_prompt, enable_thinking, reasoning_effort, preserve_thinking)
CASES = [
    ([U("Hello")], True, None, None, True),
    ([U("Hello")], True, True, None, True),
    ([U("Hello")], True, True, "xhigh", True),
    ([U("Hello")], True, True, "low", True),
    ([U("Hello")], True, True, "high", True),
    ([U("Hello")], True, False, None, True),
    ([U("Hello")], True, None, "off", True),
    ([S("You are a helpful assistant."), U("Hello")], True, True, "xhigh", True),
    ([S("日本語で答えてください。"), U("こんにちは")], True, True, "high", True),
    ([U("Q1"), A("A1", "thought 1"), U("Q2")], True, True, "xhigh", True),
    ([U("Q1"), A("A1", "thought 1"), U("Q2")], True, True, "xhigh", False),
    ([U("Q1"), A("A1", "thought 1"), U("Q2"), A("A2", "thought 2")], False, True, "xhigh", False),
    ([U("Q1"), A("A1"), U("Q2")], True, False, None, True),
    ([U("  padded  \n"), A("  reply \n", "  why \n"), U("next\n\n")], True, True, "high", True),
    ([U("a"), S("late system"), U("b")], True, True, "high", True),
    ([U("Q1"), A("A1", "")], False, True, "high", True),
]
for messages, gen, think, effort, preserve in CASES:
    kw = {}
    if think is not None:
        kw["enable_thinking"] = think
    if effort is not None:
        kw["reasoning_effort"] = effort
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=gen, chat_template=template, preserve_thinking=preserve, **kw
    )
    print(json.dumps({"messages": messages, "add_generation_prompt": gen, "enable_thinking": think, "effort": effort,
                      "preserve_thinking": preserve, "text": text}, ensure_ascii=False))
