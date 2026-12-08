"""Golden chat renderings for Llama 3.1 (8B Instruct), made by rendering its template with jinja2.

Usage:
    python gen_chat_llama31.py TOKENIZER_CONFIG.json > llama31_chat.jsonl

The template is the `chat_template` of the checkpoint's tokenizer_config.json, rendered with
`date_string` "05 Dec 2026". Each line: {"messages", "add_generation_prompt", "text"}.
"""

import json
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment

cfg = json.load(open(sys.argv[1]))
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)


def raise_exception(m):
    raise Exception(m)


env.globals["raise_exception"] = raise_exception
template = env.from_string(cfg["chat_template"])
U = lambda c: {"role": "user", "content": c}
A = lambda c: {"role": "assistant", "content": c}
S = lambda c: {"role": "system", "content": c}
CASES = [
    ([U("Hello")], True),
    ([U("  padded  \n")], True),
    ([S("You are brief."), U("Hello")], True),
    ([S("  日本語で答えてください。\n"), U("こんにちは")], True),
    ([U("Q1"), A("A1"), U("Q2")], True),
    ([U("Q1"), A(" A1 \n"), U("Q2")], False),
    ([S("S"), U("Q1"), A("A1")], False),
    ([U("a"), S("late system"), U("b")], True),
]
for messages, gen in CASES:
    text = template.render(
        messages=messages, add_generation_prompt=gen, bos_token=cfg["bos_token"], date_string="05 Dec 2026"
    )
    print(json.dumps({"messages": messages, "add_generation_prompt": gen, "text": text}, ensure_ascii=False))
