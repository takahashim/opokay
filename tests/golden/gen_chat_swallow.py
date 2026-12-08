"""Golden chat renderings for Llama-3.1-Swallow-8B-Instruct-v0.5, made by rendering its template with jinja2.

Usage:
    python gen_chat_swallow.py TOKENIZER_CONFIG.json > swallow_chat.jsonl

The template is the `chat_template` of the checkpoint's tokenizer_config.json (the text does not depend on the
tokenizer: only `bos_token` is used). Each line: {"messages", "add_generation_prompt", "text"}; the first line
carries the template's default system prompt as "default_system" too.
"""

import json
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment

cfg = json.load(open(sys.argv[1]))
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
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
for i, (messages, gen) in enumerate(CASES):
    text = template.render(messages=messages, add_generation_prompt=gen, bos_token=cfg["bos_token"])
    print(json.dumps({"messages": messages, "add_generation_prompt": gen, "text": text}, ensure_ascii=False))
