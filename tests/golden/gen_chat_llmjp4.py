"""Golden chat renderings for LLM-jp-4.2 (8b-thinking), made by rendering its template with jinja2.

Usage:
    python gen_chat_llmjp4.py llmjp4_template.jinja > llmjp4_chat.jsonl

The template is the checkpoint's chat_template.jinja, rendered on 2026-12-05. Each line: {"messages",
"effort" (null: none given), "add_generation_prompt", "text"}.
"""

import json
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment

env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])


def raise_exception(m):
    raise Exception(m)


env.globals["raise_exception"] = raise_exception
env.globals["strftime_now"] = lambda f: {"%Y-%m-%d": "2026-12-05"}[f]
template = env.from_string(open(sys.argv[1]).read())
U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: {"role": "assistant", "content": c, **k}
S = lambda c: {"role": "system", "content": c}
CASES = [
    ([U("Hello")], None, True),
    ([U("  padded  \n")], "low", True),
    ([S("You are brief."), U("Hello")], "medium", True),
    ([S("  日本語で答えてください。\n"), U("こんにちは")], "high", True),
    ([S(""), U("Hello")], None, True),
    ([U("Q1"), A("A1"), U("Q2")], None, True),
    ([U("Q1"), A(" A1 \n", thinking="hmm"), U("Q2")], None, True),
    ([U("Q1"), A("A1", thinking="hmm"), U("Q2")], None, False),
    ([S("S"), U("Q1"), A("A1")], None, False),
    ([S("S"), U("Q1"), A("A1", thinking=" 考える\n")], "high", False),
    ([U("Q1"), A("A1", thinking="a"), U("Q2"), A("A2", thinking="b")], None, False),
]
for messages, effort, gen in CASES:
    kw = {"reasoning_effort": effort} if effort else {}
    text = template.render(messages=messages, add_generation_prompt=gen, **kw)
    print(json.dumps({"messages": messages, "effort": effort, "add_generation_prompt": gen, "text": text}, ensure_ascii=False))
