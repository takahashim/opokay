"""Compares opokay's Qwen tokenizer with HF's on random Unicode strings and on real files.

Usage:
    cargo build --release -p opokay-model --example tokenize
    python fuzz_tokenizer_qwen35.py MODEL_DIR ../../target/release/examples/tokenize [COUNT]

MODEL_DIR holds tokenizer.json (Qwen/Qwen3.8-27B, say). Prints the number of mismatches.

U+05C8 and U+05C9 are left out: they were assigned in a Unicode version newer than the one in HF's
`tokenizers` (opokay's `unicode-normalization` is on Unicode 18), so after a combining mark opokay's NFC
reorders them and HF's does not. Nothing else differed in 40,000 random strings.
"""

import glob
import json
import random
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

model_dir, rust_bin = sys.argv[1], sys.argv[2]
count = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
repo = Path(__file__).resolve().parents[2]
tok = AutoTokenizer.from_pretrained(model_dir)
rng = random.Random(12345)
RANGES = [(0x20, 0x7E)] * 3 + [
    (0x0, 0x1F), (0x7F, 0x9F), (0xA0, 0x24F), (0x300, 0x36F), (0x370, 0x3FF), (0x400, 0x4FF), (0x590, 0x6FF),
    (0x900, 0x97F), (0xE00, 0xE7F), (0x1100, 0x11FF), (0x2000, 0x206F), (0x2190, 0x23FF), (0x3000, 0x30FF),
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0xFF00, 0xFFEF), (0x1F300, 0x1FAFF), (0x1D400, 0x1D7FF),
    (0xE000, 0xE0FF), (0x20000, 0x2A6DF),
]
WORDS = ["the", "The", "I'm", "don't", "WE'LL", "it's", "'s", "'T", "hello", "tokenizer", "  ", "\n", "\r\n", "\t", "12",
         "3.14", "a", "ab", "abc", "、", "。", "「", "」", "‍", "️", "<|im_start|>", "<|im_end|>", "<think>",
         "</think>", "<tool_call>", "<|endoftext|>", "<|fim_pad|>"]


def rand_text():
    out = []
    for _ in range(rng.randint(0, 60)):
        r = rng.random()
        if r < 0.35:
            out.append(rng.choice(WORDS))
        elif r < 0.9:
            lo, hi = rng.choice(RANGES)
            out.append("".join(chr(rng.randint(lo, hi)) for _ in range(rng.randint(1, 6))))
        else:
            out.append(" " * rng.randint(1, 12))
    return "".join(c for c in "".join(out) if not 0xD800 <= ord(c) <= 0xDFFF and ord(c) not in (0x5C8, 0x5C9))


texts = [rand_text() for _ in range(count)]
files = glob.glob(str(repo / "**/*.md"), recursive=True) + glob.glob(str(repo / "crates/**/*.rs"), recursive=True)
files += glob.glob(str(Path(model_dir) / "*.md")) + glob.glob(str(Path(model_dir) / "*.jinja"))
files += glob.glob(str(repo / "tests/golden/corpus/*.txt"))
for f in files:
    if "/target/" in f:
        continue
    t = Path(f).read_text(errors="replace")
    texts += [t[i : i + 3000] for i in range(0, len(t), 3000)]

inp = "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in texts) + "\n"
res = subprocess.run([rust_bin, model_dir], input=inp, capture_output=True, text=True, check=True)
got = [json.loads(l)["ids"] for l in res.stdout.splitlines()]
assert len(got) == len(texts)
bad = 0
for t, g in zip(texts, got):
    want = tok(t, add_special_tokens=False)["input_ids"]
    if want != g:
        bad += 1
        if bad <= 5:
            i = next((k for k in range(min(len(g), len(want))) if g[k] != want[k]), min(len(g), len(want)))
            print("MISMATCH", repr(t[:80]), "at token", i, "got", g[i : i + 4], "want", want[i : i + 4])
print(f"{len(texts)} texts, {bad} mismatches")
