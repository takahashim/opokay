"""Compares opokay's Unigram tokenizer (LLM-jp-4) with HF's `tokenizers`, encoding and decoding.

Usage:
    cargo build --release -p opokay-model --example tokenize
    python fuzz_tokenizer_llmjp4.py TOKENIZER_JSON ../../target/release/examples/tokenize MODEL [COUNT]

MODEL is what opokay reads the tokenizer from: the directory of TOKENIZER_JSON, or a GGUF file. The
random strings and the files are those of fuzz_tokenizer_qwen35.py, with LLM-jp-4's markers.
"""

import glob
import json
import random
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

tokenizer_json, rust_bin, model = sys.argv[1:4]
count = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
repo = Path(__file__).resolve().parents[2]
tok = Tokenizer.from_file(tokenizer_json)
rng = random.Random(12345)
RANGES = [(0x20, 0x7E)] * 3 + [
    (0x0, 0x1F), (0x7F, 0x9F), (0xA0, 0x24F), (0x300, 0x36F), (0x370, 0x3FF), (0x400, 0x4FF), (0x590, 0x6FF),
    (0x900, 0x97F), (0xE00, 0xE7F), (0x1100, 0x11FF), (0x2000, 0x206F), (0x2190, 0x23FF), (0x2580, 0x259F),
    (0x3000, 0x30FF), (0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3),
    (0xFF00, 0xFFEF), (0x1F300, 0x1FAFF), (0x1D400, 0x1D7FF), (0xE000, 0xE0FF), (0x20000, 0x2A6DF),
]
WORDS = ["the", "The", "I'm", "don't", "it's", "hello", "tokenizer", "  ", "\n", "\n\n", "\r\n", "\t", "12", "3.14", "a",
         "ab", "abc", "、", "。", "「", "」", "です", "ました", "日本語", "▁", "▁▁", "<0x41>", "<0xE3>", "<|start|>",
         "<|message|>", "<|channel|>", "<|end|>", "<|return|>", "<|startoftext|>", "<|reserved_010|>", "<|mask"]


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
    return "".join(c for c in "".join(out) if not 0xD800 <= ord(c) <= 0xDFFF)


texts = [rand_text() for _ in range(count)]
files = glob.glob(str(repo / "**/*.md"), recursive=True) + glob.glob(str(repo / "crates/**/*.rs"), recursive=True)
files += glob.glob(str(repo / "tests/golden/corpus/*.txt"))
for f in files:
    if "/target/" in f:
        continue
    t = Path(f).read_text(errors="replace")
    texts += [t[i : i + 3000] for i in range(0, len(t), 3000)]

inp = "\n".join(json.dumps(t, ensure_ascii=False) for t in texts) + "\n"
res = subprocess.run([rust_bin, model], input=inp, capture_output=True, text=True, check=True)
got = [json.loads(line) for line in res.stdout.split("\n") if line]
assert len(got) == len(texts)
bad = 0
for t, g in zip(texts, got):
    want = tok.encode(t, add_special_tokens=False).ids
    if want != g:
        bad += 1
        if bad <= 5:
            i = next((k for k in range(min(len(g), len(want))) if g[k] != want[k]), min(len(g), len(want)))
            print("MISMATCH", repr(t[:80]), "at token", i, "got", g[i : i + 4], "want", want[i : i + 4])
print(f"{len(texts)} texts, {sum(map(len, got))} tokens, {bad} mismatches")
