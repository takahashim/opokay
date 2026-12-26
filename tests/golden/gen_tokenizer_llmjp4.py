"""Golden encodings of LLM-jp-4.2's tokenizer, by HF's `tokenizers`.

Usage:
    python gen_tokenizer_llmjp4.py TOKENIZER_JSON > llmjp4_tokenizer.jsonl

Each line: {"kind": "encode", "text", "ids", "decoded"}. The decoding is that of the checkpoint's own
tokenizer class (`llmjp4_tokenizer.py`): each text up to and with a Harmony marker on its own.
"""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
MARKERS = {tok.token_to_id(f"<|{t}|>") for t in ["start", "message", "channel", "constrain", "end", "return", "call"]}


def decode(ids):
    out, begin = [], 0
    for end, i in enumerate(ids, start=1):
        if i in MARKERS or end == len(ids):
            out.append(tok.decode(ids[begin:end], skip_special_tokens=False))
            begin = end
    return "".join(out)


texts = [
    "", "a", " ", "  ", " a", "a ", "Hello, world!", "  two  spaces  ", "\n", "\n\n a\n", "tab\there\r\n",
    "こんにちは、世界。", "日本語とEnglishの混在 123 テスト", "吾輩は猫である。名前はまだ無い。", "１２３　全角　空白",
    "fn main() {\n    println!(\"{}\", 1 + 2);\n}\n", "3.14159 1,234,567", "👩‍👩‍👧 🇯🇵 𠮷野家", "\u0628\u064e\u0631\u0652 ไทย ไม้",
    "が か\u3099 \u095c", "▁▁ literal", "\u0000\u0001\u007f", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "<|start|>user<|message|>こんにちは<|end|><|start|>assistant<|channel|>final<|message|>はい、 a b<|return|>",
    "<|message|> a<|end|> b", "<|mask <|message", "a<|startoftext|>b",
]
corpus = Path(__file__).parent / "corpus"
for f in sorted(corpus.glob("*.txt")):
    texts.append(f.read_text()[:2000])
for t in texts:
    ids = tok.encode(t, add_special_tokens=False).ids
    print(json.dumps({"kind": "encode", "text": t, "ids": ids, "decoded": decode(ids)}, ensure_ascii=False))
