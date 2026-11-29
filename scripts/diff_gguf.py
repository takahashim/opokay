"""Two GGUF files compared key by key and tensor by tensor (type, shape and bytes): `opokay convert`
against llama.cpp's `convert_hf_to_gguf.py` on the same checkpoint (HISTORY 8.85).

    python -I scripts/diff_gguf.py OFFICIAL.gguf OURS.gguf        (needs numpy and gguf)
"""
import sys
import numpy as np
from gguf import GGUFReader

def load(p):
    r = GGUFReader(p)
    kv = {}
    for k, f in r.fields.items():
        if k.startswith("GGUF."): continue
        t = f.types[0].name
        if t == "STRING": v = bytes(f.parts[f.data[0]]).decode()
        elif t == "ARRAY":
            et = f.types[1].name
            v = [bytes(f.parts[i]).decode() for i in f.data] if et == "STRING" else [f.parts[i].tolist()[0] for i in f.data]
        else: v = f.parts[f.data[0]].tolist()[0]
        kv[k] = (t, v)
    ts = {t.name: (t.tensor_type.name, tuple(t.shape), t.data) for t in r.tensors}
    return kv, ts

(a_kv, a_t), (b_kv, b_t) = load(sys.argv[1]), load(sys.argv[2])
print("== key-value pairs: official %d, ours %d" % (len(a_kv), len(b_kv)))
for k in sorted(set(a_kv) | set(b_kv)):
    if k not in b_kv: print("  only in OFFICIAL:", k, "=", str(a_kv[k][1])[:80])
    elif k not in a_kv: print("  only in OURS    :", k, "=", str(b_kv[k][1])[:80])
    elif a_kv[k] != b_kv[k]:
        print("  DIFFERENT:", k, "\n     official:", str(a_kv[k])[:100], "\n     ours    :", str(b_kv[k])[:100])
same = sum(1 for k in a_kv if k in b_kv and a_kv[k] == b_kv[k])
print("  identical:", same)
print("== tensors: official %d, ours %d; names equal: %s" % (len(a_t), len(b_t), set(a_t) == set(b_t)))
bad = [n for n in a_t if n in b_t and (a_t[n][0] != b_t[n][0] or a_t[n][1] != b_t[n][1] or not np.array_equal(np.asarray(a_t[n][2]).view(np.uint8), np.asarray(b_t[n][2]).view(np.uint8)))]
print("  tensors whose type, shape or BYTES differ:", len(bad), bad[:5])
