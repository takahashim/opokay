"""Quantization goldens for `opokay-core::gguf_write`: what gguf-py (llama.cpp's converter) stores
for the same f32 values as f16, bf16 and Q8_0, written as JSON for the Rust test.

    python -I tests/golden/gen_gguf_quant.py > tests/golden/gguf_quant.json    (needs numpy and gguf)
"""
import json

import gguf
import numpy as np

rng = np.random.default_rng(7)
parts = [
    rng.standard_normal(1024).astype(np.float32),  # an ordinary weight
    (rng.standard_normal(256) * 1e-4).astype(np.float32),  # small
    (rng.standard_normal(256) * 300).astype(np.float32),  # large
    np.zeros(64, dtype=np.float32),  # a block of zeros (scale 0)
    np.array([0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5] * 4 + [127.0] + [0.0] * 31, dtype=np.float32),  # ties
    np.array([-0.0] * 32, dtype=np.float32),
    np.array([65504.0, 65520.0, 1e-8, -1e-8, 70000.0, 1e38, -1e38, 3.4e38] * 4, dtype=np.float32),  # f16 range
    np.array([np.nan, np.inf, -np.inf, 1.0] * 8, dtype=np.float32),
]
x = np.concatenate(parts).astype(np.float32)
assert x.size % 32 == 0
# (the non-finite values go in their own block so they do not meet the Q8_0 scale)
finite = x.copy()
out = {
    "x": [int(b) for b in x.view(np.uint32)],
    "f16": gguf.quants.quantize(x, gguf.GGMLQuantizationType.F16).tobytes().hex(),
    "bf16": gguf.quants.quantize(x, gguf.GGMLQuantizationType.BF16).tobytes().hex(),
}
# Q8_0 only over the finite blocks: a NaN or inf in a block makes its scale one, which the
# converter would store too, but a test of that says nothing about the format
blocks = x.reshape(-1, 32)
keep = np.isfinite(blocks).all(axis=1)
out["q8_0_blocks"] = [int(i) for i in np.nonzero(keep)[0]]
out["q8_0"] = gguf.quants.quantize(blocks[keep].reshape(-1), gguf.GGMLQuantizationType.Q8_0).tobytes().hex()
print(json.dumps(out))
