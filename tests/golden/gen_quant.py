"""Golden data for the K-quant quantizers (opokay-core `quantize`): rows of f32 values and an importance
matrix, and the bytes llama.cpp's `ggml_quantize_chunk` makes of them, called through ctypes in the
libggml-base.so of a llama.cpp build (no Python quantizer exists for K-quants).

  python tests/golden/gen_quant.py LIBGGML_BASE.so OUT_DIR
"""
import ctypes, sys, os
import numpy as np

lib = ctypes.CDLL(sys.argv[1])
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
lib.ggml_quantize_init.argtypes = [ctypes.c_int]
lib.ggml_quantize_chunk.restype = ctypes.c_size_t
lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                    ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
TYPES = {"q4_k": (12, 144), "q5_k": (13, 176), "q6_k": (14, 210)}

rng = np.random.default_rng(20261208)
rows, n = 12, 768          # three blocks of 256 per row
x = (rng.standard_normal((rows, n)) * rng.choice([0.02, 0.1, 1.0], size=(rows, 1))).astype(np.float32)
# (some blocks with outliers, one all zero, one constant)
x[1, 5] = 4.0
x[2, 256:512] = 0.0
x[3, 512:768] = 0.3
x[4] = np.abs(x[4])
# (an importance matrix: positive, uneven across columns, one zero weight)
qw = (rng.random(n) ** 3 * 5 + 0.001).astype(np.float32)
qw[7] = 0.0
x.tofile(f"{out}/x.f32")
qw.tofile(f"{out}/qw.f32")
for name, (t, bs) in TYPES.items():
    lib.ggml_quantize_init(t)
    for tag, w in (("ref", None), ("imatrix", qw)):
        dst = np.zeros(rows * (n // 256) * bs, dtype=np.uint8)
        got = lib.ggml_quantize_chunk(t, x.ctypes.data, dst.ctypes.data, 0, rows, n,
                                      None if w is None else w.ctypes.data)
        assert got == dst.size, (got, dst.size)
        dst.tofile(f"{out}/{name}_{tag}.bin")
        print(name, tag, dst.size)
