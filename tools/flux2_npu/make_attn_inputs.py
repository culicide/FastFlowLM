"""WP3.1: build NPU driver inputs from the C++ DiT dumps.

Reads fp32 [1536,3072] q/k/v (bf16-grid values) from --dump, writes bf16
q.bin/k.bin/v.bin and an fp64-computed o_ref.bin (fp32) to --out.
"""
import argparse
import os

import numpy as np

S, H, DH, DIM = 1536, 24, 128, 3072

ap = argparse.ArgumentParser()
ap.add_argument("--dump", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

def rd(n):
    return np.fromfile(f"{a.dump}/{n}.bin", dtype=np.float32).reshape(S, DIM)

q, k, v = rd("05a_q_b0"), rd("05b_k_b0"), rd("05c_v_b0")

def to_bf16_bits(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u >> 16) + ((u >> 17) & 1)).astype(np.uint16)

for name, x in [("q", q), ("k", k), ("v", v)]:
    b = to_bf16_bits(x)
    # the NPU consumes bf16: the fp64 reference below uses these exact values
    back = (b.astype(np.uint32) << 16).view(np.float32).reshape(S, DIM)
    b.tofile(f"{a.out}/{name}.bin")
    if name == "q":
        q = back
    elif name == "k":
        k = back
    else:
        v = back

scale = 1.0 / np.sqrt(DH)
o = np.empty((S, DIM), dtype=np.float64)
for h in range(H):
    qh = q[:, h * DH:(h + 1) * DH].astype(np.float64)
    kh = k[:, h * DH:(h + 1) * DH].astype(np.float64)
    vh = v[:, h * DH:(h + 1) * DH].astype(np.float64)
    s = qh @ kh.T * scale
    s -= s.max(axis=1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=1, keepdims=True)
    o[:, h * DH:(h + 1) * DH] = p @ vh
o.astype(np.float32).tofile(f"{a.out}/o_ref.bin")
print("wrote:", sorted(os.listdir(a.out)))
