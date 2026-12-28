"""WP3.1: simulate the VisionAttention kernel's exact numeric semantics on the
same bf16 inputs, to separate "kernel bug" from "inherent bf16-S storage cost".

Semantics modeled (attention_common.h exp2_bf16_noLUT + ATTN_EXP2_MCORR):
  S = bf16(q@k^T * scale)            fp32 accumulate, bf16 store
  m = rowmax(S)
  x = (S - m) * bf16(log2e)          fp32 product
  y = aie::exp2(x) = 2^n * (1+f)     linear between integers
  MCORR: c = (k*mb-3k)*mb + (1+2k)   k=0.2355, mb = y with exponent of 1.0
  P = bf16(y*c); sum = fp32 rowsum; O = bf16(P@V / sum)
"""
import argparse

import numpy as np

S, H, DH, DIM = 1536, 24, 128, 3072

def bf(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    r = ((u >> 16) + ((u >> 17) & 1)).astype(np.uint16)
    return (r.astype(np.uint32) << 16).view(np.float32)

def bf_load(path):
    return (np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(S, DIM)

def exp2_lin(x):
    n = np.floor(x)
    f = x - n
    return np.ldexp(1.0 + f, n.astype(np.int64))

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
a = ap.parse_args()
q, k, v = bf_load(f"{a.data}/q.bin"), bf_load(f"{a.data}/k.bin"), bf_load(f"{a.data}/v.bin")
ref = np.fromfile(f"{a.data}/o_ref.bin", dtype=np.float32).reshape(S, DIM)

LOG2E = bf(np.float32(1.4426950408889634))
KK = np.float32(0.2355)
O = np.empty((S, DIM), np.float32)
for h in range(H):
    sl = slice(h * DH, (h + 1) * DH)
    s_ = bf(q[:, sl].astype(np.float64) @ k[:, sl].T * np.float64(1.0 / np.sqrt(DH))).astype(np.float32)
    m = s_.max(axis=1, keepdims=True)
    x = (s_ - m) * LOG2E
    y = bf(exp2_lin(x))
    ybits = np.asarray(y, np.float32).view(np.uint32)
    # bf16 semantics: keep mantissa bits, force exponent to that of 1.0
    mb = ((ybits & np.uint32(0x007F0000)) | np.uint32(0x3F800000)).view(np.float32)
    h_ = bf(KK * mb - 3 * KK)
    c_ = bf(h_ * mb + np.float32(1.0 + 2.0 * KK))
    P = bf(y * c_)
    tot = P.astype(np.float64).sum(axis=1, keepdims=True)
    O[:, sl] = bf((P.astype(np.float64) @ v[:, sl].astype(np.float64)) / tot).astype(np.float32)

def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))

worst_sim, worst_ref = 2.0, 2.0
for h in range(H):
    sl = slice(h * DH, (h + 1) * DH)
    worst_sim = min(worst_sim, cos(O[:, sl], ref[:, sl]))
print(f"cos(sim, fp64ref): worst head = {worst_sim:.7f}")
O.astype(np.float32).tofile(f"{a.data}/o_sim.bin")
print("saved o_sim.bin")
