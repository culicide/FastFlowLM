"""WP3.1: error budget decomposition for the VisionAttention kernel.

Which stage explains the ~6e-4 per-head cosine gap vs fp64?
  A: bf16 S storage only (exact exp2, exact PV)
  B: exp2 approximation only (exact S, bf16 P store, exact PV)
  C: full kernel semantics (see sim_kernel_semantics.py)
"""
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
    return np.ldexp(1.0 + (x - n), n.astype(np.int64))

q, k, v = bf_load("/work/tmp/attn_npu/q.bin"), bf_load("/work/tmp/attn_npu/k.bin"), bf_load("/work/tmp/attn_npu/v.bin")
ref = np.fromfile("/work/tmp/attn_npu/o_ref.bin", dtype=np.float32).reshape(S, DIM)
LOG2E = bf(np.float32(1.4426950408889634))
KK = np.float32(0.2355)

def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))

def run(mode):
    O = np.empty((S, DIM), np.float32)
    for h in range(H):
        sl = slice(h * DH, (h + 1) * DH)
        s64 = q[:, sl].astype(np.float64) @ k[:, sl].T * (1.0 / np.sqrt(DH))
        if mode == "A":
            s_ = bf(s64).astype(np.float32)
            m = s_.max(axis=1, keepdims=True)
            P = np.exp2((s_ - m) * np.float32(np.log2(np.e)))
        else:
            s_ = s64.astype(np.float32) if mode == "B" else bf(s64).astype(np.float32)
            m = s_.max(axis=1, keepdims=True)
            x = (s_ - m) * LOG2E
            y = bf(exp2_lin(x))
            if mode != "E":
                yb = np.asarray(y, np.float32).view(np.uint32)
                mb = ((yb & np.uint32(0x007F0000)) | np.uint32(0x3F800000)).view(np.float32)
                h_ = bf(KK * mb - 3 * KK)
                c_ = bf(h_ * mb + np.float32(1.0 + 2.0 * KK))
                y = bf(y * c_)
            P = y
        P = bf(P) if mode != "B" else P
        tot = P.astype(np.float64).sum(axis=1, keepdims=True)
        O[:, sl] = bf((P.astype(np.float64) @ v[:, sl].astype(np.float64)) / tot).astype(np.float32)
    return O

for mode, label in [("A", "A: bf16 S only          "),
                    ("B", "B: exp2 lin only (no MCORR)"),
                    ("E", "E: exp2 lin + MCORR only  "),
                    ("C", "C: full semantics         ")]:
    O = run(mode)
    worst = min(cos(O[:, h * DH:(h + 1) * DH], ref[:, h * DH:(h + 1) * DH]) for h in range(H))
    print(f"{label}: worst head cos = {worst:.7f}")
