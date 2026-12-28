"""WP3.3: compare single-stream block 0 output across runs.

Usage: cmp_block.py <dirA_ref_bfp16_cpu> <dirB_npu_attn> [dirC_bf16_baseline]
Criterion: cos(A, B) >= 0.999 (NPU-attention block vs CPU bfp16 block).
"""
import sys
import numpy as np

def load(d, name="06b_x_out"):
    return np.fromfile(f"{d}/{name}.bin", dtype=np.float32)

def cos(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))

a = load(sys.argv[1])
b = load(sys.argv[2])
c = cos(a, b)
print(f"cos(bfp16-CPU block, NPU-attn block) = {c:.7f}  -> {'PASS' if c >= 0.999 else 'FAIL'} (crit >= 0.999)")
print(f"max|d| = {np.abs(a - b).max():.6f}  mean|d| = {np.abs(a - b).mean():.6f}")
if len(sys.argv) > 3:
    try:
        d0 = load(sys.argv[3], "06_x_s0")
        print(f"cos(bfp16-CPU, bf16 baseline) = {cos(a, d0):.7f}")
        print(f"cos(NPU-attn,   bf16 baseline) = {cos(b, d0):.7f}")
    except FileNotFoundError:
        print("(no bf16 baseline dump)")
