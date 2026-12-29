#!/usr/bin/env python3
"""Compare C++ debug dumps vs torch dumps (same names, same shapes)."""
import sys, numpy as np, os
a_dir, b_dir = sys.argv[1], sys.argv[2]
for name in sorted(os.listdir(a_dir)):
    pa, pb = os.path.join(a_dir, name), os.path.join(b_dir, name)
    if not os.path.exists(pb) or not name.endswith(".bin"):
        continue
    a = np.fromfile(pa, dtype=np.float32)
    b = np.fromfile(pb, dtype=np.float32)
    if a.shape != b.shape:
        print(f"{name:20s} SHAPE MISMATCH cpp={a.size} torch={b.size}")
        continue
    d = np.abs(a - b)
    rel = d / (np.abs(b) + 1e-3)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    print(f"{name:20s} mean|d|={d.mean():.3e} max|d|={d.max():.3e} mean_rel={rel.mean():.3e} cos={cos:.7f}")
