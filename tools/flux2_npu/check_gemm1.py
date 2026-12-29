"""Recompute v (cols 6144..9215 of GEMM1 out) in fp64 from the same bf16 operands."""
import numpy as np, json

def rbf(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)
    return r

S, C = 1536, 3072
x = np.fromfile("/work/tmp/blk_ref/06a_x_in.bin", dtype=np.float32).reshape(S, C)
ms = np.fromfile("/work/tmp/blk_ref/02_mod_single.bin", dtype=np.float32)
mean = x.mean(1, keepdims=True); var = x.var(1, keepdims=True)
a = rbf((x - mean) / np.sqrt(var + 1e-6))
a = rbf(a * (1 + ms[C:2*C]) + ms[0:C])
a_bf = a.astype(np.float32)  # already on bf16 grid

# weights
man = json.load(open("/work/flux2_dit_bf16/manifest.json"))
info = man["tensors"]["single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight"]
shape = info["shape"]
# v weights = rows 6144..9215 of W [27648, 3072]
wv_bits = np.fromfile("/work/flux2_dit_bf16/weights.bin", dtype=np.uint16,
                      count=3072 * 3072, offset=info["offset"] + 6144 * 3072 * 2)
wv = (wv_bits.astype(np.uint32) << 16).view(np.float32).reshape(3072, 3072)

ab = (a_bf.astype(np.float32))  # bf16 values in fp32
v_ref = ab.astype(np.float64) @ wv.astype(np.float64).T
v_npu = np.fromfile("/work/tmp/stages/st_v.bin", dtype=np.float32).reshape(S, C)

# v also went through rmsnorm? NO: v has no rmsnorm/rope on CPU side... but harness dumped v AFTER split only (no norm on v) — check: st_v dumped after rope_apply(q,k) only, v untouched ✓
a64, b64 = v_ref.ravel(), v_npu.ravel().astype(np.float64)
print("cos(v_npu, fp64(bf16 operands)) =", round(float(a64 @ b64 / np.sqrt((a64@a64)*(b64@b64))), 6))
print("v_npu max", np.abs(v_npu).max(), " v_ref max", np.abs(v_ref).max())
print("first row npu:", v_npu[0, :4], " ref:", v_ref[0, :4])
# CPU reference for comparison
v_cpu = np.fromfile("/work/tmp/blk_ref/06e_v_s0.bin", dtype=np.float32).reshape(S, C)
print("cos(v_cpu_ref, fp64) =", round(float(v_cpu.ravel().astype(np.float64) @ a64 / np.sqrt((v_cpu.ravel().astype(np.float64)@v_cpu.ravel().astype(np.float64))*(a64@a64))), 6))
print("v_cpu_ref max:", np.abs(v_cpu).max())
# where does v_cpu_ref actually match in W? try q rows and k rows
for lo, nm in [(0, "q"), (3072, "k"), (6144, "v")]:
    wb = np.fromfile("/work/flux2_dit_bf16/weights.bin", dtype=np.uint16, count=3072*3072, offset=info["offset"] + lo*3072*2)
    wf64 = (wb.astype(np.uint32) << 16).view(np.float32).reshape(3072, 3072).astype(np.float64)
    y = ab.astype(np.float64) @ wf64.T
    c = float(v_cpu.ravel().astype(np.float64) @ y.ravel() / np.sqrt((v_cpu.ravel().astype(np.float64)@v_cpu.ravel().astype(np.float64))*(y.ravel()@y.ravel())))
    print(f"  v_cpu_ref vs rows {lo}..{lo+3071} ({nm}): cos={c:.4f}")
