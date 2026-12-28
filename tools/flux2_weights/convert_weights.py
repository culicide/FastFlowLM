#!/usr/bin/env python3
# Copyright (c) 2026 Xcsi. Licensed under the same terms as FastFlowLM.
"""Convert a safetensors checkpoint into the flat FLM-CPU weight format.

Output layout (one directory):
    weights.bin    all selected tensors concatenated, little-endian,
                   row-major; f32 (4 B/elem) or bf16 (2 B/elem, raw bits,
                   2-byte aligned for AVX-512 _mm512_dpbf16_ps loads and for
                   the future bfp16 NPU repacking stage).
    manifest.json  {dtype, total_elems, tensors: {name: {offset, shape}}}
                   offset is in ELEMENTS from the start of weights.bin.

The C++ side (src/common/flux2/) reads manifest.json + mmap(weights.bin).

Examples:
    # VAE decoder, fp32 (Phase 2 step 1)
    python convert_weights.py --safetensors vae/diffusion_pytorch_model.safetensors \
        --prefix decoder. --prefix post_quant_conv. --prefix bn. \
        --dtype f32 --out flux2_vae_f32/

    # DiT, bf16 aligned (Phase 2 step 2)
    python convert_weights.py --safetensors transformer/diffusion_pytorch_model.safetensors \
        --dtype bf16 --out flux2_dit_bf16/
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def bf16_from_torch(t: torch.Tensor) -> np.ndarray:
    """Round-to-nearest-even to bf16 raw uint16 (matches torch .to(bfloat16))."""
    return t.detach().to(torch.bfloat16).view(torch.uint16).numpy()


def bf16_from_f32(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even f32 -> bf16 raw uint16 (matches torch .to(bfloat16))."""
    u = arr.astype(np.float32).view(np.uint32)
    rounding = ((u >> 16) & 1) + 0x7FFF
    return ((u + rounding) >> 16).astype(np.uint16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--safetensors", action="append", required=True,
                    help="path to a .safetensors file (repeatable: multi-shard checkpoints)")
    ap.add_argument("--prefix", action="append", default=[],
                    help="keep tensors whose name starts with this prefix (repeatable; empty = all)")
    ap.add_argument("--exclude", action="append", default=[],
                    help="drop tensors whose name matches this regex (repeatable)")
    ap.add_argument("--bf16-prefix", action="append", default=[],
                    help="in bfp16 mode, keep these prefixes on the raw bf16 grid (lookups, "
                         "non-GEMM tensors); repeatable")
    ap.add_argument("--dtype", choices=["f32", "bf16", "bfp16"], default="f32")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    srcs = [Path(p) for p in args.safetensors]

    import re
    excl = [re.compile(p) for p in args.exclude]

    def keep(k: str) -> bool:
        if args.prefix and not any(k.startswith(p) for p in args.prefix):
            return False
        return not any(rx.search(k) for rx in excl)

    manifest: dict = {"dtype": args.dtype, "source": "+".join(s.name for s in srcs), "tensors": {}}
    total_elems = 0
    all_keys: dict[str, Path] = {}
    for src in srcs:
        with safe_open(src, framework="pt") as f:
            for k in f.keys():
                if keep(k):
                    all_keys[k] = src
    keys = sorted(all_keys)
    with (outdir / "weights.bin").open("wb") as out:
        for k in keys:
            with safe_open(all_keys[k], framework="pt") as f:
                t = f.get_tensor(k).detach().cpu()
            if args.dtype == "bfp16" and any(k.startswith(p) for p in args.bf16_prefix):
                raw = bf16_from_torch(t) if t.dtype != torch.float32 else bf16_from_f32(t.numpy())
                out.write(raw.tobytes())
                manifest["tensors"][k] = {"offset": total_elems, "shape": list(t.shape)}
                total_elems += raw.size
                continue
            if args.dtype == "f32":
                raw = t.to(torch.float32).contiguous().numpy()
                out.write(raw.tobytes())
                n = raw.size
            elif args.dtype == "bfp16":
                # AIE2 MMUL block-float: blocks of 8 along the last dim,
                # shared exponent, 8-bit signed mantissa RNE. The dequantized
                # values are exact in bf16 (integer mantissa x power of two),
                # so they are stored as bf16 bits; the packed int8 layout is a
                # graph-builder concern (Phase 3 WP3.3).
                assert t.dtype in (torch.float32, torch.float16, torch.bfloat16), f"{k}: {t.dtype}"
                if t.ndim < 2:
                    # norm gains etc: not GEMM operands, stay exact bf16
                    raw = bf16_from_torch(t) if t.dtype != torch.float32 else bf16_from_f32(t.numpy())
                else:
                    assert t.shape[-1] % 8 == 0, f"{k}: last dim must be a multiple of 8"
                    x = t.to(torch.float32).numpy().reshape(-1, t.shape[-1], 8)
                    mx = np.max(np.abs(x), axis=-1, keepdims=True)
                    _, e = np.frexp(mx)
                    with np.errstate(invalid="ignore"):
                        q = np.rint(x * np.exp2(8.0 - e))
                        q = np.clip(q, -255.0, 255.0) * np.exp2(e - 8.0)
                    q = np.where(mx > 0, q, 0.0).astype(np.float32).reshape(t.shape)
                    raw = bf16_from_f32(q)
                out.write(raw.tobytes())
                n = raw.size
            else:
                assert t.dtype in (torch.float32, torch.float16, torch.bfloat16), f"{k}: {t.dtype}"
                raw = (bf16_from_torch(t) if t.dtype != torch.float32
                       else bf16_from_f32(t.numpy()))
                out.write(raw.tobytes())
                n = raw.size
            manifest["tensors"][k] = {"offset": total_elems, "shape": list(t.shape)}
            total_elems += n
    manifest["total_elems"] = total_elems
    manifest["bytes"] = total_elems * (4 if args.dtype == "f32" else 2)
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"[convert] {len(keys)} tensors, {manifest['bytes'] / 1e6:.1f} MB -> {outdir}")


if __name__ == "__main__":
    main()
