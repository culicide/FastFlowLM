#!/usr/bin/env python3
# Copyright (c) 2026 Xcsi. Licensed under the same terms as FastFlowLM.
"""Dump golden vectors for the FLUX.2 [klein] 4B text-to-image pipeline.

Reproduces, step by step, the exact code path of
``diffusers.pipelines.flux2.pipeline_flux2_klein.Flux2KleinPipeline.__call__``
(diffusers main, verified 2026-12-27) and writes raw little-endian binaries
plus a ``metadata.json`` manifest at every boundary the C++ port must match:

  1. ``input_ids`` / ``attention_mask`` (chat template, pad to 512)
     ``prompt_embeds`` [1, 512, 7680] bf16  (Qwen3 layers 9, 18, 27)
     ``txt_ids`` [1, 512, 4] / ``img_ids`` [1, 1024, 4] int64 (RoPE 4 axes)
  2. ``latents_init_raw`` [1, 128, 32, 32] / ``latents_init_packed``
     [1, 1024, 128] bf16 (seed=42, CPU Philox)
     ``timesteps`` [4] / ``sigmas`` [5] fp32 + ``mu`` (dynamic shifting)
  3. ``dit_out_step{N}`` raw transformer output (image tokens only: the
     transformer strips the 512 text tokens internally) and
     ``noise_pred_step{N}`` [1, 1024, 128], for N in 1..4,
     plus ``latents_step{N}`` after each Euler step
  4. ``latents_post_bn`` [1, 32, 64, 64] bf16 (unpack -> BN denorm ->
     unpatchify), ``image_pt`` [1, 3, 512, 512] fp32 and ``ref_512.png``

Run on CPU (deterministic Philox). Typical peak RAM: ~17 GB.

Usage:
    python dump_golden.py --out ./flux2_golden
    python dump_golden.py --prompt "a red fox in the snow" --seed 42 \
        --size 512 --steps 4 --out ./flux2_golden
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "f32": torch.float32,
    "i64": torch.int64,
}
# Raw element size as written to disk (bf16 is stored as raw uint16 bits).
ITEMSIZE = {"bf16": 2, "f32": 4, "i64": 8}


def torch_dtype_tag(t: torch.dtype) -> str:
    return {torch.bfloat16: "bf16", torch.float32: "f32", torch.int64: "i64"}[t]


def save_tensor(t: torch.Tensor, outdir: Path, name: str, manifest: dict) -> None:
    """Write a contiguous little-endian raw dump and register it in the manifest."""
    tag = torch_dtype_tag(t.dtype)
    t = t.detach().contiguous().cpu()
    if tag == "bf16":
        raw = t.view(torch.uint16).numpy().tobytes()
    else:
        raw = t.numpy().tobytes()
    path = outdir / f"{name}.bin"
    path.write_bytes(raw)
    manifest[name] = {
        "file": path.name,
        "shape": list(t.shape),
        "dtype": tag,
        "bytes": len(raw),
    }
    print(f"  [dump] {name:24s} {str(list(t.shape)):18s} {tag:4s} {len(raw)/1e6:9.2f} MB")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Exact copies of Flux2KleinPipeline static helpers (diffusers main).
# Keep in sync; any divergence invalidates the golden set.
# --------------------------------------------------------------------------
def compute_empirical_mu(image_seq_len: int, num_steps: int) -> float:
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def prepare_text_ids(x: torch.Tensor) -> torch.Tensor:
    B, L, _ = x.shape
    out_ids = []
    for i in range(B):
        t = torch.arange(1)
        h = torch.arange(1)
        w = torch.arange(1)
        l = torch.arange(L)
        out_ids.append(torch.cartesian_prod(t, h, w, l))
    return torch.stack(out_ids)


def prepare_latent_ids(latents: torch.Tensor) -> torch.Tensor:
    batch_size, _, height, width = latents.shape
    t = torch.arange(1)
    h = torch.arange(height)
    w = torch.arange(width)
    l = torch.arange(1)
    latent_ids = torch.cartesian_prod(t, h, w, l)
    return latent_ids.unsqueeze(0).expand(batch_size, -1, -1)


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = latents.shape
    return latents.reshape(b, c, h * w).permute(0, 2, 1)


def unpack_latents_with_ids(x: torch.Tensor, x_ids: torch.Tensor, height: int, width: int) -> torch.Tensor:
    x_list = []
    for data, pos in zip(x, x_ids):
        _, ch = data.shape
        h_ids = pos[:, 1].to(torch.int64)
        w_ids = pos[:, 2].to(torch.int64)
        h, w = height, width
        flat_ids = h_ids * w + w_ids
        out = torch.zeros((h * w, ch), device=data.device, dtype=data.dtype)
        out.scatter_(0, flat_ids.unsqueeze(1).expand(-1, ch), data)
        out = out.view(h, w, ch).permute(2, 0, 1)
        x_list.append(out)
    return torch.stack(x_list, dim=0)


def unpatchify_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = latents.shape
    latents = latents.reshape(b, c // 4, 2, 2, h, w)
    latents = latents.permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(b, c // 4, h * 2, w * 2)


def get_qwen3_prompt_embeds(text_encoder, tokenizer, prompt: str, dtype, device,
                            max_sequence_length: int = 512,
                            hidden_states_layers: tuple[int, ...] = (9, 18, 27)):
    """Exact copy of Flux2KleinPipeline._get_qwen3_prompt_embeds (batch=1 path)."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(
        text, return_tensors="pt", padding="max_length", truncation=True,
        max_length=max_sequence_length,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    with torch.no_grad():
        output = text_encoder(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True, use_cache=False,
        )
    out = torch.stack([output.hidden_states[k] for k in hidden_states_layers], dim=1)
    out = out.to(dtype=dtype, device=device)
    b, nc, seq, hd = out.shape
    prompt_embeds = out.permute(0, 2, 1, 3).reshape(b, seq, nc * hd)
    return input_ids, attention_mask, prompt_embeds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
    ap.add_argument("--prompt", default="a red fox in the snow")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=512, help="square image size, multiple of 16")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--layers", default="9,18,27", help="Qwen3 hidden-state layers")
    ap.add_argument("--out", default="./flux2_golden")
    ap.add_argument("--cache-dir", default=None, help="HF cache dir")
    args = ap.parse_args()

    import diffusers
    import transformers

    # No autograd anywhere: without this the DiT/VAE forwards build graphs
    # (slower, and needless RAM on a 16 GB model).
    torch.set_grad_enabled(False)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    layers = tuple(int(x) for x in args.layers.split(","))
    size, steps, seed = args.size, args.steps, args.seed
    device = torch.device("cpu")
    dtype = torch.bfloat16
    manifest: dict = {}
    t0 = time.time()

    from diffusers import Flux2KleinPipeline

    print(f"[load] {args.model} (bf16, CPU)")
    pipe = Flux2KleinPipeline.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True, cache_dir=args.cache_dir
    )
    pipe.set_progress_bar_config(disable=True)

    # ---- 1. Text encoder boundary -----------------------------------------
    print(f"[1/4] Qwen3 prompt embeds (layers {layers})")
    input_ids, attention_mask, prompt_embeds = get_qwen3_prompt_embeds(
        pipe.text_encoder, pipe.tokenizer, args.prompt, dtype, device,
        hidden_states_layers=layers,
    )
    text_ids = prepare_text_ids(prompt_embeds).to(device)
    assert tuple(prompt_embeds.shape) == (1, 512, 7680), prompt_embeds.shape
    assert tuple(text_ids.shape) == (1, 512, 4), text_ids.shape

    # Free the 8 GB text encoder before the DiT phase.
    del pipe.text_encoder
    pipe.text_encoder = None
    gc.collect()

    # ---- 2. Latents init + scheduler ---------------------------------------
    print(f"[2/4] latents_init (seed={seed}) + scheduler ({steps} steps)")
    vae_scale_factor = 2 ** (len(pipe.vae.config.block_out_channels) - 1)
    lat_h = 2 * (size // (vae_scale_factor * 2))
    lat_w = 2 * (size // (vae_scale_factor * 2))
    num_channels_latents = pipe.transformer.config.in_channels // 4
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (1, num_channels_latents * 4, lat_h // 2, lat_w // 2)
    latents_raw = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    latent_ids = prepare_latent_ids(latents_raw).to(device)
    latents = pack_latents(latents_raw)
    assert tuple(latents.shape) == (1, 1024, 128), latents.shape

    import numpy as np_local
    sigmas_in = np_local.linspace(1.0, 1.0 / steps, steps)
    image_seq_len = latents.shape[1]
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=steps)
    pipe.scheduler.set_timesteps(sigmas=sigmas_in.tolist(), device=device, mu=mu)
    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas

    # ---- 3. Denoising loop (exact Klein loop, distilled: no CFG, no guidance)
    print(f"[3/4] DiT: {steps} Euler steps")
    guidance = None
    latents = latents  # packed [1, 1024, 128]
    if hasattr(pipe.scheduler, "set_begin_index"):
        pipe.scheduler.set_begin_index(0)
    for i, t in enumerate(timesteps):
        timestep = t.expand(latents.shape[0]).to(latents.dtype)
        with pipe.transformer.cache_context("cond", timestep=t):
            noise_pred_raw = pipe.transformer(
                hidden_states=latents.to(pipe.transformer.dtype),
                timestep=timestep / 1000,
                guidance=guidance,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_ids,
                joint_attention_kwargs=None,
                return_dict=False,
            )[0]
        noise_pred = noise_pred_raw[:, : latents.size(1):]
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        print(f"    step {i + 1}/{steps}  t={float(t):8.3f}  "
              f"|v|={float(noise_pred.float().norm()):.1f}")
        save_tensor(noise_pred_raw, outdir, f"dit_out_step{i + 1}", manifest)
        save_tensor(noise_pred, outdir, f"noise_pred_step{i + 1}", manifest)
        save_tensor(latents, outdir, f"latents_step{i + 1}", manifest)

    # ---- 4. BN denorm + unpatchify + VAE decode -----------------------------
    print("[4/4] latents_post_bn + VAE decode")
    latents_unpacked = unpack_latents_with_ids(latents, latent_ids, lat_h // 2, lat_w // 2)
    bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(device, latents_unpacked.dtype)
    bn_std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(
        device, latents_unpacked.dtype
    )
    latents_post_bn = latents_unpacked * bn_std + bn_mean
    latents_post_bn = unpatchify_latents(latents_post_bn)
    assert tuple(latents_post_bn.shape) == (1, 32, lat_h, lat_w), latents_post_bn.shape

    # VAE decode in fp32: vae/config.json ships "force_upcast": true (the 0.37-era
    # reference decoded in fp32) and bf16 conv2d on CPU is pathologically slow.
    # latents_post_bn itself stays bf16, exactly as the bf16 pipeline computes it.
    pipe.vae.to(torch.float32)
    image = pipe.vae.decode(latents_post_bn.to(torch.float32), return_dict=False)[0]
    image_pt = pipe.image_processor.postprocess(image, output_type="pt")  # [1,3,H,W] in [0,1]
    ref_png = outdir / f"ref_{size}.png"
    pipe.image_processor.postprocess(image, output_type="pil")[0].save(ref_png)

    # ---- manifest -----------------------------------------------------------
    save_tensor(input_ids, outdir, "input_ids", manifest)
    save_tensor(attention_mask, outdir, "attention_mask", manifest)
    save_tensor(prompt_embeds, outdir, "prompt_embeds", manifest)
    save_tensor(text_ids, outdir, "txt_ids", manifest)
    save_tensor(latent_ids, outdir, "img_ids", manifest)
    save_tensor(latents_raw, outdir, "latents_init_raw", manifest)
    save_tensor(latents, outdir, "latents_final_packed", manifest)
    save_tensor(timesteps.float(), outdir, "timesteps", manifest)
    save_tensor(sigmas.float(), outdir, "sigmas", manifest)
    save_tensor(latents_post_bn, outdir, "latents_post_bn", manifest)
    save_tensor(image_pt.float(), outdir, "image_pt", manifest)
    save_tensor(pipe.vae.bn.running_mean.float(), outdir, "vae_bn_mean", manifest)
    save_tensor(torch.sqrt(pipe.vae.bn.running_var.float() + pipe.vae.config.batch_norm_eps),
                outdir, "vae_bn_std", manifest)
    # latents_init_packed is the exact DiT input at step 1; re-dump from raw.
    save_tensor(pack_latents(latents_raw), outdir, "latents_init_packed", manifest)

    manifest_meta = {
        "model": args.model,
        "prompt": args.prompt,
        "seed": seed,
        "size": size,
        "steps": steps,
        "text_encoder_layers": list(layers),
        "text_seq_len": 512,
        "image_seq_len": int(image_seq_len),
        "latent_hw": [lat_h, lat_w],
        "packed_channels": 128,
        "mu": mu,
        "timesteps": [float(x) for x in timesteps],
        "sigmas": [float(x) for x in sigmas],
        "sigmas_input": [float(x) for x in sigmas_in],
        "scheduler": "FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)",
        "guidance": None,
        "is_distilled": True,
        "cfg": False,
        "vae_decode_dtype": "f32 (force_upcast semantics; latents_post_bn is bf16)",
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
            "platform": platform.platform(),
        },
        "ref_png": ref_png.name,
        "ref_png_sha256": sha256_file(ref_png),
        "elapsed_s": round(time.time() - t0, 1),
        "tensors": manifest,
    }
    (outdir / "metadata.json").write_text(json.dumps(manifest_meta, indent=2) + "\n")
    print(f"[done] {outdir}/metadata.json  ({manifest_meta['elapsed_s']}s)")


if __name__ == "__main__":
    main()
