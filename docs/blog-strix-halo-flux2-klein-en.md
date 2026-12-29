---
layout: docs
title: "Mistral 5 Nano and Image Generation on a Single AMD Strix Halo"
permalink: /blog/strix-halo-flux2-klein-en/
description: "How I forked FastFlowLM to unlock the XDNA 2 NPU: Mistral 5 Nano on the GPU and FLUX.2 [klein] on the NPU, in parallel, on 128 GB of unified memory."
---

# Mistral 5 Nano and Image Generation on a Single AMD Strix Halo: How I Forked FastFlowLM to Unlock the NPU

<div class="btn-row">
  <a class="btn btn--ghost" href="{{ '/blog/strix-halo-flux2-klein/' | relative_url }}">Français</a>
  <a class="btn btn--primary" href="{{ '/blog/strix-halo-flux2-klein-en/' | relative_url }}">English</a>
</div>

![Illustration: a single Strix Halo SoC powering both an LLM (code brain) and image generation (lighthouse photo)]({{ '/assets/blog/hero-strix-halo.png' | relative_url }})

With 128 GB of unified memory (122 GB usable under Linux), an RDNA 3.5 GPU, and a 50 TOPS XDNA 2 NPU, the AMD Strix Halo (Ryzen AI Max+ 395) is a game-changer for local AI on Ubuntu 26.04.

On this machine, I run **Mistral 5 Nano** (95B MoE, 6.7B active parameters) through the open-source **Crucible** engine to power my coding agent, Pi. The quantized model pack takes up roughly 56 GB of RAM—leaving over 65 GB of free memory and an XDNA 2 NPU sitting completely idle. I wanted to put those spare resources to work by adding local image generation (an OpenAI-compatible `/v1/images/generations` endpoint) **without slowing down the GPU or hurting Mistral 5 Nano's throughput**.

## 1. The Roadblock: No Image Engine for the NPU on Linux

To let my coding agent generate mockups, icons, or illustrations on demand, I needed a standard `POST /v1/images/generations` API running alongside Crucible:

- **Crucible** is strictly an LLM engine (its vision support is for *reading* images, not generating them).
- Running a second heavy diffusion model on the **GPU** would cause memory bandwidth and compute contention with Mistral 5 Nano.
- **FastFlowLM** (`flm`), AMD's official lightweight runtime (~17 MB) driving the XDNA 2 NPU on Ubuntu 26.04, only supported LLMs, embeddings, and Whisper—no image generation.

Since AMD open-sourced FastFlowLM's entire NPU backend under the MIT license (C++20 engines, weight converters, and the MLIR-AIE pipeline), I decided to **fork FastFlowLM**—using Pi and Mistral 5 Nano as my pair-programming partner—to integrate the **FLUX.2 [klein] 4B** pipeline (a 4-step distilled model).

## 2. The 6 Technical Steps of Porting to Strix Halo

To guarantee strict mathematical fidelity while keeping the memory footprint tight, development followed six incremental phases:

1. **Golden Vectors & Pipeline Reverse-Engineering**: before writing any C++ engine code, we dumped binary reference tensors at every boundary of the PyTorch model. This uncovered three critical details: the text encoder concatenates hidden states from layers 9, 18, and 27 (0-based indices 8, 17, and 26 out of 36 layers, totaling 7,680 dimensions), the DiT uses a 4-axis RoPE and drops text tokens internally, and the VAE decoder requires high-precision execution (`force_upcast`).
2. **CPU C++ Baseline & Bit-Exact PRNG**: first working end-to-end implementation across the 16 Zen 5 cores. Key finding: modern PyTorch on CPU no longer uses Philox, relying instead on **MT19937 with Box-Muller transforms in blocks of 16**; porting it to C++ yielded a bit-exact match (0/131,072 variance). Initial generation time for a 512×512 image: **9 minutes and 42 seconds**.
3. **Hybrid DiT Architecture (NPU GEMMs + AVX-512 FlashAttention)**: we compiled an NPU attention kernel at `head_dim = 128` (`LK = 256` to fit within the 64 KB SRAM budget per AIE tile) and wired linear projections to the `bfp16_gemm` kernel with fused SwiGLU (18.9 TFLOPS). Isolation benchmarks revealed that bfp16 input quantization in the AIE2p matrix units degraded attention accuracy over 4 steps, even though attention accounts for a tiny fraction of total FLOPs. The final architecture runs all DiT GEMMs on the XDNA 2 NPU (with fused QKV and persistent DMA buffers) paired with an fp32 AVX-512 FlashAttention kernel on Zen 5 (padded by +64 floats to eliminate L1 cache set-associativity conflicts).
4. **Multi-Layer Qwen3-4B Text Encoder on NPU**: adapted the existing Qwen3 engine to run only the first 27 layers without an LM head (cos = 0.999502 vs. PyTorch, prefill in 2.8 seconds). A rounding drift caused by GCC's FMA contraction was eliminated by pinning `-ffp-contract=off`.
5. **AVX-512 VAE Decoder & Zero-Copy Disk Cache (mmap)**: rewrote VAE convolutions using `_mm512_dpbf16_ps` intrinsics (1.97 s at 73.1 dB PSNR), added a disk cache for pre-packed weights loaded directly via mmap, and implemented automatic spatial tiling for resolutions above 512×512.
6. **Opportunistic HIP iGPU Offload with Load Detection**: to leverage the RDNA 3.5 GPU (`gfx1151`, ROCm 7.2.4) without ever stalling Mistral 5 Nano, the VAE and FlashAttention run on HIP whenever the GPU is idle (0.80 s for the VAE, 18 ms per attention block). Before each generation, a lightweight probe reads `/sys/class/drm/card*/device/gpu_busy_percent`: if Crucible is actively using the GPU, attention seamlessly falls back to the AVX-512 CPU kernel.

## 3. Results: 27.7 Seconds per Image and 9.3 GB of RAM

The compiled binary now exposes both the `flm image` CLI command and the standard OpenAI `POST /v1/images/generations` route inside `flm serve`:

| Metric (Ryzen AI Max+ 395 / XDNA 2) | Baseline (Naive C++ CPU) | Final (NPU + Opportunistic HIP + AVX-512) |
|---|---|---|
| Cold weight loading | 19.3 s | **~1.0 s** (mmap disk cache) |
| Server memory footprint | 16.0 GB RSS (peak at 1024², pre-tiling) | **9.3 GB RSS + 2.4 GB GTT** (10.0 + 2.9 GB at 1024×576) |
| Text encoding (Qwen3-4B, 27 layers) | — | **2.8 s** (NPU) |
| DiT diffusion (4 steps, 512×512) | ~570 s (9 min 30) | **~24.1 s** (NPU GEMMs + HIP/AVX-512 FlashAttn) |
| VAE decoding (512×512) | 6.3 s | **0.80 s** (HIP gfx1151, 73.1 dB PSNR) |
| End-to-end generation (512×512) | ~9 min 42 | **27.7 s** |
| High-res generation (1024×576) | — | **48.3 s** (with auto VAE tiling) |

![Breton lighthouse at sunset]({{ '/assets/blog/phare-breton.png' | relative_url }})

*Sample output: "Un phare breton au coucher du soleil", generated locally by FLUX.2 [klein] 4B on the NPU (768×768).*

## 4. How Does It Compare to vigenflow? Two Different Philosophies

Before wrapping up, it is worth mentioning [vigenflow](https://github.com/jia1217/vigenflow), the open-source (Apache-2.0) project highlighted by AMD maintainers for visual generation on Ryzen AI. It already supports FLUX.2 [klein] 4B and posts impressive speeds: **7.66 seconds at 1024×1024** (4 steps) on a Ryzen AI 9 HX 370 (Strix Point, a smaller chip than Strix Halo), whereas my implementation takes 48.3 seconds at 1024×576 (and 27.7 s at 512×512).

Why the gap, and where does this fork fit in?

| Feature | vigenflow | This FastFlowLM fork |
|---|---|---|
| Speed (4 steps) | 7.66 s (at 1024×1024) | 27.7 s (512×512) / 48.3 s (1024×576) |
| Precision / quantization | BFP16 weights, pipeline tuned for raw speed (web UI, ComfyUI) | **zero int8**: bfp16 GEMMs on NPU, fp32 attention, fp32/bf16 VAE, fidelity validated against PyTorch golden vectors at every stage boundary (73.1 dB VAE PSNR, cos 1.0 attention) |
| Architecture & integration | dedicated Python/C++ runtime with web UI & ComfyUI support | **single native C++20 binary** (`flm`), native OpenAI API (`POST /v1/images/generations`) |
| GPU LLM coexistence | designed as the primary workload | **dynamic NPU/GPU/CPU arbitration** (`gpu_busy_percent`) to never stall Crucible |

In short: **vigenflow is unbeatable** if you want maximum speed and a full creative UI. My fork solves a different problem: a self-contained C++ server with zero Python dependencies, built natively into `flm serve`, with numerical fidelity validated against golden vectors at every pipeline boundary (no int8 anywhere, bit-exact CLI/HTTP reproducibility) and fine-grained coexistence with a 95B-parameter LLM running on the GPU.

## Seamless Coexistence on 128 GB

![Illustration: two engines (blue text, green images) sharing one unified memory bar]({{ '/assets/blog/cohabitation.png' | relative_url }})

Thanks to the mmap weight cache, spatial VAE tiling, and dynamic GPU-load routing, the entire image generation server uses only **~11.7 GB of total memory** (9.3 GB RSS + 2.4 GB GTT). Combined with the 56 GB footprint of Mistral 5 Nano in Crucible, the whole stack fits comfortably inside **~68 GB out of 122 GB usable RAM**—allowing my Pi agent to write code on the GPU while generating its own visual assets on the NPU, 100% locally.
