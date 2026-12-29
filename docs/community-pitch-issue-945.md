# Draft — technical post for ROCm/FastFlowLM issue #945

> Target: https://github.com/ROCm/FastFlowLM/issues/945 (@tawei-amd asking for
> feedback on visual-generation APIs). Paste the body below as-is.

---

Hi @tawei-amd — we forked FastFlowLM ([culicide/FastFlowLM](https://github.com/culicide/FastFlowLM), branch `flux2-klein`) to run **FLUX.2 [klein] 4B image generation**
on a Ryzen AI MAX+ 395 (Strix Halo: XDNA2 NPU + gfx1151 iGPU + Zen 5, 122 GB
unified memory). Six weeks in, the pipeline is end-to-end and reproducible.
Sharing what we built and the AIE2p/XDNA2 findings that cost us the most time,
in case they're useful for the visual-generation API design.

## 1. What we built

Native integration inside FastFlowLM — no sidecar process, no external runtime:

- **CLI `flm image "<prompt>" --size WxH --seed N`** and an **OpenAI-compatible
  route `POST /v1/images/generations`** (b64_json, strict input validation),
  sizes = multiples of 16 in [256, 1536].
- **Full pipeline in C++20**: Qwen3-4B text encoder (27 layers, GQA causal
  attention) running live on the NPU, FLUX.2 DiT (bfp16 GEMMs on NPU), tiled
  VAE decoder. Bit-exact tokenizer, golden-vector-validated intermediates at
  every stage boundary (tokenizer → text embeds → per-step DiT out → VAE out).
- **No int8 anywhere** — fp32 and bf16 with fp32 accumulation only. Against the
  torch golden at seed 42 / 4 steps: image mean error 5.3/255, PSNR 27.4 dB.

## 2. Hybrid NPU + iGPU + CPU architecture

The three engines run concurrently on one SoC and co-operate:

- **NPU (XDNA2, `amdxdna`)**: DiT + text-encoder GEMMs as bfp16 strided-batched
  kernels (xclbin), with a fused qkv projection (N=9216) and a disk cache of
  pre-packed weights.
- **iGPU (gfx1151, ROCm 7.2.4 / HIP)**: VAE decode (im2col + rocblas bf16 GEMMs,
  fp32 accumulate) in **0.80 s** vs 2.0 s on CPU, and joint FlashAttention in
  **18 ms** vs 37 ms CPU (cos = 1.00000000 vs an fp64 oracle).
- **CPU (AVX-512)**: same FlashAttention and a dpbf16 VAE as fallback.

Selection is **dynamic per image**: we read `gpu_busy_percent` from sysfs and
route attention/VAE to the iGPU only when it is idle (< 20 %), otherwise to
CPU. Verified with an LLM workload occupying the iGPU (Crucible, Mistral-class
model on the 122 GB unified pool): backends flip to CPU under load and back to
HIP at idle, mid-session, no restart. End-to-end on Strix Halo: **512² in 27.7 s
(RSS 9.3 GB, GTT 2.4 GB), 1024×576 in 48.3 s**.

## 3. XDNA2 / AIE2p engineering feedback

Three findings that generalize beyond our fork:

- **Numerical ceiling of the AIE2p attention kernel.** We ported FlashAttention
  to the NPU (shim + MMUL). Even after switching the softmax accumulation to
  full FP32 (`AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16` path aside), the kernel
  plateaus at **cos 0.99962** vs fp64 — the residual error comes from the
  **bfp16 input quantization of the MMUL itself**, not the softmax. If a visual
  API needs ≥ 0.9999 per-step cosine vs reference, the attention MMUL input
  format is the wall; we moved attention to the iGPU instead.
- **`-ffp-contract=off` is a correctness flag, not a perf knob.** GCC 13 FMA
  contraction on the host-side residual path silently changed DiT step outputs
  across build configurations (same seed, different binaries → PSNR 26.7 vs
  27.4 dB vs golden, and the acceptance gate sits at 27). We pin
  `-ffp-contract=off` on all flux2 translation units in every build target.
  Worth documenting for anyone reproducing golden vectors on Zen 5.
- **Zero-copy `mmap` weight cache.** Pre-packed NPU weight blobs (`packv1.bin`,
  mmap'd, one file for DiT + text encoder) bring cold weight setup to ~1 s and
  keep peak RSS at 9.3–10 GB (the page cache does the rest). Big win over
  parsing fp32 safetensors per boot on a 122 GB box.

## 4. Open question

Would the maintainers prefer **(a)** an upstreamable modular PR — `/v1/images/generations`
route + `flm image` CLI + the hybrid NPU/iGPU/CPU backend behind CMake options
(`FLM_FLUX2_NPU`, `FLM_FLUX2_HIP`) — or **(b)** deeper written feedback first on
the AIE2p attention kernel limits and the HIP-side kernels (rocblas im2col
bandwidth ceiling, the FP32S softmax experiment) before any PR shape is agreed?

Happy to split the branch (65 commits, tagged `flux2-klein-v0.2.0`) however
fits the roadmap best.
