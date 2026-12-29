# Plan de découpe en PRs modulaires (upstream ROCm/FastFlowLM)

Pile de 4 branches empilées, reconstruites en snapshots depuis la base amont `7b19afb`.
Chaque branche compile indépendamment (garde CMake + `#ifdef`).

```
7b19afb (amont)
 └─ pr/1-flux2-core      f91bc5c  51 fichiers  CPU + CLI + route HTTP + tests + outils
     └─ pr/2-flux2-npu   85bd848  +22          backend NPU XDNA2 (option OFF)
         └─ pr/3-flux2-hip  ebecdb2  +10       backend HIP iGPU (option auto)
             └─ pr/4-flux2-docs  ca7183e  +6   notes d'ingénierie (optionnel)
```

Vérification de cohérence : `git diff pr/4-flux2-docs flux2-klein` ne contient
que les fichiers docs/site du fork (blog, pitch, config Pages) — zéro écart de code.

## PR 1 — `pr/1-flux2-core` → base `ROCm/FastFlowLM main`

**Title:** `feat(flux2): FLUX.2 [klein] 4B image generation — CPU engine, CLI and OpenAI route`

**Body (EN) :**

> Adds a native image-generation pipeline to `flm` (no sidecar, no Python):
> FLUX.2 [klein] 4B — Qwen3-4B text encoder (27 layers, GQA), DiT with 4-axis
> RoPE, tiled VAE, bit-exact MT19937/Box-Muller sampling (matches PyTorch CPU
> 0/131 072), AVX-512 fast paths (`_mm512_dpbf16_ps` VAE, fp32 FlashAttention).
> Exposed as `flm image` CLI and `POST /v1/images/generations` (OpenAI-compatible)
> in `flm serve`. Every stage boundary is validated against PyTorch golden
> vectors (`tools/flux2_golden`): tokenizer, text embeds, per-step DiT, VAE
> (PSNR 27.4 dB end-to-end, mean 5.3/255 at seed 42 / 4 steps). Zero int8.
> CPU baseline: 512² in 9 min 42 s — NPU and iGPU backends follow in subsequent PRs.
>
> Build: no new required dependency; `-ffp-contract=off` pinned on flux2 TUs
> (documented in the commit) for cross-build reproducibility.

Contenu : `src/common/flux2/*` (hors npu/hip), CLI (`main.cpp`, `program_args`),
serveur (`image_core/handler`, `server_routes`, `http_guard`, `png_encode`),
6 suites de tests `src/test/flux2_*`, `tools/flux2_golden`, `tools/flux2_weights`.

## PR 2 — `pr/2-flux2-npu` → base `pr/1-flux2-core`

**Title:** `feat(flux2): XDNA2 NPU backend — bfp16 GEMM, text encoder, weight-pack cache`

**Body (EN) :**

> All DiT and text-encoder GEMMs run on the XDNA2 NPU via the `bfp16_gemm`
> xclbin (fused SwiGLU epilogue, fused QKV projection, persistent DMA buffers,
> 18.9 TFLOPS). Qwen3-4B encoder executes its 27 layers on the NPU
> (cos 0.999502 vs PyTorch, prefill 2.8 s). Zero-copy `mmap` cache of
> pre-packed weights (`packv1.bin`) brings cold weight setup to ~1 s and peak
> RSS to 9.3–10 GB. AIE2p FlashAttention kernel included but not used by
> default: its bfp16 MMUL input quantization caps accuracy at cos 0.99962
> (details in docs). Behind `FLM_FLUX2_NPU` (default **OFF**, requires XRT +
> flm-dev-kit). End-to-end on Strix Halo: 512² in ~30 s.

Contenu : `flm-dev-kit/FLM_Xclbin/{bfp16_gemm,VisionAttention}/**`,
`flux2_npu_engine.*`, `tools/flux2_npu/*`, bloc CMake NPU.

## PR 3 — `pr/3-flux2-hip` → base `pr/2-flux2-npu`

**Title:** `feat(flux2): opportunistic gfx1151 HIP backend with load-based selection`

**Body (EN) :**

> VAE decode (im2col + rocblas bf16 GEMMs, fp32 accumulate: **0.80 s** vs 2.0 s
> CPU, 73.1 dB PSNR) and joint FlashAttention (**18 ms** vs 37 ms, cos 1.00000000
> vs fp64 oracle) run on the iGPU **only when it is idle**: a
> `gpu_busy_percent` sysfs probe before each generation routes attention/VAE
> to the AVX-512 CPU kernels under load, so a co-tenant LLM (e.g. a 95B MoE
> on the same unified-memory box) is never slowed down. Runtime switches
> `FLM_FLUX2_ATTN_BACKEND` / `FLM_FLUX2_VAE_BACKEND` = `auto|hip|cpu`.
> Behind `FLM_FLUX2_HIP` (auto-detects ROCm; device objects built by
> `llvm/bin/clang++ --offload-arch=gfx1151 --offload-host-device`).
> Final e2e: 512² in **27.7 s** (RSS 9.3 GB, GTT 2.4 GB), 1024×576 in 48.3 s.

Contenu : `flux2_attn_hip.*`, `flux2_vae_hip.*`, `flux2_hip_probe.*`,
`tools/flux2_hip/*`, bloc CMake HIP.

## PR 4 — `pr/4-flux2-docs` → base `pr/3-flux2-hip` (optionnel)

**Title:** `docs(flux2): engineering notes for the flux2-klein port`

Notes par phase + récap (mesures, pièges : `-ffp-contract=off`, plafond MMUL
AIE2p, ROCm 7.2.4 vs hipcc Ubuntu, cache mmap). À proposer en dernier ou à
garder dans le fork selon le souhait des mainteneurs.

## Vérifications à faire sur la machine cible avant d'ouvrir les PRs

1. **PR1** : `cmake -DFLM_FLUX2_HIP=OFF` + build → `run_test.sh` ALL PASS (CPU).
2. **PR2** : build avec `-DFLM_FLUX2_NPU=ON` (conteneur `flm-hip-build` ou natif XRT) → test DiT NPU.
3. **PR3** : build HIP par défaut → `run_test.sh` + bascule auto (`switch.sh`).
4. Vérifier que chaque branche se build **depuis sa base GitHub** (les PRs amont
   cibleront la branche précédente de la pile).

## Conduite

- Ouvrir les PRs uniquement si un mainteneur répond favorablement (#610/#945).
- Chaque PR : label `enhancement`, mentionner #610 (feature request) et #945 (discussion API).
- Les branches sont sur le fork : `culicide/FastFlowLM` branches `pr/*`.
