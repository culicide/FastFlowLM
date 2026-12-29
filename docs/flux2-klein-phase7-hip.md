# Phase 7 — Déport iGPU HIP (VAE + attention)

Objectif : exécuter le VAE decode et la joint-attention du DiT sur le iGPU
(gfx1151, ROCm) derrière `-DFLM_FLUX2_HIP=ON`, avec bascule dynamique selon
la charge iGPU (co-location Crucible), sans toucher au chemin CPU existant.

Règles projet appliquées : **aucun int8** (fp32/bf16, accumulation fp32),
`-ffp-contract=off` partout, poids hors Git, commits locaux uniquement.

## Architecture

```
flux2_hip_probe.{hpp,cpp}   sélecteur de backend (sysfs gpu_busy_percent + hipGetDeviceCount)
flux2_attn_hip.{hpp,hip}    joint-attention : rocblas strided-batched + softmax HIP
flux2_vae_hip.{hpp,hip}     VAE decode complet : conv = im2col tap-major + GEMM rocblas
```

Hooks (tous optionnels, désactivés à la compile sans `FLM_FLUX2_HIP`) :

- `flux2_dit.cpp::joint_attention` — après l'opt-in NPU, avant `attention_fast` ;
- `flux2_vae.cpp::decode_impl` — en tête de fonction : le tuilage existant
  appelle `decode_impl` par tuile, donc HIP s'exécute par tuile et conserve
  le plafond RSS/VRAM ;
- `flux2_engine.cpp::generate` — `hip::refresh_backends()` une fois par image.

Échec HIP (première erreur rocblas/hip) ⇒ `demote_*_to_cpu()` : le reste du
`generate()` retourne sur le chemin CPU, l'image sort quand même.

### Bascule dynamique

`FLM_FLUX2_ATTN_BACKEND` / `FLM_FLUX2_VAE_BACKEND` = `auto` (défaut) | `hip` | `cpu`.
`auto` : HIP si un device HIP est utilisable **et** `gpu_busy_percent < 20`
(sinon CPU — laisse la main à Crucible). Le choix est loggé par image :

```
[flux2] backends: attn=hip vae=hip
```

Vérifié sur la cible : iGPU à 95 % (boucle VAE concurrente) → `attn=cpu
vae=cpu` ; retour au repos → `attn=hip vae=hip`.

### Attention HIP (`flux2_attn_hip`)

`rocblas_gemm_strided_batched_ex` fp32 batché sur les 24 têtes (stride `hd`
entre têtes), scale de softmax plié dans alpha, softmax = un block par ligne
(fp32, shared row, warp shuffles). Buffers persistants réutilisés entre blocs
et steps : aucun `hipMalloc` dans la boucle chaude après le warm-up.

### VAE HIP (`flux2_vae_hip`)

Pas de MIOpen (trop lourd pour l'image conteneur). conv2d = **im2col
tap-major bf16** (A[kk][m], lectures/écritures coalescées) + GEMM rocblas
bf16 (compute fp32) qui **écrit directement en NCHW** (vue Cᵗ, ldc=HW : pas
de tuile intermédiaire ni de passe de transpose), bias fondu dans un kernel
coalescé. GroupNorm/SiLU/upsample/mid-attention miroitent `decode_impl` 1:1.
Poids uploadés une fois (copies fp32 **et** bf16), arena grow-only persistante.

## Build

Image `flm-hip-build:latest` = `flm-build:latest` + dépôt ROCm **7.2.4** +
`hip-dev rocblas rocblas-dev rocm-device-libs`. Pièges rencontrés (tous corrigés) :

1. ROCm 6.4.1 userspace **segfaulte** sur le kernel hôte 7.0 (création de
   queue HSA au premier H2D) → passer à 7.2.4 ;
2. `/usr/bin/hipcc` (paquet 5.7.1) résout le **clang Ubuntu 17**, incapable de
   parser les en-têtes 7.2.4 → compiler le code device avec
   `/opt/rocm/lib/llvm/bin/clang++ --rocm-path=/opt/rocm
   --offload-arch=gfx1151 --offload-host-device -x hip` ;
3. `rocm-device-libs` absent → « cannot find ROCm device library » ;
4. restes `hip-runtime 5.7` dans `/usr/include` du socle aie-build → masquaient
   `/opt/rocm/include` (dédup d'inclus idirafter) → supprimer
   `/usr/include/hip` ;
5. symlink `librocblas.so` → `.so.5` (paquet 7.2.4 nomme `.so.5`).

CMake : option `FLM_FLUX2_HIP` (auto-detect, OFF propre sinon) dans `src/` ;
option `FLUX2_HIP` dans `test/flux2_http_integration`.

```
cmake --preset linux-default -DFLM_FLUX2_NPU=ON -DFLM_FLUX2_HIP=ON
cmake -S test/flux2_http_integration -B build-http-hip -DFLUX2_NPU=ON \
      -DFLUX2_HIP=ON -DFLUX2_XRT_ROOT=... -DFLUX2_KIT=...
```

## Variables d'environnement

| Variable | Valeurs | Rôle |
|---|---|---|
| `FLM_FLUX2_ATTN_BACKEND` | `auto` (défaut) / `hip` / `cpu` | backend attention jointe DiT |
| `FLM_FLUX2_VAE_BACKEND` | `auto` / `hip` / `cpu` | backend VAE decode |
| `FLM_FLUX2_HIP_TIMING` | `1` | temps par appel d'attention HIP (stderr) |
| `FLM_VAE_HIP_TIMING` | `1` | temps par conv du VAE HIP (stderr) |
| `FLM_VAE_DUMP` / `FLM_VAE_DUMP_HIP` | répertoire | dump des étapes CPU / HIP (debug) |

## Gates et mesures (gfx1151, ROCm 7.2.4, Strix Halo)

| Mesure | CPU (réf) | HIP | Gate |
|---|---|---|---|
| attention unitaire (oracle fp64) S=1536/512/4096 | — | **cos 1,00000000** | ≥ 0,9999 ✅ |
| attention 1536×24×128 (bench) | 37 ms | **18 ms** | — |
| attention en pipeline (×19/step) | ~0,7 s/step | **~0,4 s/step** | — |
| VAE standalone PSNR vs golden | 73,0 dB | **73,1 dB** (bf16) / 135,9 dB (fp32) | ≥ 50 dB ✅ |
| VAE decode 512² steady-state | 2,00 s | **0,80 s** (1ᵉʳ appel 1,15 s) | cible 0,4 s non atteinte ⚠️ |
| `run_test.sh` complet (DiT NPU + attn HIP + VAE HIP) | ~30 s | **27,7 s — ALL PASS** (mean 5,3/255, PSNR 27,4 dB) | ALL PASS ✅ |
| bascule auto iGPU occupé (95 %) | — | `attn=cpu vae=cpu`, puis `hip` au repos | ✅ |

### Limites assumées

- **VAE 0,80 s vs cible 0,4 s** : le GEMM rocblas est à ~6,6 TFLOPS fp32
  (55 % du pic) mais le coût dominant est le **trafic im2col** (9× l'entrée,
  ~50 GB/s effectifs). Atteindre 0,4 s exigerait un kernel GEMM implicite
  fondu (MFMA bf16 RDNA3.5) — hors périmètre de la phase.
- **Gain e2e modeste (−2,3 s)** : la joint-attention CPU n'était en réalité
  que ~0,7 s/step (mesuré), pas les ~4,6 s/step supposés au cadrage ; le
  goulot du step DiT reste les GEMM NPU + pack (Phase 5).

### Bugs trouvés en route (garde-fous ajoutés)

- le binaire principal `flm` ne compilait **pas** les sources flux2 avec
  `-ffp-contract=off` (seuls les harnais flux2 le faisaient) : contraction FMA
  → image CLI ≠ image HTTP (PSNR 26,7 vs 27,4 dB). Fix : la règle de
  reproductibilité est épinglée sur `common/flux2/flux2_*.cpp` +
  `server/image_core.cpp` dans `src/CMakeLists.txt` — CLI et HTTP sortent
  désormais le même PNG bit à bit.

- softmax mid-attention lancé avec `C` octets de shared au lieu de `HW` →
  hors-limites (PSNR 8 dB) ; détecté par le dump d'étapes CPU-vs-HIP
  (`tools/flux2_hip/cmp_stages`).
- test d'attention : oracle sans resize (segfault) ; `.c_str()` sur temporaire
  dans les timers de debug.

## Fichiers

- `src/common/flux2/flux2_hip_probe.{hpp,cpp}` — sélecteur + bascule
- `src/common/flux2/flux2_attn_hip.{hpp,hip}` — attention iGPU
- `src/common/flux2/flux2_vae_hip.{hpp,hip}` — VAE iGPU
- hooks : `flux2_dit.cpp`, `flux2_vae.cpp`, `flux2_engine.cpp`
- outils : `tools/flux2_hip/attn_hip_check.cpp` (gate unitaire + bench),
  `cmp_stages.cpp` (diff CPU/HIP par étape), `vae_hip_bench.cpp` (steady-state)
