# FLUX.2 [klein] 4B — golden vectors (Phase 1)

`dump_golden.py` reproduit exactement le chemin de
`Flux2KleinPipeline.__call__` (diffusers main) sur **CPU** avec `seed=42` et
écrit des tenseurs binaires bruts (little-endian) + `metadata.json` à chaque
frontière que le port C++ doit reproduire.

## Installation (machine cible Ryzen AI ou toute machine ≥ 24 GB RAM)

```bash
python3.12 -m venv .venv-flux2
.venv-flux2/bin/pip install -r requirements.txt
```

## Exécution

```bash
.venv-flux2/bin/python dump_golden.py --out ./flux2_golden
# ~16 GB téléchargés (cache HF), pic RAM ~17 GB, 5–15 min sur CPU
```

## Frontières dumpées

| Fichier | Shape | dtype | Frontière |
|---|---|---|---|
| `input_ids.bin` / `attention_mask.bin` | [1, 512] | i64 | chat template + pad 512 |
| `prompt_embeds.bin` | [1, 512, 7680] | bf16 | Qwen3 couches 9/18/27 concat |
| `txt_ids.bin` / `img_ids.bin` | [1, 512, 4] / [1, 1024, 4] | i64 | RoPE 4 axes (t,h,w,l) |
| `latents_init_raw.bin` | [1, 128, 32, 32] | bf16 | randn(seed=42) patchifié |
| `latents_init_packed.bin` | [1, 1024, 128] | bf16 | entrée DiT step 1 |
| `timesteps.bin` / `sigmas.bin` | [4] / [5] | f32 | Euler + dynamic shift (mu dans metadata) |
| `dit_out_step{1..4}.bin` | [1, 1024, 128] | bf16 | sortie brute DiT (texte retiré en interne) |
| `noise_pred_step{1..4}.bin` | [1, 1024, 128] | bf16 | identique (slice de sécurité du pipeline) |
| `latents_step{1..4}.bin` | [1, 1024, 128] | bf16 | après chaque pas d'Euler |
| `latents_final_packed.bin` | [1, 1024, 128] | bf16 | latents finaux packés |
| `latents_post_bn.bin` | [1, 32, 64, 64] | bf16 | unpack → BN denorm → unpatchify |
| `vae_bn_mean.bin` / `vae_bn_std.bin` | [128] | f32 | stats BN (std = √(var+eps)) |
| `image_pt.bin` | [1, 3, 512, 512] | f32 | sortie VAE dans [0,1] |
| `ref_512.png` | — | — | image de référence |

Format brut : row-major, little-endian. Le bf16 est écrit comme uint16 brut
(mêmes bits que `bf16` C++ / `_Float16`-style storage).

## Notes de fidélité

- Pipeline **Klein** (distillé) : `guidance=None`, pas de CFG, 4 steps,
  scheduler `FlowMatchEulerDiscreteScheduler` avec `mu = compute_empirical_mu(1024, 4)`.
- Les `hidden_states[k]` de transformers sont indexés avec hidden_states[0] =
  embeddings ; les couches demandées (9, 18, 27) sont les sorties des blocs 9/18/27.
- `torch.randn` CPU (Philox) est déterministe et portable entre x86 et ARM ;
  les matmuls bf16 CPU peuvent différer légèrement entre plateformes :
  générer le golden final **sur la machine cible** (Strix Halo) pour la
  comparaison C++, tolérance relative conseillée : cosine sim > 0.999 par
  frontière, max-abs-err à calibrer frontière par frontière.
- `metadata.json` contient versions (torch/diffusers/transformers), mu,
  timesteps, sha256 du PNG.
