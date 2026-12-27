# FLUX.2 [klein] 4B dans FastFlowLM — Plan d'architecture validé

> Branche du fork : `flux2-klein`. Document validé contre le code de
> `ROCm/FastFlowLM` (clone du 2026-12-27) et contre `black-forest-labs/FLUX.2-klein-4B`
> (config HF + `diffusers` `pipeline_flux2.py` / `transformer_flux2.py`).

---

## 0. Ce qui a été vérifié (et les corrections au plan initial)

### Brique 1 — Encodeur texte Qwen3 : **présent, mais pas « avant-dernière couche »**

- Le texte encoder de FLUX.2-klein est un **Qwen3-4B full-attention** :
  36 couches, hidden 2560, 32 têtes Q / 8 têtes KV, head_dim 128, vocab 15 1936,
  embeddings tied. L'architecture est exactement celle que l'engine `qwen3_npu`
  de FLM sait déjà faire tourner (tag `qwen3` / `qwen3-it` dans `src/model_list.json`).
- **Correction importante** : le prompt embeds n'est PAS l'avant-dernière couche.
  `Flux2Pipeline._get_prompt_embeds` concatène les hidden states des **couches
  (10, 20, 30)** → `3 × 2560 = 7680` dims (= `joint_attention_dim` du DiT).
- Le prompt est enveloppé dans un **chat template avec system message**
  (`SYSTEM_MESSAGE` dans le pipeline), padding à **512 tokens**, attention mask.
- **Attention aux poids** : le Qwen3 de FLUX.2 est *fine-tuné* pour la génération
  d'image. On ne peut PAS réutiliser les `qwen3:4b` de FLM ; il faut convertir le
  `text_encoder/*.safetensors` de FLUX avec `FLM_Q4NX_Converter`.
- **Précédent dans le repo** : `flm-dev-kit/FLM_DLL/detail/qwen3_rerank_npu/` est
  une copie de l'engine qwen3 qui remplace le LM head par une projection sur les
  hidden states. C'est le gabarit exact pour « exposer les hidden states au lieu
  de l'échantillonnage ». Pour taper les couches 10/20/30, découper la séquence NPU
  en 3 runs (1→10, 11→20, 21→30), chacun écrivant sa sortie dans un buffer shim.

### Brique 2 — Backbone DiT : **les kernels existent, spec exacte ci-dessous**

`Flux2Transformer2DModel` (7,75 GB bf16 ≈ 3,9 B params → ≈ 2,2 GB en Q4NX) :

| Paramètre | Valeur |
|---|---|
| inner_dim | 3072 (24 têtes × head_dim 128) |
| Blocs double-stream (MMDiT) | 5 |
| Blocs single-stream | 20 |
| FFN | SwiGLU, mlp_ratio 3 (linear_in dim→2·9216, gate·up, linear_out 9216→dim) |
| Modulation | AdaLN **sans biais** : `double_stream_modulation_img/txt` (mod_param_sets=2), `single_stream_modulation` (sets=1), depuis `time_guidance_embed(timestep×1000)` (pas de guidance embed : `guidance_embeds=false`) |
| RoPE | **4 axes** `[32,32,32,32]`, theta 2000 (t, h, w, id) — pas 2 axes |
| QK-norm | RMSNorm par head_dim sur q et k (double et single) |
| Entrées | `x_embedder` Linear(128→3072), `context_embedder` Linear(7680→3072) |
| Sortie | `norm_out` AdaLayerNormContinuous + `proj_out` Linear(3072→128) |
| patch_size | 1 (le packing 2×2 est fait par le VAE : 32 canaux latents → 128) |

- Kernels réutilisables dans `FLM_Xclbin/` : `dequant_mm_Q4_1_*` (GEMM Q4),
  `MM`, `Non_linear`, et surtout **`VisionAttention`** (attention bidirectionnelle,
  déjà utilisée par les encodeurs vision des VL) — l'attention du DiT est
  non-causale, `generic_prefill_attention` (causal) ne convient pas tel quel.
  Le module hôte `detail/mha` supporte head_dim 128 (`_gen_mha_seq_d128_q4`).
- Boucle d'Euler 4 pas : scheduler `FlowMatchEulerDiscreteScheduler`,
  `use_dynamic_shifting=true`, `shift=3.0`, `base_shift=0.5`, `max_shift=1.15`,
  `mu = compute_empirical_mu(image_seq_len, num_steps)` (formule à porter depuis
  `diffusers/schedulers/scheduling_flow_match_euler_discrete.py`). Modèle distillé :
  **pas de CFG**, `guidance=None`, 4 steps.
- Séquence de tokens : 1024 tokens image (512×512 → latent 64×64 → pack 2×2 → 32×32)
  + jusqu'à 512 tokens texte = **1536 tokens max**, 24 têtes → très adapté à l'AIE.

### Brique 3 — VAE sur CPU : **confirmé, et l'encodeur n'est pas nécessaire (t2i)**

- `AutoencoderKLFlux2` : 168 MB bf16. Décodeur : up-blocks `[128,256,512,512]`,
  2 ResNet/block, GroupNorm(32), SiLU, **attention au mid-block**, BN stats
  (`bn.running_mean/var`, eps 1e-4) pour normaliser/dénormaliser les latents.
- Le plan « 16 cœurs Zen 5 » est le bon : Conv2d en im2col + GEMM AVX-512 bf16.
  FLM contient déjà des helpers CPU AVX-512 (`qwen3_cpu_functions.hpp`,
  `common/modules`). ~200–300 ms en 512×512 est plausible ; à mesurer.
- Le VAE reste en **bf16/fp32 safetensors** (pas de conversion q4nx nécessaire).

### Brique 4 — Route API : **pattern exact déjà en place, et PNG déjà vendorisé**

- `src/server/server_routes.cpp` enregistre déjà `POST /v1/embeddings`,
  `/v1/rerank`, etc. via `server->register_handler(...)`. Les handlers non-chat
  vivent dans des fichiers dédiés (`embedding_handler.cpp`, `rerank_handler.cpp`) :
  → créer `src/server/image_handler.cpp`.
- **Correction** : pas besoin d'ajouter `stb_image_write` — **`lodepng` est déjà
  vendorisé** dans `src/include/lodepng/` (encode + decode PNG).
- Réponse OpenAI : `{"created":..., "data":[{"b64_json":...}]}` ; `base64.hpp` existe.

---

## 1. Architecture cible du fork

```
                    POST /v1/images/generations
                              │
                  src/server/image_handler.cpp  (nouveau)
                              │
              src/models/flux2_pipeline.{hpp,cpp}  (nouveau, orchestrateur)
              │ 1. tokenize+template  2. text encoder  3. boucle Euler 4 pas
              │ 4. unpack latents     5. dénorm BN     6. VAE decode  7. PNG
              ├──────────────┬──────────────────┬───────────────────┐
        flux2_text_npu   flux2_klein_npu    flux2_vae_cpu       lodepng
        (engine FLM_DLL, (engine FLM_DLL,   (module CPU         (déjà là)
         dérivé de        DiT sur NPU,       AVX-512,
         qwen3_rerank)    q4nx 5+20 blocs)   Conv2d im2col+GEMM)
```

Nouveaux artefacts :

| Artefact | Emplacement | Contenu |
|---|---|---|
| Engine DiT | `flm-dev-kit/FLM_DLL/detail/flux2_klein_npu/` | `flux2_npu_sequence.cpp` (build 1 séquence = 1 pas complet 5+20 blocs, ré-exécutée 4 fois avec temb different), `flux2_npu.cpp` (API), Makefile + CMakeLists, `build_flux2_klein.sh`, entrée dans `engines.json` |
| Engine texte | `flm-dev-kit/FLM_DLL/detail/flux2_text_npu/` | fork de `qwen3_rerank_npu`, 3 runs (couches 10/20/30), sortie bf16 [512,7680] |
| Convertisseur | `FLM_Q4NX_Converter` (extension) | safetensors DiT/VAE/Qwen3-FLUX → `flux2-klein.q4nx` + `flux2-text.q4nx` |
| VAE CPU | `src/models/flux2_vae.{hpp,cpp}` | décodeur Conv2d AVX-512, GroupNorm, attention mid, BN denorm |
| Pipeline | `src/models/flux2_pipeline.{hpp,cpp}` | RoPE 4 axes, AdaLN, Euler, packing/unpacking, RNG (Philox/`torch.randn` compatible si besoin de parité pixel) |
| Route | `src/server/image_handler.cpp` + `server_routes.cpp` | validation JSON, file NPU (accelerator_queue), b64_json |
| Catalogue | `src/model_list.json` | famille `flux2-klein`, tag `flux2-klein:4b`, `task: image` |
| CLI | `flm image "prompt" --size 512x512 --steps 4` | optionnel, phase 2 |

## 2. Roadmap en phases (chacune livre quelque chose de testable)

**Phase 0 — Fork & spectre (0,5 j)**
Fork GitHub (depuis votre compte), branche `flux2-klein`, ce document,
squelette de route renvoyant `501 Not Implemented`, CI inchangée.

**Phase 1 — Vecteurs d'or (1–2 j, sur la machine Ryzen AI)**
Script Python (diffusers) qui dump pour un prompt/seed fixes :
input_ids, prompt_embeds [512,7680], latents init, x_t à chaque pas de chaque
step, sortie DiT (velocity), latents finaux, image décodée PNG.
→ fixture de test C++ (`tests/flux2_golden/`). C'est le filet de sécurité de
toutes les phases suivantes (packing, RoPE, BN, mu du scheduler, ordre des axes).

**Phase 2 — Pipeline complet CPU (3–5 j)**
`image_handler` + `flux2_pipeline` + VAE CPU + DiT CPU (GEMM AVX-512 bf16,
lent ~30–60 s/image mais correct) + lodepng. Critère : `curl /v1/images/generations`
renvoie un PNG identique (± tolérance bf16) au PNG de référence Phase 1.

**Phase 3 — DiT sur NPU (1–2 sem, le gros morceau)**
Conversion q4nx des 5+20 blocs ; `npu_sequence` par bloc (GEMM Q4 via
`dequant_mm_Q4_1_*`, attention via `VisionAttention`/`mha` d128 non-causal,
SiLU/softmax via `Non_linear` ou CPU si trop petits) ; AdaLN + RoPE sur CPU
(coûteux en cycles mais minuscule en FLOPs : 3072-dim × 1536 tokens).
La séquence NPU est construite une fois, relancée 4 fois (comme le decode LLM).
Critère : parité ± tolérance Q4 avec le CPU, puis budget mémoire (≈ 2,2 Go q4nx
+ activations ≈ 3 Go — OK même en 32 Go).

**Phase 4 — Texte sur NPU (2–4 j)**
`flux2_text_npu` dérivé de `qwen3_rerank_npu`, 3 runs avec dump des couches
10/20/30, concat CPU. Critère : cosine similarity ≈ 1 avec prompt_embeds CPU.

**Phase 5 — Optimisation & polish (en continu)**
VAE par tuiles pour 1024×1024+ ; `--size` multiples de 16 ; benchmark vs
baseline diffusers ; `flm image` CLI ; docs.

## 3. Risques identifiés

1. **Attention non-causale sur AIE** : vérifier que `VisionAttention` accepte
   seq 1536 et head_dim 128 sans fenêtre ; sinon adapter le kernel MLIR
   (`FLM_Xclbin/VisionAttention/`). C'est LE risque n°1 de la Phase 3.
2. **Softmax / LayerNorm hors NPU** : les petits ops (AdaLN, RMSNorm qk,
   softmax) sur CPU Zen 5 ajoutent des transferts shim↔RAM ; à batcher par bloc.
3. **Parité numérique bf16** : figer l'ordre des accumulations dans les tests,
   sinon faux positifs.
4. **RNG** : `torch.randn` n'est pas trivial à reproduire en C++ ; soit on
   implémente Philox, soit on accepte un seed FLM maison (la parité pixel ne
   tient alors qu'en injectant les latents init du golden test).
5. **Environnement** : tout ce qui touche l'NPU exige Linux + XRT + AVX-512 sur
   machine Ryzen AI (Strix Halo). Le dev Mac = code + tests CPU uniquement.

## 4. Commandes de démarrage (sur la machine cible)

```bash
# build engines
bash flm-dev-kit/FLM_DLL/build.sh
# conversion poids (une fois l'extension du converter écrite)
python flm-dev-kit/FLM_Q4NX_Converter/convert.py --dit flux-2-klein-4b.safetensors ...
# serveur
flm serve --model flux2-klein:4b
curl -s localhost:10000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"flux2-klein:4b","prompt":"a red fox in snow","size":"512x512","n":1,"response_format":"b64_json"}'
```
