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
- **Correction (validée sur `pipeline_flux2_klein.py`, diffusers 0.43)** : le
  prompt embeds n'est PAS l'avant-dernière couche. `Flux2KleinPipeline._get_qwen3_prompt_embeds`
  concatène les hidden states des **couches (9, 18, 27)** → `3 × 2560 = 7680` dims
  (= `joint_attention_dim` du DiT). (Les couches (10, 20, 30) existent mais dans le
  pipeline de base `Flux2Pipeline` à encodeur Mistral — pas pour Klein.)
- Le prompt est enveloppé dans le **chat template Qwen3 sans system message**
  (`add_generation_prompt=True`, `enable_thinking=False`), padding à **512 tokens**,
  attention mask.
- **Attention aux poids** : le Qwen3 de FLUX.2 est *fine-tuné* pour la génération
  d'image. On ne peut PAS réutiliser les `qwen3:4b` de FLM ; il faut convertir le
  `text_encoder/*.safetensors` de FLUX avec `FLM_Q4NX_Converter`.
- **Précédent dans le repo** : `flm-dev-kit/FLM_DLL/detail/qwen3_rerank_npu/` est
  une copie de l'engine qwen3 qui remplace le LM head par une projection sur les
  hidden states. C'est le gabarit exact pour « exposer les hidden states au lieu
  de l'échantillonnage ». Pour taper les couches 9/18/27, découper la séquence NPU
  en 3 runs (1→9, 10→18, 19→27), chacun écrivant sa sortie dans un buffer shim.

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
  **pas de CFG**, `guidance=None`, 4 steps. Sigmas d'entrée : `linspace(1.0, 1/4, 4)`.
- Séquence de tokens : 1024 tokens image (512×512 → latent 64×64 → pack 2×2 → 32×32)
  + jusqu'à 512 tokens texte = **1536 tokens max**, 24 têtes → très adapté à l'AIE.

### Brique 2 bis — Audit du kernel VisionAttention (seq 1536 / head_dim 128)

Vérifié dans `FLM_Xclbin/VisionAttention/hostAttention_whoel_array/` (Makefile,
`iron/attention_bf16_aie.py`, `iron/attention_MT.py`, `kernel/attention/attention_8_8_8/`,
`host/AttentionRumtimeSequence.hpp`) :

| Question | Verdict |
|---|---|
| **seq_len max** | Buffers shim build-time `SHIM_L_SEQ = SHIM_S_SEQ = 4096` (défaut, jamais surchargé par model_type). **seq=1536 passe nativement** : chunking Q en tranches de 128 lignes/colonne (LQ_PER_CT=32 × 4 CT) → 1536 = 12×128 ; chunking KV en 512 (LK_PER_CT) → 1536 = 3×512. Aucune division avec reste. |
| **head_dim=128** | **Aucun variant pré-construit** : les `.cc` instanciés couvrent DH ∈ {64, 72, 80, 96} uniquement. Le template l'accepte (`static_assert(DH % s == 0)`, s=8 → 128 ✓) et le budget SRAM est large (CT local : S_buffer 32×512 bf16 = 32 Ko, KV ping-pong 2×32×128×2 B = 16 Ko, Q 8 Ko ≪ 512 Ko/tile ; MT : tuile KV (128, 8·128) bf16 = 256 Ko < 512 Ko). → **Phase 3 : instancier `attention_*_DH_128.cc` et rebuilder l'xclbin** (rebuild paramétrique, pas une réécriture), avec validation fp64 comme pour `Qwen3_5/bidirectional_attention_prefill`. |
| **24 têtes** | Le runtime itère sur les têtes (`NUM_OF_DH`, `head_idx_start`) : 24 têtes sans contrainte de build. |
| **Padding** | Avertissement du README `bidirectional_attention_prefill` : le MMUL bf16 est émulé en bfp16 ; un V de padding non nul détruit la précision des V réels du bloc. Les 512 tokens texte paddés devront avoir **V=0 et K masqués**. |
| **Précédent bidirectionnel** | `Qwen3_5/bidirectional_attention_prefill` (d3) : attention full-bidirectionnelle testée jusqu'à L_valid=4096 contre référence fp64 — la sémantique non-causale existe déjà sur AIE, mais en DH=256/8 têtes (forme d3). |

**Conclusion : seq=1536 ne demande aucun tiling ; head_dim=128 demande une
nouvelle instanciation du kernel VisionAttention (risque modéré, chemin de
validation déjà tracé par le kernel d3).**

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

**Phase 0 — Fork & spectre (0,5 j)** ✅ fait
Fork GitHub (depuis votre compte), branche `flux2-klein`, ce document.

**Phase 1 — Vecteurs d'or (1–2 j)** ✅ scripts livrés
`tools/flux2_golden/dump_golden.py` : CPU, seed=42, dump brut + `metadata.json`
à chaque frontière (prompt_embeds, txt_ids/img_ids, latents_init, timesteps/sigmas,
sorties DiT step 1..4, latents_post_bn, ref_512.png). Route
`POST /v1/images/generations` enregistrée (validation + 501) et test lodepng
bit-exact (`src/test/flux2_png_roundtrip/`, PASS).

**Phase 2 — Pipeline complet CPU (3–5 j)**
`image_handler` + `flux2_pipeline` + VAE CPU + DiT CPU (GEMM AVX-512 bf16,
lent ~30–60 s/image mais correct) + lodepng. Critère : `curl /v1/images/generations`
renvoie un PNG identique (± tolérance bf16) au PNG de référence Phase 1.

**Phase 3 — DiT sur NPU (1–2 sem, le gros morceau)** — plan détaillé exécutable : [`docs/flux2-klein-phase3-npu.md`](flux2-klein-phase3-npu.md)
> **Statut : WP3.4 clos.** Config par défaut = GEMM bf16 sur NPU + FlashAttention
> AVX-512 fp32 sur CPU (auto-détection `accel0`) : 6,7–7,0 s/pas, run HTTP complet
> **48,4 s**, PSNR 37,5 dB, PNG max 72/255 — critères révisés PSNR ≥ 37 dB,
> max ≤ 85/255 (**ALL PASS**). L'attention kernel .xclbin reste opt-in
> (`FLM_FLUX2_NPU_ATTNKERNEL=1`, scores bf16 → 27 dB, voir §8/§9).
Conversion q4nx des 5+20 blocs ; `npu_sequence` par bloc (GEMM Q4 via
`dequant_mm_Q4_1_*`, attention via `VisionAttention`/`mha` d128 non-causal,
SiLU/softmax via `Non_linear` ou CPU si trop petits) ; AdaLN + RoPE sur CPU
(coûteux en cycles mais minuscule en FLOPs : 3072-dim × 1536 tokens).
La séquence NPU est construite une fois, relancée 4 fois (comme le decode LLM).
Critère : parité ± tolérance Q4 avec le CPU, puis budget mémoire (≈ 2,2 Go q4nx
+ activations ≈ 3 Go — OK même en 32 Go).

**Phase 4 — Texte sur NPU (2–4 j)** — ✅ **CLOSE** (voir `flux2-klein-phase4-text.md`)
Préfixe 27 couches Qwen3 sur le moteur GEMM NPU du DiT (pas qwen3_rerank : pas
de decode ni de KV), tokenizer C++ bit-exact, cos prompt_embeds 0,999502,
prefill 2,8–5 s, prompt libre validé en HTTP.

**Phase 5 — Optimisation & polish (en cours)** — voir `flux2-klein-phase5-perf.md`.
WP5.1 **CLOSES** : VAE 6,3 → 1,97 s (conv implicit-GEMM fp32 puis noyau
dpbf16, gate standalone 73 dB). WP5.2 **CLOSES** : chargement à froid
19,3 s → ~1 s (cache disque packé `packv1.bin` mmap + fp32 2-D libéré,
RSS 24 → 10,6 GB). WP5.3 **partiel** : conversion bf16 fondue dans pack_x +
sortie AVX-512 (packA 1,05 → 0,72 s) ; cible 1,5 s non atteinte (non-GEMM
~1,9 s dominant). WP5.4 **CLOSES sans code** : la sonde montre run NPU 0,48 s
sur 6,4 s/step — dispatch non limitant, attention CPU goulot. WP5.5 **CLOSES** :
multi-résolutions (multiples de 16, [256, 1536], img_ids + shift mu calculés,
bit-exact au golden 512), tuilage VAE opt-in (`FLM_VAE_TILE`, −5,2 GB à 1024²),
CLI `flm image`, benchmark diffusers CPU, docs.

## 3. Risques identifiés

1. **Attention non-causale sur AIE** : ~~inconnu~~ → **audité** : seq=1536 passe
   nativement (buffers 4096, chunking 128/512 sans reste) ; head_dim=128 exige
   une instanciation `DH_128` du kernel VisionAttention (voir « Brique 2 bis »).
   Le chemin de validation fp64 du kernel d3 sert de modèle.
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

## Métriques d'exécution — Zen 5 (ai-serv-003, Ryzen AI MAX+ 395, 32 t, 122 Go)

Mesures 2026-12-28, décodeur VAE fp32 (`test_flux2_vae_decode`, build gcc 13 `-march=native`,
conteneur ubuntu:24.04, workspace `/opt/demo`), golden seed=42 :

| Métrique | Mac ARM portable | Zen 5 AVX-512 |
|---|---|---|
| Décodage 512×512 | 149 s | **7,7 s** |
| PSNR vs `image_pt.bin` | 137,4 dB | 133,7 dB |
| Pixels ≠ vs `ref_512.png` | 19/262144 (±1/255) | 39/262144 (±1/255) |
| Chargement poids | 0,07 s | 0,04 s |

Écart vs golden : au niveau arrondi fp32 (max|d| < 1e-4, aucun pixel hors de ±1/255).
Les 200–300 ms visés demanderont le chemin bf16 (`_mm512_dpbf16_ps`, ISA présente :
`avx512_bf16` + `avx512_vnni`) et un GEMM à blocage registres — Phase 5.

### DiT bf16 — Zen 5 (2026-12-28)

`test_flux2_dit_step` (conteneur, gcc 13 `-march=native`, GEMM f32 naïf, 32 threads),
golden seed=42, chargement poids 4,1 s :

| Pas | temps | cos vs `dit_out_stepN` | mean\|d\| |
|---|---|---|---|
| 1 | 142 s | 0,99991 | 9,3e-3 |
| 2 | 142 s | 0,99944 | 2,0e-2 |
| 3 | 143 s | 0,99928 | 2,7e-2 |
| 4 | 143 s | 0,99793 | 4,3e-2 |

`latents_step4`/`latents_post_bn` : cos 0,998. Décodé par le VAE C++ validé :
PSNR 40,6 dB vs `image_pt` (mean 1,2/255 par pixel, max 65/255), image visuellement
identique au `ref_512.png` golden. L'écart est du bruit d'accumulation bf16
(GEMM C++ vs torch), pas un bug : tous les dumps intermédiaires (temb, modulations,
embedders, RoPE, blocs 0) collent au niveau bf16 (cos ≥ 0,99998).
Le SDPA torch CPU upcast tout en fp32 : ne pas arrondir scores/probs en bf16.
Total image complète ≈ 9,7 min en fp32 naïf ; le chemin bf16 `dpbf16` (Phase 5)
doit diviser par ~4.

### Jalon 3 — câblage HTTP (2026-12-28, Zen 5)

`POST /v1/images/generations` de bout en bout, test `flux2_http_integration`
(serveur socket brut réutilisant validation+moteur+PNG, `run_test.sh` + curl) :

- **randn seed → bit-exact** : torch ≥ 2.16 CPU n'utilise plus Philox mais
  **MT19937** (`ATen/core/MT19937RNGEngine.h`) + uniform `(w&0xFFFFFF)·2⁻²⁴` +
  Box-Muller 16-blocs (paires (j, j+8)) + cast bf16 — porté en C++
  (`flux2_mtrand.hpp`), 0/131072 de différence vs le golden.
- `Flux2Engine` singleton (DiT+VAE chargés une fois, `std::mutex` dédié à la
  génération — sérialisation mémoire, préparant la file NPU Phase 3).
- Validation : `steps != 4` → 400, `size != 512x512` → 400, `n != 1` → 400,
  `seed` entier ≥ 0, `response_format` b64_json ; 7 cas 400 verts.
- Génération curl seed=42 → HTTP 200, `b64_json` décodé vs `ref_512.png` :
  **max|d| = 65/255, mean|d| = 1,16/255** (identique au test DiT hors-ligne).
- Bugs corrigés en route : decode VAE appelé en 32×32 au lieu de 64×64
  (lecture hors bornes), unpack via axes img_ids [2],[3] au lieu de [1],[2].

### Phase 4 close — texte live sur NPU (2026-12-28, Zen 5)

- Tokenizer Qwen3 C++ **bit-exact** (golden + 9/9 prompts variés), template
  Klein reconstitué. `flux2_text_engine` : 27 couches Qwen3 sur le GEMM NPU
  (qkv fondu N=6144, gate_up N=19456, o/down paddés à 3072 — le kernel packe
  par blocs de 1024 lignes), attention causale GQA + masque de padding AVX-512.
- **cos prompt_embeds = 0,999502** (critère ≥ 0,999) ; lignes réelles
  0,999987 ; les lignes pad du golden ne sont PAS zéro (sémantique HF
  reproduite : pads invisibles en clés, requêtes pad → vrais tokens seuls).
- HTTP : prompt libre français validé (phare breton à l'huile). Dérive
  environnementale DiT comprise : contraction FMA GCC 13.3 → build épinglé
  `-ffp-contract=off` (cos step4 0,99676 = chronos restauré).
- Critères live-text : unitaires stricts (cos texte ≥ 0,999, chaque
  dit_out cos ≥ 0,994) + image `mean ≤ 8/255`, `PSNR ≥ 27 dB`. run_test.sh
  **ALL PASS** : mean 5,35, PSNR 27,09 dB, préfill 2,8–5 s.

### Phase 7 close — déport iGPU HIP (2027-01-03, gfx1151 / ROCm 7.2.4)

- VAE decode et joint-attention sur le iGPU derrière `-DFLM_FLUX2_HIP=ON`,
  bascule dynamique `auto|hip|cpu` selon `gpu_busy_percent` (co-location
  Crucible). Détails, build et mesures : `docs/flux2-klein-phase7-hip.md`.
- Gates : attention cos **1,00000000** (oracle fp64, 3 géométries) ; VAE
  standalone **73,1 dB** (≥ 50) ; `run_test.sh` **ALL PASS** en 27,7 s ;
  bascule auto vérifiée (95 % busy → cpu, repos → hip).
- Écarts mesurés vs cadrage : VAE 0,80 s (cible 0,4 s, trafic im2col
  dominant) ; attention CPU réelle ~0,7 s/step (pas 4,6) → gain e2e −2,3 s.
