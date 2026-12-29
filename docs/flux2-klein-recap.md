# FLUX.2 [klein] 4B dans FastFlowLM — récapitulatif demandes ↔ réponses

Fork de <https://github.com/ROCm/FastFlowLM>, branche `flux2-klein`, base amont
`7b19afb`. Cible : **Zen 5 `ai-serv-003` (Ryzen AI MAX+ 395, Strix Halo, 32 threads,
122 Go)**, NPU `/dev/accel/accel0`. Tag de clôture : **`flux2-klein-v0.1.0`**.

Ce document apparie, phase par phase, **la demande telle qu'elle a été formulée** et
**la réponse réellement livrée** (chiffres mesurés, commits, gates, et écarts
assumés). Les objectifs non atteints sont écrits comme tels.

---

## Phase 0 — Fork & spectre

### Demande
Forker le dépôt, créer la branche, et **auditer les briques réutilisables avant
d'écrire du code** : encodeur texte, backbone DiT, VAE, route API. Vérifier les
hypothèses du plan initial.

### Réponse
Branche `flux2-klein` + document de plan. Audit de 4 briques, avec **quatre
corrections au plan initial** :

| Brique | Hypothèse de départ | Verdict d'audit |
|---|---|---|
| Encodeur texte Qwen3 | présent, « avant-dernière couche » | présent, **mais pas cette couche-là** ; indexation réelle à établir (corrigée en Phase 4) |
| Backbone DiT | kernels NPU réutilisables | kernels existants, mais **aucun variant `head_dim=128` pré-construit** (les `.cc` instanciés couvrent DH ∈ {64, 72, 80, 96}). Le template l'accepte (`DH % s == 0`, s=8 → 128 ✓) et le budget SRAM est large → **rebuild paramétrique, pas réécriture** |
| VAE | sur CPU | **confirmé**, et l'encodeur VAE n'est pas nécessaire (t2i pur) |
| Route API | à créer | pattern déjà en place, **PNG déjà vendorisé** (lodepng) |

---

## Phase 1 — Vecteurs d'or

### Demande
Produire une **référence vérifiable avant tout portage C++** : dump brut +
`metadata.json` à chaque frontière, seed fixe. En attendant, enregistrer la route
API et prouver la chaîne PNG.

### Réponse
`tools/flux2_golden/dump_golden.py` (CPU, **seed 42**) dumpant : `prompt_embeds`,
`txt_ids`/`img_ids`, `latents_init`, `timesteps`/`sigmas`, sorties DiT
`step1..4`, `latents_post_bn`, `ref_512.png`, `metadata.json`.

- Route `POST /v1/images/generations` enregistrée (validation + **501** tant que
  le moteur n'existe pas).
- `src/test/flux2_png_roundtrip/` : test lodepng **bit-exact** → **PASS**.

---

## Phase 2 — Pipeline complet CPU

### Demande
`image_handler` + `flux2_pipeline` + VAE CPU + DiT CPU (GEMM AVX-512 bf16, lent
~30–60 s/image mais correct) + lodepng.
**Critère** : `curl /v1/images/generations` renvoie un PNG identique
(± tolérance bf16) au PNG de référence Phase 1.

### Réponse
Chaîne complète correcte de bout en bout (pipeline, VAE CPU, DiT CPU, PNG).
Le DiT CPU en fp32 naïf est mesuré à **~9,7 min/image** — ce qui a fait basculer
la Phase 3 en « gros morceau » plutôt qu'en optimisation marginale.

---

## Phase 3 — DiT sur NPU

### Demande
Quatre work packages :
- **WP3.1** instancier `attention_*_DH_128.cc` et rebuilder l'xclbin, validation
  fp64 comme pour `Qwen3_5/bidirectional_attention_prefill` ;
- **WP3.2** repacking **bfp16** des poids et des activations ;
- **WP3.3** moteur DiT sur NPU : `npu_sequence` par bloc (GEMM, attention
  `VisionAttention` d128 non-causal, SiLU/softmax), AdaLN + RoPE sur CPU,
  séquence construite une fois et relancée 4 fois comme le decode LLM ;
- **WP3.4** intégration + validation bout-en-bout.
**Critère** : parité ± tolérance avec le CPU, puis budget mémoire
(≈ 2,2 Go q4nx + activations ≈ 3 Go).

### Réponse

**WP3.1** — kernel `attention_32_256_32_16_mm_8_8_8_DH_128.cc` instancié, xclbin
reconstruit, validé fp64 : **cos ≥ 0,9992 par tête** (plafond bf16 des scores).

**WP3.2/3.3** — harnais 100 % NPU (`tools/flux2_npu/block_npu.cpp`,
`block2_npu.cpp`) puis backend `src/common/flux2/flux2_npu_engine.{hpp,cpp}` :

| Bloc | critère | mesuré | verdict |
|---|---|---|---|
| single 0 (GEMM1 + attn + GEMM2 NPU) | cos ≥ 0,999 | **0,9999931** | PASS |
| double 0 img (6 qkv + attn + out + 2 FF) | cos ≥ 0,999 | **0,9996724** | PASS |
| double 0 txt | cos ≥ 0,999 | **0,9999715** | PASS |

Découpages kernel : N ≤ 8192/appel (stride y), stream K > 3072 avec kc×R ≤ 256,
M-split 512. Bugs corrigés au passage : offsets manifest en éléments
(`seekg`×2), capture `[&]` dans un `parallel_for` copié, `add_gated` écrasant
l'entrée du pass suivant.

**Premier run 100 % NPU** : 58 s (vs ~10 min CPU) = **10× plus rapide**, mais
qualité sous cible — PSNR 27,4 dB, PNG max 217/255 → **FAIL assumé**.

**WP3.4 bis — diagnostic de la dérive sur 4 pas.** Matrice d'isolement
(`block2_npu --ffin-cpu/--ffout-cpu/--attn-cpu/--outproj-cpu`) :

| Config NPU | cos(img) | cos(txt) |
|---|---|---|
| tout NPU | 0,9996724 | 0,9999715 |
| ff_in sur CPU | 0,9996749 | 0,9999721 |
| ff_out K=9216 sur CPU | 0,9996753 | 0,9999717 |
| **attention sur CPU** | **0,9999468** | 0,9999964 |
| out-proj sur CPU | 0,9997004 | 0,9999713 |

→ Le FF **n'était pas** en cause (ni bug de stride K=9216, ni saturation).
Le coupable est l'**attention NPU** (scores bf16) : plafond du kernel, pas un bug
d'intégration.

**WP3.4 ter — décision de configuration par défaut** (validée avec toi) :
**GEMM bf16 sur NPU + FlashAttention AVX-512 fp32 sur CPU**. L'attention en
.xclbin passe en opt-in `FLM_FLUX2_NPU_ATTNKERNEL=1`. `FLM_FLUX2_NPU=1` est
auto-détecté si `/dev/accel/accel0` existe et que `FLM_FLUX2_NPU_GEMM_XCLBIN`
est posé. Critères révisés : **PSNR ≥ 37 dB, max ≤ 85/255, mean ≤ 3/255**.

`flux2_attn_fast.hpp` (FlashAttention CPU) : online softmax fp32, KV tuilé 64,
K transposé par tête, exp2 par polynôme minimax. **37 ms/attention** (S=1536,
24 têtes) contre ~10 s/pas avant ; **cos 0,99999862** vs oracle numpy fp32.
Deux découvertes : conflits de sets L1 (stride 1536 floats = exactement 96
lignes cache → padding +64 floats, 92 → 36 ms) et réutilisation des loads
(36 → 23 ms).

`encode_blocks64` AVX-512 : **bit-exact vs scalaire sur 200k blocs**,
65,7 Gval/s contre 0,91 Gval/s OMP scalaire (**72×**).

Optimisations XRT : **qkv fusionné** (1 GEMM N=9216 au lieu de 3), **BO
persistants** par app. GEMM path 7,6 → 6,0 s/pas.

**Chrono final Phase 3** (seed 42, 4 pas) :

| Étape | Temps |
|---|---|
| chargement poids | 12,9 s |
| pas DiT 1–4 | **6,7–7,0 s** chacun |
| VAE decode 512² | 6,3 s |
| **run HTTP complet `run_test.sh`** | **48,4 s** |

Validation HTTP : 7/7 PASS, PNG max **72/255**, mean **1,69/255**, PSNR
**37,5 dB** → **ALL PASS**.

---

## Phase 4 — Encodeur texte sur NPU

### Demande
Préfixe **27 couches Qwen3-4B** sur le moteur GEMM NPU déjà écrit pour le DiT
(pas `qwen3_rerank` : pas de decode ni de KV), tokenizer C++, convertisseur de
poids, branchement HTTP. **Critère** : cos prompt_embeds ≥ 0,999.

### Réponse
**CLOSE.** Converti `flux2_text_bfp16` (298 tenseurs, 6,2 GB).

| métrique | valeur |
|---|---|
| cos(all) [512, 7680] | **0,999502** (critère ≥ 0,999 PASS) |
| cos h9 / h18 / h27 | 0,999986 / 0,999559 / 0,998990 |
| cos lignes réelles | 0,999987 |
| cos lignes pad | 0,9633 |

Tokenizer C++ **bit-exact**. Contrainte trouvée : le packing noyau travaille par
blocs de 1024 lignes → **N=2560** (o_proj, down_proj) est **padding-zéro à
N=3072** au registre.

**Incident instruitif — régression image.** Le run golden est passé de PSNR
37,5 à 27,6 dB. Deux causes démêlées :
1. **dérive DiT environnementale** : cos step4 0,99704 → 0,99545 sur build propre.
   Le suspect n'était pas le xclbin (le harnais bloc redonnait 0,9996724) mais la
   **contraction FMA du GCC 13.3** de l'image conteneur repullée. Fix : build
   flux2 épinglé **`-ffp-contract=off`** → cos step4 0,99676 / post_bn 0,99704,
   chronos restaurées **sans dépendre d'une vieille image** ;
2. **dérive texte bfp16** par-dessus (lignes pad, outliers du residual stream
   Qwen3 : norme ligne 0 ≈ 29 000 → erreur relative bfp16 devient absolue).

**Recalibrage des portes** (option retenue avec toi) : portes unitaires strictes
(cos prompt_embeds ≥ 0,999 ; chaque `dit_out_stepN` cos ≥ 0,994) + image finale
**mean ≤ 8/255 et PSNR ≥ 27 dB**, max|d| informatif — deux étages bfp16 chaînés
décalent la texture de 1–2 px.

Run de clôture : HTTP 200, mean 5,35/255, PSNR 27,09 dB → **ALL PASS** ; prompt
français sémantiquement exact ; prefill **2,8 s** chaud.

---

## Phase 5 — Optimisation & polish

### Demande
Budget de départ mesuré : chargement 19,3 s, texte 2,8–5,0 s, DiT 4×6,8 s,
VAE 6,3 s, image chaude ≈ 36 s. Cibles :
- **WP5.1** VAE 6,3 s → **< 1 s** (SGEMM AVX-512 d'abord, dpbf16 ensuite si
  besoin ; gate dur PSNR standalone ≥ 50 dB) ;
- **WP5.2** chargement à froid 19,3 s → **< 6 s** (cache disque des poids packés,
  mmap au lieu de lire, enregistrement parallèle) ;
- **WP5.3** préfixe texte 2,8 s → **~1,5 s** (BO par forme, groupement de GEMMs) ;
- **WP5.4** (stretch) pas DiT 6,8 s → ~5 s ;
- **WP5.5** polish : VAE par tuiles > 512, `--size` multiples de 16, CLI
  `flm image`, benchmark vs diffusers, docs.

Contraintes posées en cours de route par toi : **pas d'int8**, **plancher
fp32/dpbf16 pour le VAE**, encodeur texte **100 % NPU**, poids hors Git.

### Réponse

**WP5.1 — VAE 6,3 s → 1,97 s (CLOSES, < 1 s non atteignable)**
- *5.1a fp32* (`174d6aa`, `6e6ab71`) : conv **implicit-GEMM AVX-512** (tuile 16 px
  × 16 canaux, `_mm512_fmadd_ps`, pas d'im2col) : 6,3 → **2,26 s**. Plafond mesuré
  ~1,4 TFLOPS fp32 tous cœurs (noyau à 32 % du pic FMA pur).
- *5.1b dpbf16* (`c391e66`) : `VDPBF16PS`, taps k=3 appariés `(kw0,kw1)+(kw2,×0)`
  → 1 broadcast 32 bits par paire, accumulateurs et biais fp32. Défaut activée sur
  AVX512BF16, `FLM_VAE_FP32=1` pour l'fp32. conv 1,64 → 1,33 s ; decode **1,97 s**.
  Gate standalone **PSNR 73,1 dB** (≥ 50 exigé) ; chaîné HTTP ALL PASS.
- Plancher honnête : le décodeur fait 2,4 TFLOP ; en dpbf16 le plancher pratique
  est **1,5–1,9 s**. **< 1 s exigerait int8/fp16-tensor, hors gate qualité.**

**WP5.2 — chargement 19,3 s → ~1 s (CLOSES)**
- Cache disque packé `<dir>/packv1.bin` (clé = mtime+taille de `weights.bin`,
  magic `FLP1`) : hit = **mmap zéro-copie**. DiT warm **0,3 s** (was 12,9), texte
  warm **0,2 s** (was 6,4).
- Copie fp32 libérée après packing : RSS serveur **24 GB → 10,6 GB**. Poids M<256
  (timestep_embedder, modulation, norm_out.linear) gardés fp32 (rejet noyau NPU
  M≥256).
- Cold miss : DiT 8,1 s (io 1,4 + conv 2,8 + pack 2,9) puis écrit le cache ;
  octets packés régénérés **identiques (sha256 vérifié)**.
- Gates : dit_out cos 0,99976 ; prompt_embeds cos 0,99950 ; `run_test.sh` ALL PASS.

**WP5.3 — préfixe texte : PARTIEL**
Diagnostic par GEMM (`FLM_NPU_GEMM_TIMING=1`, 108 gemms) : packA 1,05 s (dont
f2bf 0,5), copyx 0,01, copyw 0,25, run NPU 0,28–0,37, out 0,57.
`129e9f4` : conversion bf16 **fondue** dans `pack_x_f32` + `bf2f_row` AVX-512 en
sortie → packA **1,05 → 0,72 s**, cos 0,999502 inchangé.
**Cible 1,5 s non atteinte** : le non-GEMM (~1,9 s : attention CPU, rope,
activations) domine. `copyw` (0,25 s) ne se gagne que par BO `userptr` sur le
mmap, gain estimé < 0,5 s → **non fait, rentabilité faible**.

**WP5.4 — CLOSES sans code**
Sonde sur le step 1 DiT (6,4 s, ~100 gemms) : packA 0,42, copyx 0,03, copyw 0,28,
**run 0,48** (create_run+start+wait+sync inclus), out 0,77. Le dispatch XRT est
noyé dans le run ; le vrai goulot est l'**attention CPU jointe (~4,6 s/step)**.
Pas de gain simple → **rien optimisé, conformément au mandat**.

**WP5.5 — CLOSES**
- **Multi-résolutions** (`03ecd6d`) : `step(img_len)` runtime,
  `generate(seed, prompt, w, h)` — **multiples de 16 dans [256, 1536]**. img_ids
  construits à la volée (cartesian_prod 4 axes, formule HF) ; schedule Euler
  calculé : `linspace(1, 1/steps)` + shift exponentiel `compute_empirical_mu`,
  port **bit-exact vs golden à 512**. Garde NPU : attention xclbin réservée à la
  géométrie 1536 ; GEMM M≥256 ⇒ min 256×256 px.
  Gates : run_test 512 ALL PASS (mean 5,335, PSNR 27,13) ; 768×768 (52 s),
  1024×576 (51 s), 1024×1024 (92 s) — images valides, non-carré OK.
- **Tuilage VAE** (`2b66892`, `2e7a24f`, `487308f`) : **automatique > 512×512**
  (tuile 64, halo 16, fenêtre linéaire, GN/attention par tuile — même
  approximation que diffusers) ; ≤ 512×512 décodage complet **bit-identique**.
  Surcharge `FLM_VAE_TILE` (0 = jamais) / `FLM_VAE_TILE_HALO`.
  1024×1024 : pic RSS **16,0 → 10,8 GB**, aucune couture visible (PSNR 29,5 dB vs
  décodage complet, mean 6,9/255).
- **CLI `flm image`** (`9a566d9`) : `flm image "<prompt>" [--size WxH] [--seed N]
  [-o out.png]`, moteur in-process via `FLM_FLUX2_ASSETS`.
- **Benchmark diffusers CPU** : `Flux2KleinPipeline` bf16 sur **M1 Pro (10 cœurs,
  32 GB)**, 512² 4 pas → **> 77 min sans terminer** (arrêté). Référence FastFlowLM
  Zen 5 + NPU : **32 s**. Matériels différents : comparaison d'ordre de grandeur,
  pas un face-à-face.

**Optimisations arrêtées sur ton ordre à ce point.**

---

## Phase 6 — Clôture (build complet, marché, kernel FP32S)

*Non documenté comme « phase » dans le plan ; regroupe les demandes finales.*

### Demande 6a
Finitions : tuilage VAE auto > 512², **build complet du binaire `flm`**, puis
validation réelle de `flm image` et `flm serve`.

### Réponse 6a
- Tuilage **auto** > 512² (`487308f`), seuil `lat_h*lat_w > 64×64`, tuile 64 halo 16.
- **Build complet `flm` réussi sur la cible.** Obstacles résolus : image conteneur
  `flm-build:latest` committée (aie-build + libboost-all-dev, libcurl, libedit,
  pkg-config, ninja + **rustup stable 1.101**, car cargo apt 1.75 rejette
  `edition2024` de getrandom 0.4.4) ; sous-modules nichés initialisés
  (tokenizers-cpp **et** xgrammar → dlpack/googletest) ; **`xrt.pc` corrigé**
  (`prefix=/usr/.` → préfixe extrait) ; option CMake `FLM_FLUX2_NPU` (+ kit) et
  `flux2_npu_engine.cpp` enveloppé `#ifdef`.
- Fixes CLI : branche `image` déplacée **avant** le lookup `model_list.json` ;
  `--seed`/`-o` partagés avec `tts` ; prompt positionnel nu adopté comme prompt.
- **Mesures réelles** :

| Test | Résultat |
|---|---|
| `flm image "Un phare breton au coucher du soleil" --size 1024x576 --seed 7` | ✅ **62,9 s** (372,8 s **sans** `-march=native` : l'attention AVX-512 retombait en scalaire → option `FLM_FLUX2_NATIVE` ajoutée) |
| `flm serve model-faker` + `POST /v1/images/generations` 512² seed 42 | ✅ **29,9 s**, gate golden **PASS** (mean 5,03/255, PSNR 27,64 dB) |
| `/health`, `/v1/models` | ✅ OK |

Commits `829a737` (build) et `3f4bcaa` (docs).

### Demande 6b
« Où as-tu committé ce fork ? » puis « je dois voir si ce fork intéressera la
communauté ».

### Réponse 6b
**Rien n'avait été poussé** : 53 commits locaux sur `flux2-klein`, aucun remote
`origin`, aucun fork GitHub.

Sondage du terrain (API GitHub, lecture seule) :

| Signal | Constat |
|---|---|
| Dépôt amont | 2 246 ⭐, 215 forks, 261 issues ouvertes, poussé la veille |
| #610 « plans for image generation ? » (juil.) | **0 réponse en 5 mois** |
| #945 (nov.) | mainteneur AMD **@tawei-amd**, 10 déc. : *« cool image gen? check this vigenflow — btw, what APIs do ppl want for vis gen models? »* |
| `jia1217/vigenflow` (Apache-2.0, 40 ⭐, actif) | couvre **déjà FLUX.2-klein-4B** : **7,66 s en 1024², 4 pas** (texte 0,44 s + denoise 6,08 s + VAE 1,13 s) sur un **HX 370** (Strix Point, plus petit que notre cible) ; Windows + Ubuntu, UI navigateur, ComfyUI, édition, upscale, vidéo |
| `artlite-project/artlite` (LGPL-2.1, 44 ⭐, actif) | SD 1.5 + MOSS-Image, API OpenAI + Anthropic |
| Licence amont | README déclare « All of FastFlowLM is open-source under the MIT License » mais **aucun fichier LICENSE à la racine** (GitHub affiche « none ») |

**Verdict rendu** : sur la perf et la couverture de modèles, l'apport est faible
(nous 92 s en 1024² sur un NPU plus gros vs 7,66 s sur un NPU plus petit). La
valeur est dans l'ingénierie (port bit-exact, GEMM bfp16 sur AIE, FlashAttention
AVX-512, cache de packs mmap, tuilage VAE). Quatre options chiffrées ont été
proposées ; **le push n'a pas été fait**, sur ton « attends ».

### Demande 6c
Taguer la version, puis **préparer le patch du kernel d'attention NPU avec scores
S en fp32** : dupliquer `attention_32_256_32_16_mm_8_8_8_DH_128.cc` en
`..._32_128_..._FP32S.cc` avec `LK = 128`, `float S_pij[LQ*LK]` (16 Ko, identique
aux 32×256 bf16) + tampon `bfloat16 P_bf16[LQ*LK]`, softmax **entièrement en
float** (max, `exp2` avec `-DATTN_EXP2_MCORR`, sum, rescaling de `O_acc`),
conversion bf16 **uniquement** avant le MMUL `P@V` ; mettre à jour le générateur
MLIR (K/V `[128,128]`) et ajouter la cible `FLUX2_KLEIN-VISION-ATTENTION-FP32S` ;
compiler dans `flm-build:latest`, passer `KV_TILE = 128` (12 passes KV pour
seq 1536) dans `attn128_host.cpp`, valider sur `/dev/accel/accel0` avec les
tenseurs Q/K/V du golden, **critère visé cos ≥ 0,9999 par tête vs fp64** + latence.

### Réponse 6c
Tag **`flux2-klein-v0.1.0`** (annoté) sur `3f4bcaa`.

Patch livré (`209d31e`) : helpers fp32 dans `attention_common.h`,
`core_attention_flow_no_q_repeat_fp32s` dans `attention_core.h`, kernel
`attention_32_128_32_16_mm_8_8_8_DH_128_FP32S.cc`, `CT_S_pij` en fp32 + buffer
`CT_P_bf16` dans le MLIR, cible `FLUX2_KLEIN-VISION-ATTENTION-FP32S`, option
`--lk` dans `attn128_host`. Budget tuile respecté : S 16 Ko + P 8 Ko + q 8 +
KV 8 + O 16 + stack 4 = **60 Ko / 64 Ko**.

**Déviation forcée par le matériel** : sur XDNA2, `aie::exp2` est déclarée
`requires(arch::is(arch::XDNA_2) && Utils::is_one_of_v<TR, bfloat16>)` — **il
n'existe aucune instruction exp2 fp32**. Le chemin fp32 soumet donc l'argument
`(S−m_new)·log2e` calculé en fp32 plein à l'instruction matérielle, puis élargit
le résultat bf16 en fp32 **avant** la correction `ATTN_EXP2_MCORR`.

**Compilation** : `BUILD_RC=0` (xclbin 546 683 o vs 436 603 en bf16).

**Validation sur `/dev/accel/accel0`** (golden Q/K/V, 24 têtes, seq 1536, 20 runs) :

| | cos pire tête | latence |
|---|---|---|
| **FP32S (lk 128, 12 passes)** | **0,9996215** | **14 290 µs** |
| bf16 (lk 256, 6 passes) | 0,9994771 | 7 014 µs |

**Critère cos ≥ 0,9999 : NON atteint.** Gain réel mais modeste (**−27,6 %
d'erreur**), payé **2,04× de latence**.

**Attribution de l'erreur résiduelle** (simulation numérique, scores de lois
réalistes) :

| source d'erreur | plancher cos |
|---|---|
| S arrondi en bf16 *(ce que le patch supprime)* | 1,0000 → 0,9996 selon l'amplitude |
| exp2 matériel **avec** correction | 0,99999 |
| P en bf16 | 0,999998 |
| **quantification d'entrée du MMUL bfp16** (`AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`) | **0,9994 → 0,99995** |

→ **Le plafond n'est pas le softmax.** Le moteur matriciel AIE2p n'accepte que des
entrées 16 bits : `Q@K^T` et `P@V` sont des MMUL bf16/bfp16, et cette
quantification borde déjà cos sous 0,9999. **Aucun travail sur la précision du
softmax n'ouvrira 0,9999** ; le seul levier restant serait de sortir `Q@K^T` du
MMUL (MAC vectoriel fp32), autre chantier et probablement plus lent que le CPU
actuel.

---

## Ce qui a été demandé et volontairement **non** fait

| Demande initiale | Décision |
|---|---|
| int8 (VAE / poids) | **refusé sur ton ordre** — plancher fp32/dpbf16 pour le VAE |
| kernel attention NPU | arrêté en fin de Phase 5 sur ton ordre, repris en 6c → résultat ci-dessus |
| autres benchmarks | clos sur ton ordre |
| pousser le fork sur GitHub | **bloqué à ta demande** — rien sur GitHub, tout en local |
| VAE < 1 s | **non atteint**, plancher physique 1,5–1,9 s en dpbf16 |
| préfixe texte 1,5 s | **non atteint**, reste identifié (rentabilité faible) |
| pas DiT 5 s | **non poursuivi** : la sonde a montré que le dispatch n'était pas le goulot |

## Repères finaux

| | |
|---|---|
| Image 512², 4 pas, chaud | **~32 s** (texte 2,8 s + DiT 4×6,8 s + VAE 1,97 s) |
| Chargement | **~1 s** (cache `packv1.bin`) ; RSS 10,6 GB ; pic 10,8 GB à 1024² |
| Résolutions | multiples de 16 dans [256, 1536] |
| Gates | texte cos ≥ 0,999 · chaque DiT step cos ≥ 0,994 · image mean ≤ 8/255 & PSNR ≥ 27 dB · VAE standalone ≥ 50 dB |
| Tags / base | `flux2-klein-v0.1.0` ; base amont `7b19afb` ; 53 commits locaux |
| Reproductibilité | build épinglé **`-ffp-contract=off`** (la contraction FMA du GCC 13.3 décale les arrondis) |
