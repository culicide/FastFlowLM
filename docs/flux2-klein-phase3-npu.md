# Phase 3 — DiT flux2-klein sur NPU XDNA 2 (plan détaillé)

Objectif : exécuter les 4 pas Euler du DiT (5 double + 20 single blocs) sur le
NPU XDNA 2 de la cible (Ryzen AI MAX+ 395), en gardant la parité bf16 avec le
golden (cos ≥ 0,998/pas, PNG final ≤ 80/255 max). Cible de performance :
≤ 5 s/pas (vs 142 s CPU fp32), image complète < 1 min.

Ancrage : audit « Brique 2 bis » de `docs/flux2-klein-plan.md` (seq 1536
native, shim 4096, chunking Q/KV, V padding nul) — ce document le rend
exécutable.

## 0. Prérequis bloquants (avant toute écriture de kernel)

| # | Prérequis | État | Action |
|---|---|---|---|
| P0 | Accès `/dev/accel/accel0` pour `demo` | **refusé** (`crw-rw---- root:render`) | Demander à l'admin : `usermod -aG render demo` (ou ACL `setfacl -m u:demo:rw /dev/accel/accel0`). Sans cela, rien d'NPU n'est testable sur la cible. |
| P1 | RyzenAI SDK (runtime XRT userspace + `aiecc.py` + compiler AIE) dans le conteneur de build | absent (`/opt/xilinx` vide) | Installer le SDK AMD (installeur `.run` en espace utilisateur, ou conteneur `ghcr.io/amd/ryzenai-ai-stack`) ; vérifier `aiecc.py --version` et `xrt-smi examine`. |
| P2 | Conteneur docker avec `--device /dev/accel` | image `flux2-build` sans device | Lancer les tests NPU avec `docker run --device /dev/accel/accel0 -v /dev:/dev` (groupe docker déjà acquis). |
| P3 | Poids DiT convertis | ✅ `flux2_dit_bf16` (cible) | réutiliser `tools/flux2_weights/convert_weights.py`. |

## 1. WP3.1 — Instanciation `attention_*_DH_128.cc` (kernel VisionAttention)

**Contexte vérifié** (`flm-dev-kit/FLM_Xclbin/VisionAttention/`) :
- Les kernels sont des fichiers `.cc` auto-contenus dans
  `kernel/attention/attention_8_8_8/`, nommés
  `attention_{LQ_PER_CT}_{LK_PER_CT}_{LQ_internal}_{LK_V_internal}_mm_8_8_8_DH_{DH}[_LOW_PRECISION].cc`,
  chacun définissant `extern "C" attention_bf16(q, kv_ping, kv_pong, S, O, rtp, ping_pong)`
  avec `constexpr int DH` codé en dur ; le cœur paramétrique est
  `kernel/attention/attention_core.h` (`static_assert(DH % s == 0)` → 128 % 8 = 0 ✓).
- Le build xclbin est piloté par `hostAttention_whoel_array/Makefile`
  (variables `DH`, `LQ_PER_CT`, `LK_PER_CT`, `LQ_internal`, `lk_lv_internal`,
  `NUM_HEAD`, `SHIM_L_SEQ`, `SHIM_S_SEQ`, `NUM_OF_COLUMNS`, `LOW_PRECISION`,
  table `MODEL_TYPE`).

**Étapes** :
1. Créer les deux variantes par copie de `attention_64_512_32_16_mm_8_8_8_DH_64.cc`
   (+ `_LOW_PRECISION`) → `attention_64_512_32_16_mm_8_8_8_DH_128.cc` :
   `constexpr int DH = 128;` — tout le reste identique (LQ_internal=32,
   LK_V_internal=16, r=s=t=8). Vérifier au passage les buffers SRAM déclarés
   dans le `.cc` (S_buffer, ping/pong KV) passent l'étape de compilation
   (budget 512 Ko/tile largement dimensionné d'après l'audit : KV 2·32·128·2 B
   = 16 Ko, Q 8 Ko, S 32·512 bf16 = 32 Ko).
2. Ajouter l'entrée `FLUX2_KLEIN-VISION-ATTENTION` à la table `MODEL_TYPE` du
   Makefile : `r=s=t=8, DH=128, LQ_PER_CT=32, LK_PER_CT=512, LQ_internal=32,
   lk_lv_internal=16, NUM_HEAD=24, SHIM_L_SEQ=4096, SHIM_S_SEQ=4096,
   NUM_OF_COLUMNS=8, NUM_OF_CT_PER_COLUMN=4, CU_MODE=2, LOW_PRECISION=1`.
   Mapping seq 1536 : 1536/32 = 48 tuiles Q sur 32 CT → 2 passes (16 CT en
   pointe) ; KV 1536/512 = 3 passes — pas de reste, pas de shim spécial.
3. `make bitstream MODEL_TYPE=FLUX2_KLEIN-VISION-ATTENTION` (conteneur P1/P2) ;
   l'artefact xclbin est déposé dans le dépôt (hors Git, checksum dans le plan).
4. **Validation fp64** (protocole calqué sur `Qwen3_5/bidirectional_attention_prefill`) :
   driver python (pattern `hostAttention_whoel_array/iron/attention_bf16_aie.py`)
   avec Q/K/V bf16 [1536, 24, 128] générés depuis le golden réel (Q/K/V du bloc
   double 0 dumpés par `flux2_dit --debug-dir`), attention **non causale**,
   comparaison fp64 torch : **critère révisé (28/12, validé) : cos ≥ 0,9992 par
   tête vs fp64** — le plafond architectural du kernel est le stockage bf16 des
   scores S (`S_pij` bf16 par conception, commun à tous les modèles amont) :
   `tools/flux2_npu/err_budget.py` démontre qu'un kernel bf16-S parfait plafonne
   à 0,99925 sur ces données ; l'approximation exp2 est négligeable une fois
   `-DATTN_EXP2_MCORR` activé. Cas padding : séquence paddée → V=0 strict,
   vérifié en dur (lignes 1536..4095 remplies de garbage → jamais lues).
5. Mesurer le temps kernel pour (24 têtes, 1536², DH 128) → alimenter le budget
   performance (attention ≈ 0,7 TFLOP/pas).

**Livrables** : 2 `.cc`, entrée Makefile, driver `tools/flux2_npu/attn128_check.py`,
xclbin validé, métriques dans ce document.

**Résultats (28/12)** : kernels `attention_32_256_32_16_mm_8_8_8_DH_128[_LOW_PRECISION].cc`
(flux `no_q_repeat`, LQ=LQ_internal=32 — le flux `q_repeat` a un
`static_assert(LQ/LQ_internal>1)`) + entrée `FLUX2_KLEIN-VISION-ATTENTION`
(DH 128, LQ 32, **LK 256** : à DH 128 le buffer S par tile 32×512×2 B = 32 Ko
dépasse les 64 Ko de mémoire locale tile — LK 256 → 6 passes KV, S = 16 Ko,
total tile ≈ 54 Ko). Compilation via l'image `ghcr.io/rocm/fastflowlm/aie-build:latest`
(`-u 1002:1002`, `AIEOPT_DIR=/opt/mlir-aie/install`) : **xclbin généré**
(`hostAttention_whoel_array/build/xclbins/attention_bf16.xclbin`, 372 Ko).
Reste : validation numérique fp64 sur Q/K/V réels (driver attn128_check.py, à
faire avec `--device /dev/accel/accel0` — accès NPU vérifié OK groupe render).

**Validation matérielle (28/12, close)** — driver C++ `tools/flux2_npu/attn128_host.cpp`
(XRT 2.25 du PPA lemonade extrait sans sudo, boost 1.90 idem, exécution docker
`--ulimit memlock=-1 --device /dev/accel/accel0`) sur les Q/K/V bf16 réels du
bloc double 0 (dumps `05a/b/c`, référence fp64 sur les mêmes entrées) :
- latence appel complet (24 têtes, seq 1536, 6 passes KV, relire O incluse) :
  **best 7,0 ms / mean 7,4 ms** ;
- **cos par tête vs fp64 : 0,99948** (pire tête) ≥ 0,9992 → PASS (critère révisé) ;
- padding : garbage bf16 dans les lignes 1536..4095 des buffers K/V → aucune
  contamination : les 6 passes KV ne lisent jamais au-delà de S ;
- `-DATTN_EXP2_MCORR` : +0,0002 de cos mesuré sur NPU ; LOW_PRECISION 0/1 sans
  effet mesurable (resté à 1, parité avec les autres MODEL_TYPE).

## 2. WP3.2 — Repacking bfp16 des poids (et activations)

**Contexte** : l'MMUL AIE2 n'a pas de chemin bf16 natif ; il évalue le bf16 en
**bfp16** (bloc de 8 : mantisse 8 bits + exposant partagé). Un poids bf16
chargé brut dans un MMUL sans repacking blocké = erreur de layout (et perte de
précision si l'exposant partagé est mal choisi).

**Étapes** :
1. Étendre `tools/flux2_weights/convert_weights.py` avec `--dtype bfp16` :
   pour chaque Linear `[out, in]` : découpage en blocs de 8 le long de K,
   exposant partagé = max(exposants du bloc) (RNE), mantisses 8 bits ; layout
   entrelacé exigé par `attention_core.h`/les kernels GEMM AIE (K-majeur,
   blocs 8 alignés sur r/s/t). Émettre `manifest.json` avec `dtype: bfp16`.
2. **Étude d'impact précision hors-ligne** (Mac, numpy) : GEMM simulé
   bfp16(bloc 8) vs bf16 torch sur les 122 GEMM du DiT : exiger
   cos ≥ 0,9999/pas en réinjectant dans le pipeline CPU (le dump `--debug-dir`
   sert d'oracle). Si dérive > tolérance : envisager le blocage par 4 ou le
   scaling par ligne (QAT-lite) — décision documentée ici.
3. Port C++ du repacker dans `tools/flux2_weights/repack_bfp16.cpp` (ou python,
   si le temps de conversion reste < 5 min) + test unitaire contre la référence
   numpy.
4. Les activations (sorties de GEMM → entrées du suivant) restent bf16-grid
   côté CPU ; la frontière CPU↔NPU convertit en bfp16 à l'écriture des buffers
   shim (coût négligeable, vectorisable AVX-512).

**Livrables** : convertisseur étendu, étude précision chiffrée, test unitaire.

**Résultats (Zen 5, 28/12)** — simulation C++ dans `flux2_dit.cpp`
(`FLM_FLUX2_BFP16=1` : poids quantifiés au chargement + activations quantifiées
à la consommation de chaque GEMM linéaire **et** des GEMM d'attention QK/PV ;
blocs de 8 le long de K, exposant partagé E=max floor(log2|x|), grille
MX-BF16 = multiples de 2^(E-7), clamp ±255 ; `FLM_FLUX2_BFP16_KEEP_IO=1`
garde img_in/txt_in/final_layer en bf16 CPU) :

| Config | cos dit_out pas 1 | cos dit_out pas 4 | cos latents_post_bn |
|---|---|---|---|
| bf16 baseline | 0,99991 | 0,99793 | 0,998 |
| A : bfp16 partout | 0,99982 | 0,99753 | **0,99775** |
| B : bfp16 + img_in/txt_in/final_layer CPU | 0,99985 | 0,99737 | 0,99761 |

Image décodée (config B, VAE fp32) : PSNR 37,8 dB vs image_pt, max 140/255
localisé, visuellement identique au ref_512.png. **Conclusion : le bfp16
bloc-8 suffit ; garder l'IO sur CPU n'apporte rien (dans le bruit) → tous les
GEMM peuvent aller sur NPU. Pas besoin de repli bloc 4/scaling.** Le convertisseur
`--dtype bfp16` quantifie sur la même grille (valeurs exactes en bf16, stockées
en bf16 ; le layout packed int8+exposant est un sujet WP3.3).

## 3. WP3.3 — Moteur DiT sur NPU (graphe par bloc, exécution 4×)

**Découpage op par op** (FLOPs ≈ 100 % GEMM+attention sur NPU ; le reste CPU) :

| Op | Lieu | Justification |
|---|---|---|
| QKV/out projections, FFN SwiGLU (GEMM) | NPU (MMUL bfp16) | 95 % des FLOPs |
| Attention conjointe [txt 512 \| img 1024] | NPU (kernel WP3.1) | 0,7 TFLOP/pas |
| QK-RMSNorm + RoPE 4 axes | CPU (déjà écrit, `flux2_dit.cpp`) | 1536×3072 élémentaire, minuscule |
| Modulations AdaLN (chunk 6/3), SwiGLU élémentaire, additions résiduelles | CPU | bf16-grid déjà validé |
| Philox/MT19937, Euler, BN denorm, unpatchify | CPU (déjà écrit) | bit-exact golden |
| VAE | CPU (7,7 s, Phase 5 pour dpbf16) | hors périmètre Phase 3 |

**Étapes** :
1. Abstraction backend : extraire l'interface `DitBackend` (CPU existant, NPU à
   venir) dans `flux2_dit.hpp` ; `Flux2Engine` choisit via `FLM_FLUX2_BACKEND=cpu|npu`.
2. Graphes RyzenAI MLIR par type de bloc (double ×1 représentatif, single ×1),
   pattern des engines `FLM_DLL` (`qwen3_rerank_npu`) : poids bfp16 inline,
   entrées activations bf16 via shim, sortie bf16. Compilation offline
   (`build_flux2_klein.sh`), artefacts versionnés hors Git.
3. Orchestration : `flux2_engine.cpp` appelle le backend NPU pour GEMM+attention
   de chaque bloc ; **la mutex du singleton (jalon 3) est la file d'attente NPU**.
   Peser le coût shim↔RAM par bloc (≈ 1536·3072·2 B × 3 entrées/sorties) ; si
   dominant, fusionner les petits ops dans le graphe (MLIR elementwise).
4. Streaming poids : 6,5 Go bf16 → bfp16 ≈ 6,5 Go ; vérifier le débit shim
   (objectif : chargement séquentiel par bloc < 100 ms/bloc, sinon précharger
   les poids des 25 blocs en RAM et recharger le graphe par type seulement).
5. Jalon intermédiaire : **un bloc single complet NPU** (QKV → attn → out →
   résidus + FFN) ; **critère révisé (28/12, validé) : cos ≥ 0,999 vs CPU
   bfp16** (le CPU bfp16 est la référence de parité numérique du pipeline NPU,
   cf. étude WP3.2 ; exiger 0,9999 vs golden bf16 est impossible puisque le
   bfp16 CPU lui-même est à 0,99775 du golden). Invariant de padding à tenir
   entre les GEMM et l'attention : les lignes au-delà de la séquence réelle
   (1536..4095 des buffers shim) doivent avoir **V strictement nul** — vérifié
   en dur côté attention (jamais lues) ; le harnais bloc doit les zéroter.

**Livrables** : backend NPU branché, 2 graphes compilés, jalon 1-bloc vert.

**Résultats (28/12) — jalon 1-bloc VERT (hybride)** : convertisseur `--dtype
bfp16` livré (169 tenseurs, 7,75 Go ; gains de norm 1-D laissés bf16 exact) ;
hook `FLM_FLUX2_NPU_ATTN` dans le DiT (bloc single 0 : attention sur
l'xclbin NPU, GEMM encore CPU bfp16) ; padding shim en V=0 strict (`--padzero`).
- **cos(bloc bfp16-CPU, bloc avec attention NPU) = 0,9999940 ≥ 0,999 → PASS** ;
- cos(bloc NPU, baseline bf16) = 0,9999061 vs cos(bloc bfp16-CPU, bf16) =
  0,9999108 : l'attention NPU n'ajoute presque rien au bruit de quantification ;
- latence attention : 11 ms cold / 7 ms warm (appel complet 24 têtes) ;
- step complet avec attention NPU : cos step1 = 0,9998209 (vs 0,9998432 CPU).

**GEMM sur NPU** : le dépôt contient `FLM_Xclbin/bfp16_gemm`, GEMM bfp16
ebs8 32 cœurs (`Y = act(X·Wᵀ+b)`, K%128=0, N%1024=0, SwiGLU fusionné `GLU=1`,
17–20 TFLOPS mesurés HX370) — exactement les sémantiques MMUL visées.
Build npu2 réussi (`build/xclbins/gemm.xclbin`, 212 Ko) et **validé bit-exact
sur l'accel0 sur les trois classes de formes du bloc single** (test
`host/host.cpp` auto-vérifié, operands aléatoires vs fp32 des operands packés) :
- out_proj 1536×3072×3072 : PASSED, **1,53 ms → 18,9 TFLOPS** ;
- qkv_mlp N=27648 : découpage N≤8192/call (stride y), 1536×3072×8192 PASSED ;
- to_out K=12288 : découpage M≤512/call + stream, 512×12288×3072 PASSED.

Budget bloc single estimé sur NPU : qkv_mlp ≈ 14 ms + out 1,5 ms + to_out ≈ 6 ms
+ attention 7 ms ≈ **28 ms/bloc** (vs ≈ 150 ms CPU) → step DiT ≈ 0,8 s,
4 steps ≈ 3,2 s. Intégration par `host/seq_gen.hpp` (`call_t`, pattern engines
`gemma4e_npu`/`cohere_asr`, pack poids `host/pack_bfp16.hpp`) = prochaine
itération du backend.

## 4. WP3.4 — Intégration et validation bout-en-bout

1. `test_flux2_dit_step --backend npu` : 4 pas vs golden, critères identiques
   au CPU (cos/pas ≥ 0,998, cos post_bn ≥ 0,998).
2. `run_test.sh` (harness HTTP du jalon 3) avec `FLM_FLUX2_BACKEND=npu` :
   PNG vs `ref_512.png` max ≤ 80/255, mean ≤ 3/255.
3. Budget perf : temps/pas mesuré (attention kernel + GEMM + overhead shim),
   tableau dans ce document ; comparer à l'objectif ≤ 5 s/pas.
4. Bascule : le backend NPU devient la défaut si et seulement si 1–3 sont verts
   deux runs consécutifs.

## 5. Risques et mitigation

| Risque | Impact | Mitigation |
|---|---|---|
| Accès `/dev/accel` refusé à `demo` | bloquant total | P0 — demande admin (groupe `render`) |
| SDK RyzenAI indisponible en non-root | bloquant build xclbin | conteneur officiel AMD ; sinon poste admin pour `aiecc` |
| bfp16 trop juste vs bf16 (WP3.2) | parité perdue | étude chiffrée avant intégration ; repli bloc 4 / scaling |
| DH=128 hors budget SRAM d'un CT | bloquant kernel | audit dit OK ; sinon LK_V_internal=8 (2× ping/pong) |
| Overhead shim par bloc > calcul | perf ratée | fusion MLIR des petits ops, batch par bloc, DMA double-buffer |
| 6,5 Go poids | RAM/bandwidth | streaming par bloc + préchargement sélectif |

## 6. Ordre d'exécution et effort estimé

1. **Semaine 1** : P0/P1 (admin + SDK) → WP3.1 (kernel DH_128 + xclbin + fp64)
   → WP3.2 (repack + étude précision) en parallèle (ne dépend pas du NPU).
2. **Semaine 2** : WP3.3 (1 bloc → 25 blocs) → WP3.4 (bout-en-bout + perf).
3. Repli si P0/P1 bloque > 1 semaine : WP3.2 seul (indépendant, utile Phase 5
   dpbf16 CPU) et WP3.1 compilable hors cible (aiecc sur poste dev Linux).

Critère global Phase 3 : `curl seed=42` → PNG ≤ 80/255 max en < 60 s sur Zen 5.

## 7. Jalons WP3.3 / WP3.4 (2026-08-02)

### 7.1 Harnais de bloc 100 % NPU (`tools/flux2_npu/`)

`block_npu.cpp` (bloc single 0) et `block2_npu.cpp` (bloc double 0) exécutent
toute la math du bloc sur le NPU : GEMM via `bfp16_gemm.xclbin` (découpage
N≤8192/call pour le stride y, stream K>3072 avec kc×R≤256, M-split 512),
attention via `attention_bf16.xclbin` avec invariant V=0 strict sur les lignes
paddées 1536..4095. Helpers partagés dans `flux2_npu_common.hpp`.

Résultats (vs run CPU bfp16 de référence, dumps `blk_ref`) :

| Bloc | critère | mesuré | verdict |
|---|---|---|---|
| single 0 (GEMM1+attn+GEMM2 NPU) | cos ≥ 0,999 | **0,9999931** | PASS |
| double 0 img (6 qkv+attn+out+2 FF NPU) | cos ≥ 0,999 | **0,9996724** | PASS |
| double 0 txt | cos ≥ 0,999 | **0,9999715** | PASS |

Latence warm bloc double : pre 7 ms + qkv 138 ms + attn 61 ms + out 61 ms +
FF 283 ms ≈ 450 ms (overhead CPU de packing/assembly inclus ; le GEMM seul
vaut ~1,5 ms par 3072³). Bugs corrigés au passage : offsets manifest en
éléments (seekg×2), capture `[&]` de la variable de boucle dans un
`parallel_for` copié, `add_gated` écrasant l'entrée du pass suivant.

### 7.2 Backend NPU du DiT (`src/common/flux2/flux2_npu_engine.{hpp,cpp}`)

Moteur activé par `FLM_FLUX2_NPU=1` (+ chemins xclbin dans
`FLM_FLUX2_NPU_GEMM_XCLBIN`/`FLM_FLUX2_NPU_ATTN_XCLBIN`). Accroches dans
`flux2_dit.cpp` : `linear_f` tente le NPU (poids pré-packés au chargement,
indexés par pointeur ; repli CPU si N%1024≠0, K%128≠0 ou M<256 — proj_out,
timestep et norm_out restent CPU) ; `joint_attention` tente le NPU (S=1536).
Build : `-DFLUX2_NPU=ON -DFLUX2_XRT_ROOT=<root> -DFLUX2_KIT=<FLM_Xclbin>`.

Run complet 4 pas (`test_flux2_dit_step`, seed 42, bfp16+npu) :

| étape | cos dit_out | cos latents | temps/pas |
|---|---|---|---|
| 1 | 0,99867 | 0,9999946 | 9,3 s |
| 2 | 0,99134 | 0,9999222 | 9,2 s |
| 3 | 0,98692 | 0,9990292 | 8,7 s |
| 4 | 0,97881 | 0,9794509 | 8,5 s |

post_bn cos = 0,97951. VAE CPU (6,4 s) : **PSNR 27,4 dB**, max|d| = 0,85
(échelle 0..1). Total run test : **58 s** (dont 13 s chargement + packing).

`run_test.sh` HTTP (`build-http` avec FLUX2_NPU=1) : validation 7/7 PASS,
génération HTTP 200, PNG 314 Ko, **temps total 57 s** ; PNG vs golden
max|d| = 217/255, mean 5,6/255 → hors tolérance (80/3,0) : FAIL assumé.

### 7.3 Verdict et reste

Le chemin 100 % NPU est **fonctionnel de bout en bout** et 10× plus rapide
(57 s contre ~10 min CPU). La qualité reste sous la cible : la dérive vient
surtout du bloc double (cos 0,99967, FF en particulier) et s'accumule sur
4 pas. Pistes : (a) comprendre l'écart single (0,99999) vs double (0,99967) —
suspect n°1 le ff N-split/precision 7-bit du packer sur K=9216 ; (b) réduire
l'overhead CPU (packing activation par appel, assembly scalaire) ; (c) si
nécessaire, garder les FF txt en bf16 CPU comme le fit KEEP_IO pour les
projections. Le critère de bascule (§4.4) n'est donc PAS encore atteint :
le backend NPU reste opt-in.

## 8. Diagnostic dérive 4 pas (WP3.4 bis)

### 8.1 Le FF K=9216 n'est pas en cause

Matrice d'isolement sur le bloc double 0 (`block2_npu --ffin-cpu/--ffout-cpu/
--attn-cpu/--outproj-cpu`), référence = run CPU bfp16 :

| Config NPU | cos(img) | cos(txt) |
|---|---|---|
| tout NPU | 0,9996724 | 0,9999715 |
| ff_in sur CPU | 0,9996749 | 0,9999721 |
| ff_out K=9216 sur CPU | 0,9996753 | 0,9999717 |
| **attention sur CPU** | **0,9999468** | 0,9999964 |
| out-proj sur CPU | 0,9997004 | 0,9999713 |

Aucun effet FF (ni bug de stride/découpage K=9216, ni saturation : le
clamp haut de `encode_block` ne peut théoriquement pas se déclencher, et le
[-128,127] est la plage voulue). Le coupable est l'**attention NPU** :
cos(attn NPU, attn CPU-bfp16) = 0,99963 en bloc double (propagation 1:1 vers
img_out) et 0,99856 en bloc single — ce dernier est *pire* mais atténué ~50×
par le réservoir gate_msa (d'où le 0,99999 du jalon 4). Par tête :
0,99938..0,99982, conforme au critère WP3.1 (≥ 0,9992, plafond bf16 des
scores). C'est le plafond du kernel, pas un bug d'intégration.

### 8.2 Configurations bout-en-bout (4 pas, seed 42)

| Config | s/pas | total run | cos post_bn | PSNR | PNG max/mean /255 |
|---|---|---|---|---|---|
| tout NPU | 8,3–8,7 | 58 s | 0,9795 | 27,4 dB | 217 / 5,6 FAIL |
| hybride double-CPU | 43 | 3 m 49 | 0,9829 | 28,4 dB | — |
| **GEMM NPU + attn CPU** (`FLM_FLUX2_NPU_NOATTN=1`) | **17,6–18,5** | **1 m 45** | **0,9968** | **37,2 dB** | **82 / 1,73** (max à 2 de la cible 80) |

La dérive résiduelle (post_bn 0,9968) vient du packer ebs8 7 bits effectifs
vs simulation CPU 8 bits — plancher matériel du GEMM.

### 8.3 Overhead de packing (réduit, mais n'était pas le goulot)

- Cache d'activation packé dans le moteur (clé pointeur+m_pad+K + fingerprint
  64 échantillons) : q/k/v et gate/up ne re-packent plus A.
- `encode_blocks64` AVX-512 (8 blocs/64 valeurs par load, max d'exposant par
  rotations `alignr` intra-lane 128 bits, mantisses en lanes 32 bits, RNE
  identique) : **bit-exact vs scalaire sur 200k blocs aléatoires**, 65,7
  Gval/s contre 0,91 Gval/s OMP scalaire (**72×**). Pièges corrigés en
  cours : index immédiat de `extracti64x4`, exposant à masquer `&0xFF`,
  octet d'exposant en troncature non signée, [-128,127] sans clamp bas.
- Impact mesuré : pack_x n'était que ~20 ms/pas (0,1 %) ; gain total modeste
  (8,5–9,3 → 8,3–8,7 s/pas). Le vrai coût restant : attention CPU (~10 s/pas
  en NOATTN) et overhead par appel GEMM (BO+sync+unpack ~5 s/pas).

## 9. Config par défaut : GEMM NPU + FlashAttention AVX-512 (WP3.4 ter)

Décision : le backend hybride devient le **défaut** du moteur NPU. Le kernel
attention .xclbin (scores bf16, §8.2) passe en opt-in
`FLM_FLUX2_NPU_ATTNKERNEL=1` ; les flags `NOATTN`/`HYBRID` sont supprimés.
`FLM_FLUX2_NPU=1` est **auto-détecté** quand `/dev/accel/accel0` existe et que
`FLM_FLUX2_NPU_GEMM_XCLBIN` est posé (`FLM_FLUX2_NPU=0` force le CPU).

Critères WP3.4 révisés (validés avec l'utilisateur) : **PSNR ≥ 37 dB,
max|d| ≤ 85/255, mean ≤ 3/255** — à 37 dB l'image est visuellement
indiscernable du golden.

### 9.1 Attention CPU FlashAttention AVX-512 (`flux2_attn_fast.hpp`)

Online softmax (m/l/O avec rescaling) par (tête, bloc-q 64), KV tuilé 64,
accumulation fp32 partout (sémantique torch : entrées bf16-grid, scores fp32 —
plus fidèle que l'ancien chemin CPU qui quantifiait scores/vt en bfp16).
K transposé par tête `[dh][S]` pour vectoriser les scores le long de j ;
exp via poly exp2 minimax (`roundscale` + échelle d'exposant bitée).
Sorties arrondies bf16 (rbf) comme le reste du DiT.

Perfs (S=1536, 24 têtes, 32 threads) : **37 ms/attention** (cold 127 → warm
37) soit ~0,93 s/pas contre ~10 s/pas avant. Deux découvertes clés :
- **conflits de sets L1** : stride KT = 1536 floats = exactement 96 lignes
  cache → toutes les lignes d'une tuile dans le même set L1 (8 voies) ;
  padding +64 floats : 92 → 36 ms (2,5×).
- réutilisation des loads : scores en i-majeur avec 4 strips j (1 broadcast
  pour 4 FMA), PV en bloc de 2 lignes i (1 load V pour 2 FMA) : 36 → 23 ms.
- justesse : cos = 0,99999862 vs oracle numpy fp32 (max|d| 9,7e-4 = arrondi
  bf16 de sortie).

### 9.2 Moins d'appels XRT et BO persistants

- **qkv fusionné** : `flux2_npu_gemm_fused3` concatène les poids packés de
  to_q/to_k/to_v (layout nb-contigu → simple concat, jamais re-packé) et
  fait 1 GEMM N=9216 (2 appels kernel 8192+1024) au lieu de 3 ; cache par
  triple de pointeurs. Gate/up : déjà un seul tenseur `linear_in` N=18432
  (3 appels kernel, plafond N≤8192/y-stride).
- **BO persistants par app** : les tailles bx/bw/by sont déterminées par la
  clé (R,K,N) → créés une fois à la construction de `GemmApp`, plus de
  create/destroy XRT par appel.
- GEMM path : ~7,6 → ~6,0 s/pas.

### 9.3 Chronos finaux (seed 42, 4 pas, Zen 5 + NPU)

| Étape | Temps |
|---|---|
| chargement poids | 12,9 s |
| pas DiT 1–4 | **6,7–7,0 s** chacun |
| VAE decode 512² | 6,3 s |
| **run HTTP complet `run_test.sh`** | **48,4 s** |

Validation HTTP : 7/7 cas de validation PASS, PNG max **72/255** (≤85),
mean **1,69/255** (≤3), PSNR **37,5 dB** (≥37) — **ALL PASS**.
cos step4 = 0,99704, post_bn = 0,99728.

Le CPU pur (sans NPU) bénéficie aussi de l'attention rapide : 142 → 136 s/pas.
