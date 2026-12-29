# Phase 5 — Optimisation (perf) — plan

Budget mesuré (Zen 5, hybride NPU, `-ffp-contract=off`, chaud) :

| étape | temps |
|---|---|
| chargement à froid (DiT 12,9 s + texte 6,4 s) | **19,3 s** |
| préfixe texte (NPU) | 2,8–5,0 s |
| DiT 4 pas (NPU + attention CPU) | 4 × 6,8 = 27,2 s |
| VAE decode (CPU fp32 naïf) | **6,3 s** |
| image complète chaude | ≈ 36 s |

Deux cibles demandées : VAE < 1 s ; chargement à froid drastiquement réduit.

## WP5.1 — VAE en AVX-512 (cible < 1 s)

L'existant : `conv2d` = im2col + `gemm_at` (boucle scalaire, ~50 GFLOPS
effectifs sur 32 threads → 6,3 s). Le VAE est **fp32** (manifeste `f32`),
validé standalone à PSNR ≥ 50 dB.

**WP5.1a (retenu) — SGEMM fp32 à blocage registres.** Remplacer `gemm_at` par
un noyau AVX-512 : tuiles 64×64, blocage registres 6×16 (12 zmm de
cumulateurs, 2 strips de K), accumulation fp32 — même sémantique numérique
que maintenant (mêmes classes d'arrondi, tolérance du test inchangée à
50 dB). Zen5 fp32 : ~2–4 TFLOPS réalistes sur 32 threads → conv total
0,1–0,3 s + overhead im2col. Le même noyau sert au chemin CPU de repli du
DiT (bonus).
- Critère : `test_flux2_vae_decode` standalone PSNR ≥ 50 dB / max ≤ 80 ;
  enchaîné HTTP inchangé (mean ≤ 8, PSNR ≥ 27).
- Variante à évaluer d'abord 30 min : garder im2col mais permuter les boucles
  (A en K-contigu, vectorisation par le compilateur seul, `-march=native`) —
  souvent 10–20× sans écrire d'intrinsics. Si ≥ 1 s atteint, on s'arrête là.

**WP5.1b (expérimental) — `_mm512_dpbf16_ps`.** Poids VAE → bf16 (convertis
`--dtype bf16`), produit-point dpbf16 (2× débit fp32). Risque précision :
le golden VAE est fp32 ; gate dur PSNR ≥ 50 dB standalone, sinon abandon.
Ne faire que si WP5.1a ne descend pas sous 1 s.

## WP5.2 — Chargement à froid (cible < 6 s, -70 %)

Le temps = lecture/conversion des safetensors plats (DiT 4,2 B params en
fp32 ≈ 16,8 GB RAM + texte 3,1 B) **puis** `pack_w` bfp16 (OMP, ~O(7 B/elem)).

1. **Cache disque des poids packés** (gros gain) : après un pack, écrire
   `<weights>.packv1.bin` (format : en-tête {hash weights.bin, version
   layout, tables nom→(offset,N,K)}) ; au démarrage, si le cache existe et
   correspond → mmap directe des blobs packés, zéro conversion. 19,3 s →
   ~2–4 s (page-in à la demande). Invalider par (mtime, size, hash).
2. **mmap au lieu de lire** : le DiT materialise `map<string, vector<float>>`
   (16,8 GB résidents !). Mapper `weights.bin` (bf16) et packer depuis le
   mmap ; RAM de service −17 GB, plus de phase de lecture. Le texte le fait
   déjà (Phase 4) — aligner le DiT.
3. **Enregistrement parallèle** : boucle externe `parallel_for` sur les
   poids (chaque pack est déjà OMP → choisir l'un ou l'autre, pas les deux ;
   mesurer).
- Critère : `test_flux2_dit_step` load < 4 s avec cache, < 8 s sans ;
  résultats bit-identiques (le cache ne change pas les octets packés).

## WP5.3 — Préfixe texte 2,8 s → ~1,5 s

Coûts identifiés : 162 GEMMs (dispatch ~1–2 ms chacun), pack X par appel
(A changent 6×/couche, le cache fingerprint ne sert qu'en rafale), copies
`bw` du gate_up (3 chunks N × ~100 MB), attention CPU ~30 ms × 27.
- Réserver des **BO par forme** déjà fait ; évaluer un BO unique géant pour
  gate_up (N chunké par slicing du mmap packé au lieu de memcpy).
- Grouper les 4 GEMMs d'une couche dans une seule séquence XRT quand les BO
  coexistent (moins de sync_to/from_device).
- Critère : préfill < 1,5 s chaud, cos inchangé (0,9995).

## WP5.4 (stretch) — Pas DiT 6,8 s → ~5 s

27648-N GEMM en 4 appels, ~150 dispatchs/pas. Pistes : fusion des petits
GEMMs (to_out = 2), BO persistants déjà là, mesurer la part dispatch vs
calcul (sonde XRT). Ne démarrer que si WP5.1–5.3 finis.

## WP5.5 — Polish (rappel du plan initial)

VAE par tuiles pour > 512 ; `--size` multiples de 16 ; CLI `flm image` ;
benchmark vs diffusers ; docs utilisateur.

## Ordre d'exécution

1. WP5.1 variante compilateur (30 min) puis noyau SGEMM si besoin.
2. WP5.2 (1) cache disque packé, (2) mmap DiT.
3. WP5.3.
4. WP5.4/WP5.5 selon temps restant.

## Résultats mesurés (ai-serv-003, 2025-12-28)

### WP5.1 — VAE : 6,3 s → **1,97 s** (CLOSES, < 1 s non atteignable)

- **WP5.1a fp32** (`174d6aa`, `6e6ab71`) : conv implicit-GEMM AVX-512
  (tuile 16 px × 16 canaux, `_mm512_fmadd_ps`, pas d'im2col, scratch pools) :
  6,3 → 2,26 s. Plafond mesuré : ~1,4 TFLOPS fp32 tous cœurs (le noyau est à
  ~32 % du pic FMA pur, 651 GFLOPS/cœur — goulôt broadcasts/ports mémoire ;
  MB=24 et nb-outer testés : pires ; MB8×NB32 : +7 % sur 512ch, −32 % sur 128ch).
- **WP5.1b dpbf16** (`c391e66`) : VDPBF16PS, taps k=3 appariés
  (kw0,kw1)+(kw2, dummy×0) → 1 broadcast 32 bits par paire ; accumulateurs et
  biais fp32. Défaut activée sur AVX512BF16, `FLM_VAE_FP32=1` pour l'fp32.
  conv 1,64 → 1,33 s ; decode **1,97 s**. Gate standalone : **PSNR 73,1 dB**
  (≥ 50 exigé) ; chaîné HTTP : ALL PASS (mean 5,35/255, PSNR 27,09 ≥ 27).
- Plancher honnête : le décodeur VAE fait 2,4 TFLOP ; en dpbf16 (2× le fp32,
  mesure micro-bench 242/130) le plancher pratique est ~1,5-1,9 s. **< 1 s
  exigerait int8/fp16-tensor, hors gate qualité.**

### WP5.2 — Chargement à froid : 19,3 s → **~1 s** (CLOSES)

- Cache disque packé `<dir>/packv1.bin` (clé = mtime+taille de weights.bin,
  version = magic FLP1) : hit = mmap zéro-copie, sans conversion ni packing.
  DiT warm **0,3 s** (was 12,9), texte warm **0,2 s** (was 6,4).
- Poids 2-D packés : copie fp32 libérée après packing (clés par sentinelles) :
  RSS serveur **24 GB → 10,6 GB**. Poids M<256 (timestep_embedder,
  modulation, norm_out.linear) gardés fp32 (rejet noyau NPU M≥256).
- Cold miss (premier run) : DiT 8,1 s (io 1,4 + conv 2,8 + pack 2,9) puis écrit
  le cache ; octets packés régénérés **identiques** (sha256 vérifié).
- Gates : dit_out cos 0,99976 ; prompt_embeds cos 0,99950 ; run_test.sh ALL PASS.

### Chronos courante (chaud)

texte 2,8 s + DiT 4×6,8 s + VAE 2,0 s ≈ **32 s** ; premier run après boot ≈ 33 s
(chargement ~1 s via cache).

### WP5.3 — Préfixe texte : **partiel** (packA 1,05 → 0,72 s)

- Diagnostic (`FLM_NPU_GEMM_TIMING=1`, phases par GEMM) sur le préfixe (108 gemms) :
  packA 1,05 s (dont f2bf 0,5), copyx 0,01, copyw 0,25, run NPU 0,28-0,37, out 0,57.
- `129e9f4` : conversion bf16 fondue dans `pack_x_f32` (le buffer `ab` par appel
  disparaît) + `bf2f_row` AVX-512 pour la sortie : packA **0,72 s**, cos
  0,999502 inchangé. Préfixe ~3,7 s (variance machine ±10 %).
- Cible 1,5 s non atteinte : le non-GEMM (~1,9 s : attention CPU, rope,
  activations) domine ; copyw (0,25 s) ne se gagne que par BO userptr sur le
  mmap (XRT le permet, `xrt::bo(hwctx, ptr, ...)`) — gain estimé < 0,5 s,
  non fait. **Reste identifié, rentabilité faible.**

### WP5.4 — Sonde DiT : dispatch XRT **non** limitant (CLOSES, sans optimisation)

- Step 1 DiT (6,4 s, ~100 gemms) : packA 0,42, copyx 0,03, copyw 0,28,
  **run 0,48** (create_run+start+wait+sync inclus), out 0,77. Le dispatch XRT
  est noyé dans le run ; le vrai goulot est l'**attention CPU jointe**
  (~4,6 s/step, séq 1536) hors périmètre de la sonde. Pas de gain simple →
  rien optimisé, conformément au mandat.

### WP5.5 — Multi-résolutions, tuilage VAE, CLI (CLOSES)

- **Multi-résolutions** (`03ecd6d`) : `step()` prend `img_len` runtime ;
  `generate(seed, prompt, w, h)` — multiples de 16 dans [256, 1536]. img_ids
  construits à la volée (cartesian_prod 4 axes, formule HF) ; schedule Euler
  calculé : `linspace(1, 1/steps)` + shift exponentiel `compute_empirical_mu`
  (port **bit-exact** vs golden à 512). Garde NPU : attention xclbin réservée
  à la géométrie 1536 ; GEMM M≥256 ⇒ min 256×256 px.
  Gates : run_test 512 ALL PASS (mean 5,335, PSNR 27,13) ; 768×768 (52 s),
  1024×576 (51 s), 1024×1024 (92 s) — images valides, non-carré OK.
- **Tuilage VAE** (`2b66892`, `2e7a24f`) : **automatique > 512×512** (tuile 64,
  halo 16, fenêtre linéaire, GN/attention par tuile — approximation comme
  diffusers) ; ≤ 512×512 : décodage complet bit-identique. Surcharge
  `FLM_VAE_TILE` (0 = jamais) / `FLM_VAE_TILE_HALO`.
  1024×1024 : pic RSS **16,0 → 10,8 GB**, aucune couture visible (PSNR 29,5 dB
  vs décodage complet, mean 6,9/255).
- **CLI `flm image`** (`9a566d9`) : `flm image "<prompt>" [--size WxH] [--seed N]
  [-o out.png]`, moteur in-process via `FLM_FLUX2_ASSETS` (pattern `flm tts`).
- **Benchmark diffusers CPU** : `Flux2KleinPipeline` bf16 sur CPU **M1 Pro
  (10 cœurs, 32 GB)** : 512×512, 4 étapes — **> 77 min sans terminer**
  (arrêté ; bf16 sans accélération sur M1, exécution mono-thread une grande
  partie du temps). Référence FastFlowLM Zen 5 + NPU : **32 s** la même image.
  Matériels différents : comparaison d'ordre de grandeur, pas un face-à-face —
  le CPU pur sans bf16 tensor est hors jeu pour ce modèle.
- **Binaire complet `flm` validé sur Zen 5** (`829a737`) : image conteneur
  `flm-build:latest` (aie-build + libboost-all-dev, libcurl, libedit, pkg-config,
  ninja, rustup stable 1.101 — cargo apt 1.75 rejette `edition2024`) ;
  `cmake --preset linux-default -DFLM_FLUX2_NPU=ON` (xrt.pc corrigé vers le
  préfixe extrait, `PKG_CONFIG_PATH` requis). Options : `FLM_FLUX2_NPU` compile
  `flux2_npu_engine.cpp` (désormais gardé `#ifdef`) avec les en-têtes du kit et
  XRT ; `FLM_FLUX2_NATIVE` (défaut ON) ajoute `-march=native` — sans lui
  l'attention AVX-512 retombe en scalaire : **372,8 s → 62,9 s** sur
  1024×576. Mesures réelles : `flm image "Un phare breton au coucher du
  soleil" --size 1024x576 --seed 7` → **62,9 s** ; `flm serve model-faker` +
  `POST /v1/images/generations` 512×512 seed 42 → **29,9 s**, gate golden
  **PASS** (mean 5,03/255, PSNR 27,64 dB). `flm image` géré avant le lookup
  `model_list.json` (assets via `FLM_FLUX2_ASSETS`) ; `--seed`/`-o` partagés
  avec `tts` ; prompt positionnel nu adopté comme prompt image.
