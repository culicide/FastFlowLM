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
