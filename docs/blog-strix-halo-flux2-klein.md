---
layout: docs
title: "Mistral 5 Nano et génération d'images sur un seul AMD Strix Halo"
permalink: /blog/strix-halo-flux2-klein/
description: "Comment j'ai forké FastFlowLM pour exploiter le NPU XDNA 2 : Mistral 5 Nano sur le GPU et FLUX.2 [klein] sur le NPU, en parallèle, sur 128 Go unifiés."
---

# Mistral 5 Nano et génération d'images sur un seul AMD Strix Halo : comment j'ai forké FastFlowLM pour exploiter le NPU

<div class="btn-row">
  <a class="btn btn--primary" href="{{ '/blog/strix-halo-flux2-klein/' | relative_url }}">Français</a>
  <a class="btn btn--ghost" href="{{ '/blog/strix-halo-flux2-klein-en/' | relative_url }}">English</a>
</div>

![Illustration : un seul SoC Strix Halo alimentant à la fois un LLM (cerveau de code) et la génération d'images (photo de phare)]({{ '/assets/blog/hero-strix-halo.png' | relative_url }})

Avec ses 128 Go de mémoire unifiée (122 Go utilisables sous Linux), son GPU RDNA 3.5 et son NPU XDNA 2 de 50 TOPS, l'AMD Strix Halo (Ryzen AI Max+ 395) change la donne pour l'IA locale sous Ubuntu 26.04.

Sur cette machine, j'utilise **Mistral 5 Nano** (95B MoE, 6,7B paramètres actifs) via le moteur open source **Crucible** pour propulser mon agent de code Pi. Le pack quantifié occupe environ 56 Go de RAM : il reste donc plus de 65 Go de mémoire libre et un NPU XDNA 2 totalement inactif. J'ai voulu exploiter ces ressources disponibles pour ajouter la génération d'images locale (endpoint OpenAI `/v1/images/generations`) **sans ralentir le GPU ni compromettre la fluidité de Mistral 5 Nano**.

## 1. Le blocage : aucun moteur d'images sur le NPU sous Linux

Pour que mon agent de code puisse générer des maquettes, icônes ou illustrations à la demande, il me fallait une API standard `POST /v1/images/generations` tournant en parallèle de Crucible :

- **Crucible** est un moteur purement dédié aux LLM (son support vision sert uniquement à *lire* des images, pas à en produire).
- Lancer un second gros modèle de diffusion sur le **GPU** aurait créé des conflits de bande passante et de calcul avec Mistral 5 Nano.
- **FastFlowLM** (`flm`), le runtime officiel d'AMD (~17 Mo) qui pilote le NPU XDNA 2 sous Ubuntu 26.04, ne gérait que les LLM, les embeddings et Whisper — pas la génération d'images.

Comme AMD a publié l'intégralité du backend NPU de FastFlowLM sous licence MIT (moteurs C++20, convertisseurs et chaîne MLIR-AIE), j'ai pris le parti de **forker FastFlowLM** — en utilisant Pi et Mistral 5 Nano comme binôme de code — pour y intégrer le pipeline **FLUX.2 [klein] 4B** (modèle distillé en 4 pas).

## 2. Les 6 étapes techniques du portage sur Strix Halo

Pour garantir une fidélité mathématique stricte tout en maîtrisant l'empreinte mémoire, le développement a suivi six phases incrémentales :

1. **Vecteurs d'or et rétro-ingénierie du pipeline** : avant d'écrire le moteur C++, nous avons extrait des tenseurs de référence binaires à chaque frontière du modèle PyTorch. Cela a révélé trois points critiques : l'encodeur texte concatène les états cachés des couches 9, 18 et 27 (indices 0-based 8, 17, 26 sur 36 couches, soit 7680 dimensions), le DiT utilise un RoPE à 4 axes et retire les tokens texte en interne, et le décodeur VAE exige une exécution à haute précision (`force_upcast`).
2. **Baseline C++ CPU et générateur aléatoire bit-exact** : première implémentation fonctionnelle sur les 16 cœurs Zen 5. Découverte importante : PyTorch récent sur CPU n'utilise plus Philox mais **MT19937 avec transformation de Box-Muller par blocs de 16** ; son portage C++ a produit une correspondance bit-à-bit (0/131 072 d'écart). Temps initial pour une image 512×512 : **9 minutes et 42 secondes**.
3. **Architecture hybride pour le DiT (GEMM NPU + FlashAttention AVX-512)** : nous avons compilé un kernel d'attention NPU à `head_dim = 128` (`LK = 256` pour tenir dans les 64 Ko de SRAM par tuile AIE) et branché les projections linéaires sur le kernel `bfp16_gemm` avec SwiGLU fusionné (18,9 TFLOPS). Les tests d'isolement ont montré que la quantification d'entrée bfp16 des unités matricielles AIE2p dégradait la précision de l'attention sur 4 pas, alors que l'attention ne pèse qu'une fraction des FLOPs. L'architecture retenue combine tous les GEMM du DiT sur le NPU XDNA 2 (avec fusion QKV et buffers DMA persistants) et un noyau FlashAttention AVX-512 en fp32 sur Zen 5 (avec padding +64 floats pour éliminer les conflits d'associativité du cache L1).
4. **Encodeur texte Qwen3-4B multi-couches sur NPU** : adaptation du moteur Qwen3 existant pour exécuter uniquement les 27 premières couches sans tête LM (cos = 0,999502 face à PyTorch, prefill en 2,8 secondes). Un écart d'arrondi dû à la contraction FMA de GCC a été neutralisé en épinglant `-ffp-contract=off`.
5. **Décodeur VAE AVX-512 et cache mémoire zéro-copie (mmap)** : réécriture des convolutions du VAE avec les intrinsèques `_mm512_dpbf16_ps` (1,97 s avec 73,1 dB de PSNR), mise en cache disque des poids pré-packés en mmap directe, et tuilage spatial automatique du VAE au-delà de 512×512.
6. **Déport iGPU HIP opportuniste avec détection de charge** : pour exploiter le GPU RDNA 3.5 (`gfx1151`, ROCm 7.2.4) sans jamais ralentir Mistral 5 Nano, le VAE et la FlashAttention s'exécutent sur HIP dès que le GPU est au repos (0,80 s pour le VAE, 18 ms par bloc d'attention). Avant chaque génération, une sonde lit directement `/sys/class/drm/card*/device/gpu_busy_percent` : si Crucible sollicite le GPU, l'attention bascule automatiquement sur le noyau AVX-512 CPU.

## 3. Résultats : 27,7 secondes par image et 9,3 Go de RAM

Le binaire compilé expose désormais la commande CLI `flm image` ainsi que la route OpenAI standard `POST /v1/images/generations` dans `flm serve` :

| Métrique (Ryzen AI Max+ 395 / XDNA 2) | Départ (CPU C++ naïf) | Final (NPU + HIP opportuniste + AVX-512) |
|---|---|---|
| Chargement à froid des poids | 19,3 s | **~1,0 s** (cache disque mmap) |
| Empreinte mémoire serveur | 16,0 Go RSS (pic 1024², avant tuilage) | **9,3 Go RSS + 2,4 Go GTT** (10,0 + 2,9 Go en 1024×576) |
| Encodage texte (Qwen3-4B, 27 couches) | — | **2,8 s** (NPU) |
| Diffusion DiT (4 pas, 512×512) | ~570 s (9 min 30) | **~24,1 s** (GEMM NPU + FlashAttn HIP/AVX-512) |
| Décodage VAE (512×512) | 6,3 s | **0,80 s** (HIP gfx1151, PSNR 73,1 dB) |
| Génération complète (512×512) | ~9 min 42 | **27,7 s** |
| Génération haute résolution (1024×576) | — | **48,3 s** (avec tuilage VAE auto) |

![Phare breton au coucher du soleil]({{ '/assets/blog/phare-breton.png' | relative_url }})

*Exemple de sortie : « Un phare breton au coucher du soleil », généré localement par FLUX.2 [klein] 4B sur NPU (768×768).*

## 4. Et face à vigenflow ? Deux philosophies complémentaires

Avant de conclure, il faut mentionner [vigenflow](https://github.com/jia1217/vigenflow), le projet open source (Apache-2.0) cité par les mainteneurs d'AMD pour la génération visuelle sur Ryzen AI. Il supporte déjà FLUX.2 [klein] 4B et affiche des temps redoutables : **7,66 secondes en 1024×1024** (4 pas) sur un Ryzen AI 9 HX 370 (Strix Point, pourtant moins puissant que le Strix Halo), là où mon implémentation met 48,3 secondes en 1024×576 (et 27,7 s en 512×512).

Pourquoi un tel écart, et quel est l'intérêt de ce fork ?

| Critère | vigenflow | Ce fork FastFlowLM |
|---|---|---|
| Vitesse (4 pas) | 7,66 s (en 1024×1024) | 27,7 s (512×512) / 48,3 s (1024×576) |
| Précision / quantification | poids BFP16, pipeline optimisé pour la vitesse (UI web, ComfyUI) | **zéro int8** : GEMM bfp16 sur NPU, attention fp32, VAE fp32/bf16, fidélité validée contre des vecteurs d'or PyTorch à chaque frontière (PSNR 73,1 dB VAE, cos 1,0 attention) |
| Architecture & intégration | runtime Python/C++ dédié avec UI web et support ComfyUI | **binaire C++20 natif unique** (`flm`), API OpenAI native (`POST /v1/images/generations`) |
| Cohabitation LLM GPU | conçu comme moteur principal | **arbitrage dynamique NPU/GPU/CPU** (`gpu_busy_percent`) pour ne jamais ralentir Crucible |

En résumé : **vigenflow est imbattable** si l'objectif est la vitesse pure et une interface créative complète. Mon fork répond à un autre besoin : un serveur C++ autonome, sans dépendance Python, intégré nativement dans `flm serve`, avec une fidélité numérique validée contre des vecteurs d'or à chaque frontière du pipeline (aucun int8 nulle part, reproductibilité bit-à-bit CLI/HTTP) et une gestion fine de la cohabitation avec un gros LLM de 95B paramètres sur le GPU.

## Cohabitation parfaite sur 128 Go

![Illustration : deux moteurs (texte bleu, images vert) partageant une même barre de mémoire unifiée]({{ '/assets/blog/cohabitation.png' | relative_url }})

Grâce au cache mmap, au tuilage VAE et au routage dynamique selon l'occupation du GPU, l'ensemble du serveur d'images ne consomme qu'**environ 11,7 Go de mémoire totale** (9,3 Go RSS + 2,4 Go GTT). Couplés aux 56 Go de Mistral 5 Nano dans Crucible, l'ensemble tient dans **~68 Go sur 122 Go utilisables** : mon agent Pi peut ainsi coder sur le GPU et générer ses propres visuels sur le NPU en parallèle, 100 % en local.
