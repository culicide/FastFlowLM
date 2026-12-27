# Validation du golden set (2026-12-27, macOS/arm64, torch 2.16, diffusers 0.43)

- Euler confirmé : `x_next = x + (sigma_next - sigma) * v` — rel-max-err step 1 = 3,5e-3 (bruit bf16).
- `latents_init` reproductible bit à bit via Philox seed=42 (re-tiré et comparé).
- timesteps = [1000.0, 958.085, 883.982, 717.497], sigmas = [1.0, 0.9581, 0.884, 0.7175, 0.0], mu = 2.0307.
- `image_pt` ∈ [0,1], PNG 512×512 RGB valide.
- txt_ids[-1] = (0,0,0,511) : 4e axe RoPE = position texte.
- VAE décodé en fp32 (sémantique `force_upcast` du config VAE).

⚠️ À régénérer sur la machine cible (Strix Halo, x86-64 AVX-512) pour les
tolérances finales du port C++ : mêmes latents_init (Philox portable),
arrondis bf16 des matmuls légèrement différents.
