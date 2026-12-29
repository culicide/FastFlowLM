/**
 * \file flux2_vae_hip.hpp
 * \brief Phase 7 step 2: VAE decoder on the iGPU (gfx1151), fp32 accumulate.
 *
 * Drop-in alternative to VaeDecoder::decode_impl: same inputs/outputs, called
 * per latent tile by the existing tiling orchestration so the >512x512 policy
 * (tile 64, halo 16, linear window) is untouched. Weights are uploaded once to
 * persistent device buffers (~335 MB); scratch is a grow-only arena: no
 * hipMalloc in the per-tile hot path after warmup.
 * Returns false on any HIP/rocblas failure; the caller demotes to CPU.
 */
#ifndef FLM_COMMON_FLUX2_VAE_HIP_HPP
#define FLM_COMMON_FLUX2_VAE_HIP_HPP

#include <vector>

namespace flm::flux2 {

class WeightSet;

/// True when the HIP runtime + rocblas are usable (cached).
bool vae_hip_available();

/// z: [32, lat_h, lat_w] fp32 row-major; out: [3, 8*lat_h, 8*lat_w] in [-1,1].
/// First call uploads w's tensors to the device (persistent).
bool vae_hip_decode(const WeightSet& w, const float* z, int lat_h, int lat_w,
                    std::vector<float>& out);

}  // namespace flm::flux2

#endif  // FLM_COMMON_FLUX2_VAE_HIP_HPP
