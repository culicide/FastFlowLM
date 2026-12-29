/*!
 * Copyright (c) 2026 Xcsi.
 * \file flux2_vae.hpp
 * \brief FLUX.2 VAE decoder (AutoencoderKLFlux2) on CPU, fp32.
 *
 * Decodes packed-and-BN-denormalized latents [32, h, w] to an RGB image.
 * Weights come from tools/flux2_weights/convert_weights.py (manifest.json +
 * weights.bin, f32). Portable C++20 with an AVX-512 GEMM path; no OpenMP so it
 * compiles inside the FLM product build (src/CMakeLists globs common subdirs).
 */
#ifndef FLM_COMMON_FLUX2_VAE_HPP
#define FLM_COMMON_FLUX2_VAE_HPP

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace flm::flux2 {

/// One named fp32 tensor from the converted weight directory.
struct WeightTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
    int64_t numel() const { return static_cast<int64_t>(data.size()); }
};

/// Loads manifest.json + weights.bin produced by convert_weights.py (--dtype f32).
class WeightSet {
public:
    void load(const std::string& dir);
    bool has(const std::string& name) const { return weights_.count(name) != 0; }
    const WeightTensor& at(const std::string& name) const { return weights_.at(name); }
    const float* ptr(const std::string& name) const { return weights_.at(name).data.data(); }
    const std::map<std::string, WeightTensor>& all() const { return weights_; }

private:
    std::map<std::string, WeightTensor> weights_;
};

/// bf16 raw bits (uint16) -> fp32. The golden dumps store bf16 as uint16.
inline float bf16_bits_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

/// C[M,N] = A[M,K] * B[N,K]^T (+ bias[N] if non-null). Row-major fp32.
/// Parallel over M blocks; AVX-512 dot when available, portable otherwise.
void gemm_at(float* C, int M, int N, int K, const float* A, const float* B,
            const float* bias = nullptr);

/// FLUX.2 VAE decoder. decode() consumes BN-denormalized unpatchified latents
/// ([32, h, w], i.e. the golden latents_post_bn.bin) and produces RGB in [-1, 1].
class VaeDecoder {
public:
    void load(const std::string& weight_dir);
    /// z: [32, lat_h, lat_w] fp32 row-major. out: [3, 8*lat_h, 8*lat_w] fp32 in [-1,1].
    /// Images larger than 512x512 are decoded on overlapping latent tiles by
    /// default (tile 64, halo 16): lower peak RAM, slightly different pixels
    /// (per-tile GN/attention). <= 512x512 stays the bit-identical full decode.
    /// FLM_VAE_TILE overrides (px; 0 = never tile), FLM_VAE_TILE_HALO the halo.
    void decode(const float* z, int lat_h, int lat_w, std::vector<float>& out);
    /// out is mapped to [0,1] and clamped like Flux2ImageProcessor.postprocess.
    static void to_image_01(std::vector<float>& rgb_pm1);

private:
    /// Single-pass decode of the whole latent (the untiled pipeline).
    void decode_impl(const float* z, int lat_h, int lat_w, std::vector<float>& out);

    WeightSet w_;
};

}  // namespace flm::flux2

#endif  // FLM_COMMON_FLUX2_VAE_HPP
