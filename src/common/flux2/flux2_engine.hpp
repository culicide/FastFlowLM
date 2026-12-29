/*!
 * Copyright (c) 2026 Xcsi.
 * \file flux2_engine.hpp
 * \brief flux2-klein image generation engine (Phase 2): DiT + VAE singleton.
 *
 * Loads the converted DiT/VAE weights and the fixed 512x512/4-step pipeline
 * tensors once, and serializes whole-image generation behind a dedicated
 * mutex (memory contention + future NPU serialization, Phase 3).
 *
 * Assets directory layout (see tools/flux2_weights/README.md):
 *   <dir>/dit/manifest.json + weights.bin   (bf16, convert_weights.py)
 *   <dir>/vae/manifest.json + weights.bin   (fp32)
 *   <dir>/prompt_embeds.bin  [512*7680] bf16 bits (padded zeros)
 *   <dir>/txt_ids.bin        [512*4] int64
 *   <dir>/vae_bn_mean.bin    [128] float32
 *   <dir>/vae_bn_std.bin     [128] float32
 *
 * img_ids, timesteps and sigmas are computed at runtime for the requested
 * size (Flux2KleinPipeline formulas: 4-axis RoPE ids, empirical mu shift).
 */
#ifndef FLM_COMMON_FLUX2_ENGINE_HPP
#define FLM_COMMON_FLUX2_ENGINE_HPP

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "flux2_dit.hpp"
#include "flux2_qwen_tokenizer.hpp"
#include "flux2_text_engine.hpp"
#include "flux2_vae.hpp"

namespace flm::flux2 {

class Flux2Engine {
public:
    /// Process-wide singleton: weights are ~12 GB of fp32, one copy only.
    static Flux2Engine& instance();

    /// Loads DiT + VAE + pipeline tensors. Throws std::runtime_error on failure.
    void load(const std::string& assets_dir);

    bool loaded() const { return loaded_; }

    /// One width x height RGB image (3*w*h bytes, [0,255]) for the given seed.
    /// width/height must be multiples of 16, in [256, 1536]; 512x512 is the
    /// golden-verified geometry. Serialized on the engine mutex.
    /// When the live text encoder is loaded (assets/text + assets/tokenizer),
    /// a non-empty prompt is encoded by it; otherwise the golden
    /// prompt_embeds.bin is used regardless of the prompt.
    std::vector<std::uint8_t> generate(std::uint64_t seed, const std::string& prompt = {},
                                       int width = 512, int height = 512);

    /// Euler schedule for a given patch count (Flux2KleinPipeline:
    /// linspace(1, 1/steps) + exponential shift with compute_empirical_mu).
    /// Fills timesteps[steps] and sigmas[steps+1] (terminal 0), float32.
    static void compute_schedule(int img_len, int steps,
                                 std::vector<float>& timesteps, std::vector<float>& sigmas);

    /// 4-axis RoPE ids [img_len, 4] = (0, h, w, 0) row-major (cartesian_prod).
    static void build_img_ids(int patches_h, int patches_w, std::vector<std::int64_t>& ids);

    /// The dedicated generation mutex (exposed for status/telemetry).
    std::mutex& mutex() { return mu_; }

private:
    Flux2Engine() = default;

    DitModel dit_;
    VaeDecoder vae_;
    std::unique_ptr<Flux2TextEngine> text_;      // Phase 4 live text encoder
    std::unique_ptr<Flux2QwenTokenizer> tok_;    // its tokenizer
    std::vector<std::uint16_t> prompt_embeds_;  // [512*7680] bf16 bits (golden fallback)
    std::vector<std::int64_t> txt_ids_;         // [512*4]
    std::vector<float> bn_mean_, bn_std_;       // [128]
    std::mutex mu_;
    bool loaded_ = false;
};

}  // namespace flm::flux2

#endif  // FLM_COMMON_FLUX2_ENGINE_HPP
