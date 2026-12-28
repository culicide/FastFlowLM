/*!
 * Copyright (c) 2026 Xcsi.
 * \file flux2_dit.hpp
 * \brief FLUX.2 [klein] DiT (Flux2Transformer2DModel) on CPU, bf16-grid math.
 *
 * One denoising step of the distilled Klein transformer: 5 double-stream +
 * 20 single-stream blocks, joint attention over [txt 512 | img 1024] tokens,
 * RoPE on 4 axes (theta 2000), shared AdaLN modulation (Klein), SwiGLU FFNs.
 * Weights come from tools/flux2_weights/convert_weights.py (--dtype bf16).
 *
 * Activations are fp32 values snapped to the bf16 grid after every op that
 * torch rounds to bf16 (Linear, norms, elementwise updates, softmax), which
 * reproduces the torch bf16 reference within accumulation-order noise.
 * Portable C++20; AVX-512 f32 GEMM via flux2_vae's gemm_at when available.
 */
#ifndef FLM_COMMON_FLUX2_DIT_HPP
#define FLM_COMMON_FLUX2_DIT_HPP

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace flm::flux2 {

/// Fixed Klein architecture constants (verified against the HF config).
struct DitDims {
    static constexpr int kDim = 3072;        // inner_dim = 24 heads * 128
    static constexpr int kHeads = 24;
    static constexpr int kHeadDim = 128;
    static constexpr int kTxtLen = 512;      // padded prompt length
    static constexpr int kImgLen = 1024;     // 32x32 packed latents
    static constexpr int kSeqLen = kTxtLen + kImgLen;  // 1536
    static constexpr int kDoubleBlocks = 5;
    static constexpr int kSingleBlocks = 20;
    static constexpr int kMlpInner = 9216;   // dim * mlp_ratio(3)
    static constexpr int kInCh = 128;        // in_channels (patch 2x2 x 32)
    static constexpr int kTxtCh = 7680;      // joint_attention_dim (Qwen3)
    static constexpr double kRopeTheta = 2000.0;
    static constexpr float kEps = 1e-6f;
};

/// FLUX.2 Klein transformer. Loads converted bf16 weights (kept in memory as
/// fp32 for the portable GEMM; a native bf16 GEMM path is planned for Phase 5).
class DitModel {
public:
    /// Loads manifest.json + weights.bin (dtype bf16) from weight_dir.
    void load(const std::string& weight_dir);

    /// One transformer forward pass.
    /// \param latents  [kImgLen, kInCh] bf16 bits (packed latents, step input).
    /// \param prompt_embeds [kTxtLen, kTxtCh] bf16 bits (padded with zeros).
    /// \param txt_ids  [kTxtLen, 4] int64 position ids.
    /// \param img_ids  [kImgLen, 4] int64 position ids.
    /// \param timestep the value handed to the model, i.e. scheduler_t / 1000
    ///        already rounded to the bf16 grid (matches the pipeline).
    /// \param out      [kImgLen, kInCh] bf16 bits (noise prediction).
    /// \param img_len number of image patches (default 1024 = 512x512); any
    ///        positive value works, the engine picks multiples of 16 pixels.
    void step(const std::uint16_t* latents, const std::uint16_t* prompt_embeds,
              const std::int64_t* txt_ids, const std::int64_t* img_ids,
              float timestep, std::vector<std::uint16_t>& out,
              int img_len = DitDims::kImgLen);

    bool loaded() const { return loaded_; }

    /// When non-empty, step() dumps intermediate fp32 tensors there (debug).
    std::string debug_dir;

private:
    std::map<std::string, std::vector<float>> w_;  // name -> fp32 values
    // 2-D weights packed for the NPU (WP5.2): keyed by sentinel pointer in the
    // engine; no fp32 copy is kept. W() resolves either map.
    std::map<std::string, const float*> ext_;
    const float* W(const std::string& n) const {
        auto e = ext_.find(n);
        if (e != ext_.end()) return e->second;
        return w_.at(n).data();
    }
    bool loaded_ = false;
};

/// Euler step of FlowMatchEulerDiscrete: x_next = bf16(x + (sig_next - sig) * v),
/// with the bf16 roundings torch performs on each tensor op.
void euler_flowmatch_step(const std::uint16_t* latents, const std::uint16_t* v,
                          float sigma, float sigma_next, int n,
                          std::vector<std::uint16_t>& next);

}  // namespace flm::flux2

#endif  // FLM_COMMON_FLUX2_DIT_HPP
