/*!
 * Copyright (c) 2026 Xcsi.
 * \file flux2_text_engine.hpp
 * \brief Qwen3-4B text encoder (FLUX.2 Klein) running 27 layers on the NPU.
 *
 * Loads the converted text weights (convert_weights.py --dtype bfp16, layers
 * 0..26 only) and reproduces pipeline_flux2_klein._get_qwen3_prompt_embeds:
 * embedding -> 27 Qwen3 layers -> capture hidden states after layers 9/18/27
 * (1-based) -> per-token concat [h9|h18|h27] = [512, 7680] bf16, no norm.
 * GEMMs run on the shared flux2 NPU engine (bfp16 kernel); attention is the
 * causal GQA CPU kernel (flux2_text_attn.hpp).
 */
#ifndef FLM_COMMON_FLUX2_TEXT_ENGINE_HPP
#define FLM_COMMON_FLUX2_TEXT_ENGINE_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace flm::flux2 {

class Flux2TextEngine {
public:
    static constexpr int kSeq = 512;    // padded prompt length (pipeline default)
    static constexpr int kHidden = 2560;
    static constexpr int kNH = 32;      // query heads
    static constexpr int kNKV = 8;      // kv heads (GQA rep = 4)
    static constexpr int kHD = 128;     // head dim
    static constexpr int kFF = 9728;    // intermediate (SwiGLU)
    static constexpr int kOut = 7680;   // 3 * kHidden
    static constexpr int kLayers = 27;  // layers 0..26 (captures after 9/18/27)
    // kernel weight packing works in 1024-row blocks: outputs of width 2560
    // (o_proj, down_proj) are registered padded to 3072, extra rows are zero.
    static constexpr int kHiddenPad = 3072;

    /// Loads manifest.json + weights.bin and registers GEMMs on the NPU.
    /// Throws std::runtime_error when weights are missing or the NPU is down.
    void load(const std::string& weights_dir);
    bool loaded() const { return loaded_; }

    /// ids/mask: [kSeq]. out_bf16: [kSeq, kOut] bf16 bits.
    void prefill(const std::int64_t* ids, const std::int64_t* mask,
                 std::vector<std::uint16_t>& out_bf16);

    double last_ms() const { return last_ms_; }

private:
    struct Layer {
        std::uint64_t h_qkv = 0, h_o = 0, h_gu = 0, h_down = 0;
        std::vector<float> in_ln, post_ln, q_norm, k_norm;  // bf16-grid fp32
    };
    std::vector<Layer> layers_;
    const std::uint16_t* embed_ = nullptr;  // [vocab, kHidden] bf16 bits (mmap)
    std::vector<std::uint16_t> embed_copy_;  // owns embed when no mmap path
    std::vector<float> cos_, sin_;           // [kSeq, kHD] bf16-grid fp32
    std::vector<float> x_, h_, qkv_, q_, k_, v_, attn_, gu_, act_, tmp_;
    std::vector<float> cap_[3];
    std::vector<std::uint8_t> keymask_;
    double last_ms_ = 0.0;
    bool loaded_ = false;
};

}  // namespace flm::flux2

#endif  // FLM_COMMON_FLUX2_TEXT_ENGINE_HPP
