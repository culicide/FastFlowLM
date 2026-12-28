/*!
 * Copyright (c) 2026 Xcsi.
 * \file flux2_engine.cpp
 * \brief flux2-klein engine implementation (Phase 2 pipeline).
 */
#include "flux2_engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "flux2_mtrand.hpp"

namespace flm::flux2 {

namespace {

using D = DitDims;

template <typename T>
std::vector<T> read_bin(const std::string& path, std::size_t count) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("flux2 engine: cannot open " + path);
    std::vector<T> v(count);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (in.gcount() != static_cast<std::streamsize>(count * sizeof(T)))
        throw std::runtime_error("flux2 engine: short read on " + path);
    return v;
}

}  // namespace

Flux2Engine& Flux2Engine::instance() {
    static Flux2Engine engine;
    return engine;
}

void Flux2Engine::load(const std::string& assets_dir) {
    std::lock_guard<std::mutex> lock(mu_);
    if (loaded_) return;
    dit_.load(assets_dir + "/dit");
    vae_.load(assets_dir + "/vae");
    prompt_embeds_ = read_bin<std::uint16_t>(assets_dir + "/prompt_embeds.bin",
                                              static_cast<std::size_t>(D::kTxtLen) * D::kTxtCh);
    txt_ids_ = read_bin<std::int64_t>(assets_dir + "/txt_ids.bin",
                                       static_cast<std::size_t>(D::kTxtLen) * 4);
    img_ids_ = read_bin<std::int64_t>(assets_dir + "/img_ids.bin",
                                       static_cast<std::size_t>(D::kImgLen) * 4);
    bn_mean_ = read_bin<float>(assets_dir + "/vae_bn_mean.bin", D::kInCh);
    bn_std_ = read_bin<float>(assets_dir + "/vae_bn_std.bin", D::kInCh);
    timesteps_ = read_bin<float>(assets_dir + "/timesteps.bin", 4);
    sigmas_ = read_bin<float>(assets_dir + "/sigmas.bin", 5);
    for (int c = 0; c < D::kInCh; ++c) {  // pipeline keeps BN stats on the bf16 grid
        bn_mean_[c] = rbf(bn_mean_[c]);
        bn_std_[c] = rbf(bn_std_[c]);
    }
    // Phase 4: live text encoder (optional). Requires the NPU GEMM backend.
    if (std::ifstream(assets_dir + "/text/manifest.json").good()) {
        try {
            text_ = std::make_unique<Flux2TextEngine>();
            text_->load(assets_dir + "/text");
            tok_ = std::make_unique<Flux2QwenTokenizer>();
            if (!tok_->load(assets_dir + "/tokenizer"))
                throw std::runtime_error("tokenizer load failed in " + assets_dir +
                                         "/tokenizer");
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "[WARN] flux2: live text encoder unavailable (%s) — falling back "
                         "to golden prompt_embeds.bin\n",
                         e.what());
            text_.reset();
            tok_.reset();
        }
    }
    loaded_ = true;
}

std::vector<std::uint8_t> Flux2Engine::generate(std::uint64_t seed, const std::string& prompt) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!loaded_) throw std::runtime_error("flux2 engine: not loaded");

    // 1. randn [128,32,32] bf16 (torch CPU semantics, bit-exact) then pack:
    //    packed[t][c] = raw[c][t]  (Flux2 _pack_latents = plain transpose).
    constexpr std::size_t kN = static_cast<std::size_t>(D::kImgLen) * D::kInCh;
    std::vector<std::uint16_t> raw(kN);
    randn_bf16(seed, raw.data(), kN);
    std::vector<std::uint16_t> lat(kN);
    for (int t = 0; t < D::kImgLen; ++t)
        for (int c = 0; c < D::kInCh; ++c)
            lat[static_cast<std::size_t>(t) * D::kInCh + c] =
                raw[static_cast<std::size_t>(c) * D::kImgLen + t];

    // 2. Four Euler steps (distilled Klein: no CFG, no guidance).
    const char* dbg = std::getenv("FLM_FLUX2_DEBUG_DIR");
    auto dump = [&](const char* name, const auto* data, std::size_t n, std::size_t esz) {
        if (dbg == nullptr) return;
        const std::string p = std::string(dbg) + "/" + name;
        std::ofstream out(p, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * esz));
    };
    dump("latents_init_packed.bin", lat.data(), kN, 2);
    std::vector<std::uint16_t> v;
    // live prompt embeddings (Phase 4) or the golden buffer.
    std::vector<std::uint16_t> live_embeds;
    const std::uint16_t* embeds = prompt_embeds_.data();
    if (text_ && !prompt.empty()) {
        std::vector<std::int64_t> ids, mask;
        tok_->encode_prompt(prompt, Flux2TextEngine::kSeq, ids, mask);
        text_->prefill(ids.data(), mask.data(), live_embeds);
        embeds = live_embeds.data();
        std::fprintf(stderr, "[flux2] live text prefill: %.0f ms\n", text_->last_ms());
    }
    for (int s = 0; s < 4; ++s) {
        const float t_model = rbf(rbf(timesteps_[s]) / 1000.0f);
        dit_.step(lat.data(), embeds, txt_ids_.data(), img_ids_.data(),
                  t_model, v);
        euler_flowmatch_step(lat.data(), v.data(), sigmas_[s], sigmas_[s + 1],
                             static_cast<int>(kN), lat);
        dump(("latents_step" + std::to_string(s + 1) + ".bin").c_str(), lat.data(), kN, 2);
    }

    // 3. BN denorm (bf16-grid roundings as in the pipeline) + unpatchify to fp32.
    // unpack via img_ids: token t -> spatial (h, w) = (img_ids[t][2], img_ids[t][3])
    constexpr std::size_t kN2 = kN;
    std::vector<float> unpacked(kN2);
    for (int t = 0; t < D::kImgLen; ++t) {
        // img_ids[t] = (0, h, w, 0) for latent tokens (axis 0 unused, axis 3 = text pos)
        const int h = static_cast<int>(img_ids_[static_cast<std::size_t>(t) * 4 + 1]);
        const int w = static_cast<int>(img_ids_[static_cast<std::size_t>(t) * 4 + 2]);
        float* dst = unpacked.data() + (static_cast<std::size_t>(h) * 32 + w) * D::kInCh;
        for (int c = 0; c < D::kInCh; ++c) {
            const std::uint32_t u = static_cast<std::uint32_t>(
                lat[static_cast<std::size_t>(t) * D::kInCh + c]) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            dst[c] = f;
        }
    }
    for (int c = 0; c < D::kInCh; ++c)
        for (int t = 0; t < D::kImgLen; ++t) {
            float* p = unpacked.data() + static_cast<std::size_t>(t) * D::kInCh + c;
            // pipeline: z = z * std + mean in bf16 tensor ops (RNE each step)
            *p = rbf(rbf(*p * bn_std_[c]) + bn_mean_[c]);
        }
    dump("latents_post_bn_cpp.bin", unpacked.data(), kN, 4);
    // unpatchify [128,32,32] -> [32,64,64]: out[c4][2i+a][2j+b] = z[(i*32+j)*128 + 4c4+2a+b]
    std::vector<float> z_vae(static_cast<std::size_t>(32) * 64 * 64);
    for (int c4 = 0; c4 < 32; ++c4)
        for (int i = 0; i < 32; ++i)
            for (int j = 0; j < 32; ++j)
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b)
                        z_vae[((static_cast<std::size_t>(c4) * 64 + 2 * i + a) * 64) + 2 * j + b] =
                            unpacked[(static_cast<std::size_t>(i) * 32 + j) * D::kInCh + 4 * c4 + 2 * a + b];

    // 4. VAE decode -> [0,1] -> 8-bit interleaved RGB.
    std::vector<float> rgb_planar;
    vae_.decode(z_vae.data(), 64, 64, rgb_planar);
    VaeDecoder::to_image_01(rgb_planar);
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(512) * 512 * 3);
    for (int y = 0; y < 512; ++y)
        for (int x = 0; x < 512; ++x)
            for (int c = 0; c < 3; ++c) {
                const float v = rgb_planar[static_cast<std::size_t>(c) * 512 * 512 +
                                           static_cast<std::size_t>(y) * 512 + x];
                rgb[(static_cast<std::size_t>(y) * 512 + x) * 3 + c] =
                    static_cast<std::uint8_t>(std::lround(v * 255.f));
            }
    return rgb;
}

}  // namespace flm::flux2
