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
#include "flux2_hip_probe.hpp"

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
    bn_mean_ = read_bin<float>(assets_dir + "/vae_bn_mean.bin", D::kInCh);
    bn_std_ = read_bin<float>(assets_dir + "/vae_bn_std.bin", D::kInCh);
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

void Flux2Engine::compute_schedule(int img_len, int steps,
                                   std::vector<float>& timesteps, std::vector<float>& sigmas) {
    // diffusers pipeline_flux2.compute_empirical_mu (exact port).
    const double a1 = 8.73809524e-05, b1 = 1.89833333;
    const double a2 = 0.00016927, b2 = 0.45666666;
    double mu;
    if (img_len > 4300) {
        mu = a2 * img_len + b2;
    } else {
        const double m200 = a2 * img_len + b2;
        const double m10  = a1 * img_len + b1;
        const double a = (m200 - m10) / 190.0;
        const double b = m200 - 200.0 * a;
        mu = a * steps + b;
    }
    const float em = static_cast<float>(std::exp(mu));
    timesteps.resize(static_cast<std::size_t>(steps));
    sigmas.resize(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        // numpy linspace(1.0, 1/steps, steps) in float64, then float32.
        const double s0d = (steps == 1) ? 1.0 : 1.0 - static_cast<double>(i) *
                                                            (1.0 - 1.0 / steps) / (steps - 1);
        const float s0 = static_cast<float>(s0d);
        const float u = 1.0f / s0 - 1.0f;   // torch float32 (1/t - 1)^1.0
        const float sh = em / (em + u);     // exp(mu) / (exp(mu) + u), float32
        timesteps[static_cast<std::size_t>(i)] = sh * 1000.0f;
        sigmas[static_cast<std::size_t>(i)] = sh;
    }
    sigmas[static_cast<std::size_t>(steps)] = 0.0f;
}

void Flux2Engine::build_img_ids(int patches_h, int patches_w, std::vector<std::int64_t>& ids) {
    // Flux2Pipeline._prepare_latent_ids: cartesian_prod(t=[0], h, w, l=[0]).
    ids.resize(static_cast<std::size_t>(patches_h) * patches_w * 4);
    for (int h = 0; h < patches_h; ++h)
        for (int w = 0; w < patches_w; ++w) {
            std::int64_t* p = &ids[(static_cast<std::size_t>(h) * patches_w + w) * 4];
            p[0] = 0; p[1] = h; p[2] = w; p[3] = 0;
        }
}

std::vector<std::uint8_t> Flux2Engine::generate(std::uint64_t seed, const std::string& prompt,
                                                int width, int height) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!loaded_) throw std::runtime_error("flux2 engine: not loaded");
    // Phase 7: resolve HIP-vs-CPU backends once per generate() (sysfs probe,
    // never in the block loop). Crucible on the iGPU keeps flux2 on CPU.
    flux2::hip::refresh_backends();
    if (width % 16 != 0 || height % 16 != 0 || width < 256 || height < 256 ||
        width > 1536 || height > 1536)
        throw std::invalid_argument(
            "flux2 engine: width/height must be multiples of 16 in [256, 1536]");
    const int pw = width / 16, ph = height / 16;      // patch grid (16x downsample)
    const int img_len = pw * ph;
    const int lat_h = height / 8, lat_w = width / 8;  // VAE latent (8x compression)
    constexpr int kSteps = 4;                         // distilled Klein schedule

    std::vector<std::int64_t> img_ids;
    build_img_ids(ph, pw, img_ids);
    std::vector<float> timesteps, sigmas;
    compute_schedule(img_len, kSteps, timesteps, sigmas);

    // 1. randn [128,ph,pw] bf16 (torch CPU semantics, bit-exact) then pack:
    //    packed[t][c] = raw[c][t]  (Flux2 _pack_latents = plain transpose).
    const std::size_t kN = static_cast<std::size_t>(img_len) * D::kInCh;
    std::vector<std::uint16_t> raw(kN);
    randn_bf16(seed, raw.data(), kN);
    std::vector<std::uint16_t> lat(kN);
    for (int t = 0; t < img_len; ++t)
        for (int c = 0; c < D::kInCh; ++c)
            lat[static_cast<std::size_t>(t) * D::kInCh + c] =
                raw[static_cast<std::size_t>(c) * img_len + t];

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
    for (int s = 0; s < kSteps; ++s) {
        const float t_model = rbf(rbf(timesteps[static_cast<std::size_t>(s)]) / 1000.0f);
        dit_.step(lat.data(), embeds, txt_ids_.data(), img_ids.data(),
                  t_model, v, img_len);
        euler_flowmatch_step(lat.data(), v.data(), sigmas[static_cast<std::size_t>(s)],
                             sigmas[static_cast<std::size_t>(s + 1)],
                             static_cast<int>(kN), lat);
        dump(("latents_step" + std::to_string(s + 1) + ".bin").c_str(), lat.data(), kN, 2);
    }

    // 3. BN denorm (bf16-grid roundings as in the pipeline) + unpatchify to fp32.
    // unpack via img_ids: token t -> spatial (h, w) = (img_ids[t][1], img_ids[t][2])
    std::vector<float> unpacked(kN);
    for (int t = 0; t < img_len; ++t) {
        const int h = static_cast<int>(img_ids[static_cast<std::size_t>(t) * 4 + 1]);
        const int w = static_cast<int>(img_ids[static_cast<std::size_t>(t) * 4 + 2]);
        float* dst = unpacked.data() + (static_cast<std::size_t>(h) * pw + w) * D::kInCh;
        for (int c = 0; c < D::kInCh; ++c) {
            const std::uint32_t u = static_cast<std::uint32_t>(
                lat[static_cast<std::size_t>(t) * D::kInCh + c]) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            dst[c] = f;
        }
    }
    for (int c = 0; c < D::kInCh; ++c)
        for (std::size_t t = 0; t < static_cast<std::size_t>(img_len); ++t) {
            float* p = unpacked.data() + t * D::kInCh + c;
            // pipeline: z = z * std + mean in bf16 tensor ops (RNE each step)
            *p = rbf(rbf(*p * bn_std_[c]) + bn_mean_[c]);
        }
    dump("latents_post_bn_cpp.bin", unpacked.data(), kN, 4);
    // unpatchify [128,ph,pw] -> [32,2ph,2pw]: out[c4][2i+a][2j+b] = z[(i*pw+j)*128 + 4c4+2a+b]
    std::vector<float> z_vae(static_cast<std::size_t>(32) * lat_h * lat_w);
    for (int c4 = 0; c4 < 32; ++c4)
        for (int i = 0; i < ph; ++i)
            for (int j = 0; j < pw; ++j)
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b)
                        z_vae[((static_cast<std::size_t>(c4) * lat_h + 2 * i + a) * lat_w) +
                              2 * j + b] =
                            unpacked[(static_cast<std::size_t>(i) * pw + j) * D::kInCh +
                                     4 * c4 + 2 * a + b];

    // 4. VAE decode -> [0,1] -> 8-bit interleaved RGB.
    std::vector<float> rgb_planar;
    vae_.decode(z_vae.data(), lat_h, lat_w, rgb_planar);
    VaeDecoder::to_image_01(rgb_planar);
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c) {
                const float v = rgb_planar[static_cast<std::size_t>(c) * height * width +
                                           static_cast<std::size_t>(y) * width + x];
                rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c] =
                    static_cast<std::uint8_t>(std::lround(v * 255.f));
            }
    return rgb;
}

}  // namespace flm::flux2
