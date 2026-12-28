/*!
 * Copyright (c) 2026 Xcsi.
 * \file test_flux2_dit_step.cpp
 * \brief Validates the C++ FLUX.2 [klein] DiT against the golden set.
 *
 * Milestone 1: one forward pass vs dit_out_step1.bin.
 * Milestone 2: 4 Euler steps vs dit_out_step4.bin, latents_step4.bin and
 *              latents_post_bn.bin (BN denorm + unpatchify included).
 */
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "flux2_dit.hpp"
#include "flux2_vae.hpp"  // bf16_bits_to_f32

using namespace flm::flux2;
using D = DitDims;

namespace {

template <typename T>
std::vector<T> read_bin(const std::string& path, std::size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<T> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
    return v;
}

float rbf(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) return f;
    const std::uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
    const std::uint32_t r = (u + bias) & 0xFFFF0000u;
    float out;
    std::memcpy(&out, &r, sizeof(out));
    return out;
}

/// Compare bf16-bit tensors: absolute and relative (|d|/(|ref|+1e-3)) metrics.
/// Returns the cosine similarity (callers gate dit_out on it).
double compare(const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& ref,
             const char* label) {
    double sum_abs = 0, sum_rel = 0, max_abs = 0, max_rel = 0, dot = 0, ng = 0, nr = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const float a = bf16_bits_to_f32(got[i]);
        const float b = bf16_bits_to_f32(ref[i]);
        const double d = std::abs(static_cast<double>(a) - b);
        sum_abs += d;
        max_abs = std::max(max_abs, d);
        const double rel = d / (std::abs(static_cast<double>(b)) + 1e-3);
        sum_rel += rel;
        max_rel = std::max(max_rel, rel);
        dot += static_cast<double>(a) * b;
        ng += static_cast<double>(a) * a;
        nr += static_cast<double>(b) * b;
    }
    const double n = static_cast<double>(ref.size());
    const double cos = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
    std::printf("  %-18s mean|d|=%.3e max|d|=%.3e mean_rel=%.3e max_rel=%.3e cos=%.7f\n",
                label, sum_abs / n, max_abs, sum_rel / n, max_rel, cos);
    return cos;
}

}  // namespace

int main(int argc, char** argv) {
    std::string weights_dir, golden_dir, debug_dir;
    int steps = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_dir = argv[++i];
        else if (a == "--golden" && i + 1 < argc) golden_dir = argv[++i];
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--debug-dir" && i + 1 < argc) debug_dir = argv[++i];
    }
    if (weights_dir.empty() || golden_dir.empty()) {
        std::printf("usage: %s --weights <dit_bf16> --golden <dir> [--steps 1|4]\n", argv[0]);
        return 2;
    }
    const std::string g = golden_dir + "/";

    // ---- golden inputs
    auto prompt = read_bin<std::uint16_t>(g + "prompt_embeds.bin", D::kTxtLen * D::kTxtCh);
    auto txt_ids = read_bin<std::int64_t>(g + "txt_ids.bin", D::kTxtLen * 4);
    auto img_ids = read_bin<std::int64_t>(g + "img_ids.bin", D::kImgLen * 4);
    auto latents = read_bin<std::uint16_t>(g + "latents_init_packed.bin", D::kImgLen * D::kInCh);
    auto timesteps = read_bin<float>(g + "timesteps.bin", 4);
    auto sigmas = read_bin<float>(g + "sigmas.bin", 5);

    auto t_load0 = std::chrono::steady_clock::now();
    DitModel model;
    model.debug_dir = debug_dir;
    model.load(weights_dir);
    double t_load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("[flux2_dit] weights=%s golden=%s load=%.1fs\n", weights_dir.c_str(),
                golden_dir.c_str(), t_load);

    std::vector<std::uint16_t> out;
    double min_dit_cos = 1e30;  // gate: every dit_out_stepN must keep cos >= 0.994
    // ---- milestone 1: single pass vs dit_out_step1
    {
        const float t_model = rbf(rbf(timesteps[0]) / 1000.0f);
        auto t0 = std::chrono::steady_clock::now();
        model.step(latents.data(), prompt.data(), txt_ids.data(), img_ids.data(), t_model, out);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto ref = read_bin<std::uint16_t>(g + "dit_out_step1.bin", out.size());
        std::printf("  step 1: %.2fs\n", dt);
        min_dit_cos = std::min(min_dit_cos, compare(out, ref, "dit_out_step1"));
    }

    if (steps >= 4) {
        // ---- milestone 2: 4 Euler steps
        std::vector<std::uint16_t> lat = latents;
        for (int s = 0; s < 4; ++s) {
            const float t_model = rbf(rbf(timesteps[s]) / 1000.0f);
            auto t0 = std::chrono::steady_clock::now();
            model.step(lat.data(), prompt.data(), txt_ids.data(), img_ids.data(), t_model, out);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            auto ref = read_bin<std::uint16_t>(g + "dit_out_step" + std::to_string(s + 1) + ".bin", out.size());
            std::printf("  step %d: %.2fs\n", s + 1, dt);
            min_dit_cos = std::min(min_dit_cos,
                                   compare(out, ref, ("dit_out_step" + std::to_string(s + 1)).c_str()));
            euler_flowmatch_step(lat.data(), out.data(), sigmas[s], sigmas[s + 1],
                                 D::kImgLen * D::kInCh, lat);
            auto ref_lat = read_bin<std::uint16_t>(g + "latents_step" + std::to_string(s + 1) + ".bin", lat.size());
            compare(lat, ref_lat, ("latents_step" + std::to_string(s + 1)).c_str());
        }

        // ---- BN denorm + unpatchify vs latents_post_bn (pipeline order:
        // unpack via img_ids -> *std+mean -> unpatchify)
        std::vector<float> unpacked(static_cast<std::size_t>(D::kImgLen) * D::kInCh);
        for (int s = 0; s < D::kImgLen; ++s) {
            const int h = static_cast<int>(img_ids[static_cast<std::size_t>(s) * 4 + 1]);
            const int w = static_cast<int>(img_ids[static_cast<std::size_t>(s) * 4 + 2]);
            float* dst = unpacked.data() + (static_cast<std::size_t>(h) * 32 + w) * D::kInCh;
            for (int c = 0; c < D::kInCh; ++c)
                dst[c] = bf16_bits_to_f32(lat[static_cast<std::size_t>(s) * D::kInCh + c]);
        }
        auto bn_mean = read_bin<float>(g + "vae_bn_mean.bin", D::kInCh);
        auto bn_std = read_bin<float>(g + "vae_bn_std.bin", D::kInCh);
        for (int c = 0; c < D::kInCh; ++c) { bn_mean[c] = rbf(bn_mean[c]); bn_std[c] = rbf(bn_std[c]); }
        for (std::size_t tok = 0; tok < D::kImgLen; ++tok)
            for (int c = 0; c < D::kInCh; ++c) {
                float* p = unpacked.data() + tok * D::kInCh + c;
                *p = rbf(rbf(*p * bn_std[c]) + bn_mean[c]);
            }
        // unpatchify [128,32,32] -> [32,64,64]: out[c4][2i+a][2j+b] = z[4c4+2a+b][i][j]
        std::vector<std::uint16_t> post(static_cast<std::size_t>(32) * 64 * 64);
        for (int c4 = 0; c4 < 32; ++c4)
            for (int i = 0; i < 32; ++i)
                for (int j = 0; j < 32; ++j)
                    for (int a = 0; a < 2; ++a)
                        for (int b = 0; b < 2; ++b) {
                            const float z = unpacked[(i * 32 + j) * D::kInCh + (4 * c4 + 2 * a + b)];
                            post[(static_cast<std::size_t>(c4) * 64 + 2 * i + a) * 64 + 2 * j + b] =
                                static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(z) >> 16);
                        }
        auto ref_post = read_bin<std::uint16_t>(g + "latents_post_bn.bin", post.size());
        compare(post, ref_post, "latents_post_bn");
        std::ofstream po("latents_post_bn_cpp.bin", std::ios::binary);
        po.write(reinterpret_cast<const char*>(post.data()), post.size() * sizeof(std::uint16_t));
        std::printf("  wrote latents_post_bn_cpp.bin for VAE chaining\n");
    }

    std::printf("[flux2_dit] done\n");
    if (min_dit_cos < 0.994) {
        std::printf("[flux2_dit] FAIL: dit_out cos %.7f < 0.994\n", min_dit_cos);
        return 1;
    }
    return 0;
}
