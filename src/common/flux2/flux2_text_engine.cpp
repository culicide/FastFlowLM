/*!
 * Copyright (c) 2026 Xcsi.
 * \file flux2_text_engine.cpp
 * \brief Qwen3-4B text encoder prefill (27 layers) on the flux2 NPU engine.
 */
#include "flux2_text_engine.hpp"

#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#ifdef FLM_FLUX2_NPU
#include "flux2_npu_engine.hpp"
#else
// compile-only stubs: the text encoder needs the NPU GEMM backend at runtime
namespace flm::flux2 {
inline bool flux2_npu_active() { return false; }
inline std::uint64_t flux2_npu_register_weight_ex(const std::string&, const float*, int, int) {
    return 0;
}
inline bool flux2_npu_gemm_h(std::uint64_t, const float*, int, float*) { return false; }
inline void flux2_npu_cache_begin(const std::string&) {}
inline void flux2_npu_cache_end() {}
inline bool flux2_npu_cache_lookup(const std::string&, int, int) { return false; }
inline std::uint64_t flux2_npu_register_cached_id(const std::string&, int, int) { return 0; }
}  // namespace flm::flux2
#endif
#include "flux2_text_attn.hpp"

namespace flm::flux2 {
namespace {

inline float bf2f(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline std::uint16_t f2bf(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

/// RMSNorm over rows of width W: y = rbf(w * x * rsqrt(mean(x^2)+eps)).
void rmsnorm(const float* x, float* y, const float* w, int rows, int W, float eps) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const float* xr = x + (size_t)r * W;
        float* yr = y + (size_t)r * W;
        double ss = 0.0;
        for (int d = 0; d < W; d++) ss += static_cast<double>(xr[d]) * xr[d];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / W + eps));
        for (int d = 0; d < W; d++) yr[d] = text_rbf(xr[d] * inv * w[d]);
    }
}

/// Qwen rotate-half RoPE, in place on [rows, heads*128] token-major.
/// cos/sin: [rows, 128] bf16-grid fp32 (already cast like torch).
void rope_qwen(float* x, int rows, int heads, const float* cos, const float* sin) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        for (int h = 0; h < heads; h++) {
            float* xr = x + (size_t)r * heads * 128 + (size_t)h * 128;
            const float* c = cos + (size_t)r * 128;
            const float* s = sin + (size_t)r * 128;
            for (int d = 0; d < 64; d++) {
                const float x1 = xr[d], x2 = xr[d + 64];
                const float t1a = text_rbf(x1 * c[d]), t1b = text_rbf(-x2 * s[d]);
                const float t2a = text_rbf(x2 * c[d + 64]), t2b = text_rbf(x1 * s[d + 64]);
                xr[d] = text_rbf(t1a + t1b);
                xr[d + 64] = text_rbf(t2a + t2b);
            }
        }
    }
}

/// bf16 bits -> fp32 (parallel).
void bf2f_vec(const std::uint16_t* in, float* out, size_t n) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) out[i] = bf2f(in[i]);
}

}  // namespace

void Flux2TextEngine::load(const std::string& dir) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    if (!flux2_npu_active())
        throw std::runtime_error(
            "flux2_text: NPU GEMM backend not active — text encoder requires it");
    std::ifstream mf(dir + "/manifest.json");
    if (!mf) throw std::runtime_error("flux2_text: no manifest.json in " + dir);
    nlohmann::json man;
    mf >> man;
    const std::string dtype = man.at("dtype").get<std::string>();
    if (dtype != "bfp16" && dtype != "bf16")
        throw std::runtime_error("flux2_text: manifest dtype must be bf16/bfp16");

    const std::string bin = dir + "/weights.bin";
    const int fd = ::open(bin.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("flux2_text: cannot open " + bin);
    const off_t fsz = ::lseek(fd, 0, SEEK_END);
    void* base = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (base == MAP_FAILED) throw std::runtime_error("flux2_text: mmap failed");

    auto tensors = man.at("tensors").get<std::map<std::string, nlohmann::json>>();
    auto ptr = [&](const std::string& name) -> const std::uint16_t* {
        auto it = tensors.find(name);
        if (it == tensors.end())
            throw std::runtime_error("flux2_text: missing tensor " + name);
        return static_cast<const std::uint16_t*>(base) +
               it->second.at("offset").get<std::size_t>();
    };
    auto gain = [&](const std::string& name, int n) {
        const std::uint16_t* p = ptr(name);
        std::vector<float> v(n);
        bf2f_vec(p, v.data(), n);
        return v;
    };

    embed_ = ptr("model.embed_tokens.weight");
    layers_.resize(kLayers);
    flux2_npu_cache_begin(dir);  // <dir>/packv1.bin (WP5.2): skip packing on hit
    for (int l = 0; l < kLayers; l++) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        Layer& L = layers_[l];
        L.in_ln = gain(p + "input_layernorm.weight", kHidden);
        L.post_ln = gain(p + "post_attention_layernorm.weight", kHidden);
        L.q_norm = gain(p + "self_attn.q_norm.weight", kHD);
        L.k_norm = gain(p + "self_attn.k_norm.weight", kHD);
        const std::string q = p + "self_attn.q_proj.weight", k = p + "self_attn.k_proj.weight",
                        v = p + "self_attn.v_proj.weight", o = p + "self_attn.o_proj.weight",
                        g = p + "mlp.gate_proj.weight", u = p + "mlp.up_proj.weight",
                        dn = p + "mlp.down_proj.weight";
        {
            const std::string nm = "txt.qkv" + std::to_string(l);
            const int Nq = (kNH + 2 * kNKV) * kHD;
            L.h_qkv = flux2_npu_cache_lookup(nm, Nq, kHidden)
                          ? flux2_npu_register_cached_id(nm, Nq, kHidden) : 0;
            if (!L.h_qkv) {
                std::vector<float> w((size_t)(4 * kHidden + 2 * kNKV * kHD) * kHidden);
                bf2f_vec(ptr(q), w.data(), (size_t)kNH * kHD * kHidden);
                bf2f_vec(ptr(k), w.data() + (size_t)kNH * kHD * kHidden, (size_t)kNKV * kHD * kHidden);
                bf2f_vec(ptr(v), w.data() + (size_t)(kNH + kNKV) * kHD * kHidden,
                         (size_t)kNKV * kHD * kHidden);
                L.h_qkv = flux2_npu_register_weight_ex(nm, w.data(), Nq, kHidden);
            }
        }
        {
            const std::string nm = "txt.o" + std::to_string(l);
            L.h_o = flux2_npu_cache_lookup(nm, kHiddenPad, kNH * kHD)
                        ? flux2_npu_register_cached_id(nm, kHiddenPad, kNH * kHD) : 0;
            if (!L.h_o) {
                std::vector<float> w((size_t)kHiddenPad * kNH * kHD, 0.f);  // zero-padded rows
                bf2f_vec(ptr(o), w.data(), (size_t)kHidden * kNH * kHD);
                L.h_o = flux2_npu_register_weight_ex(nm, w.data(), kHiddenPad, kNH * kHD);
            }
        }
        {  // gate+up fused [19456, 2560]
            const std::string nm = "txt.gu" + std::to_string(l);
            L.h_gu = flux2_npu_cache_lookup(nm, 2 * kFF, kHidden)
                         ? flux2_npu_register_cached_id(nm, 2 * kFF, kHidden) : 0;
            if (!L.h_gu) {
                std::vector<float> w((size_t)2 * kFF * kHidden);
                bf2f_vec(ptr(g), w.data(), (size_t)kFF * kHidden);
                bf2f_vec(ptr(u), w.data() + (size_t)kFF * kHidden, (size_t)kFF * kHidden);
                L.h_gu = flux2_npu_register_weight_ex(nm, w.data(), 2 * kFF, kHidden);
            }
        }
        {
            const std::string nm = "txt.down" + std::to_string(l);
            L.h_down = flux2_npu_cache_lookup(nm, kHiddenPad, kFF)
                           ? flux2_npu_register_cached_id(nm, kHiddenPad, kFF) : 0;
            if (!L.h_down) {
                std::vector<float> w((size_t)kHiddenPad * kFF, 0.f);  // zero-padded rows
                bf2f_vec(ptr(dn), w.data(), (size_t)kHidden * kFF);
                L.h_down = flux2_npu_register_weight_ex(nm, w.data(), kHiddenPad, kFF);
            }
        }
        if (!L.h_qkv || !L.h_o || !L.h_gu || !L.h_down)
            throw std::runtime_error("flux2_text: NPU registration failed (layer " +
                                     std::to_string(l) + ": qkv=" + std::to_string(L.h_qkv) +
                                     " o=" + std::to_string(L.h_o) +
                                     " gu=" + std::to_string(L.h_gu) +
                                     " down=" + std::to_string(L.h_down) + ")");
    }
    flux2_npu_cache_end();

    // RoPE tables: theta 1e6, positions 0..kSeq-1, bf16-rounded cos/sin.
    cos_.resize((size_t)kSeq * kHD);
    sin_.resize((size_t)kSeq * kHD);
    for (int t = 0; t < kSeq; t++)
        for (int i = 0; i < kHD / 2; i++) {
            const double f = t * std::pow(1e6, -static_cast<double>(i) / (kHD / 2));
            const float c = text_rbf(static_cast<float>(std::cos(f)));
            const float s = text_rbf(static_cast<float>(std::sin(f)));
            cos_[(size_t)t * kHD + i] = c;
            cos_[(size_t)t * kHD + i + kHD / 2] = c;
            sin_[(size_t)t * kHD + i] = s;
            sin_[(size_t)t * kHD + i + kHD / 2] = s;
        }

    // scratch buffers
    x_.resize((size_t)kSeq * kHidden);
    h_.resize((size_t)kSeq * kHidden);
    qkv_.resize((size_t)kSeq * (kNH + 2 * kNKV) * kHD);
    q_.resize((size_t)kSeq * kNH * kHD);
    k_.resize((size_t)kSeq * kNKV * kHD);
    v_.resize((size_t)kSeq * kNKV * kHD);
    attn_.resize((size_t)kSeq * kNH * kHD);
    gu_.resize((size_t)kSeq * 2 * kFF);
    act_.resize((size_t)kSeq * kFF);
    tmp_.resize((size_t)kSeq * kHiddenPad);
    for (int i = 0; i < 3; i++) cap_[i].resize((size_t)kSeq * kHidden);
    keymask_.resize(kSeq);
    loaded_ = true;
    std::fprintf(stderr, "[flux2_text] loaded %d layers in %.1f s\n", kLayers,
                 std::chrono::duration<double>(clk::now() - t0).count());
}

void Flux2TextEngine::prefill(const std::int64_t* ids, const std::int64_t* mask,
                              std::vector<std::uint16_t>& out_bf16) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    if (!loaded_) throw std::runtime_error("flux2_text: not loaded");
    constexpr float eps = 1e-6f;
    constexpr float scale = 0.08838834764831845f;  // 1/sqrt(128)

    // embedding gather (bf16 -> fp32)
#pragma omp parallel for schedule(static)
    for (int t = 0; t < kSeq; t++) {
        const std::uint16_t* row = embed_ + (size_t)ids[t] * kHidden;
        float* dst = x_.data() + (size_t)t * kHidden;
        for (int d = 0; d < kHidden; d++) dst[d] = bf2f(row[d]);
    }
    for (int t = 0; t < kSeq; t++) keymask_[t] = (std::uint8_t)(mask ? mask[t] : 1);

    for (int l = 0; l < kLayers; l++) {
        Layer& L = layers_[l];
        rmsnorm(x_.data(), h_.data(), L.in_ln.data(), kSeq, kHidden, eps);
        if (!flux2_npu_gemm_h(L.h_qkv, h_.data(), kSeq, qkv_.data()))
            throw std::runtime_error("flux2_text: qkv gemm failed");
        // split heads + qk-norm
#pragma omp parallel for schedule(static)
        for (int t = 0; t < kSeq; t++) {
            const float* src = qkv_.data() + (size_t)t * (kNH + 2 * kNKV) * kHD;
            float* dq = q_.data() + (size_t)t * kNH * kHD;
            float* dk = k_.data() + (size_t)t * kNKV * kHD;
            float* dv = v_.data() + (size_t)t * kNKV * kHD;
            std::memcpy(dq, src, (size_t)kNH * kHD * 4);
            std::memcpy(dk, src + (size_t)kNH * kHD, (size_t)kNKV * kHD * 4);
            std::memcpy(dv, src + (size_t)(kNH + kNKV) * kHD, (size_t)kNKV * kHD * 4);
            for (int h = 0; h < kNH; h++) {  // q_norm per head (width 128)
                float* xr = dq + (size_t)h * kHD;
                double ss = 0;
                for (int d = 0; d < kHD; d++) ss += (double)xr[d] * xr[d];
                const float inv = (float)(1.0 / std::sqrt(ss / kHD + eps));
                for (int d = 0; d < kHD; d++) xr[d] = text_rbf(xr[d] * inv * L.q_norm[d]);
            }
            for (int h = 0; h < kNKV; h++) {
                float* xr = dk + (size_t)h * kHD;
                double ss = 0;
                for (int d = 0; d < kHD; d++) ss += (double)xr[d] * xr[d];
                const float inv = (float)(1.0 / std::sqrt(ss / kHD + eps));
                for (int d = 0; d < kHD; d++) xr[d] = text_rbf(xr[d] * inv * L.k_norm[d]);
            }
        }
        rope_qwen(q_.data(), kSeq, kNH, cos_.data(), sin_.data());
        rope_qwen(k_.data(), kSeq, kNKV, cos_.data(), sin_.data());
        text_attn_causal(attn_.data(), q_.data(), k_.data(), v_.data(), keymask_.data(), kSeq,
                         kNH, kNKV, kHD, scale);
        if (!flux2_npu_gemm_h(L.h_o, attn_.data(), kSeq, tmp_.data()))
            throw std::runtime_error("flux2_text: o gemm failed");
#pragma omp parallel for schedule(static)
        for (int t = 0; t < kSeq; t++) {
            float* xr = x_.data() + (size_t)t * kHidden;
            const float* tr = tmp_.data() + (size_t)t * kHiddenPad;
            for (int d = 0; d < kHidden; d++) xr[d] = text_rbf(xr[d] + tr[d]);
        }

        rmsnorm(x_.data(), h_.data(), L.post_ln.data(), kSeq, kHidden, eps);
        if (!flux2_npu_gemm_h(L.h_gu, h_.data(), kSeq, gu_.data()))
            throw std::runtime_error("flux2_text: gate_up gemm failed");
#pragma omp parallel for schedule(static)
        for (int t = 0; t < kSeq; t++) {
            const float* g = gu_.data() + (size_t)t * 2 * kFF;
            const float* u = g + kFF;
            float* a = act_.data() + (size_t)t * kFF;
            for (int d = 0; d < kFF; d++)
                a[d] = text_rbf(text_rbf(g[d] / (1.0f + std::exp(-g[d]))) * u[d]);
        }
        if (!flux2_npu_gemm_h(L.h_down, act_.data(), kSeq, tmp_.data()))
            throw std::runtime_error("flux2_text: down gemm failed");
#pragma omp parallel for schedule(static)
        for (int t = 0; t < kSeq; t++) {
            float* xr = x_.data() + (size_t)t * kHidden;
            const float* tr = tmp_.data() + (size_t)t * kHiddenPad;
            for (int d = 0; d < kHidden; d++) xr[d] = text_rbf(xr[d] + tr[d]);
        }

        if (l == 8 || l == 17 || l == 26)
            cap_[l == 8 ? 0 : (l == 17 ? 1 : 2)] = x_;
    }

    out_bf16.resize((size_t)kSeq * kOut);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < kSeq; t++)
        for (int c = 0; c < 3; c++) {
            const float* src = cap_[c].data() + (size_t)t * kHidden;
            std::uint16_t* dst = out_bf16.data() + (size_t)t * kOut + (size_t)c * kHidden;
            for (int d = 0; d < kHidden; d++) dst[d] = f2bf(src[d]);
        }
    last_ms_ = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

}  // namespace flm::flux2
