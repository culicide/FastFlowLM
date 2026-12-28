// shared helpers for the flux2 NPU block harnesses (block_npu / block2_npu)
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdfloat>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "npu_utils/npu_utils.hpp"
#include "AttentionRumtimeSequence.hpp"
#include "pack_bfp16.hpp"
#include "seq_gen.hpp"

using json = nlohmann::json;
using clk = std::chrono::steady_clock;
using bf16 = std::uint16_t;

namespace {

constexpr int kDim = 3072, kHeads = 24, kDH = 128, kSeq = 1536, kMlp = 9216;
constexpr int kTxt = 512, kImg = 1024;
constexpr float kEps = 1e-6f;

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
float bf2f(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::uint16_t f2bf(float f) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(rbf(f));
    return static_cast<std::uint16_t>(u >> 16);
}

void parallel_for(int n, const std::function<void(int)>& fn) {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw <= 1 || n <= 1) { for (int i = 0; i < n; ++i) fn(i); return; }
    const int nt = static_cast<int>(std::min<unsigned>(hw, n));
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) th.emplace_back([&, t] { for (int i = t; i < n; i += nt) fn(i); });
    for (auto& x : th) x.join();
}

void layer_norm_rows(float* x, int rows, int C, float eps) {
    parallel_for(rows, [&](int r) {
        float* row = x + static_cast<std::size_t>(r) * C;
        double sum = 0.0, sq = 0.0;
        for (int c = 0; c < C; ++c) { sum += row[c]; sq += static_cast<double>(row[c]) * row[c]; }
        const float mean = static_cast<float>(sum / C);
        const float var = static_cast<float>(sq / C - static_cast<double>(mean) * mean);
        const float inv = 1.0f / std::sqrt(var + eps);
        for (int c = 0; c < C; ++c) row[c] = rbf((row[c] - mean) * inv);
    });
}
void modulate(float* x, int rows, int C, const float* scale, const float* shift) {
    parallel_for(rows, [&](int r) {
        float* row = x + static_cast<std::size_t>(r) * C;
        for (int c = 0; c < C; ++c) row[c] = rbf(row[c] * (1.0f + scale[c]) + shift[c]);
    });
}
void rmsnorm_heads(float* x, int rows, const float* w, float eps) {
    parallel_for(rows, [&](int r) {
        float* row = x + static_cast<std::size_t>(r) * kDH;
        double sq = 0.0;
        for (int c = 0; c < kDH; ++c) sq += static_cast<double>(row[c]) * row[c];
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / kDH) + eps);
        for (int c = 0; c < kDH; ++c) row[c] = rbf(row[c] * inv * w[c]);
    });
}
void rope_apply(float* x, int S, const float* cos_t, const float* sin_t) {
    for (int s = 0; s < S; ++s) {
        float* row = x + static_cast<std::size_t>(s) * kDim;
        const float* cs = cos_t + static_cast<std::size_t>(s) * kDH;
        const float* sn = sin_t + static_cast<std::size_t>(s) * kDH;
        for (int c = 0; c < kDim; c += 2) {
            const int d = c % kDH;
            const float x0 = row[c], x1 = row[c + 1];
            row[c] = rbf(x0 * cs[d] - x1 * sn[d]);
            row[c + 1] = rbf(x1 * cs[d + 1] + x0 * sn[d + 1]);
        }
    }
}
void swiglu(const float* in, int M, int H, std::vector<float>& out) {
    out.resize(static_cast<std::size_t>(M) * H);
    parallel_for(M, [&](int m) {
        const float* g = in + static_cast<std::size_t>(m) * 2 * H;
        const float* u = g + H;
        float* o = out.data() + static_cast<std::size_t>(m) * H;
        for (int h = 0; h < H; ++h) {
            const float gate = g[h];
            o[h] = rbf(gate / (1.0f + std::exp(-gate)) * u[h]);
        }
    });
}
void add_gated(float* x, int rows, int C, const float* gate, const float* y) {
    parallel_for(rows, [&](int r) {
        float* row = x + static_cast<std::size_t>(r) * C;
        for (int c = 0; c < C; ++c) row[c] = rbf(row[c] + gate[c] * y[static_cast<std::size_t>(r) * C + c]);
    });
}

std::vector<float> read_f32(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot read " + p);
    const auto n = f.tellg();
    f.seekg(0);
    std::vector<float> v(n / 4);
    f.read(reinterpret_cast<char*>(v.data()), n);
    return v;
}

// ---- weights (bf16 dir, raw bf16: the GEMM packer is the quantizer) --------
struct Weights {
    std::map<std::string, std::vector<std::uint16_t>> t;
    void load(const std::string& dir, const std::vector<std::string>& names) {
        std::ifstream mf(dir + "/manifest.json");
        if (!mf) throw std::runtime_error("no manifest in " + dir);
        json man = json::parse(mf);
        std::ifstream wf(dir + "/weights.bin", std::ios::binary);
        for (const auto& nm : names) {
            auto& info = man["tensors"][nm];
            std::int64_t numel = 1;
            for (auto s : info["shape"]) numel *= s.get<std::int64_t>();
            std::vector<std::uint16_t> v(numel);
            wf.seekg(info["offset"].get<std::int64_t>() * 2);  // manifest offsets are in ELEMENTS
            wf.read(reinterpret_cast<char*>(v.data()), numel * 2);
            t[nm] = std::move(v);
        }
    }
    const std::vector<std::uint16_t>& operator[](const std::string& n) { return t.at(n); }
};

// ---- GEMM call wrapper ------------------------------------------------------
struct GemmCall {
    npu_app app;
    bfp16_gemm::call_t call;
    size_t xbytes, wbytes, yelems;
    GemmCall(npu_app_manager* mgr, uint32_t R, uint32_t K, uint32_t N, bool stream)
        : app(mgr->create_app()), call{R, K / 128, N / 1024, N, 0} {
        call.stream = stream;
        xbytes = bfp16_gemm::x_bytes(R * 256, K);
        wbytes = bfp16_gemm::w_bytes(N, K);
        yelems = static_cast<size_t>(R) * 256 * N;
        bfp16_gemm::gen_gemm(app.seq(), call);
    }
};

void pack_x(uint8_t* dst, const std::uint16_t* x, uint32_t M, uint32_t m_pad, uint32_t K) {
    const uint32_t KC = K / 128;
#pragma omp parallel for
    for (uint32_t r = 0; r < m_pad; r++)
        for (uint32_t k8 = 0; k8 < K / 8; k8++) {
            const uint32_t kc = k8 / 16, kt = k8 % 16;
            uint8_t* o = dst + (((size_t)(r / 16) * KC + kc) * bfp16_gemm::X_BLOCK_WORDS * 4) +
                         kt * 144 + ((r % 16) / 8) * 72 + (r % 8) * 9;
            if (r < M) pack_bfp16::encode_block(o, &x[(size_t)r * K + 8 * k8]);
            else std::memset(o, 0, 9);
        }
}
void pack_w(uint8_t* dst, const std::uint16_t* w, uint32_t N, uint32_t K) {
    const uint32_t KC = K / 128;
    const size_t half_bytes = bfp16_gemm::W_HALF_WORDS * 4;
#pragma omp parallel for
    for (uint32_t n = 0; n < N; n++) {
        const uint32_t nb = n / 1024, col = (n / 128) % 8, h = (n / 64) % 2, jp = (n / 16) % 4,
                       j = (n / 8) % 2, c8 = n % 8;
        for (uint32_t kc = 0; kc < KC; kc++) {
            uint8_t* chunk = dst + ((((size_t)nb * 8 + col) * KC + kc) * 2 + h) * half_bytes;
            for (uint32_t kt = 0; kt < 16; kt++)
                pack_bfp16::encode_block(chunk + ((jp * 16 + kt) * 2 + j) * 72 + c8 * 9,
                                         &w[(size_t)n * K + kc * 128 + kt * 8]);
            std::memset(chunk + 9216 + 2 * (n % 64), 0, 2);  // no bias in Klein
        }
    }
}

double cos_f(const float* a, const float* b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) { dot += a[i] * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
    return dot / std::sqrt(na * nb);
}

}  // namespace
