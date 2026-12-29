/*!
 * Copyright (c) 2026 Xcsi.
 * \file flux2_dit.cpp
 * \brief FLUX.2 [klein] DiT forward on CPU (bf16-grid fp32 math).
 *
 * Semantics copied from diffusers transformer_flux2.py (Flux2AttnProcessor,
 * Flux2ParallelSelfAttnProcessor, Flux2Modulation, Flux2PosEmbed) — verified
 * line by line against the pinned reference. QK-RMSNorm is applied BEFORE
 * RoPE; joint attention order is [txt | img]; modulation is computed once and
 * shared by all blocks (Klein). Padded text tokens keep v == 0 naturally
 * because every projection is bias-free and the padded prompt rows are zero.
 */
#include "flux2_dit.hpp"
#ifdef FLM_FLUX2_NPU
#include "flux2_npu_engine.hpp"
#endif
#include "flux2_attn_fast.hpp"
#ifdef FLM_FLUX2_HIP
#include "flux2_attn_hip.hpp"
#include "flux2_hip_probe.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <thread>

#include <nlohmann/json.hpp>

#include "flux2_vae.hpp"  // gemm_at, bf16_bits_to_f32

namespace flm::flux2 {
namespace {

using D = DitDims;

/// Run fn(i) for i in [0, n) on hardware threads (chunked, no OpenMP).
void parallel_for(int n, const std::function<void(int)>& fn) {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw <= 1 || n <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const int nt = static_cast<int>(std::min<unsigned>(hw, static_cast<unsigned>(n)));
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        threads.emplace_back([&, t] {
            for (int i = t; i < n; i += nt) fn(i);
        });
    }
    for (auto& th : threads) th.join();
}

/// Round-to-nearest-even fp32 -> bf16 grid (value kept in fp32).
inline float rbf(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) return f;  // inf/nan passthrough
    const std::uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
    const std::uint32_t r = (u + bias) & 0xFFFF0000u;
    float out;
    std::memcpy(&out, &r, sizeof(out));
    return out;
}

void rbf_inplace(float* x, std::size_t n) {
    const int parts = static_cast<int>(n / 65536 + 1);
    parallel_for(parts, [&](int part) {
        const std::size_t lo = static_cast<std::size_t>(part) * 65536;
        const std::size_t hi = std::min(n, lo + 65536);
        for (std::size_t i = lo; i < hi; ++i) x[i] = rbf(x[i]);
    });
}

/// bf16 bits -> fp32 values into dst.
void bf16_to_f32(const std::uint16_t* src, float* dst, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(src[i]);
}

void f32_to_bf16(const float* src, std::uint16_t* dst, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t u = std::bit_cast<std::uint32_t>(rbf(src[i]));
        dst[i] = static_cast<std::uint16_t>(u >> 16);
    }
}

// ---- bfp16 simulation (AIE2 MMUL emulates bf16 as block-float) ------------
// Blocks of 8 along K: shared exponent E = max floor(log2|x|) in the block,
// 8-bit signed mantissa RNE, value = m * 2^(E-7). Enabled by DitModel::load
// from FLM_FLUX2_BFP16=1; FLM_FLUX2_BFP16_KEEP_IO=1 keeps x_embedder /
// context_embedder / proj_out (img_in / txt_in / final_layer) in bf16.
static int g_bfp16 = 0;
static int g_bfp16_keep_io = 0;
// WP3.4 default: GEMMs on the NPU, attention on the CPU AVX-512 fast path
// (the NPU attention kernel quantizes scores to bf16: cos 0.99963 in double
// blocks, which propagates 1:1 and costs ~10 dB of PSNR over 4 steps).
// FLM_FLUX2_NPU_ATTNKERNEL=1 opts back into the NPU attention xclbin.
static int g_npu_attn_kernel = 0;

static void bfp16_quant(float* x, std::size_t n) {
    for (std::size_t b = 0; b + 8 <= n; b += 8) {
        float mx = 0.0f;
        for (int i = 0; i < 8; ++i) mx = std::max(mx, std::fabs(x[b + i]));
        if (!(mx > 0.0f)) {
            for (int i = 0; i < 8; ++i) x[b + i] = 0.0f;
            continue;
        }
        int e = 0;
        std::frexp(mx, &e);  // mx = m*2^e with m in [0.5,1) -> floor(log2 mx) = e-1
        // MX-BF16 semantics: grid = multiples of 2^(E-7) with E = floor(log2 mx);
        // mantissa m = x/2^(E-7) in [-255,255] (8 bits incl. the implicit MSB).
        const float scale = std::exp2(static_cast<float>(e - 8));
        const float inv = std::exp2(static_cast<float>(8 - e));
        for (int i = 0; i < 8; ++i) {
            float m = std::nearbyint(x[b + i] * inv);
            m = std::max(-255.0f, std::min(255.0f, m));
            x[b + i] = m * scale;
        }
    }
}

static bool bfp16_kept(const std::string& name) {
    return g_bfp16_keep_io && (name == "x_embedder.weight" || name == "context_embedder.weight" ||
                               name == "proj_out.weight");
}

// Weights consumed with M < 256 (timestep MLP, modulation): the NPU kernel
// rejects those, so they must keep their fp32 copy — never pack them.
static bool is_small_m_weight(const std::string& name) {
    return name.find("timestep_embedder") != std::string::npos ||
           name.find("modulation") != std::string::npos ||
           name == "norm_out.linear.weight";
}

/// Linear: out[M,N] = bf16grid(A[M,K] * W[N,K]^T). W row-major [N,K].
/// Under FLM_FLUX2_BFP16=1, activations are quantized to the bfp16 grid at
/// consumption (like the AIE2 MMUL); `exempt` marks the io layers kept in bf16
/// when FLM_FLUX2_BFP16_KEEP_IO=1.
void linear_f(std::vector<float>& out, int M, int N, int K, const float* A, const float* W,
              bool exempt = false) {
    out.resize(static_cast<std::size_t>(M) * N);
#ifdef FLM_FLUX2_NPU
    if (flux2_npu_active() && flux2_npu_gemm(A, M, W, N, K, out.data())) return;  // bf16-grid out
    if (flux2_npu_is_sentinel(W)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "flux2_npu: gemm failed for packed weight M=%d N=%d K=%d (no CPU fallback)",
                      M, N, K);
        throw std::runtime_error(buf);
    }
#endif
    if (g_bfp16 && !(exempt && g_bfp16_keep_io)) {
        std::vector<float> aq(A, A + static_cast<std::size_t>(M) * K);
        bfp16_quant(aq.data(), aq.size());
        gemm_at(out.data(), M, N, K, aq.data(), W);
    } else {
        gemm_at(out.data(), M, N, K, A, W);
    }
    rbf_inplace(out.data(), out.size());
}

/// Fused qkv projection: one NPU GEMM over [W1;W2;W3] (N=3*3072=9216) when the
/// engine is active — 3x fewer XRT dispatches; falls back to 3x linear_f.
void linear_f_qkv(std::vector<float>& o1, std::vector<float>& o2, std::vector<float>& o3, int M,
                  int N, int K, const float* A, const float* W1, const float* W2, const float* W3) {
#ifdef FLM_FLUX2_NPU
    if (flux2_npu_active()) {
        const size_t n = static_cast<size_t>(M) * N;
        o1.resize(n);
        o2.resize(n);
        o3.resize(n);
        if (flux2_npu_gemm_fused3(A, M, W1, W2, W3, N, K, o1.data(), o2.data(), o3.data())) return;
    }
#endif
    linear_f(o1, M, N, K, A, W1);
    linear_f(o2, M, N, K, A, W2);
    linear_f(o3, M, N, K, A, W3);
}

/// LayerNorm (no affine) over rows of C, eps, bf16-rounded output.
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

/// RMSNorm over rows of 128 (per attention head), affine weight w[128].
void rmsnorm_heads(float* x, int rows, const float* w, float eps) {
    parallel_for(rows, [&](int r) {
        float* row = x + static_cast<std::size_t>(r) * D::kHeadDim;
        double sq = 0.0;
        for (int c = 0; c < D::kHeadDim; ++c) sq += static_cast<double>(row[c]) * row[c];
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / D::kHeadDim) + eps);
        for (int c = 0; c < D::kHeadDim; ++c) row[c] = rbf(row[c] * inv * w[c]);
    });
}

/// AdaLN modulation: x = bf16(x * (1 + scale) + shift), rows x C, mod[C].
void modulate(float* x, int rows, int C, const float* scale, const float* shift) {
    parallel_for(rows, [&](int r) {
        float* row = x + static_cast<std::size_t>(r) * C;
        for (int c = 0; c < C; ++c) row[c] = rbf(row[c] * (1.0f + scale[c]) + shift[c]);
    });
}

/// x += bf16(gate * y) elementwise (gate broadcast over rows: gate[C]).
void add_gated(float* x, int rows, int C, const float* gate, const float* y) {
    parallel_for(rows, [&](int r) {
        float* row = x + static_cast<std::size_t>(r) * C;
        for (int c = 0; c < C; ++c) row[c] = rbf(row[c] + gate[c] * y[static_cast<std::size_t>(r) * C + c]);
    });
}

/// SwiGLU over fused [M, 2*H] rows: out[M,H] = bf16(silu(first) * second).
void swiglu(const float* in, int M, int H, std::vector<float>& out) {
    out.resize(static_cast<std::size_t>(M) * H);
    for (int m = 0; m < M; ++m) {
        const float* g = in + static_cast<std::size_t>(m) * 2 * H;
        const float* u = g + H;
        float* o = out.data() + static_cast<std::size_t>(m) * H;
        for (int h = 0; h < H; ++h) {
            const float gate = g[h];
            o[h] = rbf(gate / (1.0f + std::exp(-gate)) * u[h]);
        }
    }
}

/// Joint non-causal attention over S tokens, 24 heads of 128.
/// q,k,v: [S, 3072] token-major (heads interleaved). out: [S, 3072].
void joint_attention(float* out, const float* q, const float* k, const float* v, int S) {
#ifdef FLM_FLUX2_NPU
    if (g_npu_attn_kernel && flux2_npu_active() && flux2_npu_attention(out, q, k, v, S)) return;
#endif
    const float scale = 1.0f / std::sqrt(static_cast<float>(D::kHeadDim));
#ifdef FLM_FLUX2_HIP
    // Phase 7: iGPU attention when the probe says the GPU is free (auto) or
    // when forced; any HIP failure latches back to CPU for this generate().
    if (hip::attn_now() == hip::Backend::Hip) {
        static std::atomic<double> g_hip_attn_s{0.0};
        static std::atomic<int> g_hip_attn_n{0};
        const bool tm = std::getenv("FLM_FLUX2_HIP_TIMING") != nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = attn_hip_joint(out, q, k, v, S, D::kHeads, D::kHeadDim, scale);
        if (tm && ok) {
            g_hip_attn_s += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            g_hip_attn_n.fetch_add(1);
            std::fprintf(stderr, "[flux2] hip attention: %.3f s\n",
                         g_hip_attn_s.exchange(0.0));
        }
        if (ok) return;
        hip::demote_attn_to_cpu();
    }
#endif
    if (attention_fast(out, q, k, v, S, D::kHeads, D::kHeadDim, scale)) return;
    std::vector<float> qh(static_cast<std::size_t>(S) * D::kHeadDim),
        kh(static_cast<std::size_t>(S) * D::kHeadDim),
        vt(static_cast<std::size_t>(D::kHeadDim) * S),
        scores(static_cast<std::size_t>(S) * S),
        oh(static_cast<std::size_t>(S) * D::kHeadDim);
    for (int h = 0; h < D::kHeads; ++h) {
        const int off = h * D::kHeadDim;
        for (int s = 0; s < S; ++s) {
            const float* src_q = q + static_cast<std::size_t>(s) * D::kDim + off;
            std::memcpy(qh.data() + static_cast<std::size_t>(s) * D::kHeadDim, src_q,
                        D::kHeadDim * sizeof(float));
            std::memcpy(kh.data() + static_cast<std::size_t>(s) * D::kHeadDim,
                        k + static_cast<std::size_t>(s) * D::kDim + off, D::kHeadDim * sizeof(float));
            for (int d = 0; d < D::kHeadDim; ++d)
                vt[static_cast<std::size_t>(d) * S + s] = v[static_cast<std::size_t>(s) * D::kDim + off + d];
        }
        if (g_bfp16) {
            bfp16_quant(qh.data(), qh.size());
            bfp16_quant(kh.data(), kh.size());
        }
        gemm_at(scores.data(), S, S, D::kHeadDim, qh.data(), kh.data());
        // torch CPU SDPA upcasts the whole attention to fp32 (no bf16 rounding
        // of scores or probs) and rounds only the final output — match that.
        // softmax(scores * scale) in fp32
        for (int s = 0; s < S; ++s) {
            float* row = scores.data() + static_cast<std::size_t>(s) * S;
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < S; ++j) mx = std::max(mx, row[j]);
            double sum = 0.0;
            for (int j = 0; j < S; ++j) { row[j] = std::exp((row[j] - mx) * scale); sum += row[j]; }
            const float inv = static_cast<float>(1.0 / sum);
            for (int j = 0; j < S; ++j) row[j] = row[j] * inv;
        }
        if (g_bfp16) {
            bfp16_quant(scores.data(), scores.size());
            bfp16_quant(vt.data(), vt.size());
        }
        gemm_at(oh.data(), S, D::kHeadDim, S, scores.data(), vt.data());
        for (int s = 0; s < S; ++s)
            std::memcpy(out + static_cast<std::size_t>(s) * D::kDim + off,
                        oh.data() + static_cast<std::size_t>(s) * D::kHeadDim,
                        D::kHeadDim * sizeof(float));
    }
}

/// RoPE (use_real, interleave pairs): x[S,3072] with cos/sin tables [S,128].
void rope_apply(float* x, int S, const float* cos_t, const float* sin_t) {
    for (int s = 0; s < S; ++s) {
        float* row = x + static_cast<std::size_t>(s) * D::kDim;
        const float* cs = cos_t + static_cast<std::size_t>(s) * D::kHeadDim;
        const float* sn = sin_t + static_cast<std::size_t>(s) * D::kHeadDim;
        for (int c = 0; c < D::kDim; c += 2) {
            const int d = c % D::kHeadDim;  // head-local dim
            const float x0 = row[c], x1 = row[c + 1];
            row[c] = rbf(x0 * cs[d] - x1 * sn[d]);
            row[c + 1] = rbf(x1 * cs[d + 1] + x0 * sn[d + 1]);
        }
    }
}

/// Flux2PosEmbed over 4 axes of 32 (theta 2000), f64 like torch CPU.
void build_rope(const std::int64_t* txt_ids, const std::int64_t* img_ids,
                float* cos_t, float* sin_t, int seq_len) {
    double freq[16];
    for (int j = 0; j < 16; ++j) freq[j] = 1.0 / std::pow(D::kRopeTheta, (2.0 * j) / 32.0);
    for (int s = 0; s < seq_len; ++s) {
        const std::int64_t* ids = (s < D::kTxtLen) ? txt_ids + static_cast<std::size_t>(s) * 4
                                                   : img_ids + static_cast<std::size_t>(s - D::kTxtLen) * 4;
        for (int a = 0; a < 4; ++a) {
            const double pos = static_cast<double>(ids[a]);
            for (int j = 0; j < 16; ++j) {
                const double f = pos * freq[j];
                const float c = static_cast<float>(std::cos(f));
                const float sn = static_cast<float>(std::sin(f));
                const int base = a * 32 + 2 * j;
                cos_t[static_cast<std::size_t>(s) * D::kHeadDim + base] = c;
                cos_t[static_cast<std::size_t>(s) * D::kHeadDim + base + 1] = c;
                sin_t[static_cast<std::size_t>(s) * D::kHeadDim + base] = sn;
                sin_t[static_cast<std::size_t>(s) * D::kHeadDim + base + 1] = sn;
            }
        }
    }
}

void dump_dbg(const std::string& dir, const char* name, const std::vector<float>& v) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name + ".bin", std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}

}  // namespace

void DitModel::load(const std::string& dir) {
    std::ifstream mf(dir + "/manifest.json");
    if (!mf) throw std::runtime_error("flux2_dit: no manifest.json in " + dir);
    nlohmann::json man;
    mf >> man;
    if (const char* e = std::getenv("FLM_FLUX2_BFP16"); e && *e == '1') g_bfp16 = 1;
    if (const char* e = std::getenv("FLM_FLUX2_BFP16_KEEP_IO"); e && *e == '1') g_bfp16_keep_io = 1;
    if (const char* e = std::getenv("FLM_FLUX2_NPU_ATTNKERNEL"); e && *e == '1') g_npu_attn_kernel = 1;
    const std::string dt = man["dtype"].get<std::string>();
    if (dt != "bf16" && dt != "bfp16")  // bfp16 = values pre-rounded to the grid, stored as bf16 bits
        throw std::runtime_error("flux2_dit: manifest dtype must be bf16 or bfp16");
    std::ifstream wf(dir + "/weights.bin", std::ios::binary);
    if (!wf) throw std::runtime_error("flux2_dit: no weights.bin in " + dir);
#ifdef FLM_FLUX2_NPU
    flux2_npu_cache_begin(dir);  // <dir>/packv1.bin: skip conversion+packing on hit
#endif
    const bool load_timing = std::getenv("FLM_FLUX2_LOAD_TIMING") != nullptr;
    double t_io = 0, t_conv = 0, t_pack = 0, t_cache = 0;
    const auto now_s = [] { return std::chrono::duration<double>(
                            std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (auto& [name, info] : man["tensors"].items()) {
        const auto off = info["offset"].get<std::int64_t>();
        std::int64_t numel = 1;
        bool matrix = info["shape"].size() >= 2;  // 1-D norm gains stay bf16
        for (auto s : info["shape"]) numel *= s.get<std::int64_t>();
#ifdef FLM_FLUX2_NPU
        if (info["shape"].size() == 2 && flux2_npu_active() && !is_small_m_weight(name)) {
            const int N = static_cast<int>(info["shape"][0].get<int64_t>());
            const int K = static_cast<int>(info["shape"][1].get<int64_t>());
            const double t0 = load_timing ? now_s() : 0;
            if (const float* s = flux2_npu_cache_lookup(name, N, K)
                                    ? flux2_npu_register_cached(name, N, K)
                                    : nullptr) {
                ext_[name] = s;  // packed bytes already on disk: no read, no fp32
                if (load_timing) t_cache += now_s() - t0;
                continue;
            }
        }
#endif
        double t0 = load_timing ? now_s() : 0;
        std::vector<std::uint16_t> raw(numel);
        wf.seekg(off * 2);
        wf.read(reinterpret_cast<char*>(raw.data()), numel * 2);
        double t1 = load_timing ? now_s() : 0;
        std::vector<float> tmp(numel);
        for (std::int64_t i = 0; i < numel; ++i) tmp[i] = bf16_bits_to_f32(raw[i]);
        if (g_bfp16 && matrix && !bfp16_kept(name)) bfp16_quant(tmp.data(), tmp.size());
        double t2 = load_timing ? now_s() : 0;
#ifdef FLM_FLUX2_NPU
        if (info["shape"].size() == 2 && flux2_npu_active() && !is_small_m_weight(name)) {
            const int N = static_cast<int>(info["shape"][0].get<int64_t>());
            const int K = static_cast<int>(info["shape"][1].get<int64_t>());
            if (const float* s = flux2_npu_register_weight(name, tmp.data(), N, K)) {
                ext_[name] = s;  // packed; fp32 copy dropped (WP5.2 RAM saving)
                if (load_timing) { t_io += t1 - t0; t_conv += t2 - t1; t_pack += now_s() - t2; }
                continue;
            }
        }
#endif
        w_[name] = std::move(tmp);
        if (load_timing) { t_io += t1 - t0; t_conv += t2 - t1; }
    }
#ifdef FLM_FLUX2_NPU
    flux2_npu_cache_end();
#endif
    if (load_timing)
        std::printf("[load] dit: io=%.2fs conv=%.2fs pack=%.2fs cached=%.2fs\n", t_io, t_conv,
                    t_pack, t_cache);
    std::fflush(stdout);
    loaded_ = true;
}

void DitModel::step(const std::uint16_t* latents, const std::uint16_t* prompt_embeds,
                    const std::int64_t* txt_ids, const std::int64_t* img_ids,
                    float timestep, std::vector<std::uint16_t>& out, int img_len) {
    const int seq_len = D::kTxtLen + img_len;
    // ---- 1. timestep embedding (pipeline passes t/1000; model multiplies by 1000)
    const float t1000 = rbf(rbf(timestep) * 1000.0f);
    std::vector<float> tproj(256);
    // torch: exponent = float(-log(10000)) * arange_f32 / 128; freqs = exp(exponent);
    // args = t_f32 * freqs; cos/sin in f32. Large args (t=1000) are phase-sensitive,
    // so every step must stay in f32 exactly like torch.
    const float log10000 = static_cast<float>(std::log(10000.0));
    for (int i = 0; i < 128; ++i) {
        const float exponent = -log10000 * static_cast<float>(i) / 128.0f;
        const float freq = std::exp(exponent);
        const float args = t1000 * freq;
        tproj[i] = rbf(std::cos(args));
        tproj[128 + i] = rbf(std::sin(args));
    }
    dump_dbg(debug_dir, "00_tproj", tproj);
    std::vector<float> temb, temb2;
    linear_f(temb, 1, D::kDim, 256, tproj.data(), W("time_guidance_embed.timestep_embedder.linear_1.weight"));
    for (auto& x : temb) x = rbf(x / (1.0f + std::exp(-x)));  // SiLU
    linear_f(temb2, 1, D::kDim, D::kDim, temb.data(), W("time_guidance_embed.timestep_embedder.linear_2.weight"));
    temb = std::move(temb2);
    dump_dbg(debug_dir, "01_temb", temb);

    // ---- 2. shared modulations: mod = Linear(SiLU(temb))
    std::vector<float> silu_temb(D::kDim);
    for (int i = 0; i < D::kDim; ++i) silu_temb[i] = rbf(temb[i] / (1.0f + std::exp(-temb[i])));
    std::vector<float> mod_img, mod_txt, mod_single;
    linear_f(mod_img, 1, 6 * D::kDim, D::kDim, silu_temb.data(), W("double_stream_modulation_img.linear.weight"));
    linear_f(mod_txt, 1, 6 * D::kDim, D::kDim, silu_temb.data(), W("double_stream_modulation_txt.linear.weight"));
    linear_f(mod_single, 1, 3 * D::kDim, D::kDim, silu_temb.data(), W("single_stream_modulation.linear.weight"));
    dump_dbg(debug_dir, "02_mod_img", mod_img);
    dump_dbg(debug_dir, "02_mod_txt", mod_txt);
    dump_dbg(debug_dir, "02_mod_single", mod_single);

    // ---- 3. input projections
    std::vector<float> img_lat(img_len * D::kInCh), txt_pe(D::kTxtLen * D::kTxtCh);
    bf16_to_f32(latents, img_lat.data(), img_lat.size());
    bf16_to_f32(prompt_embeds, txt_pe.data(), txt_pe.size());
    std::vector<float> img, txt;
    linear_f(img, img_len, D::kDim, D::kInCh, img_lat.data(), W("x_embedder.weight"), true);
    linear_f(txt, D::kTxtLen, D::kDim, D::kTxtCh, txt_pe.data(), W("context_embedder.weight"), true);
    dump_dbg(debug_dir, "03_img0", img);
    dump_dbg(debug_dir, "03_txt0", txt);

    // ---- 4. RoPE tables [1536,128]
    std::vector<float> cos_t(seq_len * D::kHeadDim), sin_t(seq_len * D::kHeadDim);
    build_rope(txt_ids, img_ids, cos_t.data(), sin_t.data(), seq_len);
    dump_dbg(debug_dir, "04_rope_cos", cos_t);
    dump_dbg(debug_dir, "04_rope_sin", sin_t);

    // scratch
    std::vector<float> a, b, c, d, e, f, g;

    // ---- 5. double-stream blocks
    for (int blk = 0; blk < D::kDoubleBlocks; ++blk) {
        const std::string p = "transformer_blocks." + std::to_string(blk) + ".";
        const float* mi = mod_img.data();  // sets: [msa, mlp] of (shift,scale,gate)
        const float* mt = mod_txt.data();
        // img stream pre-attn
        a = img; layer_norm_rows(a.data(), img_len, D::kDim, D::kEps);
        modulate(a.data(), img_len, D::kDim, mi + D::kDim, mi);            // scale_msa, shift_msa
        b = txt; layer_norm_rows(b.data(), D::kTxtLen, D::kDim, D::kEps);
        modulate(b.data(), D::kTxtLen, D::kDim, mt + D::kDim, mt);            // c_scale_msa, c_shift_msa
        // qkv (img side: to_q/k/v ; txt side: add_q/k_proj, add_v_proj)
        std::vector<float> qi, ki, vi, qt, kt, vt;
        linear_f_qkv(qi, ki, vi, img_len, D::kDim, D::kDim, a.data(), W(p + "attn.to_q.weight"),
                     W(p + "attn.to_k.weight"), W(p + "attn.to_v.weight"));
        linear_f_qkv(qt, kt, vt, D::kTxtLen, D::kDim, D::kDim, b.data(),
                     W(p + "attn.add_q_proj.weight"), W(p + "attn.add_k_proj.weight"),
                     W(p + "attn.add_v_proj.weight"));
        // QK RMSNorm BEFORE RoPE
        rmsnorm_heads(qi.data(), img_len * D::kHeads, W(p + "attn.norm_q.weight"), D::kEps);
        rmsnorm_heads(ki.data(), img_len * D::kHeads, W(p + "attn.norm_k.weight"), D::kEps);
        rmsnorm_heads(qt.data(), D::kTxtLen * D::kHeads, W(p + "attn.norm_added_q.weight"), D::kEps);
        rmsnorm_heads(kt.data(), D::kTxtLen * D::kHeads, W(p + "attn.norm_added_k.weight"), D::kEps);
        // concat [txt | img]
        std::vector<float> q(seq_len * D::kDim), k(seq_len * D::kDim), v(seq_len * D::kDim);
        std::memcpy(q.data(), qt.data(), qt.size() * sizeof(float));
        std::memcpy(q.data() + static_cast<std::size_t>(D::kTxtLen) * D::kDim, qi.data(), qi.size() * sizeof(float));
        std::memcpy(k.data(), kt.data(), kt.size() * sizeof(float));
        std::memcpy(k.data() + static_cast<std::size_t>(D::kTxtLen) * D::kDim, ki.data(), ki.size() * sizeof(float));
        std::memcpy(v.data(), vt.data(), vt.size() * sizeof(float));
        std::memcpy(v.data() + static_cast<std::size_t>(D::kTxtLen) * D::kDim, vi.data(), vi.size() * sizeof(float));
        rope_apply(q.data(), seq_len, cos_t.data(), sin_t.data());
        rope_apply(k.data(), seq_len, cos_t.data(), sin_t.data());
        if (blk == 0) {  // oracle for the NPU VisionAttention kernel (WP3.1)
            dump_dbg(debug_dir, "05a_q_b0", q);
            dump_dbg(debug_dir, "05b_k_b0", k);
            dump_dbg(debug_dir, "05c_v_b0", v);
        }
        // attention + split outputs
        std::vector<float> attn_out(seq_len * D::kDim);
        joint_attention(attn_out.data(), q.data(), k.data(), v.data(), seq_len);
        std::vector<float> o_txt, o_img;
        linear_f(o_txt, D::kTxtLen, D::kDim, D::kDim, attn_out.data(), W(p + "attn.to_add_out.weight"));
        linear_f(o_img, img_len, D::kDim, D::kDim,
                 attn_out.data() + static_cast<std::size_t>(D::kTxtLen) * D::kDim, W(p + "attn.to_out.0.weight"));
        // gated residuals
        add_gated(img.data(), img_len, D::kDim, mi + 2 * D::kDim, o_img.data());  // gate_msa
        add_gated(txt.data(), D::kTxtLen, D::kDim, mt + 2 * D::kDim, o_txt.data());  // c_gate_msa
        // FF img
        c = img; layer_norm_rows(c.data(), img_len, D::kDim, D::kEps);
        modulate(c.data(), img_len, D::kDim, mi + 4 * D::kDim, mi + 3 * D::kDim);  // scale_mlp, shift_mlp
        linear_f(d, img_len, 2 * D::kMlpInner, D::kDim, c.data(), W(p + "ff.linear_in.weight"));
        swiglu(d.data(), img_len, D::kMlpInner, e);
        linear_f(f, img_len, D::kDim, D::kMlpInner, e.data(), W(p + "ff.linear_out.weight"));
        add_gated(img.data(), img_len, D::kDim, mi + 5 * D::kDim, f.data());       // gate_mlp
        // FF txt
        c = txt; layer_norm_rows(c.data(), D::kTxtLen, D::kDim, D::kEps);
        modulate(c.data(), D::kTxtLen, D::kDim, mt + 4 * D::kDim, mt + 3 * D::kDim);
        linear_f(d, D::kTxtLen, 2 * D::kMlpInner, D::kDim, c.data(), W(p + "ff_context.linear_in.weight"));
        swiglu(d.data(), D::kTxtLen, D::kMlpInner, e);
        linear_f(f, D::kTxtLen, D::kDim, D::kMlpInner, e.data(), W(p + "ff_context.linear_out.weight"));
        add_gated(txt.data(), D::kTxtLen, D::kDim, mt + 5 * D::kDim, f.data());       // c_gate_mlp
        if (blk == 0) { dump_dbg(debug_dir, "05_img_b0", img); dump_dbg(debug_dir, "05_txt_b0", txt); }
    }

    // ---- 6. single-stream blocks over [txt | img]
    std::vector<float> x(seq_len * D::kDim);
    std::memcpy(x.data(), txt.data(), txt.size() * sizeof(float));
    std::memcpy(x.data() + static_cast<std::size_t>(D::kTxtLen) * D::kDim, img.data(), img.size() * sizeof(float));
    for (int blk = 0; blk < D::kSingleBlocks; ++blk) {
        const std::string p = "single_transformer_blocks." + std::to_string(blk) + ".";
        const float* ms = mod_single.data();  // (shift, scale, gate)
        if (blk == 0) dump_dbg(debug_dir, "06a_x_in", x);
        a = x; layer_norm_rows(a.data(), seq_len, D::kDim, D::kEps);
        modulate(a.data(), seq_len, D::kDim, ms + D::kDim, ms);
        if (blk == 0) dump_dbg(debug_dir, "06f_a", a);
        linear_f(b, seq_len, 3 * D::kDim + 2 * D::kMlpInner, D::kDim, a.data(),
                 W(p + "attn.to_qkv_mlp_proj.weight"));
        if (blk == 0) dump_dbg(debug_dir, "06g_b", b);
        // split qkv | mlp
        std::vector<float> q(seq_len * D::kDim), k(seq_len * D::kDim), v(seq_len * D::kDim);
        for (int s = 0; s < seq_len; ++s) {
            const float* row = b.data() + static_cast<std::size_t>(s) * (3 * D::kDim + 2 * D::kMlpInner);
            std::memcpy(q.data() + static_cast<std::size_t>(s) * D::kDim, row, D::kDim * sizeof(float));
            std::memcpy(k.data() + static_cast<std::size_t>(s) * D::kDim, row + D::kDim, D::kDim * sizeof(float));
            std::memcpy(v.data() + static_cast<std::size_t>(s) * D::kDim, row + 2 * D::kDim, D::kDim * sizeof(float));
        }
        rmsnorm_heads(q.data(), seq_len * D::kHeads, W(p + "attn.norm_q.weight"), D::kEps);
        rmsnorm_heads(k.data(), seq_len * D::kHeads, W(p + "attn.norm_k.weight"), D::kEps);
        rope_apply(q.data(), seq_len, cos_t.data(), sin_t.data());
        rope_apply(k.data(), seq_len, cos_t.data(), sin_t.data());
        if (blk == 0) {
            dump_dbg(debug_dir, "06c_q_s0", q);
            dump_dbg(debug_dir, "06d_k_s0", k);
            dump_dbg(debug_dir, "06e_v_s0", v);
        }
        std::vector<float> attn_out(seq_len * D::kDim);
        const char* npu_dir = (blk == 0) ? std::getenv("FLM_FLUX2_NPU_ATTN") : nullptr;
        const char* npu_tool = std::getenv("FLM_FLUX2_NPU_TOOL");
        const char* npu_xcl = std::getenv("FLM_FLUX2_NPU_XCLBIN");
        if (npu_dir && *npu_dir && npu_tool && npu_xcl && seq_len == D::kSeqLen) {
            // attention on the NPU xclbin via the attn128_host tool (WP3.3 block harness)
            const std::string d = npu_dir;
            auto wr = [&](const char* nm, const std::vector<float>& t) {
                std::vector<std::uint16_t> h(t.size());
                f32_to_bf16(t.data(), h.data(), t.size());
                std::ofstream f(d + nm, std::ios::binary);
                if (!f) throw std::runtime_error("flux2_dit: cannot write " + d + nm);
                f.write(reinterpret_cast<const char*>(h.data()), h.size() * 2);
            };
            wr("q.bin", q); wr("k.bin", k); wr("v.bin", v);
            const std::string cmd = std::string(npu_tool) + " --xclbin " + npu_xcl + " --data " + d + " --out " + d + "o.bin --runs 1 --padzero";
            const int rc = std::system(cmd.c_str());
            if (rc != 0) throw std::runtime_error("flux2_dit: NPU attention failed rc=" + std::to_string(rc));
            std::vector<std::uint16_t> h(std::size_t(seq_len) * D::kDim);
            std::ifstream f(d + "o.bin", std::ios::binary);
            if (!f.read(reinterpret_cast<char*>(h.data()), h.size() * 2))
                throw std::runtime_error("flux2_dit: o.bin short read");
            bf16_to_f32(h.data(), attn_out.data(), h.size());
        } else {
            joint_attention(attn_out.data(), q.data(), k.data(), v.data(), seq_len);
        }
        // mlp half: [1536, 18432] -> SwiGLU -> [1536, 9216]
        std::vector<float> mlp_in(static_cast<std::size_t>(seq_len) * 2 * D::kMlpInner);
        for (int s = 0; s < seq_len; ++s) {
            const float* row = b.data() + static_cast<std::size_t>(s) * (3 * D::kDim + 2 * D::kMlpInner) + 3 * D::kDim;
            std::memcpy(mlp_in.data() + static_cast<std::size_t>(s) * 2 * D::kMlpInner, row,
                        2 * D::kMlpInner * sizeof(float));
        }
        swiglu(mlp_in.data(), seq_len, D::kMlpInner, c);
        // cat [attn_out, swiglu] -> to_out
        std::vector<float> cat(static_cast<std::size_t>(seq_len) * (D::kDim + D::kMlpInner));
        for (int s = 0; s < seq_len; ++s) {
            float* dst = cat.data() + static_cast<std::size_t>(s) * (D::kDim + D::kMlpInner);
            std::memcpy(dst, attn_out.data() + static_cast<std::size_t>(s) * D::kDim, D::kDim * sizeof(float));
            std::memcpy(dst + D::kDim, c.data() + static_cast<std::size_t>(s) * D::kMlpInner,
                        D::kMlpInner * sizeof(float));
        }
        linear_f(d, seq_len, D::kDim, D::kDim + D::kMlpInner, cat.data(), W(p + "attn.to_out.weight"));
        add_gated(x.data(), seq_len, D::kDim, ms + 2 * D::kDim, d.data());  // gate
        if (blk == 0) dump_dbg(debug_dir, "06_x_s0", x);
        if (blk == 0) dump_dbg(debug_dir, "06b_x_out", x);
    }

    // ---- 7. drop txt tokens, norm_out (AdaLayerNormContinuous), proj_out
    std::vector<float> img_out(x.begin() + static_cast<std::size_t>(D::kTxtLen) * D::kDim, x.end());
    std::vector<float> out_mod;
    linear_f(out_mod, 1, 2 * D::kDim, D::kDim, silu_temb.data(), W("norm_out.linear.weight"));
    layer_norm_rows(img_out.data(), img_len, D::kDim, D::kEps);
    modulate(img_out.data(), img_len, D::kDim, out_mod.data(), out_mod.data() + D::kDim);  // scale, shift
    dump_dbg(debug_dir, "07_img_norm_out", img_out);
    linear_f(g, img_len, D::kInCh, D::kDim, img_out.data(), W("proj_out.weight"), true);

    out.resize(g.size());
    f32_to_bf16(g.data(), out.data(), g.size());
}

void euler_flowmatch_step(const std::uint16_t* latents, const std::uint16_t* v,
                          float sigma, float sigma_next, int n,
                          std::vector<std::uint16_t>& next) {
    next.resize(n);
    const float ds = sigma_next - sigma;
    for (int i = 0; i < n; ++i) {
        const float x = bf16_bits_to_f32(latents[i]);
        const float vv = bf16_bits_to_f32(v[i]);
        const float delta = rbf(ds * vv);  // bf16 tensor * f32 scalar -> bf16
        const float r = rbf(x + delta);
        next[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(r) >> 16);
    }
}

}  // namespace flm::flux2
