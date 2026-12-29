/*!
 * Copyright (c) 2026 Xcsi.
 * \file flux2_vae.cpp
 * \brief FLUX.2 VAE decoder implementation (fp32 CPU, AVX-512 GEMM path).
 */
#include "flux2_vae.hpp"
#ifdef FLM_FLUX2_HIP
#include "flux2_hip_probe.hpp"
#include "flux2_vae_hip.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>

#include <nlohmann/json.hpp>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace flm::flux2 {
namespace {

static const bool g_conv_selfcheck = getenv("FLM_CONV_SELFCHECK") != nullptr;
static const bool g_conv_timing = getenv("FLM_CONV_TIMING") != nullptr;
static const bool g_conv_bf16 = getenv("FLM_VAE_FP32") == nullptr;  // dpbf16 default (WP5.1b)
static inline float bf16_round(float f) {  // RNE to bf16 grid, fp32 storage
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return std::bit_cast<float>((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}
static std::atomic<double> g_conv_seconds{0.0};
static std::atomic<double> g_gn_seconds{0.0};
static std::atomic<double> g_silu_seconds{0.0};
static std::atomic<double> g_misc_seconds{0.0};
struct StageTimer {
    std::atomic<double>& dst;
    std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
    explicit StageTimer(std::atomic<double>& d) : dst(d) {}
    ~StageTimer() { dst += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

/// Reusable scratch slots: decode() is serialized (engine mutex); per-call
/// std::vector buffers were faulting ~2 GB of fresh pages per decode.
/// resize() zero-fills only on growth and every buffer is fully written
/// before it is read.
float* use(int i, size_t n) {
    static std::vector<std::vector<float>> s(16);
    auto& v = s[i];
    if (v.size() < n) v.resize(n);
    return v.data();
}

/// Run fn(i) for i in [0, n) on hardware threads (chunked, no OpenMP dependency).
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

constexpr int kMBlock = 256;  // im2col rows per block: 256*K*4 B stays L2-friendly

#if defined(__AVX512F__)
inline float dot_avx512(const float* __restrict a, const float* __restrict b, int K) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= K; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= K; i += 16) acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < K; ++i) acc += a[i] * b[i];
    return acc;
}
#define FLM_DOT dot_avx512
#else
inline float dot_portable(const float* __restrict a, const float* __restrict b, int K) {
    float acc = 0.f;
    for (int i = 0; i < K; ++i) acc += a[i] * b[i];
    return acc;
}
#define FLM_DOT dot_portable
#endif

void silu_inplace(float* data, size_t n) {
    struct G { std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
               ~G() { if (g_conv_timing) g_silu_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } } gtimer;
    parallel_for(static_cast<int>((n + 8191) / 8192), [&](int blk) {
        const size_t lo = static_cast<size_t>(blk) * 8192, hi = std::min(n, lo + 8192);
        for (size_t i = lo; i < hi; ++i) data[i] = data[i] / (1.f + std::exp(-data[i]));
    });
}

/// GroupNorm over C channels (groups g), spatial size HW, affine.
/// eps=1e-6: the FLUX.2 VAE passes resnet_eps=1e-6 to every GroupNorm
/// (resnets, mid attention group_norm, conv_norm_out) — verified against diffusers.
void groupnorm(float* x, int C, int64_t HW, int g, const float* w, const float* b, float eps = 1e-6f) {
    struct G { std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
               ~G() { if (g_conv_timing) g_gn_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } } gtimer;
    const int cpg = C / g;
    parallel_for(g, [&](int gi) {
        const float* wp = w + gi * cpg;
        const float* bp = b + gi * cpg;
        double sum = 0.0, sq = 0.0;
        const int64_t n = static_cast<int64_t>(cpg) * HW;
        float* base = x + static_cast<int64_t>(gi) * cpg * HW;
        for (int64_t i = 0; i < n; ++i) { sum += base[i]; sq += static_cast<double>(base[i]) * base[i]; }
        const float mean = static_cast<float>(sum / n);
        const float var = static_cast<float>(sq / n - static_cast<double>(mean) * mean);
        const float inv = 1.f / std::sqrt(var + eps);
        for (int c = 0; c < cpg; ++c) {
            const float scale = inv * wp[c];
            const float shift = bp[c] - mean * scale;
            float* row = base + static_cast<int64_t>(c) * HW;
            for (int64_t i = 0; i < HW; ++i) row[i] = row[i] * scale + shift;
        }
    });
}

/// y[i] = a[i] + b[i]
void add_into(float* y, const float* a, const float* b, size_t n) {
    parallel_for(static_cast<int>((n + 8191) / 8192), [&](int blk) {
        const size_t lo = static_cast<size_t>(blk) * 8192, hi = std::min(n, lo + 8192);
        for (size_t i = lo; i < hi; ++i) y[i] = a[i] + b[i];
    });
}

/// Nearest-neighbor 2x upsample of a [C,H,W] plane.
void upsample_nearest_2x(const float* x, float* y, int C, int H, int W) {
    const int H2 = 2 * H, W2 = 2 * W;
    parallel_for(C, [&](int c) {
        const float* sx = x + static_cast<int64_t>(c) * H * W;
        float* sy = y + static_cast<int64_t>(c) * H2 * W2;
        for (int h = 0; h < H; ++h)
            for (int w = 0; w < W; ++w) {
                const float v = sx[static_cast<int64_t>(h) * W + w];
                float* d = sy + static_cast<int64_t>(2 * h) * W2 + 2 * w;
                d[0] = d[1] = d[W2] = d[W2 + 1] = v;
            }
    });
}

/// Conv2d stride 1 pad `pad`, kernel k x k, via im2col + gemm_at with M blocking.
/// x: [Ci,H,W], w: [Co,Ci,k,k] (row-major = B[Co][Ci*k*k]), b: [Co], y: [Co,H,W].
void conv2d_generic(float* y, const float* x, const float* w, const float* bias,
            int Ci, int Co, int H, int W, int k, int pad) {
    const int K = Ci * k * k;
    const int M = H * W;
    const int blocks = (M + kMBlock - 1) / kMBlock;
    parallel_for(blocks, [&](int b) {
        const int m0 = b * kMBlock, m1 = std::min(M, m0 + kMBlock), Mb = m1 - m0;
        std::vector<float> A(static_cast<size_t>(Mb) * K);
        std::vector<float> Cblk(static_cast<size_t>(Mb) * Co);
        // im2col: A[m][ci][kh][kw] = x[ci][h+kh-pad][w+kw-pad]
        for (int m = 0; m < Mb; ++m) {
            const int h = (m0 + m) / W, cw = (m0 + m) % W;
            float* dst = A.data() + static_cast<size_t>(m) * K;
            for (int ci = 0; ci < Ci; ++ci) {
                const float* plane = x + static_cast<int64_t>(ci) * H * W;
                for (int kh = 0; kh < k; ++kh) {
                    const int sh = h + kh - pad;
                    for (int kw = 0; kw < k; ++kw) {
                        const int sw = cw + kw - pad;
                        const float v = (sh >= 0 && sh < H && sw >= 0 && sw < W)
                                            ? plane[static_cast<int64_t>(sh) * W + sw] : 0.f;
                        dst[(static_cast<int64_t>(ci) * k + kh) * k + kw] = v;
                    }
                }
            }
        }
        gemm_at(Cblk.data(), Mb, Co, K, A.data(), w, bias);
        for (int m = 0; m < Mb; ++m)
            for (int co = 0; co < Co; ++co)
                y[static_cast<int64_t>(co) * H * W + m0 + m] = Cblk[static_cast<size_t>(m) * Co + co];
    });
}

#if defined(__AVX512F__)
/// Pack W [N,K] row-major into Bp[k][nb][16] = W[nb*16+j][k], zero-padded in N.
/// Enables the implicit-GEMM conv: one zmm load of Bp feeds 16 FMAs.
void pack_wt(const float* W, int N, int K, std::vector<float>& Bp, int& NB) {
    NB = (N + 15) / 16;
    Bp.assign(static_cast<size_t>(K) * NB * 16, 0.f);
    for (int n = 0; n < N; ++n) {
        const int nb = n / 16, j = n % 16;
        const float* src = W + static_cast<size_t>(n) * K;
        for (int kk = 0; kk < K; ++kk)
            Bp[(static_cast<size_t>(kk) * NB + nb) * 16 + j] = src[kk];
    }
}

#if defined(__AVX512BF16__)
static inline uint16_t f32_to_bf16(float f) {  // RNE to bf16, stored as bits
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/// Conv2d stride 1 on the bf16 grid (WP5.1b): VDPBF16PS does 2 bf16 MACs per
/// instruction into fp32 accumulators (~2x the fp32 FMA rate on Zen 5).
/// k=3 taps pair as (kw0,kw1) + (kw2, dummy): the dummy lane carries the next
/// column's value against a zero weight, so every pair is one contiguous
/// 32-bit broadcast. Weights and activations are RNE-rounded to bf16; the
/// accumulator and bias stay fp32 (standalone gate: PSNR 73 dB on 512x512).
void conv2d_bf16(float* y, const float* x, const float* w, const float* bias,
                 int Ci, int Co, int H, int W, int k, int pad) {
    const int K = Ci * k * k;
    const int PQ = (k + 1) / 2;              // pairs per (ci,kh)
    const int PP = Ci * k * PQ;              // total pairs
    const int NB = (Co + 15) / 16;
    std::vector<uint32_t> Bp(static_cast<size_t>(PP) * NB * 16, 0u);
    for (int n = 0; n < Co; ++n) {
        const int nb = n / 16, j = n % 16;
        const float* src = w + static_cast<size_t>(n) * K;
        for (int ci = 0; ci < Ci; ++ci)
            for (int kh = 0; kh < k; ++kh)
                for (int q = 0; q < PQ; ++q) {
                    const int t0 = q * 2, t1 = t0 + 1;
                    const int base = ((ci * k + kh) * k);
                    const uint32_t lo = f32_to_bf16(src[base + t0]);
                    const uint32_t hi = (t1 < k) ? f32_to_bf16(src[base + t1]) : 0u;
                    Bp[(static_cast<size_t>((ci * k + kh) * PQ + q)) * NB * 16 + nb * 16 + j] =
                        lo | (hi << 16);
                }
    }
    std::vector<float> bpad(static_cast<size_t>(NB) * 16, 0.f);
    if (bias) std::memcpy(bpad.data(), bias, Co * sizeof(float));

    const int Hp = H + 2 * pad, Wp = W + 2 * pad + 16;
    static std::vector<uint16_t> xp;  // bf16 padded input (serialized by engine mutex)
    xp.assign(static_cast<size_t>(Ci) * Hp * Wp, uint16_t(0));
    for (int ci = 0; ci < Ci; ++ci) {
        uint16_t* plane = xp.data() + static_cast<size_t>(ci) * Hp * Wp;
        const float* src = x + static_cast<size_t>(ci) * H * W;
        for (int h = 0; h < H; ++h) {
            uint16_t* d = plane + static_cast<size_t>(h + pad) * Wp + pad;
            const float* srow = src + static_cast<size_t>(h) * W;
            for (int ww = 0; ww < W; ++ww) d[ww] = f32_to_bf16(srow[ww]);
        }
    }

    parallel_for(H, [&](int h) {
        alignas(64) float tcol[16];
        for (int w0 = 0; w0 < W; w0 += 16) {
            const int mw = std::min(16, W - w0);
            if (mw == 16) {
                for (int nb = 0; nb < NB; ++nb) {
                    __m512 acc[16];
                    const __m512 bv = _mm512_loadu_ps(bpad.data() + nb * 16);
                    for (int j = 0; j < 16; ++j) acc[j] = bv;
                    for (int ci = 0; ci < Ci; ++ci) {
                        const uint16_t* plane = xp.data() + static_cast<size_t>(ci) * Hp * Wp;
                        for (int kh = 0; kh < k; ++kh) {
                            const uint16_t* row = plane + static_cast<size_t>(h + kh) * Wp + w0;
                            const uint32_t* brow = Bp.data() + static_cast<size_t>(ci * k + kh) * PQ * NB * 16 + nb * 16;
                            for (int q = 0; q < PQ; ++q, brow += NB * 16) {
                                const __m512i b = _mm512_loadu_si512(brow);
                                const uint16_t* a = row + 2 * q;
                                for (int j = 0; j < 16; ++j) {
                                    uint32_t av;
                                    std::memcpy(&av, a + j, 4);  // pair (tap 2q, tap 2q+1)
                                    acc[j] = _mm512_dpbf16_ps(acc[j],
                                        (__m512bh)_mm512_set1_epi32(static_cast<int>(av)),
                                        (__m512bh)b);
                                }
                            }
                        }
                    }
                    for (int l = 0, lmax = std::min(16, Co - nb * 16); l < lmax; ++l) {
                        for (int j = 0; j < 16; ++j) tcol[j] = acc[j][l];
                        _mm512_storeu_ps(y + static_cast<size_t>(nb * 16 + l) * H * W
                                             + static_cast<size_t>(h) * W + w0,
                                         _mm512_load_ps(tcol));
                    }
                }
            } else {  // trailing partial tile: scalar on the bf16 grid
                for (int j = 0; j < mw; ++j) {
                    const int ww = w0 + j;
                    for (int n = 0; n < Co; ++n) {
                        const int nb = n / 16, jj = n % 16;
                        float s = bpad[n];
                        int kk = 0;
                        for (int ci = 0; ci < Ci; ++ci) {
                            const uint16_t* plane = xp.data() + static_cast<size_t>(ci) * Hp * Wp;
                            for (int kh = 0; kh < k; ++kh)
                                for (int kw = 0; kw < k; ++kw, ++kk)
                                    s += std::bit_cast<float>(static_cast<uint32_t>(
                                             plane[static_cast<size_t>(h + kh) * Wp + ww + kw]) << 16)
                                         * bf16_round(w[static_cast<size_t>(n) * K + kk]);
                        }
                        y[static_cast<size_t>(n) * H * W + static_cast<size_t>(h) * W + ww] = s;
                    }
                }
            }
        }
    });
}
#endif

/// Conv2d stride 1 — implicit GEMM, no im2col (WP5.1). Micro-kernel: 16 output
/// pixels (contiguous w) x 16 channels, 16 zmm accumulators, explicit
/// _mm512_fmadd_ps (immune to -ffp-contract). Input is zero-padded once per
/// conv; the k-loop reads shifted padded rows directly (L1-resident tile).
void conv2d(float* y, const float* x, const float* w, const float* bias,
            int Ci, int Co, int H, int W, int k, int pad) {
#if defined(__AVX512BF16__)
    if (g_conv_bf16) {
        const auto tc0 = std::chrono::steady_clock::now();
        conv2d_bf16(y, x, w, bias, Ci, Co, H, W, k, pad);
        if (g_conv_timing) {
            g_conv_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
            std::printf("[convtime] bf16 Ci=%d Co=%d %dx%d k=%d p=%d cum=%.3fs\n", Ci, Co, H, W, k, pad,
                        g_conv_seconds.load());
        }
        return;
    }
#endif
    const auto tc0 = std::chrono::steady_clock::now();
    const int K = Ci * k * k;
    std::vector<float> Bp;
    int NB = 0;
    pack_wt(w, Co, K, Bp, NB);
    std::vector<float> bpad(static_cast<size_t>(NB) * 16, 0.f);
    if (bias) std::memcpy(bpad.data(), bias, Co * sizeof(float));

    const int Hp = H + 2 * pad, Wp = W + 2 * pad + 16;  // +16: read slack for the 16-wide tile
    // Shared scratch: conv2d is called serially (generation is serialized by
    // the engine mutex); workers only READ xp after the caller fills it.
    static std::vector<float> xp;
    xp.resize(static_cast<size_t>(Ci) * Hp * Wp);  // zeroed on first growth
    for (int ci = 0; ci < Ci; ++ci) {
        float* plane = xp.data() + static_cast<size_t>(ci) * Hp * Wp;
        const float* src = x + static_cast<size_t>(ci) * H * W;
        if (pad > 0) {
            std::memset(plane, 0, static_cast<size_t>(pad) * Wp * sizeof(float));
            std::memset(plane + static_cast<size_t>(H + pad) * Wp, 0,
                        static_cast<size_t>(pad) * Wp * sizeof(float));
        }
        for (int h = 0; h < H; ++h) {
            float* d = plane + static_cast<size_t>(h + pad) * Wp;
            std::memcpy(d + pad, src + static_cast<size_t>(h) * W, W * sizeof(float));
            std::memset(d, 0, pad * sizeof(float));
            std::memset(d + pad + W, 0, (pad + 16) * sizeof(float));  // right pad + slack
        }
    }

    parallel_for(H, [&](int h) {
        for (int w0 = 0; w0 < W; w0 += 16) {
            const int mw = std::min(16, W - w0);
            if (mw == 16) {
            for (int nb = 0; nb < NB; ++nb) {
                __m512 acc[16];
                const __m512 b0 = _mm512_loadu_ps(bpad.data() + nb * 16);
                for (int j = 0; j < 16; ++j) acc[j] = b0;
                int kk = 0;
                for (int ci = 0; ci < Ci; ++ci) {
                    const float* plane = xp.data() + static_cast<size_t>(ci) * Hp * Wp;
                    for (int kh = 0; kh < k; ++kh) {
                        // padded col of pixel w at tap kw = w + pad + (kw - pad) = w + kw
                        const float* row = plane + static_cast<size_t>(h + kh) * Wp + w0;
                        for (int kw = 0; kw < k; ++kw, ++kk) {
                            const __m512 b = _mm512_loadu_ps(Bp.data() + (static_cast<size_t>(kk) * NB + nb) * 16);
                            const float* a = row + kw;
                            for (int j = 0; j < 16; ++j)
                                acc[j] = _mm512_fmadd_ps(_mm512_set1_ps(a[j]), b, acc[j]);
                        }
                    }
                }
                // acc[j][l] = channel nb*16+l of pixel w0+j -> y[n][h][w]: transpose
                // the 16x16 block through a stack tile, then store 16-pixel rows.
                alignas(64) float tile[16][16];
                for (int j = 0; j < 16; ++j) _mm512_store_ps(&tile[j][0], acc[j]);
                const int nmax = std::min(16, Co - nb * 16);
                for (int l = 0; l < nmax; ++l) {
                    alignas(64) float col[16];
                    for (int j = 0; j < 16; ++j) col[j] = tile[j][l];
                    _mm512_storeu_ps(y + static_cast<size_t>(nb * 16 + l) * H * W
                                         + static_cast<size_t>(h) * W + w0,
                                     _mm512_load_ps(col));
                }
            }
            } else {  // trailing partial pixel tile: scalar (rare: W % 16 != 0)
                for (int j = 0; j < mw; ++j) {
                    const int w = w0 + j;
                    for (int n = 0; n < Co; ++n) {
                        const int nb = n / 16, jj = n % 16;
                        float s = bpad[n];
                        int kk = 0;
                        for (int ci = 0; ci < Ci; ++ci) {
                            const float* plane = xp.data() + static_cast<size_t>(ci) * Hp * Wp;
                            for (int kh = 0; kh < k; ++kh)
                                for (int kw = 0; kw < k; ++kw, ++kk)
                                    s += plane[static_cast<size_t>(h + kh) * Wp + w + kw] * Bp[(static_cast<size_t>(kk) * NB + nb) * 16 + jj];
                        }
                        y[static_cast<size_t>(n) * H * W + static_cast<size_t>(h) * W + w] = s;
                    }
                }
            }
        }
    });
    if (g_conv_selfcheck) {
        std::vector<float> ref(static_cast<size_t>(Co) * H * W);
        conv2d_generic(ref.data(), x, w, bias, Ci, Co, H, W, k, pad);
        double mx = 0; std::size_t at = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double d = std::abs(y[i] - ref[i]);
            if (d > mx) { mx = d; at = i; }
        }
        std::printf("[convchk] Ci=%d Co=%d %dx%d k=%d p=%d maxdiff=%.3e at %zu (n=%zu h=%zu w=%zu) got=%.6f ref=%.6f\n",
                    Ci, Co, H, W, k, pad, mx, at, at / (H * W), (at / W) % H, at % W,
                    y[at], ref[at]);
    }
    if (g_conv_timing) {
        g_conv_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        std::printf("[convtime] Ci=%d Co=%d %dx%d k=%d p=%d cum=%.3fs\n", Ci, Co, H, W, k, pad,
                    g_conv_seconds.load());
    }
}
#else
void conv2d(float* y, const float* x, const float* w, const float* bias,
            int Ci, int Co, int H, int W, int k, int pad) {
    conv2d_generic(y, x, w, bias, Ci, Co, H, W, k, pad);
}
#endif

/// ResnetBlock2D: y = (shortcut(x) or x) + conv2(SiLU(GN2(conv1(SiLU(GN1(x)))))).
/// x has Ci channels, y has Co channels (separate buffers; Ci==Co iff no shortcut).
void resnet_block(WeightSet& w, const std::string& p, const float* x, float* y,
                  int Ci, int Co, int H, int W) {
    const int64_t HW = static_cast<int64_t>(H) * W;
    float* h = use(0, static_cast<size_t>(Ci) * HW);
    std::memcpy(h, x, static_cast<size_t>(Ci) * HW * sizeof(float));
    groupnorm(h, Ci, HW, 32, w.ptr(p + ".norm1.weight"), w.ptr(p + ".norm1.bias"));
    silu_inplace(h, static_cast<size_t>(Ci) * HW);
    float* out = use(1, static_cast<size_t>(Co) * HW);
    conv2d(out, h, w.ptr(p + ".conv1.weight"), w.ptr(p + ".conv1.bias"), Ci, Co, H, W, 3, 1);
    groupnorm(out, Co, HW, 32, w.ptr(p + ".norm2.weight"), w.ptr(p + ".norm2.bias"));
    silu_inplace(out, static_cast<size_t>(Co) * HW);
    float* out2 = use(2, static_cast<size_t>(Co) * HW);
    conv2d(out2, out, w.ptr(p + ".conv2.weight"), w.ptr(p + ".conv2.bias"), Co, Co, H, W, 3, 1);
    if (w.has(p + ".conv_shortcut.weight")) {
        float* sc = use(3, static_cast<size_t>(Co) * HW);
        conv2d(sc, x, w.ptr(p + ".conv_shortcut.weight"), w.ptr(p + ".conv_shortcut.bias"),
               Ci, Co, H, W, 1, 0);
        add_into(y, sc, out2, static_cast<size_t>(Co) * HW);
    } else {
        add_into(y, x, out2, static_cast<size_t>(Co) * HW);
    }
}

/// VAE mid attention: GN(32, eps 1e-6) -> q,k,v Linear(512) -> SINGLE head of 512
/// (UNetMidBlock2D passes attention_head_dim=block_out_channels[-1]) -> softmax
/// (scale 1/sqrt(512), fp32) -> to_out, residual. x is [C][HW] CHW, updated in place.
void mid_attention(WeightSet& w, float* x, int C, int HW) {
    StageTimer tm(g_misc_seconds);
    const std::string p = "decoder.mid_block.attentions.0";
    float* xn = use(4, static_cast<size_t>(C) * HW);
    std::memcpy(xn, x, static_cast<size_t>(C) * HW * sizeof(float));
    groupnorm(xn, C, HW, 32, w.ptr(p + ".group_norm.weight"), w.ptr(p + ".group_norm.bias"));
    // x is [C][HW]; GEMM wants rows=tokens: build token-major [HW][C]
    float* tok = use(5, static_cast<size_t>(HW) * C);
    parallel_for(C, [&](int c) {
        for (int t = 0; t < HW; ++t) tok[static_cast<size_t>(t) * C + c] = xn[static_cast<int64_t>(c) * HW + t];
    });
    float* q = use(6, static_cast<size_t>(HW) * C);
    float* k = use(7, static_cast<size_t>(HW) * C);
    float* v = use(8, static_cast<size_t>(HW) * C);
    gemm_at(q, HW, C, C, tok, w.ptr(p + ".to_q.weight"), w.ptr(p + ".to_q.bias"));
    gemm_at(k, HW, C, C, tok, w.ptr(p + ".to_k.weight"), w.ptr(p + ".to_k.bias"));
    gemm_at(v, HW, C, C, tok, w.ptr(p + ".to_v.weight"), w.ptr(p + ".to_v.bias"));
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));
    float* attn = use(10, static_cast<size_t>(HW) * HW);
    float* v_t = use(9, static_cast<size_t>(C) * HW);  // [C][HW] = v^T
    parallel_for(C, [&](int c) {
        for (int t = 0; t < HW; ++t) v_t[static_cast<size_t>(c) * HW + t] = v[static_cast<size_t>(t) * C + c];
    });
    gemm_at(attn, HW, HW, C, q, k);  // scores [HW][HW]
    parallel_for(HW, [&](int t) {
        float* row = attn + static_cast<size_t>(t) * HW;
        float mx = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < HW; ++j) mx = std::max(mx, row[j]);
        double sum = 0.0;
        for (int j = 0; j < HW; ++j) { row[j] = std::exp((row[j] - mx) * scale); sum += row[j]; }
        const float inv = static_cast<float>(1.0 / sum);
        for (int j = 0; j < HW; ++j) row[j] *= inv;
    });
    float* ao = use(11, static_cast<size_t>(HW) * C);
    gemm_at(ao, HW, C, HW, attn, v_t);  // attn @ v
    float* proj = use(12, static_cast<size_t>(HW) * C);
    gemm_at(proj, HW, C, C, ao, w.ptr(p + ".to_out.0.weight"), w.ptr(p + ".to_out.0.bias"));
    // proj [HW][C] -> CHW, residual add onto x
    parallel_for(C, [&](int c) {
        float* dst = x + static_cast<int64_t>(c) * HW;
        for (int t = 0; t < HW; ++t) dst[t] += proj[static_cast<size_t>(t) * C + c];
    });
}

#if defined(__AVX512F__)
/// C[M,N] = A[M,K] * B[N,K]^T + bias — 16x16 register-tiled GEMM (WP5.1):
/// B packed [k][nb][16], 16 zmm accumulators over 16 A-rows, explicit FMAs.
void gemm_fast(float* C, int M, int N, int K, const float* A, const float* B, const float* bias) {
    std::vector<float> Bp;
    int NB = 0;
    pack_wt(B, N, K, Bp, NB);
    std::vector<float> bpad(static_cast<size_t>(NB) * 16, 0.f);
    if (bias) std::memcpy(bpad.data(), bias, N * sizeof(float));
    const int mt = (M + 15) / 16;
    parallel_for(mt, [&](int t) {
        const int m0 = t * 16, mm = std::min(16, M - m0);
        for (int nb = 0; nb < NB; ++nb) {
            __m512 acc[16];
            const __m512 b0 = _mm512_loadu_ps(bpad.data() + nb * 16);
            for (int j = 0; j < 16; ++j) acc[j] = b0;
            for (int kk = 0; kk < K; ++kk) {
                const __m512 b = _mm512_loadu_ps(Bp.data() + (static_cast<size_t>(kk) * NB + nb) * 16);
                const float* ac = A + static_cast<size_t>(m0) * K + static_cast<size_t>(kk);
                for (int j = 0; j < 16; ++j)
                    acc[j] = _mm512_fmadd_ps(_mm512_set1_ps(ac[static_cast<size_t>(j) * K]), b, acc[j]);
            }
            const int nmax = std::min(16, N - nb * 16);
            if (nmax == 16 && mm == 16) {
                for (int j = 0; j < 16; ++j)
                    _mm512_storeu_ps(C + static_cast<size_t>(m0 + j) * N + nb * 16, acc[j]);
            } else {  // ragged M or N edge: scalar scatter of the 16x16 block
                alignas(64) float tmp[16][16];
                for (int j = 0; j < 16; ++j) _mm512_store_ps(&tmp[j][0], acc[j]);
                for (int j = 0; j < mm; ++j)
                    for (int l = 0; l < nmax; ++l)
                        C[static_cast<size_t>(m0 + j) * N + nb * 16 + l] = tmp[j][l];
            }
        }
    });
}
#endif

}  // namespace

void gemm_at(float* C, int M, int N, int K, const float* A, const float* B, const float* bias) {
#if defined(__AVX512F__)
    // Fast path (WP5.1): same 16x16 micro-kernel as the conv — B packed to
    // [k][nb][16], 16 zmm accumulators over 16 A-rows, explicit FMAs.
    if (M >= 32 && K >= 16) {
#if defined(__AVX512F__)
        gemm_fast(C, M, N, K, A, B, bias);
        return;
#endif
    }
#endif
    const int rows = std::max(1, (M + kMBlock - 1) / kMBlock);
    parallel_for(rows, [&](int b) {
        const int m0 = b * kMBlock, m1 = std::min(M, m0 + kMBlock);
        for (int m = m0; m < m1; ++m) {
            const float* arow = A + static_cast<size_t>(m) * K;
            float* crow = C + static_cast<size_t>(m) * N;
            for (int n = 0; n < N; ++n)
                crow[n] = (bias ? bias[n] : 0.f) + FLM_DOT(arow, B + static_cast<size_t>(n) * K, K);
        }
    });
}

void WeightSet::load(const std::string& dir) {
    std::ifstream mf(dir + "/manifest.json");
    if (!mf) throw std::runtime_error("WeightSet: missing " + dir + "/manifest.json");
    const nlohmann::json manifest = nlohmann::json::parse(mf);
    if (manifest.at("dtype").get<std::string>() != "f32")
        throw std::runtime_error("WeightSet: manifest dtype must be f32 for the VAE");
    std::ifstream wf(dir + "/weights.bin", std::ios::binary);
    if (!wf) throw std::runtime_error("WeightSet: missing " + dir + "/weights.bin");
    for (const auto& [name, info] : manifest.at("tensors").items()) {
        WeightTensor t;
        t.shape = info.at("shape").get<std::vector<int64_t>>();
        int64_t numel = 1;
        for (auto s : t.shape) numel *= s;
        t.data.resize(numel);
        wf.seekg(info.at("offset").get<int64_t>() * 4);
        wf.read(reinterpret_cast<char*>(t.data.data()), numel * 4);
        if (!wf) throw std::runtime_error("WeightSet: short read for " + name);
        weights_.emplace(name, std::move(t));
    }
}

void VaeDecoder::load(const std::string& weight_dir) { w_.load(weight_dir); }

void VaeDecoder::to_image_01(std::vector<float>& rgb_pm1) {
    for (float& v : rgb_pm1) v = std::clamp(v * 0.5f + 0.5f, 0.f, 1.f);
}

void VaeDecoder::decode_impl(const float* z, int lat_h, int lat_w, std::vector<float>& out) {
#ifdef FLM_FLUX2_HIP
    // Phase 7: iGPU decode when selected; failure latches back to the CPU path
    // for the rest of this generate(). Tiling (decode) is untouched: it calls
    // this per tile, so HIP runs per tile too and keeps the RSS/VRAM bound.
    if (hip::vae_now() == hip::Backend::Hip) {
        if (vae_hip_decode(w_, z, lat_h, lat_w, out)) return;
        hip::demote_vae_to_cpu();
    }
#endif
    // Phase 7 debug: FLM_VAE_DUMP=<dir> writes stage tensors for HIP-vs-CPU diff.
    const char* dump_dir = std::getenv("FLM_VAE_DUMP");
    auto dump = [&](int n, const float* p, size_t cnt) {
        if (!dump_dir) return;
        char path[512];
        std::snprintf(path, sizeof path, "%s/stage%02d.bin", dump_dir, n);
        if (FILE* f = std::fopen(path, "wb")) { std::fwrite(p, 4, cnt, f); std::fclose(f); }
    };
    // Static ping-pong buffers: decode is serialized (engine mutex); reusing
    // them avoids ~0.7 GB of page faults per call. Physical size >= logical.
    static std::vector<float> x, y, buf, up, y2, out_r;
    const auto rsz = [](std::vector<float>& v, size_t n) { if (v.size() < n) v.resize(n); };
    // post_quant_conv: 1x1 conv 32->32
    rsz(x, static_cast<size_t>(32) * lat_h * lat_w);
    conv2d(x.data(), z, w_.ptr("post_quant_conv.weight"), w_.ptr("post_quant_conv.bias"),
           32, 32, lat_h, lat_w, 1, 0);
    dump(0, x.data(), static_cast<size_t>(32) * lat_h * lat_w);
    // conv_in: 3x3 32->512
    rsz(y, static_cast<size_t>(512) * lat_h * lat_w);
    conv2d(y.data(), x.data(), w_.ptr("decoder.conv_in.weight"), w_.ptr("decoder.conv_in.bias"),
           32, 512, lat_h, lat_w, 3, 1);
    x.swap(y);
    dump(1, x.data(), static_cast<size_t>(512) * lat_h * lat_w);
    int C = 512, H = lat_h, W = lat_w;
    // mid block: resnet, attention, resnet (ping-pong buffers)
    rsz(buf, static_cast<size_t>(C) * H * W);
    resnet_block(w_, "decoder.mid_block.resnets.0", x.data(), buf.data(), C, C, H, W);
    x.swap(buf);
    dump(2, x.data(), static_cast<size_t>(C) * H * W);
    mid_attention(w_, x.data(), C, H * W);
    dump(3, x.data(), static_cast<size_t>(C) * H * W);
    resnet_block(w_, "decoder.mid_block.resnets.1", x.data(), buf.data(), C, C, H, W);
    x.swap(buf);
    dump(4, x.data(), static_cast<size_t>(C) * H * W);
    // up blocks: [in, out, upsample] per block (matches the converted weight shapes)
    struct UpCfg { int in, out; bool upsample; };
    const UpCfg cfgs[4] = {{512, 512, true}, {512, 512, true}, {512, 256, true}, {256, 128, false}};
    for (int b = 0; b < 4; ++b) {
        const auto& cfg = cfgs[b];
        const std::string p = "decoder.up_blocks." + std::to_string(b);
        int Ci = cfg.in;
        for (int r = 0; r < 3; ++r) {
            rsz(out_r, static_cast<size_t>(cfg.out) * H * W);
            resnet_block(w_, p + ".resnets." + std::to_string(r), x.data(), out_r.data(), Ci, cfg.out, H, W);
            x.swap(out_r);
            Ci = cfg.out;
        }
        if (cfg.upsample) {
            const int H2 = 2 * H, W2 = 2 * W;
            rsz(up, static_cast<size_t>(Ci) * H2 * W2);
            upsample_nearest_2x(x.data(), up.data(), Ci, H, W);
            rsz(y2, static_cast<size_t>(Ci) * H2 * W2);
            conv2d(y2.data(), up.data(), w_.ptr(p + ".upsamplers.0.conv.weight"),
                   w_.ptr(p + ".upsamplers.0.conv.bias"), Ci, Ci, H2, W2, 3, 1);
            x.swap(y2);
            H = H2; W = W2;
        }
        C = cfg.out;
        dump(10 + b, x.data(), static_cast<size_t>(C) * H * W);
    }
    // norm_out -> SiLU -> conv_out 128->3
    groupnorm(x.data(), C, static_cast<int64_t>(H) * W, 32,
              w_.ptr("decoder.conv_norm_out.weight"), w_.ptr("decoder.conv_norm_out.bias"));
    silu_inplace(x.data(), static_cast<size_t>(C) * H * W);
    dump(20, x.data(), static_cast<size_t>(C) * H * W);
    out.assign(static_cast<size_t>(3) * H * W, 0.f);
    conv2d(out.data(), x.data(), w_.ptr("decoder.conv_out.weight"), w_.ptr("decoder.conv_out.bias"),
           C, 3, H, W, 3, 1);
    dump(21, out.data(), out.size());
    if (g_conv_timing)
        std::printf("[stages] conv=%.2fs gn=%.2fs silu=%.2fs attn=%.2fs\n", g_conv_seconds.load(),
                    g_gn_seconds.load(), g_silu_seconds.load(), g_misc_seconds.load());
}

namespace {
/// Tile starts covering [0, n) with the full halo whenever possible.
std::vector<int> tile_starts(int n, int tile, int stride) {
    std::vector<int> s;
    for (int p = 0; p < n; p += stride) {
        const int q = std::min(p, n - tile);
        if (s.empty() || s.back() != q) s.push_back(q);
        if (q + tile >= n) break;
    }
    return s;
}

/// Linear window over a tile of length `len` (<= tile at the far edge): 1 in the
/// interior, ramping over `halo` at the edges that touch another tile.
float tile_window(int r, int len, int halo_lo, int halo_hi) {
    const float up = (halo_lo <= 0) ? 1.f : std::min(1.f, static_cast<float>(r + 1) / halo_lo);
    const float dn = (halo_hi <= 0) ? 1.f : std::min(1.f, static_cast<float>(len - r) / halo_hi);
    return std::min(up, dn);
}
}  // namespace

void VaeDecoder::decode(const float* z, int lat_h, int lat_w, std::vector<float>& out) {
    // FLM_VAE_TILE: manual tile size in latent px (0 = never tile). Unset = auto:
    // tile images larger than 512x512 (bit-identical full decode at <= 512).
    static const int tile_manual = [] {
        const char* e = std::getenv("FLM_VAE_TILE");
        return e ? std::atoi(e) : -1;
    }();
    static const int halo_manual = [] {
        const char* e = std::getenv("FLM_VAE_TILE_HALO");
        return e ? std::atoi(e) : -1;
    }();
    int tile = tile_manual;
    int halo = halo_manual;
    if (tile < 0) {  // auto
        if (static_cast<long long>(lat_h) * lat_w > 64LL * 64) {
            tile = 64;
            if (halo < 0) halo = 16;  // validated: no visible seams at 1024x1024
        } else {
            tile = 0;
        }
    }
    if (halo < 0) halo = 8;
    if (tile <= 0 || 2 * halo >= tile || (lat_h <= tile && lat_w <= tile)) {
        decode_impl(z, lat_h, lat_w, out);  // untiled
        return;
    }
    const int stride = tile - 2 * halo;
    const int oh = lat_h * 8, ow = lat_w * 8;
    out.assign(static_cast<size_t>(3) * oh * ow, 0.f);
    std::vector<float> wsum(static_cast<size_t>(oh) * ow, 0.f);
    std::vector<float> ztile, tout;
    const auto ys = tile_starts(lat_h, tile, stride);
    const auto xs = tile_starts(lat_w, tile, stride);
    for (const int y0 : ys)
        for (const int x0 : xs) {
            const int th = std::min(tile, lat_h - y0), tw = std::min(tile, lat_w - x0);
            ztile.resize(static_cast<size_t>(32) * th * tw);
            for (int c = 0; c < 32; ++c)
                for (int r = 0; r < th; ++r)
                    std::memcpy(&ztile[(static_cast<size_t>(c) * th + r) * tw],
                                z + (static_cast<size_t>(c) * lat_h + y0 + r) * lat_w + x0,
                                static_cast<size_t>(tw) * sizeof(float));
            decode_impl(ztile.data(), th, tw, tout);  // [3, 8*th, 8*tw]
            // linear window per axis (full halo only where a neighbour exists)
            std::vector<float> wy(static_cast<size_t>(th) * 8), wx(static_cast<size_t>(tw) * 8);
            for (size_t r = 0; r < wy.size(); ++r)
                wy[r] = tile_window(static_cast<int>(r), th * 8,
                                    y0 > 0 ? halo * 8 : 0, y0 + tile < lat_h ? halo * 8 : 0);
            for (size_t c = 0; c < wx.size(); ++c)
                wx[c] = tile_window(static_cast<int>(c), tw * 8,
                                    x0 > 0 ? halo * 8 : 0, x0 + tile < lat_w ? halo * 8 : 0);
            const int oy0 = y0 * 8, ox0 = x0 * 8;
            for (int c = 0; c < 3; ++c)
                for (int r = 0; r < th * 8; ++r) {
                    const float* src = tout.data() + (static_cast<size_t>(c) * th * 8 + r) * tw * 8;
                    float* dst = out.data() + (static_cast<size_t>(c) * oh + oy0 + r) * ow + ox0;
                    const float wr = wy[static_cast<size_t>(r)];
                    for (int q = 0; q < tw * 8; ++q) dst[q] += src[q] * wr * wx[static_cast<size_t>(q)];
                }
            for (int r = 0; r < th * 8; ++r) {
                float* wdst = wsum.data() + static_cast<size_t>(oy0 + r) * ow + ox0;
                const float wr = wy[static_cast<size_t>(r)];
                for (int q = 0; q < tw * 8; ++q) wdst[q] += wr * wx[static_cast<size_t>(q)];
            }
        }
    for (size_t i = 0; i < wsum.size(); ++i) {
        const float inv = wsum[i] > 0.f ? 1.f / wsum[i] : 0.f;
        for (int c = 0; c < 3; ++c) out[static_cast<size_t>(c) * oh * ow + i] *= inv;
    }
}

}  // namespace flm::flux2
