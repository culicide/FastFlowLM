// flux2_attn_fast.hpp — tiled online-softmax attention, AVX-512 fp32 (Zen 5).
// FlashAttention-style: per (head, q-block) task, KV streamed in 64-row tiles
// with running max/sum rescaling. K is pre-transposed per head so score tiles
// vectorize along j; fp32 accumulation throughout (matches torch semantics:
// bf16 operands, fp32 softmax). Returns false when AVX-512 is unavailable or
// S is not a multiple of 64 (caller keeps its fallback).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#ifdef ATTN_DEBUG
#include <chrono>
#include <cstdio>
#define TICK auto _t0 = std::chrono::steady_clock::now()
#define TICK_2 auto _t1 = std::chrono::steady_clock::now()
#define TOCK(msg) std::printf("  %-12s %8.2f ms\n", msg, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t0).count())
#define TOCK2(msg) std::printf("  %-12s %8.2f ms\n", msg, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t1).count())
#else
#define TICK
#define TICK_2
#define TOCK(msg)
#define TOCK2(msg)
#endif

namespace flm::flux2 {

#if defined(__AVX512F__)
namespace attn_fast {

inline float rbf(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u >>= 16;
    u <<= 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

/// exp(x) for x <= 0 (clamped at -83), ~1e-7 rel via exp2 minimax poly.
inline __m512 exp_ps(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-83.0f));
    __m512 y = _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f));
    __m512 n = _mm512_roundscale_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_sub_ps(y, n);
    __m512 p = _mm512_set1_ps(0.0013329f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.0096765f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.0554906f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.2401597f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.6931472f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    __m512i ni = _mm512_slli_epi32(
        _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(ni));
}

/// out[S,D] = softmax(qk^T*scale) v ; q,k,v fp32 [S, heads*dh] token-major.
inline bool run(float* out, const float* q, const float* k, const float* v, int S, int heads,
                int dh, float scale) {
    if (S % 64 || dh != 128) return false;
    const int D = heads * dh;
    const int PQ = D + 64;  // padded row pitch: D=3072 floats = 96 L1 lines -> set conflicts
    const int R = S + 64;  // padded KT row stride (S=1536 = 24 lines*64: same trap)
    // phase 1: per-head contiguous copies; K transposed [dh][S]
    std::vector<float> Qh((size_t)S * PQ), Vh((size_t)S * PQ), KT((size_t)D * R);
    TICK;
#pragma omp parallel for schedule(dynamic)
    for (int h = 0; h < heads; h++) {
        for (int i = 0; i < S; i++) {
            std::memcpy(&Qh[(size_t)i * PQ + (size_t)h * dh], &q[(size_t)i * D + (size_t)h * dh], dh * 4);
            std::memcpy(&Vh[(size_t)i * PQ + (size_t)h * dh], &v[(size_t)i * D + (size_t)h * dh], dh * 4);
        }
        for (int d = 0; d < dh; d++) {  // KT[d][j] = K[j][d] (4.7M moves total, OMP)
            float* dst = &KT[(size_t)h * dh * R + (size_t)d * R];
            const float* src = &k[(size_t)h * dh + d];
            for (int j = 0; j < S; j++) dst[j] = src[(size_t)j * D];
        }
    }
    TOCK("phase1");
    // phase 2: online softmax per (head, q-block)
    TICK_2;
#pragma omp parallel for schedule(dynamic) collapse(2)
    for (int h = 0; h < heads; h++)
        for (int i0 = 0; i0 < S; i0 += 64) {
            const float* Qb = &Qh[(size_t)i0 * PQ + (size_t)h * dh];
            float O[64 * 128];
            std::memset(O, 0, sizeof O);
            float mrow[64], lrow[64], alpha[64], rowmax[64];
            for (int i = 0; i < 64; i++) { mrow[i] = -1e38f; lrow[i] = 0.0f; }
            for (int j0 = 0; j0 < S; j0 += 64) {
                // scores S_ij = scale * Qb[i] . K[j]  (KT layout: [d][j])
                float P[64 * 64];
                const __m512 vs = _mm512_set1_ps(scale);
                for (int i = 0; i < 64; i++) {
                    const float* qi = Qb + (size_t)i * PQ;
                    const float* kt = &KT[(size_t)h * dh * R + (size_t)j0];
                    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                    for (int d = 0; d < 128; d++) {
                        const __m512 qb = _mm512_set1_ps(qi[d]);
                        a0 = _mm512_fmadd_ps(qb, _mm512_loadu_ps(kt + (size_t)d * R), a0);
                        a1 = _mm512_fmadd_ps(qb, _mm512_loadu_ps(kt + (size_t)d * R + 16), a1);
                        a2 = _mm512_fmadd_ps(qb, _mm512_loadu_ps(kt + (size_t)d * R + 32), a2);
                        a3 = _mm512_fmadd_ps(qb, _mm512_loadu_ps(kt + (size_t)d * R + 48), a3);
                    }
                    _mm512_storeu_ps(&P[i * 64], _mm512_mul_ps(a0, vs));
                    _mm512_storeu_ps(&P[i * 64 + 16], _mm512_mul_ps(a1, vs));
                    _mm512_storeu_ps(&P[i * 64 + 32], _mm512_mul_ps(a2, vs));
                    _mm512_storeu_ps(&P[i * 64 + 48], _mm512_mul_ps(a3, vs));
                }
                // online softmax bookkeeping
                const __m512 vzero = _mm512_setzero_ps();
                for (int i = 0; i < 64; i++) {
                    __m512 mx = vzero;
                    for (int s = 0; s < 4; s++) mx = _mm512_max_ps(mx, _mm512_loadu_ps(&P[i * 64 + s * 16]));
                    rowmax[i] = _mm512_reduce_max_ps(mx);
                    const float mn = std::max(mrow[i], rowmax[i]);
                    alpha[i] = std::exp(mrow[i] - mn);  // scalar: 64 per tile, negligible
                    const __m512 vmn = _mm512_set1_ps(-mn);
                    __m512 sum = vzero;
                    for (int s = 0; s < 4; s++) {
                        __m512 e = exp_ps(_mm512_add_ps(_mm512_loadu_ps(&P[i * 64 + s * 16]), vmn));
                        _mm512_storeu_ps(&P[i * 64 + s * 16], e);
                        sum = _mm512_add_ps(sum, e);
                    }
                    lrow[i] = lrow[i] * alpha[i] + _mm512_reduce_add_ps(sum);
                    mrow[i] = mn;
                }
                // O = O*alpha + P . V   (Vh row-major [S][heads*dh])
                const float* Vb = &Vh[(size_t)j0 * PQ + (size_t)h * dh];
                for (int ds = 0; ds < 8; ds++)
                    for (int i = 0; i < 64; i += 2) {
                        const __m512 va0 = _mm512_set1_ps(alpha[i]), va1 = _mm512_set1_ps(alpha[i + 1]);
                        __m512 oa = _mm512_mul_ps(_mm512_loadu_ps(&O[i * 128 + ds * 16]), va0);
                        __m512 ob = _mm512_mul_ps(_mm512_loadu_ps(&O[(i + 1) * 128 + ds * 16]), va1);
                        const float* pa = &P[i * 64];
                        const float* pb = pa + 64;
                        for (int j = 0; j < 64; j++) {
                            const __m512 vv = _mm512_loadu_ps(Vb + (size_t)j * PQ + ds * 16);
                            oa = _mm512_fmadd_ps(_mm512_set1_ps(pa[j]), vv, oa);
                            ob = _mm512_fmadd_ps(_mm512_set1_ps(pb[j]), vv, ob);
                        }
                        _mm512_storeu_ps(&O[i * 128 + ds * 16], oa);
                        _mm512_storeu_ps(&O[(i + 1) * 128 + ds * 16], ob);
                    }
            }
            for (int i = 0; i < 64; i++) {
                const float inv = 1.0f / lrow[i];
                float* dst = out + (size_t)(i0 + i) * D + (size_t)h * dh;
                for (int d = 0; d < 128; d++) dst[d] = rbf(O[i * 128 + d] * inv);
            }
        }
    TOCK2("phase2");
    return true;
}

}  // namespace attn_fast
#endif  // __AVX512F__

/// true if handled (out written); false -> caller must fall back.
inline bool attention_fast(float* out, const float* q, const float* k, const float* v, int S,
                           int heads, int dh, float scale) {
#if defined(__AVX512F__)
    return attn_fast::run(out, q, k, v, S, heads, dh, scale);
#else
    (void)out; (void)q; (void)k; (void)v; (void)S; (void)heads; (void)dh; (void)scale;
    return false;
#endif
}

}  // namespace flm::flux2
