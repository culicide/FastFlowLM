// flux2_text_attn.hpp — causal GQA attention for the Qwen3 text encoder.
// q [S, nh*128], k/v [S, nkv*128] token-major fp32 (bf16-grid values),
// visible(i,j) = (j <= i) && key_mask[j], softmax fp32, output bf16-grid.
// AVX-512 tiled kernel (same online-softmax pattern as flux2_attn_fast) with a
// portable scalar fallback for non-AVX512 dev machines.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace flm::flux2 {

#if defined(__AVX512F__)
/// exp(x) for x <= 0 (clamped at -83), exp2 minimax poly (same as attn_fast).
inline __m512 text_exp_ps(__m512 x) {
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
#endif


inline float text_rbf(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u >>= 16;
    u <<= 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

inline bool text_attn_causal(float* out, const float* q, const float* k, const float* v,
                             const std::uint8_t* key_mask, int S, int nh, int nkv, int dh,
                             float scale) {
    const int DQ = nh * dh, DK = nkv * dh;
    const int rep = nh / nkv;  // GQA repetition
    // last visible key (all keys beyond are masked -> never attended)
    int last_vis = -1;
    if (key_mask) {
        for (int j = S - 1; j >= 0; --j)
            if (key_mask[j]) { last_vis = j; break; }
        if (last_vis < 0) last_vis = S - 1;  // all-masked: fall back to full causal
    } else {
        last_vis = S - 1;
    }

#if defined(__AVX512F__)
    if (dh == 128 && !(S % 64)) {
        const int PQ = DQ + 64;  // L1 set-conflict padding (see flux2_attn_fast)
        const int R = S + 64;    // KT row pitch
        std::vector<float> Qh((size_t)S * PQ, 0.f), Vh((size_t)S * PQ, 0.f),
            KT((size_t)DQ * R, 0.f);
#pragma omp parallel for schedule(dynamic)
        for (int h = 0; h < nh; h++) {
            const int kv = h / rep;
            for (int i = 0; i < S; i++) {
                std::memcpy(&Qh[(size_t)i * PQ + (size_t)h * dh], &q[(size_t)i * DQ + (size_t)h * dh],
                            dh * 4);
                std::memcpy(&Vh[(size_t)i * PQ + (size_t)h * dh], &v[(size_t)i * DK + (size_t)kv * dh],
                            dh * 4);
            }
            for (int d = 0; d < dh; d++) {
                float* dst = &KT[(size_t)h * dh * R + (size_t)d * R];
                const float* src = &k[(size_t)kv * dh + d];
                for (int j = 0; j < S; j++) dst[j] = src[(size_t)j * DK];
            }
        }
#pragma omp parallel for schedule(dynamic) collapse(2)
        for (int h = 0; h < nh; h++)
            for (int i0 = 0; i0 < S; i0 += 64) {
                const float* Qb = &Qh[(size_t)i0 * PQ + (size_t)h * dh];
                float O[64 * 128];
                std::memset(O, 0, sizeof O);
                float mrow[64], lrow[64];
                for (int i = 0; i < 64; i++) { mrow[i] = -1e38f; lrow[i] = 0.0f; }
                const int jmax = std::min(i0 + 63, last_vis);  // last row-reachable key
                for (int j0 = 0; j0 <= jmax; j0 += 64) {
                    const bool need_mask = (j0 + 63 > i0) ||
                        (key_mask && !std::all_of(key_mask + j0, key_mask + j0 + 64,
                                                  []( std::uint8_t m) { return m; }));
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
                    if (need_mask)
                        for (int i = 0; i < 64; i++)
                            for (int j = 0; j < 64; j++)
                                if (j0 + j > i0 + i || (key_mask && !key_mask[j0 + j]))
                                    P[i * 64 + j] = -1e30f;
                    const __m512 vzero = _mm512_setzero_ps();
                    for (int i = 0; i < 64; i++) {
                        __m512 mx = vzero;
                        for (int s = 0; s < 4; s++)
                            mx = _mm512_max_ps(mx, _mm512_loadu_ps(&P[i * 64 + s * 16]));
                        const float rowmax = _mm512_reduce_max_ps(mx);
                        const float mn = std::max(mrow[i], rowmax);
                        const float alpha = std::exp(mrow[i] - mn);
                        const __m512 vmn = _mm512_set1_ps(-mn);
                        __m512 sum = vzero;
                        for (int s = 0; s < 4; s++) {
                            __m512 e = text_exp_ps(_mm512_add_ps(_mm512_loadu_ps(&P[i * 64 + s * 16]), vmn));
                            _mm512_storeu_ps(&P[i * 64 + s * 16], e);
                            sum = _mm512_add_ps(sum, e);
                        }
                        lrow[i] = lrow[i] * alpha + _mm512_reduce_add_ps(sum);
                        mrow[i] = mn;
                        // fold alpha into O lazily below (same loop as attn_fast)
                        for (int ds = 0; ds < 8; ds++) {
                            float* o = &O[i * 128 + ds * 16];
                            const __m512 va = _mm512_set1_ps(alpha);
                            _mm512_storeu_ps(o, _mm512_mul_ps(_mm512_loadu_ps(o), va));
                        }
                    }
                    const float* Vb = &Vh[(size_t)j0 * PQ + (size_t)h * dh];
                    for (int ds = 0; ds < 8; ds++)
                        for (int i = 0; i < 64; i += 2) {
                            __m512 oa = _mm512_loadu_ps(&O[i * 128 + ds * 16]);
                            __m512 ob = _mm512_loadu_ps(&O[(i + 1) * 128 + ds * 16]);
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
                    const float inv = lrow[i] > 0 ? 1.0f / lrow[i] : 0.0f;
                    float* dst = out + (size_t)(i0 + i) * DQ + (size_t)h * dh;
                    for (int d = 0; d < 128; d++) dst[d] = text_rbf(O[i * 128 + d] * inv);
                }
            }
        return true;
    }
#endif
    // portable fallback (dev machines without AVX-512)
#pragma omp parallel for schedule(dynamic)
    for (int h = 0; h < nh; h++) {
        const int kv = h / rep;
        std::vector<float> row(S);
        for (int i = 0; i < S; i++) {
            const float* qi = q + (size_t)i * DQ + (size_t)h * dh;
            float mx = -1e38f, sum = 0.f;
            for (int j = 0; j <= i; j++) {
                if (key_mask && !key_mask[j]) { row[j] = 0.f; continue; }
                const float* kj = k + (size_t)j * DK + (size_t)kv * dh;
                float s = 0.f;
                for (int d = 0; d < dh; d++) s += qi[d] * kj[d];
                s *= scale;
                row[j] = s;
                mx = std::max(mx, s);
            }
            float acc[128] = {0.f};
            for (int j = 0; j <= i; j++) {
                if (key_mask && !key_mask[j]) continue;
                const float e = std::exp(row[j] - mx);
                sum += e;
                const float* vj = v + (size_t)j * DK + (size_t)kv * dh;
                for (int d = 0; d < dh; d++) acc[d] += e * vj[d];
            }
            float* dst = out + (size_t)i * DQ + (size_t)h * dh;
            for (int d = 0; d < dh; d++) dst[d] = text_rbf(acc[d] / sum);
        }
    }
    return true;
}

}  // namespace flm::flux2
