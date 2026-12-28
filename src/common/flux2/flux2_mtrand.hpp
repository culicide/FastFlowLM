/*!
 * Copyright (c) 2026 Xcsi.
 * \file flux2_mtrand.hpp
 * \brief torch-CPU-compatible randn (bit-exact): MT19937 + Box-Muller 16-blocks.
 *
 * Reproduces at::randn CPU semantics of torch >= 2.16 (ATen/core/MT19937RNGEngine.h
 * + ATen/native/cpu/DistributionTemplates.h):
 *  - MT19937 seeded with the low 32 bits of the seed;
 *  - uniform u = float(word & 0xFFFFFF) * 2^-24, one word per element;
 *  - per 16-element block: pairs (j, j+8) -> radius = sqrt(-2*log(1-u1)) (float),
 *    theta = float(2*pi_double*u2), out[j] = radius*cos(theta),
 *    out[j+8] = radius*sin(theta);
 *  - bf16 RNE cast.
 * Verified bit-exact against the golden latents_init_raw.bin (seed 42, 131072 elems).
 */
#ifndef FLM_COMMON_FLUX2_MTRAND_HPP
#define FLM_COMMON_FLUX2_MTRAND_HPP

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace flm::flux2 {

/// Standard Mersenne Twister MT19937, torch flavor (ATen/core/MT19937RNGEngine.h).
class Mt19937 {
public:
    static constexpr int kN = 624, kM = 397;

    explicit Mt19937(uint64_t seed) {
        s_[0] = static_cast<uint32_t>(seed & 0xFFFFFFFFu);
        for (int j = 1; j < kN; ++j) {
            const uint32_t prev = s_[j - 1];
            s_[j] = 1812433253u * (prev ^ (prev >> 30)) + static_cast<uint32_t>(j);
        }
        left_ = 1;
        next_ = 0;
    }

    uint32_t operator()() {
        if (--left_ == 0) next_state();
        uint32_t y = s_[next_++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C5680u;
        y ^= (y << 15) & 0xEFC60000u;
        y ^= y >> 18;
        return y;
    }

private:
    void next_state() {
        left_ = kN;
        next_ = 0;
        uint32_t* p = s_;
        for (int j = kN - kM + 1; --j; ++p) {
            *p = p[kM] ^ twist(p[0], p[1]);
        }
        for (int j = kM; --j; ++p) {
            *p = p[kM - kN] ^ twist(p[0], p[1]);
        }
        *p = p[kM - kN] ^ twist(p[0], s_[0]);
    }

    static uint32_t mix_bits(uint32_t u, uint32_t v) { return (u & 0x80000000u) | (v & 0x7FFFFFFFu); }
    static uint32_t twist(uint32_t u, uint32_t v) {
        return (mix_bits(u, v) >> 1) ^ ((v & 1u) ? 0x9908B0DFu : 0u);
    }

    uint32_t s_[kN];
    int left_ = 1, next_ = 0;
};

/// bf16 round-to-nearest-even bits of a float (same RNE as torch casts).
inline uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

/// Snap a float to the bf16 grid (RNE), keeping fp32 representation.
inline float rbf(float f) {
    const uint16_t b = bf16_bits(f);
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

/// torch CPU randn into bf16 bits. n must be a multiple of 16 (golden shape is).
inline void randn_bf16(uint64_t seed, uint16_t* out, size_t n) {
    Mt19937 mt(seed);
    float buf[16];
    const auto fill_block = [&](size_t start) {
        for (int j = 0; j < 16; ++j) {
            buf[j] = static_cast<float>(mt() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        }
        for (int j = 0; j < 8; ++j) {
            const float u1 = 1.0f - buf[j];
            const float u2 = buf[j + 8];
            const float radius = std::sqrt(-2.0f * std::log(u1));
            const float theta = static_cast<float>(2.0 * M_PI * static_cast<double>(u2));
            buf[j] = radius * std::cos(theta);
            buf[j + 8] = radius * std::sin(theta);
        }
        for (int j = 0; j < 16; ++j) out[start + j] = bf16_bits(buf[j]);
    };
    size_t i = 0;
    for (; i + 16 <= n; i += 16) fill_block(i);
    if (i < n && n >= 16) {  // torch recomputes the last 16 values in place
        fill_block(n - 16);
    } else {
        for (; i < n; ++i) out[i] = bf16_bits(static_cast<float>(mt() & 0xFFFFFFu) * (1.0f / 16777216.0f));
    }
}

}  // namespace flm::flux2

#endif  // FLM_COMMON_FLUX2_MTRAND_HPP
