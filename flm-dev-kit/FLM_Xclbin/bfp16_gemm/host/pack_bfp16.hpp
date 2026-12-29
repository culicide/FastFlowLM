// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file pack_bfp16.hpp
/// \brief bf16 <-> fp32 and the bf16 -> bfp16ebs8 block encoder the GEMM's operands use.
#ifndef __PACK_BFP16_HPP__
#define __PACK_BFP16_HPP__
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace pack_bfp16 {

inline float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline uint16_t f32_to_bf16(float f) {   // round to nearest even
    uint32_t u; std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/// 8 bf16 -> one 9 B block: the largest fp32 exponent field of the 8, then each
/// value's signed 24-bit mantissa shifted right by (17 + max_exp - exp), capped at
/// 31, rounded to nearest even (what the core's own bf16 -> bfp16 conversion does
/// under conv_even). A value is mantissa x 2^(exponent - 133).
inline void encode_block(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) { ex[i] = (v[i] >> 7) & 0xFF; if (ex[i] > mx) mx = ex[i]; }
    out[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) {
        int32_t mag = (int32_t)(((uint32_t)v[i] & 0x7Fu) << 16);
        if (ex[i]) mag |= 0x800000;
        const int32_t s = (v[i] & 0x8000u) ? -mag : mag;
        int sh = 17 + mx - ex[i]; if (sh > 31) sh = 31;
        int32_t q = s >> sh;
        const int32_t rem = s - (int32_t)((uint32_t)q << sh), half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q > 127) q = 127;
        out[1 + i] = (uint8_t)(int8_t)q;
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
/// AVX-512 kernel: 8 blocks (64 bf16 -> 72 B), bit-identical to encode_block.
/// One 512-bit load = 32 bf16 = 4 blocks; each 128-bit lane is one block of 8.
inline void encode_blocks64(uint8_t* out, const uint16_t* v) {
    for (int half = 0; half < 2; half++) {
        const __m512i vv = _mm512_loadu_si512((const void*)(v + half * 32));
        const __m512i ex = _mm512_and_si512(_mm512_srli_epi16(vv, 7), _mm512_set1_epi16(0xFF));
        const __m512i sg = _mm512_srli_epi16(vv, 15);
        const __m512i mt = _mm512_and_si512(vv, _mm512_set1_epi16(0x7F));
        __m512i m = _mm512_max_epu16(ex, _mm512_alignr_epi8(ex, ex, 8));  // rot 4 in lane
        m = _mm512_max_epu16(m, _mm512_alignr_epi8(m, m, 4));             // rot 2
        m = _mm512_max_epu16(m, _mm512_alignr_epi8(m, m, 2));             // rot 1
        auto pair = [&](auto q2c, auto ex, auto m, auto mt, auto sg) {  // two blocks, 32-bit lanes
            constexpr int q2 = decltype(q2c)::value;
            const __m512i ex32 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(ex, q2));
            const __m512i m32 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(m, q2));
            const __m512i mt32 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(mt, q2));
            const __m512i sg32 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(sg, q2));
            __m512i mag = _mm512_slli_epi32(mt32, 16);
            const __mmask16 nz = _mm512_cmpneq_epi32_mask(ex32, _mm512_setzero_si512());
            mag = _mm512_mask_or_epi32(mag, nz, mag, _mm512_set1_epi32(0x800000));
            const __mmask16 neg = _mm512_cmpneq_epi32_mask(sg32, _mm512_setzero_si512());
            const __m512i s = _mm512_mask_sub_epi32(mag, neg, _mm512_setzero_si512(), mag);
            __m512i sh = _mm512_add_epi32(_mm512_set1_epi32(17), _mm512_sub_epi32(m32, ex32));
            sh = _mm512_min_epi32(sh, _mm512_set1_epi32(31));
            const __m512i q0 = _mm512_srav_epi32(s, sh);
            const __m512i rem = _mm512_sub_epi32(s, _mm512_sllv_epi32(q0, sh));
            const __m512i hv = _mm512_sllv_epi32(_mm512_set1_epi32(1), _mm512_sub_epi32(sh, _mm512_set1_epi32(1)));
            const __mmask16 c1 = _mm512_cmpgt_epi32_mask(rem, hv);
            const __mmask16 c2 = _mm512_cmpeq_epi32_mask(rem, hv);
            const __mmask16 odd = _mm512_test_epi32_mask(q0, _mm512_set1_epi32(1));
            __m512i q = _mm512_mask_add_epi32(q0, c1 | (c2 & odd), q0, _mm512_set1_epi32(1));
            q = _mm512_min_epi32(q, _mm512_set1_epi32(127));  // scalar clamps only the top; -128 is legal int8
            const __m128i mant = _mm512_cvtsepi32_epi8(q);   // 16 mantissa bytes
            uint8_t ebytes[16];
            _mm_storeu_si128((__m128i*)ebytes, _mm512_cvtepi32_epi8(m32));  // [mx_a x8, mx_b x8]
            uint8_t* ob = out + (half * 2 + q2) * 18;                        // two 9-B blocks
            ob[0] = ebytes[0];
            ob[9] = ebytes[8];
            _mm_storeu_si64(ob + 1, mant);
            _mm_storeu_si64(ob + 10, _mm_srli_si128(mant, 8));
        };
        using I0 = std::integral_constant<int, 0>;
        using I1 = std::integral_constant<int, 1>;
        pair(I0{}, ex, m, mt, sg);
        pair(I1{}, ex, m, mt, sg);
    }
}
#define PACK_BFP16_HAVE_AVX512 1
#else
inline void encode_blocks64(uint8_t* out, const uint16_t* v) {
    for (int b = 0; b < 8; b++) encode_block(out + b * 9, v + b * 8);
}
#endif

}  // namespace pack_bfp16

#endif
