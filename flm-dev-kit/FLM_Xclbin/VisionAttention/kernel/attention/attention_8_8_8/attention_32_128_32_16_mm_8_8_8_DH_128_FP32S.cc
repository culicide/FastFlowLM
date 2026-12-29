// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

// flux2-klein DiT attention, FP32-score variant.
//
// Derived from attention_32_256_32_16_mm_8_8_8_DH_128.cc with LK halved to 128:
// the score tile is fp32 instead of bf16, so LQ*LK*4 = 32*128*4 = 16 KB keeps the
// exact footprint the bf16 flow spent on 32*256*2 = 16 KB. The tile budget is
// otherwise unchanged (q 8 KB + KV ping/pong 8 KB + S 16 KB + P 8 KB + O 16 KB +
// 4 KB stack = 60 KB of the 64 KB local memory).
//
// Consequence on the schedule: seq 1536 now runs 1536/128 = 12 KV passes per Q
// tile instead of 6.
//
// The two score buffers are declared by the MLIR generator as compute-tile
// buffers and passed in as arguments (attention_CT.py: CT_S_pij_buffer as fp32,
// CT_P_bf16_buffer as bf16). They are deliberately not local arrays: the core
// stack is 4 KB, so a 16 KB S_pij[] would not fit.

#define NOCPP

#include <stdint.h>
#include <stdlib.h>

#include <aie_api/aie.hpp>


#include "../../passThroughCommon.hpp"

#include "../../common_external.hpp"
#include "../../lock_util.hpp"

#include "../attention_core.h"
extern "C"
{
    void attention_bf16_fp32s(
        bfloat16 *q_buffer,        // size of LQ_internal * DH
        bfloat16 *k_v_buffer_ping, // size of LK_V_internal * DH
        bfloat16 *k_v_buffer_pong, // size of LK_V_internal * DH
        float *S_pij_buffer,       // size of LQ_internal * LK, fp32 scores
        bfloat16 *P_bf16_buffer,   // size of LQ_internal * LK, bf16 probabilities
        float *O_buffer,           // size of LQ * DH
        int32_t *rtp_buffer,
        int32_t *ping_pong_buffer)
    {

        // NOTE: need to sync with the python definition, for now just hardcode it

        constexpr int DH = 128;

        constexpr int LQ_internal = 32;
        constexpr int LK_V_internal = 16;

        constexpr int r = 8;
        constexpr int s = 8;
        constexpr int t = 8;

        // The dimension that each CT process
        constexpr int LQ = 32;
        constexpr int LK = 128;   // fp32 S: half the bf16 tile width

        core_attention_flow_no_q_repeat_fp32s<
            LQ_internal,
            LK_V_internal,
            DH,
            LQ,
            LK,
            r,
            s,
            t>(
            q_buffer,
            k_v_buffer_ping,
            k_v_buffer_pong,
            S_pij_buffer,
            P_bf16_buffer,
            O_buffer,
            rtp_buffer,
            ping_pong_buffer);
    }

} // extern "C"
