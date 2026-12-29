/**
 * \file flux2_attn_hip.hpp
 * \brief Phase 7 step 3: joint non-causal attention on the iGPU (gfx1151).
 *
 * Plain-C++ entry points so the g++-compiled DiT can call the hipcc-compiled
 * object without hip headers. fp32 in, fp32 accumulate (rocblas_datatype_f32_r
 * compute), softmax in full fp32 - no int8/bf16 anywhere (project rule).
 * Returns false on any HIP/rocblas failure; the caller then demotes to CPU.
 */
#ifndef FLM_COMMON_FLUX2_ATTN_HIP_HPP
#define FLM_COMMON_FLUX2_ATTN_HIP_HPP

namespace flm::flux2 {

/// True when the HIP runtime + rocblas are usable (cached).
bool attn_hip_available();

/// Joint attention over S tokens, `heads` heads of `hd`, non-causal.
/// q,k,v: [S, heads*hd] row-major fp32, head h at column offset h*hd.
/// out:   [S, heads*hd] row-major fp32.
/// Persistent device buffers, allocated on first call, reused after: no
/// hipMalloc in the DiT hot loop.
bool attn_hip_joint(float* out, const float* q, const float* k, const float* v,
                    int S, int heads, int hd, float scale);

}  // namespace flm::flux2

#endif  // FLM_COMMON_FLUX2_ATTN_HIP_HPP
