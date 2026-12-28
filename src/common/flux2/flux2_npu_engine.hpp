// flux2_npu_engine.hpp — NPU backend for the flux2 DiT (WP3.4).
// GEMMs on bfp16_gemm.xclbin (weights packed once at load, keyed by pointer),
// attention on attention_bf16.xclbin (V=0 strict on padded rows).
// All entry points are no-ops returning false when the engine is not active.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace flm::flux2 {

/// init loads both xclbins; returns false on failure (engine stays inactive).
bool flux2_npu_init(const std::string& gemm_xclbin, const std::string& attn_xclbin);
bool flux2_npu_active();

/// register a bf16-grid weight [N,K] (fp32 values) for NPU execution; packs it
/// once. ptr identity is later used by flux2_npu_gemm to find the packed copy.
void flux2_npu_register_weight(const std::string& name, const float* w, int N, int K);

/// Handle variant: returns a non-zero id (0 on failure) instead of keying on
/// the source pointer, so the caller may free the fp32 source after packing.
/// Used by the text encoder, whose fused weights are built once at load.
std::uint64_t flux2_npu_register_weight_ex(const std::string& name, const float* w, int N, int K);

/// out[M,N] = A[M,K] @ W[N,K]^T for a handle-registered weight (N,K implied).
bool flux2_npu_gemm_h(std::uint64_t handle, const float* A, int M, float* out);

/// out[M,N] = A[M,K] @ W[N,K]^T on the NPU if W was registered and shapes fit;
/// returns false (nothing written) otherwise.
bool flux2_npu_gemm(const float* A, int M, const float* W, int N, int K, float* out);

/// Fused qkv-style projection: one GEMM over the concatenation of three
/// same-K weights sharing activation A (3x fewer XRT dispatches). Outputs
/// o1/o2/o3 are [M,N] each. Falls back (false) if any weight is unregistered.
bool flux2_npu_gemm_fused3(const float* A, int M, const float* W1, const float* W2, const float* W3,
                           int N, int K, float* o1, float* o2, float* o3);

/// joint attention [S,24x128] token-major, non causal, scale 1/sqrt(128).
/// q/k/v fp32 [S,3072]; out fp32 [S,3072]. S must be 1536.
bool flux2_npu_attention(float* out, const float* q, const float* k, const float* v, int S);

}  // namespace flm::flux2
