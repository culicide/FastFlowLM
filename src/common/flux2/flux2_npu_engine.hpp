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
/// once. Returns a stable sentinel pointer to key future flux2_npu_gemm calls
/// (the fp32 source may be freed afterwards), or nullptr if the shape is
/// rejected (caller keeps the fp32 copy for the CPU fallback).
const float* flux2_npu_register_weight(const std::string& name, const float* w, int N, int K);

/// Handle variant: returns a non-zero id (0 on failure) instead of keying on
/// a sentinel, so the caller may free the fp32 source after packing.
/// Used by the text encoder, whose fused weights are built once at load.
std::uint64_t flux2_npu_register_weight_ex(const std::string& name, const float* w, int N, int K);

// --- packed-weights disk cache (WP5.2) -------------------------------------
// Wrap a load phase: cache_begin(dir) tries <dir>/packv1.bin, validated
// against weights.bin (mtime+size). On hit, register_cached() attaches the
// mmap'd packed bytes without any conversion/packing; on miss, every packed
// weight of the phase is appended and cache_end() writes the file. The packed
// bytes are byte-identical to a fresh pack (layout version = file magic).
void flux2_npu_cache_begin(const std::string& dir);
void flux2_npu_cache_end();
bool flux2_npu_cache_lookup(const std::string& name, int N, int K);
const float* flux2_npu_register_cached(const std::string& name, int N, int K);
std::uint64_t flux2_npu_register_cached_id(const std::string& name, int N, int K);

/// true if p was returned by register_weight/register_cached (never
/// dereferenceable as fp32 — CPU fallback must not touch it).
bool flux2_npu_is_sentinel(const float* p);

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
