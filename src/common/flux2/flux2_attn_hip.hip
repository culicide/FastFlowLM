/**
 * \file flux2_attn_hip.hip
 * \brief Phase 7 step 3: joint attention on the iGPU via rocblas strided-batched
 * GEMMs (fp32 compute) + a block-per-row fp32 softmax kernel.
 *
 * Layout derivation (row-major X[M,N] with ld L is column-major X' = X^T):
 *   scores_h[S,S] = scale * Q_h K_h^T  ->  C' = (scores)^T = K Q^T = (K')^T Q'
 *       gemm(opA=T on K (lda=L), opB=N on Q (ldb=L), m=S, n=S, k=hd, ldc=S)
 *   out_h[S,hd]   = P_h V_h            ->  C' = (out)^T = V^T P^T = V' P'
 *       gemm(opA=N on V (lda=L), opB=N on P (ldb=S), m=hd, n=S, k=S, ldc=L)
 * Batched over heads: stride hd between heads of q/k/v/out, S*S between score
 * slabs. All fp32 in/out/accumulate: no int8, no bf16 (project rule).
 */
#include "flux2_attn_hip.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <cmath>
#include <cstdio>
#include <mutex>

namespace flm::flux2 {
namespace {

#define HIP_CHECK(x)                                                        \
    do {                                                                    \
        const hipError_t e_ = (x);                                          \
        if (e_ != hipSuccess) {                                             \
            std::fprintf(stderr, "[flux2 attn hip] %s -> %s\n", #x,         \
                         hipGetErrorString(e_));                            \
            st_.broken = true;                                              \
            return false;                                                   \
        }                                                                   \
    } while (0)

#define RB_CHECK(x)                                                         \
    do {                                                                    \
        const rocblas_status s_ = (x);                                      \
        if (s_ != rocblas_status_success) {                                 \
            std::fprintf(stderr, "[flux2 attn hip] %s -> %d\n", #x,         \
                         static_cast<int>(s_));                             \
            st_.broken = true;                                              \
            return false;                                                   \
        }                                                                   \
    } while (0)

struct State {
    rocblas_handle rb = nullptr;
    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dsc = nullptr, *dout = nullptr;
    size_t cap_qkv = 0;
    size_t cap_scores = 0;
    bool broken = false;
    std::mutex mu;
};
State st_;

/// Block-wide reduction over up to 32 warps (op=max or sum, `init` neutral).
__device__ inline float block_reduce(float v, int nth, float init, bool is_max) {
    __shared__ float red[32];
    for (int off = 16; off > 0; off >>= 1)
        v = is_max ? fmaxf(v, __shfl_down(v, off)) : v + __shfl_down(v, off);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[wid] = v;
    __syncthreads();
    const int nwarps = (nth + 31) / 32;
    if (wid == 0) {
        v = lane < nwarps ? red[lane] : init;
        for (int off = 16; off > 0; off >>= 1)
            v = is_max ? fmaxf(v, __shfl_down(v, off)) : v + __shfl_down(v, off);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();  // everyone has read red[0] before a later call rewrites it
    return r;
}

/// softmax over one row of length S; dynamic shared holds the row
/// (S <= 4096 -> 16 KiB, under the 48 KiB default).
__global__ void softmax_rows_kernel(float* scores, int S) {
    extern __shared__ float row[];
    float* g = scores + static_cast<long long>(blockIdx.x) * S;
    const int tid = threadIdx.x, nth = blockDim.x;

    float mx = -INFINITY;
    for (int j = tid; j < S; j += nth) {
        const float v = g[j];
        row[j] = v;
        mx = fmaxf(mx, v);
    }
    mx = block_reduce(mx, nth, -INFINITY, true);

    float sum = 0.f;
    for (int j = tid; j < S; j += nth) {
        const float e = expf(row[j] - mx);
        row[j] = e;
        sum += e;
    }
    sum = block_reduce(sum, nth, 0.f, false);

    const float inv = 1.f / sum;
    for (int j = tid; j < S; j += nth) g[j] = row[j] * inv;
}

bool ensure_state() {
    if (st_.broken) return false;
    if (st_.rb) return true;
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        st_.broken = true;
        return false;
    }
    if (rocblas_create_handle(&st_.rb) != rocblas_status_success) {
        st_.broken = true;
        return false;
    }
    return true;
}

bool ensure_capacity(int S, int heads, int hd) {
    const size_t qkv = static_cast<size_t>(S) * heads * hd;
    const size_t sc = static_cast<size_t>(heads) * S * S;
    if (qkv > st_.cap_qkv) {
        if (st_.dq) hipFree(st_.dq);
        if (st_.dk) hipFree(st_.dk);
        if (st_.dv) hipFree(st_.dv);
        if (st_.dout) hipFree(st_.dout);
        st_.dq = st_.dk = st_.dv = st_.dout = nullptr;
        HIP_CHECK(hipMalloc(&st_.dq, qkv * sizeof(float)));
        HIP_CHECK(hipMalloc(&st_.dk, qkv * sizeof(float)));
        HIP_CHECK(hipMalloc(&st_.dv, qkv * sizeof(float)));
        HIP_CHECK(hipMalloc(&st_.dout, qkv * sizeof(float)));
        st_.cap_qkv = qkv;
    }
    if (sc > st_.cap_scores) {
        if (st_.dsc) hipFree(st_.dsc);
        st_.dsc = nullptr;
        HIP_CHECK(hipMalloc(&st_.dsc, sc * sizeof(float)));
        st_.cap_scores = sc;
    }
    return true;
}

}  // namespace

bool attn_hip_available() {
    std::lock_guard<std::mutex> lk(st_.mu);
    return ensure_state();
}

bool attn_hip_joint(float* out, const float* q, const float* k, const float* v,
                    int S, int heads, int hd, float scale) {
    std::lock_guard<std::mutex> lk(st_.mu);
    if (!ensure_state()) return false;
    if (!ensure_capacity(S, heads, hd)) return false;
    const int L = heads * hd;
    const size_t bytes = static_cast<size_t>(S) * L * sizeof(float);
    HIP_CHECK(hipMemcpy(st_.dq, q, bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(st_.dk, k, bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(st_.dv, v, bytes, hipMemcpyHostToDevice));

    const float one = 1.f, zero = 0.f;
    // scores = scale * Q K^T, batched over heads.
    RB_CHECK(rocblas_gemm_strided_batched_ex(
        st_.rb, rocblas_operation_transpose, rocblas_operation_none, S, S, hd, &scale,
        st_.dk, rocblas_datatype_f32_r, L, hd, st_.dq, rocblas_datatype_f32_r, L, hd,
        &zero, st_.dsc, rocblas_datatype_f32_r, S, static_cast<long long>(S) * S, st_.dsc,
        rocblas_datatype_f32_r, S, static_cast<long long>(S) * S, heads,
        rocblas_datatype_f32_r, rocblas_gemm_algo(0), 0, 0));

    // softmax in place, one block per (head, row).
    softmax_rows_kernel<<<heads * S, 256, S * sizeof(float)>>>(st_.dsc, S);
    HIP_CHECK(hipGetLastError());

    // out = P V, batched over heads.
    RB_CHECK(rocblas_gemm_strided_batched_ex(
        st_.rb, rocblas_operation_none, rocblas_operation_none, hd, S, S, &one,
        st_.dv, rocblas_datatype_f32_r, L, hd, st_.dsc, rocblas_datatype_f32_r, S,
        static_cast<long long>(S) * S, &zero, st_.dout, rocblas_datatype_f32_r, L, hd,
        st_.dout, rocblas_datatype_f32_r, L, hd, heads, rocblas_datatype_f32_r,
        rocblas_gemm_algo(0), 0, 0));

    HIP_CHECK(hipMemcpy(out, st_.dout, bytes, hipMemcpyDeviceToHost));
    return true;
}

}  // namespace flm::flux2
