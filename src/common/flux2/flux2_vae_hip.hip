/**
 * \file flux2_vae_hip.hip
 * \brief Phase 7 step 2: VAE decoder on the iGPU. fp32 everywhere (project
 * rule: no int8; accumulation fp32 via rocblas_datatype_f32_r).
 *
 * conv2d = chunked im2col kernel + strided GEMM (C[M,pixels] = A[pixels,K] x
 * W[Co,K]^T) + bias kernel; GroupNorm/SiLU/Upsample/transpose are small
 * elementwise kernels; mid attention reuses the GEMM path (single head of C).
 * The layer sequence mirrors VaeDecoder::decode_impl exactly so the tiled and
 * untiled orchestration in decode() is untouched.
 */
#include "flux2_vae_hip.hpp"

#include "flux2_vae.hpp"  // WeightSet (pure C++ header)

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace flm::flux2 {
namespace {

#define VHIP_CHECK(x)                                                       \
    do {                                                                    \
        const hipError_t e_ = (x);                                          \
        if (e_ != hipSuccess) {                                             \
            std::fprintf(stderr, "[flux2 vae hip] %s -> %s\n", #x,          \
                         hipGetErrorString(e_));                            \
            st_.broken = true;                                              \
            return false;                                                   \
        }                                                                   \
    } while (0)

#define VRB_CHECK(x)                                                        \
    do {                                                                    \
        const rocblas_status s_ = (x);                                      \
        if (s_ != rocblas_status_success) {                                 \
            std::fprintf(stderr, "[flux2 vae hip] %s -> %d\n", #x,          \
                         static_cast<int>(s_));                             \
            st_.broken = true;                                              \
            return false;                                                   \
        }                                                                   \
    } while (0)

struct VState {
    rocblas_handle rb = nullptr;
    std::map<std::string, float*> dw;  // device weights, persistent (fp32)
    std::map<std::string, __hip_bfloat16*> dw_bf;  // same, bf16 (conv GEMM inputs)
    const WeightSet* loaded = nullptr;
    float* arena = nullptr;
    size_t arena_floats = 0;
    bool broken = false;
    std::mutex mu;
};
VState st_;

// Phase 7 debug: FLM_VAE_HIP_TIMING=1 prints per-stage GPU time.
struct HipTimer {
    const bool on = std::getenv("FLM_VAE_HIP_TIMING") != nullptr;
    std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
    long long bytes = 0;
    void start(long long b = 0) {
        bytes = b;
        t0 = std::chrono::steady_clock::now();
    }
    void stop(const char* what) {
        if (!on) return;
        hipDeviceSynchronize();
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[hip-stage] %-28s %8.2f ms", what, ms);
        if (bytes > 0)
            std::printf("   %6.1f GB/s", static_cast<double>(bytes) / ms / 1e6);
        std::printf("\n");
    }
};

// Phase 7 debug: FLM_VAE_DUMP_HIP=<dir> writes stage tensors for CPU-vs-HIP diff.
void dump_dev(int n, const float* dptr, size_t cnt) {
    const char* dir = std::getenv("FLM_VAE_DUMP_HIP");
    if (!dir) return;
    std::vector<float> h(cnt);
    hipMemcpy(h.data(), dptr, cnt * sizeof(float), hipMemcpyDeviceToHost);
    char path[512];
    std::snprintf(path, sizeof path, "%s/stage%02d.bin", dir, n);
    if (FILE* f = std::fopen(path, "wb")) { std::fwrite(h.data(), 4, cnt, f); std::fclose(f); }
}

// ---------------------------------------------------------------- kernels

__global__ void silu_kernel(float* x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = v / (1.f + expf(-v));
    }
}

__device__ inline float v_block_reduce(float v, int nth, float init, bool is_max) {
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

/// GroupNorm(32): one block per group; group elements are contiguous (CHW).
__global__ void groupnorm_kernel(float* x, int C, long long HW, const float* w,
                                 const float* b, float eps) {
    const int g = blockIdx.x, G = gridDim.x, cpg = C / G;
    const long long n = static_cast<long long>(cpg) * HW;
    float* base = x + static_cast<long long>(g) * cpg * HW;
    const int tid = threadIdx.x, nth = blockDim.x;
    double sum = 0.0, sq = 0.0;
    for (long long i = tid; i < n; i += nth) {
        const double v = base[i];
        sum += v;
        sq += v * v;
    }
    sum = v_block_reduce(static_cast<float>(sum), nth, 0.f, false);
    sq = v_block_reduce(static_cast<float>(sq), nth, 0.f, false);
    // broadcast via shared (block_reduce leaves the value in thread 0's red[0])
    __shared__ float sh[2];
    if (tid == 0) { sh[0] = static_cast<float>(sum); sh[1] = static_cast<float>(sq); }
    __syncthreads();
    const float mean = sh[0] / static_cast<float>(n);
    const float var = sh[1] / static_cast<float>(n) - mean * mean;
    const float rstd = rsqrtf(var + eps);
    for (long long i = tid; i < n; i += nth) {
        const int c = g * cpg + static_cast<int>(i / HW);
        base[i] = (base[i] - mean) * rstd * w[c] + b[c];
    }
}

__global__ void bias_add_kernel(float* Cbuf, int M, int N, const float* bias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    Cbuf[i] += bias[i % N];
}

/// im2col for one chunk of pixels, tap-major: A[kk, m_local] (lda = padded mc),
/// bf16 output (GEMM inputs; accumulation stays fp32). Consecutive threads
/// walk consecutive pixels for a fixed tap -> coalesced reads and writes.
__global__ void im2col_kernel(const float* x, __hip_bfloat16* A, int Ci, int H, int W, int k,
                              int pad, int m0, int K, int lda, int mc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int kk = idx / lda, ml = idx % lda;
    if (kk >= K || ml >= mc) return;
    const int m = m0 + ml;
    const int h = m / W, w = m % W;
    const int kk2 = k * k;
    const int ci = kk / kk2, r = kk % kk2, kh = r / k, kw = r % k;
    const int gh = h + kh - pad, gw = w + kw - pad;
    A[static_cast<long long>(kk) * lda + ml] = __float2bfloat16(
        (gh >= 0 && gh < H && gw >= 0 && gw < W)
            ? x[(static_cast<long long>(ci) * H + gh) * W + gw]
            : 0.f);
}

__global__ void up2x_kernel(const float* x, float* y, int C, int H, int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * H * W) return;
    const int c = i / (H * W), r = i % (H * W), h = r / W, w = r % W;
    float* d = y + (static_cast<long long>(c) * 2 * H + 2 * h) * 2 * W + 2 * w;
    const float v = x[i];
    d[0] = v; d[1] = v; d[2 * W] = v; d[2 * W + 1] = v;
}

__global__ void add_kernel(float* y, const float* a, const float* b, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

__global__ void chw_to_tok_kernel(const float* x, float* tok, int C, int HW) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(C) * HW) return;
    const int c = i / HW, t = i % HW;
    tok[static_cast<long long>(t) * C + c] = x[static_cast<long long>(c) * HW + t];
}

__global__ void tok_to_chw_add_kernel(float* x, const float* tok, int C, int HW) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(C) * HW) return;
    const int c = i / HW, t = i % HW;
    x[static_cast<long long>(c) * HW + t] += tok[static_cast<long long>(t) * C + c];
}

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
    mx = v_block_reduce(mx, nth, -INFINITY, true);
    float sum = 0.f;
    for (int j = tid; j < S; j += nth) {
        const float e = expf(row[j] - mx);
        row[j] = e;
        sum += e;
    }
    sum = v_block_reduce(sum, nth, 0.f, false);
    const float inv = 1.f / sum;
    for (int j = tid; j < S; j += nth) g[j] = row[j] * inv;
}

// ------------------------------------------------------------------ gemm

/// Row-major C[M,N] = A[M,K] (ld lda) x B[N,K]^T (ld ldb) (+ bias if non-null).
bool gemm_at(float* Cbuf, int M, int N, int K, const float* A, int lda, const float* B,
             int ldb, float alpha = 1.f, const float* bias = nullptr) {
    const float zero = 0.f;
    VRB_CHECK(rocblas_gemm_strided_batched_ex(
        st_.rb, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &alpha,
        B, rocblas_datatype_f32_r, ldb, 0, A, rocblas_datatype_f32_r, lda, 0, &zero,
        Cbuf, rocblas_datatype_f32_r, N, 0, Cbuf, rocblas_datatype_f32_r, N, 0, 1,
        rocblas_datatype_f32_r, rocblas_gemm_algo(0), 0, 0));
    if (bias) {
        const int n = M * N;
        bias_add_kernel<<<(n + 255) / 256, 256>>>(Cbuf, M, N, bias);
        VHIP_CHECK(hipGetLastError());
    }
    return true;
}

/// GEMM output written directly in NCHW: y[co][m0+ml] = sum_k A_t[k][ml] * w[co][k].
/// (Transposed C view: C_cm[mc, Co] with ldc = HW, base y + m0.)
bool gemm_direct(float* y, int Co, long long HW, int m0, int mc, int K,
                 const __hip_bfloat16* At, int lda, const __hip_bfloat16* w, int ldb) {
    const float alpha = 1.f, zero = 0.f;
    VRB_CHECK(rocblas_gemm_strided_batched_ex(
        st_.rb, rocblas_operation_none, rocblas_operation_none, mc, Co, K, &alpha,
        At, rocblas_datatype_bf16_r, lda, 0, w, rocblas_datatype_bf16_r, ldb, 0, &zero,
        y + m0, rocblas_datatype_f32_r, static_cast<int>(HW), 0, y + m0,
        rocblas_datatype_f32_r, static_cast<int>(HW), 0, 1, rocblas_datatype_f32_r,
        rocblas_gemm_algo(0), 0, 0));
    return true;
}

/// y[co][m0..m0+mc) += bias[co] (coalesced along m).
__global__ void bias_add_chw_kernel(float* y, int Co, long long HW, int m0, int mc,
                                    const float* bias) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(Co) * mc) return;
    const int co = static_cast<int>(idx / mc), ml = static_cast<int>(idx % mc);
    y[static_cast<long long>(co) * HW + m0 + ml] += bias[co];
}

/// Row-major C[M,N] = A[M,K] (ld lda) x B[K,N] (ld ldb).
bool gemm_nn(float* Cbuf, int M, int N, int K, const float* A, int lda, const float* B,
             int ldb, float alpha = 1.f) {
    const float zero = 0.f;
    VRB_CHECK(rocblas_gemm_strided_batched_ex(
        st_.rb, rocblas_operation_none, rocblas_operation_none, N, M, K, &alpha,
        B, rocblas_datatype_f32_r, ldb, 0, A, rocblas_datatype_f32_r, lda, 0, &zero,
        Cbuf, rocblas_datatype_f32_r, N, 0, Cbuf, rocblas_datatype_f32_r, N, 0, 1,
        rocblas_datatype_f32_r, rocblas_gemm_algo(0), 0, 0));
    return true;
}

// ------------------------------------------------------------- composite

void silu_dev(float* x, size_t n) {
    silu_kernel<<<static_cast<int>((n + 255) / 256), 256>>>(x, n);
}

void gn_dev(float* x, int C, long long HW, const float* w, const float* b) {
    groupnorm_kernel<<<32, 256>>>(x, C, HW, w, b, 1e-6f);
}

/// conv2d: chunked im2col + GEMM (NHWC tile) + transpose to NCHW with bias.
bool conv2d_dev(float* y, const float* x, const __hip_bfloat16* w, const float* bias, int Ci,
                int Co, int H, int W, int k, int pad, __hip_bfloat16* im2col, float* tile,
                const char* dbg = nullptr) {
    HipTimer tm;
    if (tm.on) tm.start(static_cast<long long>(H) * W * Ci * k * k * 4);
    const int K = Ci * k * k;
    const int M = H * W;
    const int chunk = 8192;
    for (int m0 = 0; m0 < M; m0 += chunk) {
        const int mc = std::min(chunk, M - m0);
        const int lda = (mc + 7) & ~7;  // padded row pitch of the tap-major tile
        im2col_kernel<<<(static_cast<long long>(K) * lda + 255) / 256, 256>>>(
            x, im2col, Ci, H, W, k, pad, m0, K, lda, mc);
        VHIP_CHECK(hipGetLastError());
        if (!gemm_direct(y, Co, static_cast<long long>(H) * W, m0, mc, K, im2col, lda, w,
                         K))
            return false;
        const long long n = static_cast<long long>(Co) * mc;
        bias_add_chw_kernel<<<static_cast<int>((n + 255) / 256), 256>>>(y, Co,
                                                                        static_cast<long long>(H) * W, m0, mc, bias);
        VHIP_CHECK(hipGetLastError());
    }
    if (tm.on && dbg) tm.stop(dbg);
    return true;
}

bool resnet_dev(const std::string& p, float* x, float* y, float* h, float* out,
                float* out2, int Ci, int Co, int H, int W, __hip_bfloat16* im2col,
                float* tile, const char* dbg = nullptr) {
    const long long n = static_cast<long long>(Co) * H * W;
    const long long ni = static_cast<long long>(Ci) * H * W;
    VHIP_CHECK(hipMemcpyDtoD(h, x, ni * sizeof(float)));
    gn_dev(h, Ci, static_cast<long long>(H) * W, st_.dw.at(p + ".norm1.weight"),
           st_.dw.at(p + ".norm1.bias"));
    silu_dev(h, ni);
    const std::string d1 = dbg ? dbg + std::string(".c1") : std::string();
    const std::string d2 = dbg ? dbg + std::string(".c2") : std::string();
    if (!conv2d_dev(out, h, st_.dw_bf.at(p + ".conv1.weight"),
                    st_.dw.at(p + ".conv1.bias"), Ci, Co, H, W, 3, 1, im2col, tile,
                    dbg ? d1.c_str() : nullptr))
        return false;
    gn_dev(out, Co, static_cast<long long>(H) * W, st_.dw.at(p + ".norm2.weight"),
           st_.dw.at(p + ".norm2.bias"));
    silu_dev(out, n);
    if (!conv2d_dev(out2, out, st_.dw_bf.at(p + ".conv2.weight"),
                    st_.dw.at(p + ".conv2.bias"), Co, Co, H, W, 3, 1, im2col, tile,
                    dbg ? d2.c_str() : nullptr))
        return false;
    const bool sc = st_.dw.count(p + ".conv_shortcut.weight") != 0;
    if (sc) {
        if (!conv2d_dev(h, x, st_.dw_bf.at(p + ".conv_shortcut.weight"),
                        st_.dw.at(p + ".conv_shortcut.bias"), Ci, Co, H, W, 1, 0, im2col, tile))
            return false;
    }
    add_kernel<<<static_cast<int>((n + 255) / 256), 256>>>(
        y, sc ? h : x, out2, n);
    VHIP_CHECK(hipGetLastError());
    return true;
}

/// VAE mid attention (single head of C), x [C][HW] updated in place.
bool mid_attn_dev(const std::string& p, float* x, int C, int HW, float* xn, float* tok,
                  float* q, float* k, float* v, float* scores, float* ao, float* proj) {
    VHIP_CHECK(hipMemcpyDtoD(xn, x, static_cast<long long>(C) * HW * sizeof(float)));
    gn_dev(xn, C, HW, st_.dw.at(p + ".group_norm.weight"),
           st_.dw.at(p + ".group_norm.bias"));
    const int n = C * HW;
    chw_to_tok_kernel<<<(n + 255) / 256, 256>>>(xn, tok, C, HW);
    VHIP_CHECK(hipGetLastError());
    if (!gemm_at(q, HW, C, C, tok, C, st_.dw.at(p + ".to_q.weight"), C, 1.f,
                 st_.dw.at(p + ".to_q.bias"))) return false;
    if (!gemm_at(k, HW, C, C, tok, C, st_.dw.at(p + ".to_k.weight"), C, 1.f,
                 st_.dw.at(p + ".to_k.bias"))) return false;
    if (!gemm_at(v, HW, C, C, tok, C, st_.dw.at(p + ".to_v.weight"), C, 1.f,
                 st_.dw.at(p + ".to_v.bias"))) return false;
    const float scale = 1.f / std::sqrt(static_cast<float>(C));
    if (!gemm_at(scores, HW, HW, C, q, C, k, C, scale)) return false;
    softmax_rows_kernel<<<HW, 256, HW * sizeof(float)>>>(scores, HW);
    VHIP_CHECK(hipGetLastError());
    if (!gemm_nn(ao, HW, C, HW, scores, HW, v, C)) return false;
    if (!gemm_at(proj, HW, C, C, ao, C, st_.dw.at(p + ".to_out.0.weight"), C, 1.f,
                 st_.dw.at(p + ".to_out.0.bias"))) return false;
    tok_to_chw_add_kernel<<<(n + 255) / 256, 256>>>(x, proj, C, HW);
    VHIP_CHECK(hipGetLastError());
    return true;
}

bool upload_weights(const WeightSet& w) {
    for (auto& kv : st_.dw) hipFree(kv.second);
    for (auto& kv : st_.dw_bf) hipFree(kv.second);
    st_.dw.clear();
    st_.dw_bf.clear();
    for (const auto& t : w.all()) {
        float* d = nullptr;
        VHIP_CHECK(hipMalloc(&d, t.second.numel() * sizeof(float)));
        VHIP_CHECK(hipMemcpy(d, t.second.data.data(), t.second.numel() * sizeof(float),
                             hipMemcpyHostToDevice));
        st_.dw[t.first] = d;
        std::vector<__hip_bfloat16> hb(static_cast<size_t>(t.second.numel()));
        for (size_t i = 0; i < hb.size(); ++i)
            hb[i] = __float2bfloat16(t.second.data[i]);
        __hip_bfloat16* db = nullptr;
        VHIP_CHECK(hipMalloc(&db, hb.size() * sizeof(__hip_bfloat16)));
        VHIP_CHECK(hipMemcpy(db, hb.data(), hb.size() * sizeof(__hip_bfloat16),
                             hipMemcpyHostToDevice));
        st_.dw_bf[t.first] = db;
    }
    st_.loaded = &w;
    return true;
}

bool ensure_arena(size_t floats) {
    if (floats <= st_.arena_floats) return true;
    if (st_.arena) hipFree(st_.arena);
    st_.arena = nullptr;
    VHIP_CHECK(hipMalloc(&st_.arena, floats * sizeof(float)));
    st_.arena_floats = floats;
    return true;
}

}  // namespace

bool vae_hip_available() {
    std::lock_guard<std::mutex> lk(st_.mu);
    if (st_.broken) return false;
    int ndev = 0;
    return hipGetDeviceCount(&ndev) == hipSuccess && ndev >= 1;
}

bool vae_hip_decode(const WeightSet& w, const float* z, int lat_h, int lat_w,
                    std::vector<float>& out) {
    std::lock_guard<std::mutex> lk(st_.mu);
    if (st_.broken) return false;
    if (!st_.rb && rocblas_create_handle(&st_.rb) != rocblas_status_success) {
        st_.broken = true;
        return false;
    }
    if (st_.loaded != &w && !upload_weights(w)) return false;

    // Arena layout (floats), mirrors decode_impl's live buffers.
    const long long lh = lat_h, lw = lat_w;
    const auto sz = [](long long C, long long H, long long W) { return C * H * W; };
    const long long maxbuf = std::max(
        {sz(32, lh, lw), sz(512, lh, lw), sz(512, 2 * lh, 2 * lw), sz(512, 4 * lh, 4 * lw),
         sz(256, 8 * lh, 8 * lw), sz(128, 8 * lh, 8 * lw)});
    const long long im2col_sz = 8192LL * 512 * 9;  // chunk x max K
    const long long tile_sz = 8192LL * 512;        // GEMM NHWC tile
    const long long midC = 512, midHW = lh * lw;
    const long long scores_sz = midHW * midHW;
    const long long tok_sz = 6 * midHW * midC;
    const size_t total =
        static_cast<size_t>(5 * maxbuf + im2col_sz + scores_sz + tok_sz + tile_sz + 4096);
    if (!ensure_arena(total)) return false;
    size_t off = 0;
    const auto carve = [&](long long n) {
        off = (off + 255) & ~static_cast<size_t>(255);
        float* p = st_.arena + off;
        off += static_cast<size_t>(n) + 256;
        return p;
    };
    float* x = carve(maxbuf);
    float* y = carve(maxbuf);
    auto* im2col = reinterpret_cast<__hip_bfloat16*>(carve(im2col_sz));
    float* tile = carve(tile_sz);
    float* scores = carve(scores_sz);
    float* xn = carve(midHW * midC);
    float* tok = carve(midHW * midC);
    float* q = carve(midHW * midC);
    float* k = carve(midHW * midC);
    float* v = carve(midHW * midC);
    float* ao = carve(midHW * midC);
    float* proj = carve(midHW * midC);
    float* h = carve(maxbuf);
    float* out1 = carve(maxbuf);
    float* out2 = carve(maxbuf);

    // post_quant_conv 1x1 32->32, then conv_in 3x3 32->512.
    VHIP_CHECK(hipMemcpy(y, z, static_cast<size_t>(32) * lh * lw * sizeof(float),
                         hipMemcpyHostToDevice));
    if (!conv2d_dev(x, y, st_.dw_bf.at("post_quant_conv.weight"),
                    st_.dw.at("post_quant_conv.bias"), 32, 32, lat_h, lat_w, 1, 0, im2col,
                    tile))
        return false;
    dump_dev(0, x, static_cast<size_t>(32) * lh * lw);
    if (!conv2d_dev(y, x, st_.dw_bf.at("decoder.conv_in.weight"),
                    st_.dw.at("decoder.conv_in.bias"), 32, 512, lat_h, lat_w, 3, 1, im2col,
                    tile, "conv_in"))
        return false;
    std::swap(x, y);
    dump_dev(1, x, static_cast<size_t>(512) * lh * lw);
    int C = 512, H = lat_h, W = lat_w;
    if (!resnet_dev("decoder.mid_block.resnets.0", x, y, h, out1, out2, C, C, H, W, im2col,
                    tile, "mid.r0"))
        return false;
    std::swap(x, y);
    dump_dev(2, x, static_cast<size_t>(C) * H * W);
    if (!mid_attn_dev("decoder.mid_block.attentions.0", x, C, H * W, xn, tok, q, k, v,
                      scores, ao, proj))
        return false;
    dump_dev(3, x, static_cast<size_t>(C) * H * W);
    if (!resnet_dev("decoder.mid_block.resnets.1", x, y, h, out1, out2, C, C, H, W, im2col,
                    tile, "mid.r1"))
        return false;
    std::swap(x, y);
    dump_dev(4, x, static_cast<size_t>(C) * H * W);

    struct UpCfg { int in, out; bool upsample; };
    const UpCfg cfgs[4] = {{512, 512, true}, {512, 512, true}, {512, 256, true},
                           {256, 128, false}};
    for (int b = 0; b < 4; ++b) {
        const auto& cfg = cfgs[b];
        const std::string p = "decoder.up_blocks." + std::to_string(b);
        int Ci = cfg.in;
        for (int r = 0; r < 3; ++r) {
            const std::string rb = "up" + std::to_string(b) + ".r" + std::to_string(r);
            if (!resnet_dev(p + ".resnets." + std::to_string(r), x, y, h, out1, out2, Ci,
                            cfg.out, H, W, im2col, tile, rb.c_str()))
                return false;
            std::swap(x, y);
            Ci = cfg.out;
        }
        if (cfg.upsample) {
            const int H2 = 2 * H, W2 = 2 * W;
            up2x_kernel<<<(static_cast<long long>(Ci) * H * W + 255) / 256, 256>>>(x, y,
                                                                                   Ci, H, W);
            VHIP_CHECK(hipGetLastError());
            const std::string ub = "up" + std::to_string(b) + ".up";
            if (!conv2d_dev(x, y, st_.dw_bf.at(p + ".upsamplers.0.conv.weight"),
                            st_.dw.at(p + ".upsamplers.0.conv.bias"), Ci, Ci, H2, W2, 3, 1,
                            im2col, tile, ub.c_str()))
                return false;
            H = H2; W = W2;
        }
        C = cfg.out;
        dump_dev(10 + b, x, static_cast<size_t>(C) * H * W);
    }
    gn_dev(x, C, static_cast<long long>(H) * W, st_.dw.at("decoder.conv_norm_out.weight"),
           st_.dw.at("decoder.conv_norm_out.bias"));
    silu_dev(x, static_cast<long long>(C) * H * W);
    dump_dev(20, x, static_cast<size_t>(C) * H * W);
    if (!conv2d_dev(y, x, st_.dw_bf.at("decoder.conv_out.weight"),
                    st_.dw.at("decoder.conv_out.bias"), C, 3, H, W, 3, 1, im2col, tile,
                    "conv_out"))
        return false;
    out.assign(static_cast<size_t>(3) * H * W, 0.f);
    VHIP_CHECK(hipMemcpy(out.data(), y, out.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (const char* dir = std::getenv("FLM_VAE_DUMP_HIP")) {
        char path[512];
        std::snprintf(path, sizeof path, "%s/stage21.bin", dir);
        if (FILE* f = std::fopen(path, "wb")) { std::fwrite(out.data(), 4, out.size(), f); std::fclose(f); }
    }
    return true;
}

}  // namespace flm::flux2
