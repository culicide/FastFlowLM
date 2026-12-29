/**
 * \file attn_hip_check.cpp
 * \brief Phase 7 step 3 gate: HIP joint attention vs fp64 CPU oracle.
 *
 * Random fp32 q/k/v with realistic DiT geometry (S=1536, 24 heads, hd=128),
 * plus a VAE-mid geometry run (single head of 512, S=4096). Prints per-case
 * cosine similarity; exit code 0 iff every case >= 0.9999.
 * Build (inside flm-hip-build): see tools/flux2_hip/build.sh
 */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "flux2_attn_hip.hpp"

namespace {

// naive fp64 oracle: scores fp64, softmax fp64, PV fp64.
void oracle(std::vector<double>& out, const std::vector<float>& q,
            const std::vector<float>& k, const std::vector<float>& v, int S,
            int heads, int hd, double scale) {
    const int L = heads * hd;
    out.assign(static_cast<size_t>(S) * L, 0.0);
    std::vector<double> sc(static_cast<size_t>(S) * S);
    for (int h = 0; h < heads; ++h) {
        const int off = h * hd;
        for (int i = 0; i < S; ++i) {
            double* row = sc.data() + static_cast<size_t>(i) * S;
            double mx = -1e300;
            for (int j = 0; j < S; ++j) {
                double acc = 0;
                for (int d = 0; d < hd; ++d)
                    acc += static_cast<double>(q[static_cast<size_t>(i) * L + off + d]) *
                           static_cast<double>(k[static_cast<size_t>(j) * L + off + d]);
                acc *= scale;
                row[j] = acc;
                if (acc > mx) mx = acc;
            }
            double sum = 0;
            for (int j = 0; j < S; ++j) { row[j] = std::exp(row[j] - mx); sum += row[j]; }
            const double inv = 1.0 / sum;
            for (int j = 0; j < S; ++j) row[j] *= inv;
            for (int d = 0; d < hd; ++d) {
                double acc = 0;
                for (int j = 0; j < S; ++j)
                    acc += row[j] * static_cast<double>(v[static_cast<size_t>(j) * L + off + d]);
                out[static_cast<size_t>(i) * L + off + d] = acc;
            }
        }
    }
}

double cos_f64_f32(const std::vector<double>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(na * nb);
}

bool run_case(int S, int heads, int hd, unsigned seed, int bench = 0) {
    const int L = heads * hd;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 0.3f);
    std::vector<float> q(static_cast<size_t>(S) * L), k(static_cast<size_t>(S) * L),
        v(static_cast<size_t>(S) * L), out(static_cast<size_t>(S) * L, 0.f);
    for (auto* p : {&q, &k, &v})
        for (auto& x : *p) x = nd(rng);
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    if (!flm::flux2::attn_hip_joint(out.data(), q.data(), k.data(), v.data(), S, heads,
                                    hd, scale)) {
        std::printf("case S=%d h=%d hd=%d: HIP FAILED\n", S, heads, hd);
        return false;
    }
    std::vector<double> ref;
    oracle(ref, q, k, v, S, heads, hd, scale);
    const double c = cos_f64_f32(ref, out);
    std::printf("case S=%-5d heads=%-3d hd=%-4d cos=%.8f %s\n", S, heads, hd, c,
                c >= 0.9999 ? "PASS" : "FAIL");
    if (bench > 0) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < bench; ++r)
            flm::flux2::attn_hip_joint(out.data(), q.data(), k.data(), v.data(), S, heads,
                                       hd, scale);
        auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() / bench;
        std::printf("bench S=%d: %.2f ms/attention (HIP, incl H2D+D2H)\n", S, ms);
    }
    return c >= 0.9999;
}

}  // namespace

int main() { setbuf(stdout, NULL);
    if (!flm::flux2::attn_hip_available()) {
        std::printf("HIP unavailable\n");
        return 2;
    }
    bool ok = true;
    ok &= run_case(1536, 24, 128, 42, 20);  // DiT joint attention + bench
    ok &= run_case(512, 24, 128, 7);        // smaller S
    ok &= run_case(4096, 1, 512, 13);       // VAE mid-block geometry
    return ok ? 0 : 1;
}
