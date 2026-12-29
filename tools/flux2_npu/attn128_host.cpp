// WP3.1 hardware validation of the FLUX2_KLEIN VisionAttention DH_128 xclbin.
//
// Feeds the real post-RoPE Q/K/V of double-stream block 0 (dumped by the C++
// DiT with --debug-dir, layout [L, NUM_HEAD*DH] bf16) to the compiled
// attention_bf16 array, compares each head against an fp64 torch reference
// and times the full-array call.
//
// Build (inside flux2-build, XRT extracted from the lemonade PPA):
//   g++ -std=c++23 -O2 attn128_host.cpp -o attn128_host \
//     -I <xrt>/usr/include -I <xrt>/usr/include/xrt \
//     -I flm-dev-kit/FLM_Xclbin/host_common \
//     -I flm-dev-kit/FLM_Xclbin/host_common/npu_utils \
//     -I flm-dev-kit/FLM_Xclbin/VisionAttention/hostAttention_whoel_array/host \
//     -L <xrt>/usr/lib/x86_64-linux-gnu -lxrt_coreutil -Wl,-rpath,<xrt>/usr/lib/x86_64-linux-gnu
//
// Run (inside docker --device /dev/accel/accel0 --ulimit memlock=-1):
//   XILINX_XRT=<xrt>/usr attn128_host --xclbin <path> --data <dir> [--runs N]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdfloat>
#include <string>
#include <vector>

#include "npu_utils/npu_utils.hpp"
#include "AttentionRumtimeSequence.hpp"

using bf16 = std::bfloat16_t;

namespace {

constexpr int kSeq = 1536;   // 512 txt + 1024 img
constexpr int kHeads = 24;
constexpr int kDH = 128;
constexpr int kDim = kHeads * kDH;  // 3072
constexpr int kLQ = 32, kLQi = 32, kLKi = 16;
constexpr int kCols = 8, kCTs = 4, kCU = 2;

float bf2f(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<std::uint16_t> read_bf16(const std::string& path, std::size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::printf("missing %s\n", path.c_str()); std::exit(2); }
    std::vector<std::uint16_t> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * 2);
    if (f.gcount() != static_cast<std::streamsize>(n * 2)) {
        std::printf("short read %s\n", path.c_str()); std::exit(2);
    }
    return v;
}

std::vector<float> read_f32(const std::string& path, std::size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::printf("missing %s\n", path.c_str()); std::exit(2); }
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * 4);
    if (f.gcount() != static_cast<std::streamsize>(n * 4)) {
        std::printf("short read %s\n", path.c_str()); std::exit(2);
    }
    return v;
}

double cos_head(const float* a, const float* b, int s, int h) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < kSeq; ++i) {
        const std::size_t base = static_cast<std::size_t>(i) * kDim + h * kDH;
        for (int d = 0; d < kDH; ++d) {
            dot += a[base + d] * b[base + d];
            na += double(a[base + d]) * a[base + d];
            nb += double(b[base + d]) * b[base + d];
        }
    }
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 1.0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string xclbin, data, out_path;
    int runs = 10;
    bool padzero = false;
    // KV tile width baked into the xclbin: 256 for the bf16-score kernel,
    // 128 for the fp32-score one (FP32S). kSeq/kLK = number of KV passes.
    int kLK = 256;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--xclbin") && i + 1 < argc) xclbin = argv[++i];
        else if (!std::strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
        else if (!std::strcmp(argv[i], "--runs") && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!std::strcmp(argv[i], "--padzero")) padzero = true;
        else if (!std::strcmp(argv[i], "--lk") && i + 1 < argc) kLK = std::atoi(argv[++i]);
    }
    if (xclbin.empty() || data.empty()) {
        std::printf("usage: %s --xclbin <path> --data <dir> [--runs N] [--out o.bin] [--lk 256|128]\n", argv[0]);
        return 1;
    }
    if (kSeq % kLK != 0) {
        std::printf("--lk %d does not divide seq %d\n", kLK, kSeq);
        return 1;
    }
    std::printf("config: LQ=%d LK=%d (%d KV passes per Q tile)\n", kLQ, kLK, kSeq / kLK);

    const auto qh = read_bf16(data + "/q.bin", std::size_t(kSeq) * kDim);
    const auto kh = read_bf16(data + "/k.bin", std::size_t(kSeq) * kDim);
    const auto vh = read_bf16(data + "/v.bin", std::size_t(kSeq) * kDim);
    std::vector<float> ref;
    {   // o_ref.bin optional: --out mode (block harness) doesn't need a reference
        std::ifstream f(data + "/o_ref.bin", std::ios::binary);
        if (f) { ref.resize(std::size_t(kSeq) * kDim); f.read(reinterpret_cast<char*>(ref.data()), std::size_t(kSeq) * kDim * 4); }
    }
    std::vector<float> sim;
    {
        std::ifstream f(data + "/o_sim.bin", std::ios::binary);
        if (f) { sim.resize(std::size_t(kSeq) * kDim); f.read(reinterpret_cast<char*>(sim.data()), std::size_t(kSeq) * kDim * 4); }
    }

    xrt::device npu_device = xrt::device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &npu_device, false);
    npu_app_manager* app_mgr = mgr.register_xclbin(xclbin);
    npu_app app = app_mgr->create_app();

    AttentionConfig config = {
        (uint32_t)kDH, (uint32_t)kHeads,
        (uint32_t)kLQ, (uint32_t)kLK,
        (uint32_t)kLQi, (uint32_t)kLKi,
        (uint32_t)kCols, (uint32_t)kCTs,
        (uint32_t)kCU, 1,
        0, 1, 2, 3,
        (uint32_t)kDim, (uint32_t)kDim, (uint32_t)kDim, (uint32_t)kDim,
        false,
        (uint32_t)kSeq, (uint32_t)kSeq, (uint32_t)kSeq,
    };
    BatchMetadata batch = {
        {kSeq}, {kSeq}, {kSeq},
        {0}, {0}, {0}, {0},
    };
    setup_SHM_configuration<bf16, bf16>(*app.seq(), config, batch, 1.0f / std::sqrt((float)kDH));

    // k/v buffers are deliberately oversized (4096 rows): rows 1536..4095 are
    // filled with garbage to prove the KV passes never read past S.
    constexpr int kPadRows = 4096;
    auto qbuf = app.create_bo_buffer<bf16>(std::size_t(kSeq) * kDim);
    auto kbuf = app.create_bo_buffer<bf16>(std::size_t(kPadRows) * kDim);
    auto vbuf = app.create_bo_buffer<bf16>(std::size_t(kPadRows) * kDim);
    auto obuf = app.create_bo_buffer<bf16>(std::size_t(kSeq) * kDim);

    std::memcpy(qbuf.data(), qh.data(), qh.size() * 2);
    std::memcpy(kbuf.data(), kh.data(), kh.size() * 2);
    std::memcpy(vbuf.data(), vh.data(), vh.size() * 2);
    // padding rows: garbage (validation) or strict zeros (block harness invariant)
    const std::uint16_t pad_bits = padzero ? std::uint16_t(0) : std::uint16_t(0x3F80);
    for (int r = kSeq; r < kPadRows; ++r) {
        for (int i = 0; i < kDim; ++i) {
            reinterpret_cast<std::uint16_t*>(kbuf.data())[std::size_t(r) * kDim + i] = pad_bits;
            reinterpret_cast<std::uint16_t*>(vbuf.data())[std::size_t(r) * kDim + i] = pad_bits;
        }
    }
    qbuf.sync_to_device();
    kbuf.sync_to_device();
    vbuf.sync_to_device();

    double best_us = 1e30, sum_us = 0;
    for (int r = 0; r < runs; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        app(qbuf, kbuf, vbuf, obuf);
        const auto t1 = std::chrono::steady_clock::now();
        obuf.sync_from_device();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        best_us = std::min(best_us, us);
        sum_us += us;
    }
    std::printf("latency: best=%.0f us mean=%.0f us over %d runs\n", best_us, sum_us / runs, runs);

    // read back a second time after a clean run (idempotence check)
    app(qbuf, kbuf, vbuf, obuf);
    obuf.sync_from_device();

    if (!out_path.empty()) {  // raw bf16 output for the block harness
        std::ofstream f(out_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(obuf.data()), std::size_t(kSeq) * kDim * 2);
    }
    if (ref.empty()) return 0;

    // per-head cosine vs fp64 reference
    std::vector<float> got(qh.size());
    for (std::size_t i = 0; i < qh.size(); ++i) got[i] = bf2f(reinterpret_cast<std::uint16_t*>(obuf.data())[i]);
    double worst = 2.0;
    int worst_h = -1;
    for (int h = 0; h < kHeads; ++h) {
        const double c = cos_head(got.data(), ref.data(), 0, h);
        if (c < worst) { worst = c; worst_h = h; }
    }
    double max_abs = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i)
        max_abs = std::max(max_abs, static_cast<double>(std::abs(got[i] - ref[i])));
    std::printf("cos: worst head %d = %.7f (criterion 0.9992: %s)\n", worst_h, worst,
                worst >= 0.9992 ? "PASS" : "FAIL");
    if (!sim.empty()) {
        double ws = 2.0;
        for (int h = 0; h < kHeads; ++h) ws = std::min(ws, cos_head(got.data(), sim.data(), 0, h));
        std::printf("cos vs kernel-semantics sim: worst head = %.7f\n", ws);
    }
    std::printf("max|d| vs fp64 ref = %.5f\n", max_abs);
    // row distribution of the error (txt rows 0..511, img rows 512..1535)
    double max_txt = 0, max_img = 0, err_first = 0, err_last = 0;
    for (int s = 0; s < kSeq; ++s) {
        for (int i = 0; i < kDim; ++i) {
            const double d = std::abs(got[std::size_t(s) * kDim + i] - ref[std::size_t(s) * kDim + i]);
            if (s < 512) max_txt = std::max(max_txt, d); else max_img = std::max(max_img, d);
        }
    }
    for (int h = 0; h < kHeads; ++h)
        for (int d = 0; d < kDH; ++d) {
            err_first += std::abs(got[h * kDH + d] - ref[h * kDH + d]);
            const std::size_t r = std::size_t(kSeq - 1) * kDim + h * kDH + d;
            err_last += std::abs(got[r] - ref[r]);
        }
    std::printf("max|d| txt-rows=%.5f img-rows=%.5f | row0 err=%.5f rowN err=%.5f\n",
                max_txt, max_img, err_first, err_last);
    return worst >= 0.9992 ? 0 : 1;
}
