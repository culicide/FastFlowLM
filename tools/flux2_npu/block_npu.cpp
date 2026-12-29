// flux2_block_npu.cpp — WP3.3 step 1: single-stream block 0 with 100% NPU math
// (bfp16_gemm xclbin for the two linear layers + VisionAttention xclbin for the
// attention), CPU only for the small elementwise ops (LN/modulate/RMSNorm/RoPE/
// SwiGLU/gated-residual), exactly what the future NPU backend will keep on host.
//
// Reference: the blk_ref dump dir of a full DiT run with FLM_FLUX2_BFP16=1
// (06a_x_in, 02_mod_single, 04_rope_cos/sin, 06b_x_out).
//
// Build (inside flux2-build):
//   X=/work/xrt-noble-root; K=/work/flm-dev-kit/FLM_Xclbin
//   g++ -std=c++23 -O2 block_npu.cpp -o block_npu \
//     -I $X/usr/include -I $X/usr/include/xrt -I $K/host_common \
//     -I $K/host_common/npu_utils -I $K/bfp16_gemm/host \
//     -I $K/VisionAttention/hostAttention_whoel_array/host \
//     -I /work/src/include -fopenmp \
//     -L $X/usr/lib/x86_64-linux-gnu -lxrt_coreutil $X/usr/lib/x86_64-linux-gnu/libaiebu.a \
//     -Wl,-rpath,$X/usr/lib/x86_64-linux-gnu
//
// Run:
//   docker run --rm --ulimit memlock=-1:-1 --device /dev/accel/accel0 -v /opt/demo:/work \
//     flux2-build /work/tools/flux2_npu/block_npu --dumpdir /work/tmp/blk_ref \
//     --weights /work/flux2_dit_bf16 \
//     --gemm-xclbin /work/flm-dev-kit/FLM_Xclbin/bfp16_gemm/build/xclbins/gemm.xclbin \
//     --attn-xclbin /work/flm-dev-kit/FLM_Xclbin/VisionAttention/hostAttention_whoel_array/build/xclbins/attention_bf16.xclbin

#include "flux2_npu_common.hpp"

int main(int argc, char** argv) {

    std::string dumpdir, wdir, gemm_xcl, attn_xcl, out_path, stage_dir;
    bool skip_attn = false, gemm1_only = false;
    double attn_us = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dumpdir") && i + 1 < argc) dumpdir = argv[++i];
        else if (!std::strcmp(argv[i], "--weights") && i + 1 < argc) wdir = argv[++i];
        else if (!std::strcmp(argv[i], "--gemm-xclbin") && i + 1 < argc) gemm_xcl = argv[++i];
        else if (!std::strcmp(argv[i], "--attn-xclbin") && i + 1 < argc) attn_xcl = argv[++i];
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!std::strcmp(argv[i], "--stagedir") && i + 1 < argc) stage_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--skip-attn")) skip_attn = true;
        else if (!std::strcmp(argv[i], "--gemm1-only")) gemm1_only = true;
    }
    if (dumpdir.empty() || wdir.empty() || gemm_xcl.empty() || attn_xcl.empty()) {
        std::printf("usage: %s --dumpdir <blk_ref> --weights <dit_bf16> --gemm-xclbin <p> --attn-xclbin <p> [--out f]\n", argv[0]);
        return 1;
    }
    auto t_total = clk::now();

    // ---- inputs from the CPU bfp16 reference dump
    auto x_in = read_f32(dumpdir + "/06a_x_in.bin");
    auto ms = read_f32(dumpdir + "/02_mod_single.bin");
    auto cos_t = read_f32(dumpdir + "/04_rope_cos.bin");
    auto sin_t = read_f32(dumpdir + "/04_rope_sin.bin");
    const auto x_ref = read_f32(dumpdir + "/06b_x_out.bin");
    Weights wg;
    wg.load(wdir, {"single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight",
                   "single_transformer_blocks.0.attn.norm_q.weight",
                   "single_transformer_blocks.0.attn.norm_k.weight",
                   "single_transformer_blocks.0.attn.to_out.weight"});
    auto& w_qkv = wg["single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight"];  // [27648,3072]
    auto& nq = wg["single_transformer_blocks.0.attn.norm_q.weight"];
    auto& nk = wg["single_transformer_blocks.0.attn.norm_k.weight"];
    auto& w_out = wg["single_transformer_blocks.0.attn.to_out.weight"];           // [3072,12288]
    std::printf("inputs: x %zu ms %zu cos %zu sin %zu | w_qkv %zu w_out %zu\n",
                x_in.size(), ms.size(), cos_t.size(), sin_t.size(), w_qkv.size(), w_out.size());

    xrt::device device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &device, false);
    npu_app_manager* gemm_mgr = mgr.register_xclbin(gemm_xcl);
    npu_app_manager* attn_mgr = skip_attn ? nullptr : mgr.register_xclbin(attn_xcl);

    // ---- stage timings (warm = second pass)
    double t_ln = 0, t_g1 = 0, t_pre = 0, t_attn = 0, t_sw = 0, t_g2 = 0, t_post = 0;
    std::vector<float> x_out;
    for (int pass = 0; pass < 2; ++pass) {
        auto t0 = clk::now();
        // CPU: LN + modulate
        std::vector<float> a(x_in);
        layer_norm_rows(a.data(), kSeq, kDim, kEps);
        modulate(a.data(), kSeq, kDim, ms.data() + kDim, ms.data());
        auto t1 = clk::now();
        if (!stage_dir.empty() && pass == 1) {
            std::ofstream f(stage_dir + "st_a.bin", std::ios::binary);
            f.write((const char*)a.data(), a.size() * 4);
        }
        std::vector<std::uint16_t> a_bf(a.size());
        for (size_t i = 0; i < a.size(); ++i) a_bf[i] = f2bf(a[i]);

        // GEMM1: [1536,3072] x [27648,3072]^T -> 4 calls N=8192/8192/8192/3072
        static const uint32_t Nsplit[4] = {8192, 8192, 8192, 3072};
        std::vector<float> y1(static_cast<size_t>(kSeq) * 27648);
        std::vector<std::uint16_t> zero_bias(1024, 0);
        uint32_t n0 = 0;
        const int ng1 = gemm1_only ? 1 : 4;
        for (int j = 0; j < ng1; ++j) {
            const uint32_t Nj = Nsplit[j];
            GemmCall g(gemm_mgr, kSeq / 256, kDim, Nj, false);
            auto bx = g.app.create_bo_buffer<uint8_t>(g.xbytes);
            auto bw = g.app.create_bo_buffer<uint8_t>(g.wbytes);
            auto by = g.app.create_bo_buffer<uint16_t>(g.yelems);
            pack_x(bx.data(), a_bf.data(), kSeq, kSeq, kDim);
            pack_w(bw.data(), w_qkv.data() + static_cast<size_t>(n0) * kDim, Nj, kDim);
            std::fill(by.data(), by.data() + by.size(), 0);
            bx.sync_to_device(); bw.sync_to_device(); by.sync_to_device();
            auto run = g.app.create_run(by, bx, bw);
            run.start();
            if (run.wait(std::chrono::milliseconds(20000)) != ERT_CMD_STATE_COMPLETED) {
                std::printf("GEMM1 call %d FAILED\n", j); return 2;
            }
            by.sync_from_device();
            if (gemm1_only && !stage_dir.empty()) {
                std::ofstream f(stage_dir + "iso_by.bin", std::ios::binary);
                f.write((const char*)by.data(), (size_t)kSeq * Nj * 2);
                std::ofstream g2f(stage_dir + "iso_abf.bin", std::ios::binary);
                g2f.write((const char*)a_bf.data(), a_bf.size() * 2);
                std::ofstream wf(stage_dir + "iso_w.bin", std::ios::binary);
                wf.write((const char*)(w_qkv.data() + (size_t)n0 * kDim), (size_t)Nj * kDim * 2);
            }
            for (uint32_t r = 0; r < kSeq; ++r)
                for (uint32_t c = 0; c < Nj; ++c)
                    y1[static_cast<size_t>(r) * 27648 + n0 + c] = bf2f(by[static_cast<size_t>(r) * Nj + c]);
            n0 += Nj;
        }
        auto t2 = clk::now();

        // CPU: split qkv, RMSNorm, RoPE
        std::vector<float> q(static_cast<size_t>(kSeq) * kDim), k(static_cast<size_t>(kSeq) * kDim),
            v(static_cast<size_t>(kSeq) * kDim);
        for (int s = 0; s < kSeq; ++s) {
            const float* row = y1.data() + static_cast<size_t>(s) * 27648;
            std::memcpy(q.data() + static_cast<size_t>(s) * kDim, row, kDim * 4);
            std::memcpy(k.data() + static_cast<size_t>(s) * kDim, row + kDim, kDim * 4);
            std::memcpy(v.data() + static_cast<size_t>(s) * kDim, row + 2 * kDim, kDim * 4);
        }
        {
            std::vector<float> nqf(nq.size()), nkf(nk.size());
            for (size_t i = 0; i < nq.size(); ++i) nqf[i] = bf2f(nq[i]);
            for (size_t i = 0; i < nk.size(); ++i) nkf[i] = bf2f(nk[i]);
            rmsnorm_heads(q.data(), kSeq * kHeads, nqf.data(), kEps);
            rmsnorm_heads(k.data(), kSeq * kHeads, nkf.data(), kEps);
        }
        rope_apply(q.data(), kSeq, cos_t.data(), sin_t.data());
        rope_apply(k.data(), kSeq, cos_t.data(), sin_t.data());
        if (!stage_dir.empty()) {
            if (gemm1_only) {  // isolation: dump qkv and stop
                auto wr0 = [&](const char* nm, const std::vector<float>& t) {
                    std::ofstream f(stage_dir + nm, std::ios::binary);
                    f.write((const char*)t.data(), t.size() * 4); };
                wr0("iso_q.bin", q); wr0("iso_k.bin", k); wr0("iso_v.bin", v);
                std::printf("gemm1-only done\n"); return 0;
            }
            auto wr = [&](const char* nm, const std::vector<float>& t) {
                std::ofstream f(stage_dir + nm, std::ios::binary);
                f.write((const char*)t.data(), t.size() * 4);
            };
            wr("st_q.bin", q); wr("st_k.bin", k); wr("st_v.bin", v);
        }
        std::vector<std::uint16_t> qb(q.size()), kb(k.size()), vb(v.size());
        for (size_t i = 0; i < q.size(); ++i) { qb[i] = f2bf(q[i]); kb[i] = f2bf(k[i]); vb[i] = f2bf(v[i]); }
        auto t3 = clk::now();

        // Attention on the NPU (V=0 strict on padded rows 1536..4095)
        std::vector<float> attn_out(static_cast<size_t>(kSeq) * kDim);
        if (skip_attn) {
            auto t4a = clk::now();
            auto t4b = clk::now();
            attn_us += 0;
            (void)t4a; (void)t4b;
        } else {
        npu_app attn_app = attn_mgr->create_app();
        AttentionConfig config = {
            (uint32_t)kDH, (uint32_t)kHeads, (uint32_t)32, (uint32_t)256,
            (uint32_t)32, (uint32_t)16,       (uint32_t)8,  (uint32_t)4,
            (uint32_t)2,  1,                  0, 1, 2, 3,
            (uint32_t)kDim, (uint32_t)kDim, (uint32_t)kDim, (uint32_t)kDim,
            false, (uint32_t)kSeq, (uint32_t)kSeq, (uint32_t)kSeq,
        };
        BatchMetadata batch = {{kSeq}, {kSeq}, {kSeq}, {0}, {0}, {0}, {0}};
        setup_SHM_configuration<bf16, bf16>(*attn_app.seq(), config, batch, 1.0f / std::sqrt((float)kDH));
        constexpr int kPadRows = 4096;
        auto qbuf = attn_app.create_bo_buffer<bf16>(static_cast<size_t>(kSeq) * kDim);
        auto kbuf = attn_app.create_bo_buffer<bf16>(static_cast<size_t>(kPadRows) * kDim);
        auto vbuf = attn_app.create_bo_buffer<bf16>(static_cast<size_t>(kPadRows) * kDim);
        auto obuf = attn_app.create_bo_buffer<bf16>(static_cast<size_t>(kSeq) * kDim);
        std::memcpy(qbuf.data(), qb.data(), qb.size() * 2);
        std::memcpy(kbuf.data(), kb.data(), kb.size() * 2);
        std::memcpy(vbuf.data(), vb.data(), vb.size() * 2);
        // V=0 strict on padded rows (invariant WP3.3)
        std::memset(kbuf.data() + static_cast<size_t>(kSeq) * kDim, 0,
                    static_cast<size_t>(kPadRows - kSeq) * kDim * 2);
        std::memset(vbuf.data() + static_cast<size_t>(kSeq) * kDim, 0,
                    static_cast<size_t>(kPadRows - kSeq) * kDim * 2);
        qbuf.sync_to_device(); kbuf.sync_to_device(); vbuf.sync_to_device();
        attn_app(qbuf, kbuf, vbuf, obuf);
        obuf.sync_from_device();
        for (size_t i = 0; i < attn_out.size(); ++i) attn_out[i] = bf2f(obuf.data()[i]);
        }
        if (!stage_dir.empty() && pass == 1) {
            std::ofstream f(stage_dir + "st_attn.bin", std::ios::binary);
            f.write((const char*)attn_out.data(), attn_out.size() * 4);
        }
        auto t4 = clk::now();

        // CPU: SwiGLU on the mlp half, cat, then GEMM2 (3 calls M=512, K=12288 stream)
        std::vector<float> mlp_in(static_cast<size_t>(kSeq) * 2 * kMlp);
        for (int s = 0; s < kSeq; ++s)
            std::memcpy(mlp_in.data() + static_cast<size_t>(s) * 2 * kMlp,
                        y1.data() + static_cast<size_t>(s) * 27648 + 3 * kDim, 2 * kMlp * 4);
        std::vector<float> c;
        swiglu(mlp_in.data(), kSeq, kMlp, c);
        std::vector<float> cat(static_cast<size_t>(kSeq) * (kDim + kMlp));
        for (int s = 0; s < kSeq; ++s) {
            std::memcpy(cat.data() + static_cast<size_t>(s) * (kDim + kMlp),
                        attn_out.data() + static_cast<size_t>(s) * kDim, kDim * 4);
            std::memcpy(cat.data() + static_cast<size_t>(s) * (kDim + kMlp) + kDim,
                        c.data() + static_cast<size_t>(s) * kMlp, kMlp * 4);
        }
        std::vector<std::uint16_t> cat_bf(cat.size());
        for (size_t i = 0; i < cat.size(); ++i) cat_bf[i] = f2bf(cat[i]);
        auto t5 = clk::now();

        const int K2 = kDim + kMlp;  // 12288
        GemmCall g2(gemm_mgr, 2, K2, kDim, true);  // M=512/call, stream
        auto bw2 = g2.app.create_bo_buffer<uint8_t>(g2.wbytes);
        pack_w(bw2.data(), w_out.data(), kDim, K2);
        bw2.sync_to_device();
        std::vector<float> d(static_cast<size_t>(kSeq) * kDim);
        for (int j = 0; j < 3; ++j) {
            auto bx = g2.app.create_bo_buffer<uint8_t>(g2.xbytes);
            auto by = g2.app.create_bo_buffer<uint16_t>(g2.yelems);
            pack_x(bx.data(), cat_bf.data() + static_cast<size_t>(j) * 512 * K2, 512, 512, K2);
            std::fill(by.data(), by.data() + by.size(), 0);
            bx.sync_to_device(); by.sync_to_device();
            auto run = g2.app.create_run(by, bx, bw2);
            run.start();
            if (run.wait(std::chrono::milliseconds(20000)) != ERT_CMD_STATE_COMPLETED) {
                std::printf("GEMM2 call %d FAILED\n", j); return 2;
            }
            by.sync_from_device();
            for (uint32_t r = 0; r < 512; ++r)
                for (uint32_t cc = 0; cc < kDim; ++cc)
                    d[static_cast<size_t>(j) * 512 * kDim + r * kDim + cc] = bf2f(by[static_cast<size_t>(r) * kDim + cc]);
        }
        auto t6 = clk::now();
        if (!stage_dir.empty() && pass == 1) {
            std::ofstream f(stage_dir + "st_d.bin", std::ios::binary);
            f.write((const char*)d.data(), d.size() * 4);
        }
        x_out = x_in;  // copy: x_in must stay pristine for the next pass
        add_gated(x_out.data(), kSeq, kDim, ms.data() + 2 * kDim, d.data());
        auto t7 = clk::now();

        if (pass == 1) {
            auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
            std::printf("warm pass latencies (ms): LN+mod %.1f | GEMM1 %.1f | qkv-pre %.1f | attn %.1f | swiglu %.1f | GEMM2 %.1f | post %.1f\n",
                        us(t0, t1) / 1e3, us(t1, t2) / 1e3, us(t2, t3) / 1e3, us(t3, t4) / 1e3,
                        us(t4, t5) / 1e3, us(t5, t6) / 1e3, us(t6, t7) / 1e3);
        } else {
            std::printf("cold pass total: %.1f ms\n", std::chrono::duration<double, std::milli>(t7 - t0).count());
        }
    }
    const double total_ms = std::chrono::duration<double, std::milli>(clk::now() - t_total).count();

    const double c = cos_f(x_out.data(), x_ref.data(), x_ref.size());
    double maxd = 0;
    for (size_t i = 0; i < x_ref.size(); ++i) maxd = std::max(maxd, static_cast<double>(std::abs(x_out[i] - x_ref[i])));
    std::printf("cos(block 100%% NPU, CPU bfp16 ref) = %.7f  -> %s (crit >= 0.999)\n", c,
                c >= 0.999 ? "PASS" : "FAIL");
    std::printf("max|d| = %.5f  total wall = %.0f ms\n", maxd, total_ms);
    if (!out_path.empty()) {
        std::ofstream f(out_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(x_out.data()), x_out.size() * 4);
    }
    return c >= 0.999 ? 0 : 1;
}
