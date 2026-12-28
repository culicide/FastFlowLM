// block2_npu.cpp — WP3.3 step 2: double-stream block 0 with 100% NPU math.
// img(1024)+txt(512) streams: 6 qkv GEMMs + joint attention 1536 + 2 out-proj
// GEMMs + 2 FF (linear_in SwiGLU linear_out), all GEMMs on bfp16_gemm.xclbin,
// attention on attention_bf16.xclbin (V=0 strict on padded rows).
// Reference: blk_ref dumps 03_img0/03_txt0/02_mod_img/02_mod_txt/04_rope_*
// vs outputs 05_img_b0/05_txt_b0 (CPU bfp16 run).
//
// Build (flux2-build): same flags as block_npu.cpp.
#include "flux2_npu_common.hpp"

int main(int argc, char** argv) {
    std::string dumpdir, wdir, gemm_xcl, attn_xcl, refdir, stagedir;
    bool ffout_cpu = false, ffin_cpu = false, attn_cpu = false, outproj_cpu = false, qkv_cpu = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dumpdir") && i + 1 < argc) dumpdir = argv[++i];
        else if (!std::strcmp(argv[i], "--weights") && i + 1 < argc) wdir = argv[++i];
        else if (!std::strcmp(argv[i], "--gemm-xclbin") && i + 1 < argc) gemm_xcl = argv[++i];
        else if (!std::strcmp(argv[i], "--attn-xclbin") && i + 1 < argc) attn_xcl = argv[++i];
        else if (!std::strcmp(argv[i], "--refdir") && i + 1 < argc) refdir = argv[++i];
        else if (!std::strcmp(argv[i], "--stagedir") && i + 1 < argc) stagedir = argv[++i];
        else if (!std::strcmp(argv[i], "--ffout-cpu")) ffout_cpu = true;
        else if (!std::strcmp(argv[i], "--ffin-cpu")) ffin_cpu = true;
        else if (!std::strcmp(argv[i], "--attn-cpu")) attn_cpu = true;
        else if (!std::strcmp(argv[i], "--outproj-cpu")) outproj_cpu = true;
        else if (!std::strcmp(argv[i], "--qkv-cpu")) qkv_cpu = true;
    }
    if (dumpdir.empty() || wdir.empty() || gemm_xcl.empty() || attn_xcl.empty()) {
        std::printf("usage: %s --dumpdir <blk_ref> --weights <dit_bf16> --gemm-xclbin <p> --attn-xclbin <p>\n", argv[0]);
        return 1;
    }
    const std::string P = "transformer_blocks.0.";
    auto t_total = clk::now();
    auto img_in = read_f32(dumpdir + "/03_img0.bin");
    auto txt_in = read_f32(dumpdir + "/03_txt0.bin");
    auto mi = read_f32(dumpdir + "/02_mod_img.bin");
    auto mt = read_f32(dumpdir + "/02_mod_txt.bin");
    auto cos_t = read_f32(dumpdir + "/04_rope_cos.bin");
    auto sin_t = read_f32(dumpdir + "/04_rope_sin.bin");
    if (refdir.empty()) refdir = dumpdir;
    const auto img_ref = read_f32(refdir + "/05_img_b0.bin");
    const auto txt_ref = read_f32(refdir + "/05_txt_b0.bin");
    Weights wg;
    wg.load(wdir, {P + "attn.to_q.weight", P + "attn.to_k.weight", P + "attn.to_v.weight",
                   P + "attn.add_q_proj.weight", P + "attn.add_k_proj.weight", P + "attn.add_v_proj.weight",
                   P + "attn.norm_q.weight", P + "attn.norm_k.weight",
                   P + "attn.norm_added_q.weight", P + "attn.norm_added_k.weight",
                   P + "attn.to_add_out.weight", P + "attn.to_out.0.weight",
                   P + "ff.linear_in.weight", P + "ff.linear_out.weight",
                   P + "ff_context.linear_in.weight", P + "ff_context.linear_out.weight"});

    xrt::device device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &device, false);
    npu_app_manager* gemm_mgr = mgr.register_xclbin(gemm_xcl);
    npu_app_manager* attn_mgr = mgr.register_xclbin(attn_xcl);

    // one GEMM app per (M,K,N) shape; runs bind buffers per call
    GemmCall appA(gemm_mgr, kImg / 256, kDim, kDim, false);   // img M=1024 K=3072 N=3072
    GemmCall appB(gemm_mgr, kTxt / 256, kDim, kDim, false);   // txt M=512
    GemmCall appC(gemm_mgr, kImg / 256, kDim, 8192, false);   // ff_in split
    GemmCall appD(gemm_mgr, kImg / 256, kDim, 2048, false);
    GemmCall appE(gemm_mgr, kTxt / 256, kDim, 8192, false);
    GemmCall appF(gemm_mgr, kTxt / 256, kDim, 2048, false);
    GemmCall appG(gemm_mgr, 2, kMlp, kDim, true);             // ff_out M=512 K=9216 stream

    // run one GEMM: X[M,K] bf16 x W[N,K] bf16 -> Y fp32 [M,N]
    auto gemm = [&](GemmCall& g, const std::vector<std::uint16_t>& x, uint32_t M,
                    const std::uint16_t* w, uint32_t N, std::vector<float>& y) {
        const uint32_t m_pad = (M + 255) / 256 * 256;
        auto bx = g.app.create_bo_buffer<uint8_t>(bfp16_gemm::x_bytes(m_pad, g.call.kc * 128));
        auto bw = g.app.create_bo_buffer<uint8_t>(bfp16_gemm::w_bytes(N, g.call.kc * 128));
        auto by = g.app.create_bo_buffer<uint16_t>(static_cast<size_t>(m_pad) * N);
        pack_x(bx.data(), x.data(), M, m_pad, g.call.kc * 128);
        pack_w(bw.data(), w, N, g.call.kc * 128);
        std::fill(by.data(), by.data() + by.size(), 0);
        bx.sync_to_device(); bw.sync_to_device(); by.sync_to_device();
        auto run = g.app.create_run(by, bx, bw);
        run.start();
        if (run.wait(std::chrono::milliseconds(20000)) != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("gemm run failed");
        by.sync_from_device();
        y.resize(static_cast<size_t>(M) * N);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                y[static_cast<size_t>(r) * N + c] = bf2f(by[static_cast<size_t>(r) * N + c]);
    };
    auto gemm_cpu = [&](const std::vector<float>& A, int M, const std::uint16_t* Wb, int N, int K,
                        std::vector<float>& out) {
        std::vector<float> W((size_t)N * K);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < W.size(); ++i) W[i] = bf2f(Wb[i]);
        out.resize(static_cast<size_t>(M) * N);
#pragma omp parallel for schedule(static)
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += A[(size_t)r * K + k] * W[(size_t)c * K + k];
                out[(size_t)r * N + c] = rbf(acc);
            }
    };
    auto dump_stage = [&](const char* nm, const std::vector<float>& v) {
        if (stagedir.empty()) return;
        std::ofstream f(stagedir + nm, std::ios::binary);
        f.write((const char*)v.data(), v.size() * 4);
    };
    auto to_bf = [](const std::vector<float>& v) {
        std::vector<std::uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = f2bf(v[i]);
        return h;
    };
    // ff_in: N=18432 as 8192+8192+2048
    auto ff_in = [&](GemmCall& g8, GemmCall& g2, const std::vector<std::uint16_t>& x, uint32_t M,
                     const std::uint16_t* w, std::vector<float>& y, const std::vector<float>& x_f32) {
        if (ffin_cpu) { gemm_cpu(x_f32, M, w, 18432, kDim, y); return; }
        std::vector<float> y1, y2, y3;
        gemm(g8, x, M, w, 8192, y1);
        gemm(g8, x, M, w + static_cast<size_t>(8192) * kDim, 8192, y2);
        gemm(g2, x, M, w + static_cast<size_t>(16384) * kDim, 2048, y3);
        y.resize(static_cast<size_t>(M) * 18432);
        for (uint32_t r = 0; r < M; ++r) {
            std::memcpy(&y[static_cast<size_t>(r) * 18432], &y1[static_cast<size_t>(r) * 8192], 8192 * 4);
            std::memcpy(&y[static_cast<size_t>(r) * 18432 + 8192], &y2[static_cast<size_t>(r) * 8192], 8192 * 4);
            std::memcpy(&y[static_cast<size_t>(r) * 18432 + 16384], &y3[static_cast<size_t>(r) * 2048], 2048 * 4);
        }
    };
    // ff_out: K=9216 stream, M split into 512-row calls
    auto ff_out = [&](const std::vector<float>& e, uint32_t M, const std::uint16_t* w, std::vector<float>& y) {
        if (ffout_cpu) { gemm_cpu(e, M, w, kDim, kMlp, y); return; }
        auto e_bf = to_bf(e);
        y.clear();
        const uint32_t nch = (M + 511) / 512;
        for (uint32_t ch = 0; ch < nch; ++ch) {
            const uint32_t rows = std::min<uint32_t>(512, M - ch * 512);
            std::vector<std::uint16_t> xb(e_bf.begin() + static_cast<size_t>(ch) * 512 * kMlp,
                                          e_bf.begin() + static_cast<size_t>(ch) * 512 * kMlp + static_cast<size_t>(rows) * kMlp);
            std::vector<float> yc;
            gemm(appG, xb, rows, w, kDim, yc);
            y.insert(y.end(), yc.begin(), yc.end());
        }
    };

    double t_pre = 0, t_qkv = 0, t_attn = 0, t_out = 0, t_ff = 0;
    std::vector<float> img2, txt2;
    for (int pass = 0; pass < 2; ++pass) {
        auto t0 = clk::now();
        std::vector<float> a_img(img_in), a_txt(txt_in);
        layer_norm_rows(a_img.data(), kImg, kDim, kEps);
        modulate(a_img.data(), kImg, kDim, mi.data() + kDim, mi.data());
        layer_norm_rows(a_txt.data(), kTxt, kDim, kEps);
        modulate(a_txt.data(), kTxt, kDim, mt.data() + kDim, mt.data());
        auto a_img_bf = to_bf(a_img), a_txt_bf = to_bf(a_txt);
        auto t1 = clk::now();

        std::vector<float> qi, ki, vi, qt, kt, vt;
        if (qkv_cpu) {
            gemm_cpu(a_img, kImg, wg[P + "attn.to_q.weight"].data(), kDim, kDim, qi);
            gemm_cpu(a_img, kImg, wg[P + "attn.to_k.weight"].data(), kDim, kDim, ki);
            gemm_cpu(a_img, kImg, wg[P + "attn.to_v.weight"].data(), kDim, kDim, vi);
            gemm_cpu(a_txt, kTxt, wg[P + "attn.add_q_proj.weight"].data(), kDim, kDim, qt);
            gemm_cpu(a_txt, kTxt, wg[P + "attn.add_k_proj.weight"].data(), kDim, kDim, kt);
            gemm_cpu(a_txt, kTxt, wg[P + "attn.add_v_proj.weight"].data(), kDim, kDim, vt);
        } else {
        gemm(appA, a_img_bf, kImg, wg[P + "attn.to_q.weight"].data(), kDim, qi);
        gemm(appA, a_img_bf, kImg, wg[P + "attn.to_k.weight"].data(), kDim, ki);
        gemm(appA, a_img_bf, kImg, wg[P + "attn.to_v.weight"].data(), kDim, vi);
        gemm(appB, a_txt_bf, kTxt, wg[P + "attn.add_q_proj.weight"].data(), kDim, qt);
        gemm(appB, a_txt_bf, kTxt, wg[P + "attn.add_k_proj.weight"].data(), kDim, kt);
        gemm(appB, a_txt_bf, kTxt, wg[P + "attn.add_v_proj.weight"].data(), kDim, vt);
        }
        auto t2 = clk::now();

        auto f32w = [&](const std::vector<std::uint16_t>& w) {
            std::vector<float> f(w.size());
            for (size_t i = 0; i < w.size(); ++i) f[i] = bf2f(w[i]);
            return f;
        };
        auto nq = f32w(wg[P + "attn.norm_q.weight"]), nk = f32w(wg[P + "attn.norm_k.weight"]);
        auto nqt = f32w(wg[P + "attn.norm_added_q.weight"]), nkt = f32w(wg[P + "attn.norm_added_k.weight"]);
        rmsnorm_heads(qi.data(), kImg * kHeads, nq.data(), kEps);
        rmsnorm_heads(ki.data(), kImg * kHeads, nk.data(), kEps);
        rmsnorm_heads(qt.data(), kTxt * kHeads, nqt.data(), kEps);
        rmsnorm_heads(kt.data(), kTxt * kHeads, nkt.data(), kEps);
        std::vector<float> q(static_cast<size_t>(kSeq) * kDim), k(static_cast<size_t>(kSeq) * kDim),
            v(static_cast<size_t>(kSeq) * kDim);
        std::memcpy(q.data(), qt.data(), qt.size() * 4);
        std::memcpy(q.data() + static_cast<size_t>(kTxt) * kDim, qi.data(), qi.size() * 4);
        std::memcpy(k.data(), kt.data(), kt.size() * 4);
        std::memcpy(k.data() + static_cast<size_t>(kTxt) * kDim, ki.data(), ki.size() * 4);
        std::memcpy(v.data(), vt.data(), vt.size() * 4);
        std::memcpy(v.data() + static_cast<size_t>(kTxt) * kDim, vi.data(), vi.size() * 4);
        rope_apply(q.data(), kSeq, cos_t.data(), sin_t.data());
        rope_apply(k.data(), kSeq, cos_t.data(), sin_t.data());
        if (pass == 1) { dump_stage("st2_q.bin", q); dump_stage("st2_k.bin", k); dump_stage("st2_v.bin", v); }
        auto qb = to_bf(q), kb = to_bf(k), vb = to_bf(v);

        // attention on the NPU, V=0 strict on padded rows
        npu_app attn_app = attn_mgr->create_app();
        AttentionConfig config = {
            (uint32_t)kDH, (uint32_t)kHeads, (uint32_t)32, (uint32_t)256,
            (uint32_t)32, (uint32_t)16, (uint32_t)8, (uint32_t)4,
            (uint32_t)2, 1, 0, 1, 2, 3,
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
        std::memset(kbuf.data() + static_cast<size_t>(kSeq) * kDim, 0, static_cast<size_t>(kPadRows - kSeq) * kDim * 2);
        std::memset(vbuf.data() + static_cast<size_t>(kSeq) * kDim, 0, static_cast<size_t>(kPadRows - kSeq) * kDim * 2);
        qbuf.sync_to_device(); kbuf.sync_to_device(); vbuf.sync_to_device();
        attn_app(qbuf, kbuf, vbuf, obuf);
        obuf.sync_from_device();
        std::vector<float> attn_out(static_cast<size_t>(kSeq) * kDim);
        if (attn_cpu) {
            // fp32 joint non-causal attention, per-head, scale 1/sqrt(128)
            const float sc = 1.0f / std::sqrt((float)kDH);
            for (int h = 0; h < kHeads; ++h) {
                std::vector<float> sc_mat(kSeq * kSeq);
#pragma omp parallel for schedule(static)
                for (int i = 0; i < kSeq; ++i)
                    for (int j = 0; j < kSeq; ++j) {
                        float acc = 0;
                        for (int d = 0; d < kDH; ++d)
                            acc += q[(size_t)i * kDim + h * kDH + d] * k[(size_t)j * kDim + h * kDH + d];
                        sc_mat[(size_t)i * kSeq + j] = acc * sc;
                    }
#pragma omp parallel for schedule(static)
                for (int i = 0; i < kSeq; ++i) {
                    float* row = &sc_mat[(size_t)i * kSeq];
                    float mx = row[0];
                    for (int j = 1; j < kSeq; ++j) mx = std::max(mx, row[j]);
                    float sum = 0;
                    for (int j = 0; j < kSeq; ++j) { row[j] = std::exp(row[j] - mx); sum += row[j]; }
                    for (int j = 0; j < kSeq; ++j) row[j] /= sum;
                }
#pragma omp parallel for schedule(static)
                for (int i = 0; i < kSeq; ++i)
                    for (int d = 0; d < kDH; ++d) {
                        float acc = 0;
                        for (int j = 0; j < kSeq; ++j)
                            acc += sc_mat[(size_t)i * kSeq + j] * v[(size_t)j * kDim + h * kDH + d];
                        attn_out[(size_t)i * kDim + h * kDH + d] = rbf(acc);
                    }
            }
        } else {
            for (size_t i = 0; i < attn_out.size(); ++i) attn_out[i] = bf2f(obuf.data()[i]);
        }
        if (pass == 1) dump_stage("st2_attn.bin", attn_out);
        auto t3 = clk::now();

        std::vector<float> attn_txt(attn_out.begin(), attn_out.begin() + static_cast<size_t>(kTxt) * kDim);
        std::vector<float> attn_img(attn_out.begin() + static_cast<size_t>(kTxt) * kDim, attn_out.end());
        std::vector<float> o_txt, o_img;
        if (outproj_cpu) {
            gemm_cpu(attn_txt, kTxt, wg[P + "attn.to_add_out.weight"].data(), kDim, kDim, o_txt);
            gemm_cpu(attn_img, kImg, wg[P + "attn.to_out.0.weight"].data(), kDim, kDim, o_img);
        } else {
            gemm(appB, to_bf(attn_txt), kTxt, wg[P + "attn.to_add_out.weight"].data(), kDim, o_txt);
            gemm(appA, to_bf(attn_img), kImg, wg[P + "attn.to_out.0.weight"].data(), kDim, o_img);
        }
        std::vector<float> img1(img_in), txt1(txt_in);
        add_gated(img1.data(), kImg, kDim, mi.data() + 2 * kDim, o_img.data());
        add_gated(txt1.data(), kTxt, kDim, mt.data() + 2 * kDim, o_txt.data());
        if (pass == 1) { dump_stage("st2_o_img.bin", o_img); dump_stage("st2_img1.bin", img1); }
        auto t4 = clk::now();

        std::vector<float> c_img(img1), c_txt(txt1);
        layer_norm_rows(c_img.data(), kImg, kDim, kEps);
        modulate(c_img.data(), kImg, kDim, mi.data() + 4 * kDim, mi.data() + 3 * kDim);
        layer_norm_rows(c_txt.data(), kTxt, kDim, kEps);
        modulate(c_txt.data(), kTxt, kDim, mt.data() + 4 * kDim, mt.data() + 3 * kDim);
        std::vector<float> d_img, d_txt, e_img, e_txt, f_img, f_txt;
        ff_in(appC, appD, to_bf(c_img), kImg, wg[P + "ff.linear_in.weight"].data(), d_img, c_img);
        swiglu(d_img.data(), kImg, kMlp, e_img);
        ff_out(e_img, kImg, wg[P + "ff.linear_out.weight"].data(), f_img);
        if (pass == 1) { dump_stage("st2_e_img.bin", e_img); dump_stage("st2_f_img.bin", f_img); }
        img2 = img1;
        add_gated(img2.data(), kImg, kDim, mi.data() + 5 * kDim, f_img.data());
        ff_in(appE, appF, to_bf(c_txt), kTxt, wg[P + "ff_context.linear_in.weight"].data(), d_txt, c_txt);
        swiglu(d_txt.data(), kTxt, kMlp, e_txt);
        ff_out(e_txt, kTxt, wg[P + "ff_context.linear_out.weight"].data(), f_txt);
        if (pass == 1) { dump_stage("st2_e_txt.bin", e_txt); dump_stage("st2_f_txt.bin", f_txt); }
        txt2 = txt1;
        add_gated(txt2.data(), kTxt, kDim, mt.data() + 5 * kDim, f_txt.data());
        if (pass == 1) { dump_stage("st2_img2.bin", img2); dump_stage("st2_txt2.bin", txt2); }
        auto t5 = clk::now();

        if (pass == 1) {
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::printf("warm latencies (ms): pre %.1f | qkv-gemms %.1f | attn %.1f | out+resid %.1f | FF %.1f\n",
                        ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t4, t5));
        }
        (void)t_pre; (void)t_qkv; (void)t_attn; (void)t_out; (void)t_ff;
    }

    const double ci = cos_f(img2.data(), img_ref.data(), img_ref.size());
    const double ct = cos_f(txt2.data(), txt_ref.data(), txt_ref.size());
    double di = 0, dt = 0;
    for (size_t i = 0; i < img_ref.size(); ++i) di = std::max(di, static_cast<double>(std::abs(img2[i] - img_ref[i])));
    for (size_t i = 0; i < txt_ref.size(); ++i) dt = std::max(dt, static_cast<double>(std::abs(txt2[i] - txt_ref[i])));
    std::printf("double block 0 100%% NPU: cos(img) = %.7f  cos(txt) = %.7f  -> %s (crit >= 0.999)\n",
                ci, ct, (ci >= 0.999 && ct >= 0.999) ? "PASS" : "FAIL");
    std::printf("max|d| img = %.4f  txt = %.4f  total wall = %.0f ms\n", di, dt,
                std::chrono::duration<double, std::milli>(clk::now() - t_total).count());
    return (ci >= 0.999 && ct >= 0.999) ? 0 : 1;
}
