// flux2_text_encoder test: Qwen3 prefill (27 layers, NPU) vs golden prompt_embeds.
//   cmake -S src/test/flux2_text_encoder -B build-text -DFLUX2_NPU=ON ...
//   ./build-text/test_flux2_text_encoder --weights <flux2_text_bfp16> \
//       --tokenizer <tokenizer dir> --golden <flux2_golden dir> [--prompt "..."]
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "flux2_qwen_tokenizer.hpp"
#include "flux2_text_engine.hpp"

namespace {
std::vector<char> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p);
    return std::vector<char>((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
}
float bf2f(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
double cosine(const float* a, const float* b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; i++) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}
}  // namespace

int main(int argc, char** argv) {
    std::string weights, tokdir, goldendir, prompt_override;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* val) {
            if (val) return std::string(val);
            if (i + 1 < argc) return std::string(argv[++i]);
            throw std::runtime_error("missing value for " + a);
        };
        if (a == "--weights") weights = next(argv[++i]);
        else if (a == "--tokenizer") tokdir = next(nullptr);
        else if (a == "--golden") goldendir = next(nullptr);
        else if (a == "--prompt") prompt_override = next(nullptr);
    }
    if (weights.empty() || tokdir.empty() || goldendir.empty()) {
        std::fprintf(stderr, "usage: --weights DIR --tokenizer DIR --golden DIR [--prompt S]\n");
        return 2;
    }
    using TE = flm::flux2::Flux2TextEngine;
    const int SEQ = TE::kSeq, OUT = TE::kOut;

    // golden prompt + embeds
    nlohmann::json meta;
    { std::ifstream mf(goldendir + "/metadata.json"); mf >> meta; }
    const std::string prompt =
        prompt_override.empty() ? meta.at("prompt").get<std::string>() : prompt_override;
    const auto pe_raw = slurp(goldendir + "/prompt_embeds.bin");
    const auto* pe_bf = reinterpret_cast<const std::uint16_t*>(pe_raw.data());
    if (pe_raw.size() != (size_t)SEQ * OUT * 2) {
        std::fprintf(stderr, "golden prompt_embeds size %zu != %zu\n", pe_raw.size(),
                     (size_t)SEQ * OUT * 2);
        return 2;
    }
    std::vector<float> pe_ref((size_t)SEQ * OUT);
    for (size_t i = 0; i < pe_ref.size(); i++) pe_ref[i] = bf2f(pe_bf[i]);

    // tokenize
    flm::flux2::Flux2QwenTokenizer tok;
    if (!tok.load(tokdir)) { std::fprintf(stderr, "tokenizer load failed\n"); return 2; }
    std::vector<std::int64_t> ids, mask;
    tok.encode_prompt(prompt, SEQ, ids, mask);
    int n_real = 0;
    for (auto m : mask) n_real += m != 0;
    std::printf("[text] prompt=\"%s\" -> %d real tokens (padded to %d)\n", prompt.c_str(),
                n_real, SEQ);

    // engine
    flm::flux2::Flux2TextEngine eng;
    eng.load(weights);
    std::vector<std::uint16_t> out_bf;
    eng.prefill(ids.data(), mask.data(), out_bf);
    std::vector<float> out((size_t)SEQ * OUT);
    for (size_t i = 0; i < out.size(); i++) out[i] = bf2f(out_bf[i]);

    // metrics: global + per capture block + per real-token row
    const double cos_all = cosine(out.data(), pe_ref.data(), out.size());
    std::printf("[text] prefill %.0f ms | cos(all) = %.6f\n", eng.last_ms(), cos_all);
    for (int c = 0; c < 3; c++) {
        double dot = 0, na = 0, nb = 0, mx = 0;
        for (int t = 0; t < SEQ; t++)
            for (int d = 0; d < TE::kHidden; d++) {
                const size_t i = (size_t)t * OUT + (size_t)c * TE::kHidden + d;
                dot += (double)out[i] * pe_ref[i]; na += (double)out[i] * out[i];
                nb += (double)pe_ref[i] * pe_ref[i];
                mx = std::max(mx, std::abs((double)out[i] - pe_ref[i]));
            }
        std::printf("[text]   h%d: cos=%.6f max|d|=%.4f\n", 9 * (c + 1),
                    dot / (std::sqrt(na) * std::sqrt(nb)), mx);
    }
    // rows where the golden is the reference: real tokens vs pad tokens
    for (int part = 0; part < 2; part++) {
        double dot = 0, na = 0, nb = 0;
        size_t n = 0;
        for (int t = 0; t < SEQ; t++) {
            if ((mask[t] != 0) != (part == 0)) continue;
            for (int d = 0; d < OUT; d++) {
                const size_t i = (size_t)t * OUT + d;
                dot += (double)out[i] * pe_ref[i]; na += (double)out[i] * out[i];
                nb += (double)pe_ref[i] * pe_ref[i]; n++;
            }
        }
        std::printf("[text]   %s rows: cos=%.6f (%zu elems)\n", part ? "pad" : "real",
                    dot / (std::sqrt(na) * std::sqrt(nb)), n);
    }
    const bool pass = cos_all >= 0.999;
    std::printf("[text] %s (criterion cos >= 0.999)\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
