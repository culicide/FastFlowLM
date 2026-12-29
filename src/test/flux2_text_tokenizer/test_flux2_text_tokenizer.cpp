// test_flux2_text_tokenizer.cpp — validate the C++ Qwen tokenizer against the
// golden input_ids/attention_mask (bit-exact requirement).
#include "flux2_qwen_tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>

namespace {
std::vector<std::int64_t> read_i64(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::printf("FATAL: cannot read %s\n", path.c_str());
        return {};
    }
    const auto n = f.tellg() / sizeof(std::int64_t);
    std::vector<std::int64_t> v(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(std::int64_t)));
    return v;
}
}  // namespace

int main(int argc, char** argv) {
    std::string tok_dir, golden_dir, prompt = "a red fox in the snow";
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--tokenizer" && i + 1 < argc) tok_dir = argv[++i];
        else if (a == "--golden" && i + 1 < argc) golden_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    }
    if (tok_dir.empty() || golden_dir.empty()) {
        std::printf("usage: %s --tokenizer <tokenizer dir> --golden <golden dir> [--prompt P]\n",
                    argv[0]);
        return 2;
    }
    flm::flux2::Flux2QwenTokenizer tok;
    if (!tok.load(tok_dir)) {
        std::printf("FATAL: cannot load tokenizer from %s\n", tok_dir.c_str());
        return 2;
    }
    std::printf("vocab=%zu\n", tok.vocab_size());
    std::printf("rendered: %s\n", flm::flux2::Flux2QwenTokenizer::render_chat(prompt).c_str());

    std::vector<std::int64_t> ids, mask;
    tok.encode_prompt(prompt, 512, ids, mask);

    auto ref_ids = read_i64(golden_dir + "/input_ids.bin");
    auto ref_mask = read_i64(golden_dir + "/attention_mask.bin");
    if (ref_ids.empty() || ref_mask.empty()) return 2;

    int bad = 0;
    for (size_t k = 0; k < ref_ids.size() && k < ids.size(); k++) {
        if (ids[k] != ref_ids[k] || mask[k] != ref_mask[k]) {
            if (bad < 10)
                std::printf("  mismatch @%zu: got %lld/%lld want %lld/%lld\n", k, (long long)ids[k],
                            (long long)mask[k], (long long)ref_ids[k], (long long)ref_mask[k]);
            bad++;
        }
    }
    const bool ok = bad == 0 && ref_ids.size() == ids.size();
    std::printf("tokens: got %d real (want %d) — %s\n", (int)std::count(mask.begin(), mask.end(), 1),
                (int)std::count(ref_mask.begin(), ref_mask.end(), 1),
                ok ? "BIT-EXACT PASS" : "FAIL");
    return ok ? 0 : 1;
}
