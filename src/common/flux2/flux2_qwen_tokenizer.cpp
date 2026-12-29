// flux2_qwen_tokenizer.cpp — see header. Semantics mirrored from HF
// tokenizers (Rust): special-token split, Qwen pre-tokenizer regex
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// (leftmost-first alternation), byte-level BPE with merges.txt ranks.
#include "flux2_qwen_tokenizer.hpp"
#include "flux2_unicode_tables.hpp"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "nlohmann/json.hpp"

namespace flm::flux2 {
namespace {

/// GPT-2 byte -> visible code point map (byte-level BPE alphabet).
struct ByteMap {
    std::string s[256];
    ByteMap() {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; b++) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; b++)
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n++);
            }
        for (size_t i = 0; i < bs.size(); i++) {  // zip(bs, cs): index by byte VALUE
            std::string u;
            const int c = cs[i];
            if (c < 0x80) u += static_cast<char>(c);
            else if (c < 0x800) {
                u += static_cast<char>(0xC0 | (c >> 6));
                u += static_cast<char>(0x80 | (c & 63));
            } else {
                u += static_cast<char>(0xE0 | (c >> 12));
                u += static_cast<char>(0x80 | ((c >> 6) & 63));
                u += static_cast<char>(0x80 | (c & 63));
            }
            s[bs[i]] = u;
        }
    }
};
const ByteMap& bm() {
    static ByteMap m;
    return m;
}

/// decode utf-8 -> (codepoint, byte offset) per character
std::vector<std::pair<int, size_t>> utf8_decode(const std::string& t) {
    std::vector<std::pair<int, size_t>> out;
    size_t i = 0;
    while (i < t.size()) {
        const unsigned char c = t[i];
        int cp;
        int len = 1;
        if (c < 0x80) cp = c;
        else if ((c >> 5) == 0x6) { cp = c & 0x1F; len = 2; }
        else if ((c >> 4) == 0xE) { cp = c & 0x0F; len = 3; }
        else { cp = c & 0x07; len = 4; }
        for (int k = 1; k < len && i + k < t.size(); k++) cp = (cp << 6) | (t[i + k] & 0x3F);
        out.emplace_back(cp, i);
        i += len;
    }
    return out;
}

inline bool is_rn(int cp) { return cp == '\r' || cp == '\n'; }
inline bool is_punct(int cp) {
    return !uni::is_space(cp) && !uni::is_letter(cp) && !uni::is_number(cp);
}

/// Qwen pre-tokenizer: returns byte ranges of words (leftmost-first match of
/// the 7-alternation regex, Isolated behavior).
std::vector<std::pair<size_t, size_t>> qwen_pretokenize(const std::string& text) {
    const auto cps = utf8_decode(text);
    const int n = static_cast<int>(cps.size());
    auto end_byte = [&](int idx) -> size_t {
        return idx < n ? cps[idx].second : text.size();
    };
    static const char* kContraction[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    std::vector<std::pair<size_t, size_t>> words;
    int i = 0;
    while (i < n) {
        int j = -1;
        // alt1: case-insensitive contractions 's 't 're 've 'm 'll 'd
        if (cps[i].first == '\'') {
            for (const char* suf : kContraction) {
                int p = i + 1, k = 0;
                bool ok = true;
                for (; suf[k]; k++, p++) {
                    if (p >= n) { ok = false; break; }
                    const int cp = cps[p].first;
                    if (cp != suf[k] && cp != (suf[k] - 32)) { ok = false; break; }
                }
                if (ok) { j = p; break; }
            }
        }
        // alt2: [^\r\n\p{L}\p{N}]?\p{L}+
        if (j < 0) {
            int p = i;
            const int c0 = cps[i].first;
            if (!is_rn(c0) && !uni::is_letter(c0) && !uni::is_number(c0) && p + 1 < n &&
                uni::is_letter(cps[p + 1].first))
                p++;
            if (p < n && uni::is_letter(cps[p].first)) {
                while (p < n && uni::is_letter(cps[p].first)) p++;
                j = p;
            }
        }
        // alt3: \p{N}
        if (j < 0 && uni::is_number(cps[i].first)) j = i + 1;
        // alt4: " ?"[^\s\p{L}\p{N}]+[\r\n]*   (greedy optional space, backtrack)
        if (j < 0) {
            for (const bool with_space : {true, false}) {
                int p = i;
                if (with_space) {
                    if (p < n && cps[p].first == ' ') p++;
                    else continue;
                }
                if (p < n && is_punct(cps[p].first)) {
                    while (p < n && is_punct(cps[p].first)) p++;
                    while (p < n && is_rn(cps[p].first)) p++;
                    j = p;
                    break;
                }
            }
        }
        // whitespace run [i, w) for alts 5-7
        if (j < 0 && uni::is_space(cps[i].first)) {
            int w = i;
            while (w < n && uni::is_space(cps[w].first)) w++;
            // alt5: \s*[\r\n]+  -> match up to last \r\n in the run, +1
            int last_rn = -1;
            for (int p = i; p < w; p++)
                if (is_rn(cps[p].first)) last_rn = p;
            if (last_rn >= 0) j = last_rn + 1;
            // alt6: \s+(?!\S): whole run at end, else run minus one char
            else if (w == n) j = w;
            else if (w - i >= 2) j = w - 1;
            // alt7: \s+
            else j = w;
        }
        if (j < 0) j = i + 1;  // uncovered cp (should not happen)
        words.emplace_back(cps[i].second, end_byte(j));
        i = j;
    }
    return words;
}

}  // namespace

bool Flux2QwenTokenizer::load(const std::string& tokenizer_dir) {
    {
        std::ifstream f(tokenizer_dir + "/vocab.json");
        if (!f) return false;
        nlohmann::json j;
        f >> j;
        for (auto& [k, v] : j.items()) vocab_[k] = v.get<int>();
    }
    {
        std::ifstream f(tokenizer_dir + "/merges.txt");
        if (!f) return false;
        std::string line;
        int rank = 0;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;  // "#version" header
            auto sp = line.find(' ');
            if (sp == std::string::npos) continue;
            ranks_[line] = rank++;
        }
    }
    {
        std::ifstream f(tokenizer_dir + "/added_tokens.json");
        if (f) {
            nlohmann::json j;
            f >> j;
            for (auto& [k, v] : j.items()) specials_.emplace_back(k, v.get<int>());
        }
    }
    if (specials_.empty()) {
        specials_ = {{"", 151643}, {"<|im_start|>", 151644}, {"<|im_end|>", 151645}};
    }
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return true;
}

std::string Flux2QwenTokenizer::render_chat(const std::string& prompt) {
    // Qwen3 template, single user turn, add_generation_prompt=True,
    // enable_thinking=False (verified token-exact against the golden).
    return "<|im_start|>user\n" + prompt +
           "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

std::vector<int> Flux2QwenTokenizer::encode_plain(const std::string& text) const {
    std::vector<int> ids;
    for (auto [b0, b1] : qwen_pretokenize(text)) {
        const std::string word = text.substr(b0, b1 - b0);
        if (getenv("TOKDBG"))
            std::fprintf(stderr, "word=[%s] bytes=(%zu,%zu)\n", word.c_str(), b0, b1);
        std::vector<std::string> syms;
        syms.reserve(word.size());
        for (unsigned char b : word) syms.push_back(bm().s[b]);
        while (syms.size() >= 2) {
            int best = INT_MAX;
            std::string best_key;
            for (size_t k = 0; k + 1 < syms.size(); k++) {
                std::string key = syms[k] + " " + syms[k + 1];
                auto it = ranks_.find(key);
                if (it != ranks_.end() && it->second < best) {
                    best = it->second;
                    best_key = std::move(key);
                }
            }
            if (best == INT_MAX) break;
            const std::string a = best_key.substr(0, best_key.find(' '));
            const std::string b = best_key.substr(a.size() + 1);
            const std::string merged = a + b;
            std::vector<std::string> out;
            out.reserve(syms.size());
            for (size_t k = 0; k < syms.size();) {
                if (k + 1 < syms.size() && syms[k] == a && syms[k + 1] == b) {
                    out.push_back(merged);
                    k += 2;
                } else {
                    out.push_back(std::move(syms[k]));
                    k += 1;
                }
            }
            syms = std::move(out);
        }
        if (getenv("TOKDBG")) {
            std::fprintf(stderr, "  syms:");
            for (const auto& s : syms) std::fprintf(stderr, " [%s]", s.c_str());
            std::fprintf(stderr, "\n");
        }
        for (const auto& s : syms) {
            auto it = vocab_.find(s);
            if (it == vocab_.end()) continue;  // no unk in byte-level vocab normally
            ids.push_back(it->second);
        }
    }
    return ids;
}

std::vector<int> Flux2QwenTokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    size_t seg = 0, i = 0;
    auto flush = [&](size_t end) {
        if (end > seg) {
            auto v = encode_plain(text.substr(seg, end - seg));
            ids.insert(ids.end(), v.begin(), v.end());
        }
        seg = end;
    };
    while (i < text.size()) {
        bool hit = false;
        for (const auto& [tok, id] : specials_) {
            if (text.compare(i, tok.size(), tok) == 0) {
                flush(i);
                ids.push_back(id);
                i += tok.size();
                seg = i;
                hit = true;
                break;
            }
        }
        if (!hit) i++;
    }
    flush(text.size());
    return ids;
}

void Flux2QwenTokenizer::encode_prompt(const std::string& prompt, int max_len,
                                       std::vector<std::int64_t>& ids,
                                       std::vector<std::int64_t>& mask) const {
    auto raw = encode(render_chat(prompt));
    if (static_cast<int>(raw.size()) > max_len) raw.resize(max_len);  // truncation=True
    ids.assign(max_len, pad_id_);
    mask.assign(max_len, 0);
    for (size_t k = 0; k < raw.size(); k++) {
        ids[k] = raw[k];
        mask[k] = 1;
    }
}

}  // namespace flm::flux2
