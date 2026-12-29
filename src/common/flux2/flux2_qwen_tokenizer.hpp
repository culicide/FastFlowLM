// flux2_qwen_tokenizer.hpp — self-contained Qwen2/3 byte-level BPE tokenizer
// for the Flux2-Klein prompt path (chat template + pad to 512).
// Bit-exact with HF Qwen2TokenizerFast for this model's tokenizer.json
// (validated against the golden input_ids.bin).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace flm::flux2 {

class Flux2QwenTokenizer {
public:
    /// Load vocab.json + merges.txt + added_tokens.json from tokenizer_dir.
    bool load(const std::string& tokenizer_dir);

    /// Flux2-Klein chat template, single user turn, add_generation_prompt=True,
    /// enable_thinking=False (matches tokenizer.apply_chat_template output).
    static std::string render_chat(const std::string& prompt);

    /// Encode text: special tokens split first, Qwen pre-tokenizer + BPE.
    std::vector<int> encode(const std::string& text) const;

    /// Full Flux2-Klein prep: render_chat + encode + right-pad to max_len.
    /// ids/mask are int64 like the golden dumps.
    void encode_prompt(const std::string& prompt, int max_len,
                       std::vector<std::int64_t>& ids,
                       std::vector<std::int64_t>& mask) const;

    int pad_id() const { return pad_id_; }
    size_t vocab_size() const { return vocab_.size(); }

private:
    std::unordered_map<std::string, int> vocab_;
    std::unordered_map<std::string, int> ranks_;  // "A B" -> merge rank
    std::vector<std::pair<std::string, int>> specials_;  // longest first
    int pad_id_ = 151643;

    std::vector<int> encode_plain(const std::string& text) const;
};

}  // namespace flm::flux2
