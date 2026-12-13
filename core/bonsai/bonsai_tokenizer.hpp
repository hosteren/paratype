#pragma once

#include "gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace bonsai {

enum class TokenizerKind {
    ByteBpe,
    SentencePiece,
};

struct ChatTurn {
    std::string user;
    std::string assistant;
};

class Tokenizer {
public:
    bool load(const struct gguf_context* gguf, std::string& err);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode_token(int32_t id) const;
    std::string decode_tokens(const std::vector<int32_t>& ids) const;

    std::vector<int32_t> format_chat_prefix(const std::string& system_prompt,
                                            const std::vector<ChatTurn>& examples) const;
    std::vector<int32_t> format_chat_suffix(const std::string& user_prompt) const;
    std::vector<int32_t> format_chat_prompt(const std::string& system_prompt,
                                            const std::string& user_prompt) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t vocab_size() const { return static_cast<int32_t>(vocab_.size()); }

private:
    TokenizerKind kind_ = TokenizerKind::ByteBpe;
    std::vector<std::string> vocab_;
    std::vector<int32_t> token_types_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int> merge_ranks_;
    size_t max_spm_piece_len_ = 0;

    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    int32_t im_start_id_ = -1;
    int32_t im_end_id_ = -1;
    int32_t think_start_id_ = -1;
    int32_t think_end_id_ = -1;
    bool add_bos_token_ = false;
    bool add_space_prefix_ = true;

    void init_byte_tables();
    std::vector<int32_t> bpe_encode_chunk(const std::string& raw_chunk) const;
    std::vector<int32_t> spm_encode_text(const std::string& text) const;
    int32_t find_special(const char* tok) const;
};

} // namespace bonsai
