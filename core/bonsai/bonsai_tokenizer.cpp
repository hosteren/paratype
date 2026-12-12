#include "bonsai_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstring>

namespace bonsai {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > s.size()) len = 1;
        out.emplace_back(s.substr(i, len));
        i += len;
    }
    return out;
}

bool is_ascii_letter(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool is_ascii_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

bool is_word_byte(unsigned char c) {
    // Include UTF-8 continuation/multibyte characters so accented words stay together.
    return is_ascii_letter(c) || c >= 0x80;
}

std::vector<std::string> pretokenize(const std::string& text) {
    std::vector<std::string> chunks;
    size_t i = 0;
    const size_t n = text.size();

    while (i < n) {
        size_t start = i;
        unsigned char c = static_cast<unsigned char>(text[i]);

        if (c == '\r' || c == '\n') {
            while (i < n && (text[i] == '\r' || text[i] == '\n')) {
                ++i;
            }
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        if (c == ' ' || c == '\t') {
            // GPT-2 / Qwen pre-tokenizer attaches a single leading space to the next word/punct.
            if (i + 1 < n && text[i + 1] != ' ' && text[i + 1] != '\t' &&
                text[i + 1] != '\r' && text[i + 1] != '\n') {
                ++i;
                c = static_cast<unsigned char>(text[i]);
            } else {
                while (i < n && (text[i] == ' ' || text[i] == '\t')) {
                    ++i;
                }
                chunks.push_back(text.substr(start, i - start));
                continue;
            }
        }

        if (is_word_byte(c)) {
            ++i;
            while (i < n && is_word_byte(static_cast<unsigned char>(text[i]))) {
                ++i;
            }
            chunks.push_back(text.substr(start, i - start));
        } else if (is_ascii_digit(c)) {
            // Qwen3.5 splits numbers into single digits (matching \p{N} style or short runs).
            ++i;
            chunks.push_back(text.substr(start, 1));
        } else {
            ++i;
            while (i < n) {
                unsigned char nc = static_cast<unsigned char>(text[i]);
                if (nc == ' ' || nc == '\t' || nc == '\r' || nc == '\n' ||
                    is_word_byte(nc) || is_ascii_digit(nc)) {
                    break;
                }
                ++i;
            }
            chunks.push_back(text.substr(start, i - start));
        }
    }

    return chunks;
}

} // namespace

void Tokenizer::init_byte_tables() {
    bool printable[256] = {};
    for (int b = '!'; b <= '~'; ++b) printable[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) printable[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) printable[b] = true;

    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = printable[b] ? static_cast<uint32_t>(b)
                                   : static_cast<uint32_t>(next_cp++);
        std::string u = codepoint_to_utf8(cp);
        byte_to_utf8_[b] = u;
        utf8_to_byte_[u] = static_cast<uint8_t>(b);
    }
}

int32_t Tokenizer::find_special(const char* tok) const {
    auto it = token_to_id_.find(tok);
    return it != token_to_id_.end() ? it->second : -1;
}

bool Tokenizer::load(const struct gguf_context* gguf, std::string& err) {
    init_byte_tables();

    const int64_t tok_key = gguf_find_key(gguf, "tokenizer.ggml.tokens");
    if (tok_key < 0) {
        err = "missing tokenizer.ggml.tokens in GGUF";
        return false;
    }
    const size_t n_vocab = gguf_get_arr_n(gguf, tok_key);
    vocab_.resize(n_vocab);
    token_to_id_.reserve(n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) {
        const char* s = gguf_get_arr_str(gguf, tok_key, i);
        vocab_[i] = s ? s : "";
        token_to_id_[vocab_[i]] = static_cast<int32_t>(i);
    }

    const int64_t type_key = gguf_find_key(gguf, "tokenizer.ggml.token_type");
    if (type_key >= 0 && gguf_get_arr_n(gguf, type_key) == n_vocab) {
        const int32_t* types = static_cast<const int32_t*>(gguf_get_arr_data(gguf, type_key));
        token_types_.assign(types, types + n_vocab);
    } else {
        token_types_.assign(n_vocab, 1);
    }

    const int64_t merges_key = gguf_find_key(gguf, "tokenizer.ggml.merges");
    if (merges_key >= 0) {
        const size_t n_merges = gguf_get_arr_n(gguf, merges_key);
        merge_ranks_.reserve(n_merges);
        for (size_t i = 0; i < n_merges; ++i) {
            const char* m = gguf_get_arr_str(gguf, merges_key, i);
            if (m) {
                merge_ranks_.emplace(m, static_cast<int>(i));
            }
        }
    }

    const int64_t eos_key = gguf_find_key(gguf, "tokenizer.ggml.eos_token_id");
    eos_id_ = (eos_key >= 0) ? static_cast<int32_t>(gguf_get_val_u32(gguf, eos_key)) : -1;

    im_start_id_ = find_special("<|im_start|>");
    im_end_id_ = find_special("<|im_end|>");
    think_start_id_ = find_special("<think>");
    think_end_id_ = find_special("</think>");
    if (eos_id_ < 0) {
        eos_id_ = im_end_id_;
    }

    if (im_start_id_ < 0 || im_end_id_ < 0) {
        err = "missing ChatML <|im_start|>/<|im_end|> special tokens";
        return false;
    }
    return true;
}

std::vector<int32_t> Tokenizer::bpe_encode_chunk(const std::string& raw_chunk) const {
    if (raw_chunk.empty()) {
        return {};
    }

    std::vector<std::string> pieces;
    pieces.reserve(raw_chunk.size());
    for (unsigned char b : raw_chunk) {
        pieces.push_back(byte_to_utf8_[b]);
    }

    while (pieces.size() > 1) {
        int best_rank = INT_MAX;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < pieces.size(); ++i) {
            std::string key;
            key.reserve(pieces[i].size() + 1 + pieces[i + 1].size());
            key.append(pieces[i]);
            key.push_back(' ');
            key.append(pieces[i + 1]);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == INT_MAX) {
            break;
        }
        pieces[best_idx].append(pieces[best_idx + 1]);
        pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    std::vector<int32_t> ids;
    ids.reserve(pieces.size());
    for (const auto& p : pieces) {
        auto it = token_to_id_.find(p);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            for (const auto& ch : split_utf8_chars(p)) {
                auto cit = token_to_id_.find(ch);
                if (cit != token_to_id_.end()) {
                    ids.push_back(cit->second);
                }
            }
        }
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    for (const auto& chunk : pretokenize(text)) {
        auto sub = bpe_encode_chunk(chunk);
        out.insert(out.end(), sub.begin(), sub.end());
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) {
        return "";
    }
    // Control/special token types (3 = control in llama.cpp GGUF)
    if (static_cast<size_t>(id) < token_types_.size() && token_types_[id] == 3) {
        return "";
    }
    std::string raw_bytes;
    for (const auto& ch : split_utf8_chars(vocab_[id])) {
        auto it = utf8_to_byte_.find(ch);
        if (it != utf8_to_byte_.end()) {
            raw_bytes.push_back(static_cast<char>(it->second));
        } else {
            raw_bytes.append(ch);
        }
    }
    return raw_bytes;
}

std::string Tokenizer::decode_tokens(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        out.append(decode_token(id));
    }
    return out;
}

std::vector<int32_t> Tokenizer::format_chat_prefix(const std::string& system_prompt,
                                                     const std::vector<ChatTurn>& examples) const {
    std::vector<int32_t> ids;
    auto push_text = [&](const std::string& s) {
        auto e = encode(s);
        ids.insert(ids.end(), e.begin(), e.end());
    };

    if (!system_prompt.empty()) {
        ids.push_back(im_start_id_);
        push_text("system\n" + system_prompt);
        ids.push_back(im_end_id_);
        push_text("\n");
    }

    for (const auto& ex : examples) {
        ids.push_back(im_start_id_);
        push_text("user\n" + ex.user);
        ids.push_back(im_end_id_);
        push_text("\n");

        ids.push_back(im_start_id_);
        push_text("assistant\n");
        if (think_start_id_ >= 0 && think_end_id_ >= 0) {
            ids.push_back(think_start_id_);
            push_text("\n\n");
            ids.push_back(think_end_id_);
            push_text("\n");
        }
        push_text(ex.assistant);
        ids.push_back(im_end_id_);
        push_text("\n");
    }

    return ids;
}

std::vector<int32_t> Tokenizer::format_chat_suffix(const std::string& user_prompt) const {
    std::vector<int32_t> ids;
    auto push_text = [&](const std::string& s) {
        auto e = encode(s);
        ids.insert(ids.end(), e.begin(), e.end());
    };

    ids.push_back(im_start_id_);
    push_text("user\n" + user_prompt);
    ids.push_back(im_end_id_);
    push_text("\n");

    ids.push_back(im_start_id_);
    push_text("assistant\n");
    if (think_start_id_ >= 0 && think_end_id_ >= 0) {
        ids.push_back(think_start_id_);
        push_text("\n\n");
        ids.push_back(think_end_id_);
        push_text("\n");
    }

    return ids;
}

std::vector<int32_t> Tokenizer::format_chat_prompt(const std::string& system_prompt,
                                                     const std::string& user_prompt) const {
    auto ids = format_chat_prefix(system_prompt, {});
    auto suffix = format_chat_suffix(user_prompt);
    ids.insert(ids.end(), suffix.begin(), suffix.end());
    return ids;
}

} // namespace bonsai
