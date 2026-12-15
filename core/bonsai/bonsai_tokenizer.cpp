#include "bonsai_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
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
            chunks.push_back(text.substr(start, i - start));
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

    const int64_t tok_model_key = gguf_find_key(gguf, "tokenizer.ggml.model");
    if (tok_model_key >= 0 && gguf_get_kv_type(gguf, tok_model_key) == GGUF_TYPE_STRING) {
        const char* tmodel = gguf_get_val_str(gguf, tok_model_key);
        if (tmodel && std::strcmp(tmodel, "llama") == 0) {
            kind_ = TokenizerKind::SentencePiece;
        }
    }

    // ggml aborts the process on a read of the wrong type, so check each first.
    auto array_of = [&](int64_t k, enum gguf_type type) {
        return gguf_get_kv_type(gguf, k) == GGUF_TYPE_ARRAY && gguf_get_arr_type(gguf, k) == type;
    };

    const int64_t tok_key = gguf_find_key(gguf, "tokenizer.ggml.tokens");
    if (tok_key < 0 || !array_of(tok_key, GGUF_TYPE_STRING)) {
        err = "missing or malformed tokenizer.ggml.tokens in GGUF";
        return false;
    }
    const size_t n_vocab = gguf_get_arr_n(gguf, tok_key);
    if (n_vocab == 0 || n_vocab > (1u << 21)) {
        err = "unreasonable vocabulary size in GGUF";
        return false;
    }
    vocab_.resize(n_vocab);
    token_to_id_.reserve(n_vocab);
    max_spm_piece_len_ = 0;
    for (size_t i = 0; i < n_vocab; ++i) {
        const char* s = gguf_get_arr_str(gguf, tok_key, i);
        vocab_[i] = s ? s : "";
        token_to_id_[vocab_[i]] = static_cast<int32_t>(i);
        if (vocab_[i].size() > max_spm_piece_len_) {
            max_spm_piece_len_ = vocab_[i].size();
        }
    }

    const int64_t type_key = gguf_find_key(gguf, "tokenizer.ggml.token_type");
    if (type_key >= 0 && array_of(type_key, GGUF_TYPE_INT32) &&
        gguf_get_arr_n(gguf, type_key) == n_vocab) {
        const int32_t* types = static_cast<const int32_t*>(gguf_get_arr_data(gguf, type_key));
        token_types_.assign(types, types + n_vocab);
    } else {
        token_types_.assign(n_vocab, 1);
    }

    const int64_t score_key = gguf_find_key(gguf, "tokenizer.ggml.scores");
    if (score_key >= 0 && array_of(score_key, GGUF_TYPE_FLOAT32) &&
        gguf_get_arr_n(gguf, score_key) == n_vocab) {
        const float* scores = static_cast<const float*>(gguf_get_arr_data(gguf, score_key));
        scores_.assign(scores, scores + n_vocab);
    } else {
        scores_.assign(n_vocab, 0.0f);
    }

    const int64_t merges_key = gguf_find_key(gguf, "tokenizer.ggml.merges");
    if (merges_key >= 0 && array_of(merges_key, GGUF_TYPE_STRING)) {
        const size_t n_merges = gguf_get_arr_n(gguf, merges_key);
        merge_ranks_.reserve(n_merges);
        for (size_t i = 0; i < n_merges; ++i) {
            const char* m = gguf_get_arr_str(gguf, merges_key, i);
            if (m) {
                merge_ranks_.emplace(m, static_cast<int>(i));
            }
        }
    }

    auto read_bool_kv = [&](const char* key, bool fallback) {
        const int64_t k = gguf_find_key(gguf, key);
        if (k < 0) return fallback;
        return gguf_get_kv_type(gguf, k) == GGUF_TYPE_BOOL ? gguf_get_val_bool(gguf, k) : fallback;
    };

    const int64_t bos_key = gguf_find_key(gguf, "tokenizer.ggml.bos_token_id");
    const int64_t eos_key = gguf_find_key(gguf, "tokenizer.ggml.eos_token_id");
    auto token_id = [&](int64_t k, int32_t& out) {
        out = -1;
        if (k < 0) return true;
        if (gguf_get_kv_type(gguf, k) != GGUF_TYPE_UINT32) return false;
        out = static_cast<int32_t>(gguf_get_val_u32(gguf, k));
        return out >= 0 && static_cast<size_t>(out) < n_vocab;
    };
    if (!token_id(bos_key, bos_id_) || !token_id(eos_key, eos_id_)) {
        err = "malformed BOS or EOS token id in GGUF";
        return false;
    }
    add_bos_token_ = read_bool_kv("tokenizer.ggml.add_bos_token", kind_ == TokenizerKind::SentencePiece);
    add_space_prefix_ = read_bool_kv("tokenizer.ggml.add_space_prefix", true);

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

std::vector<int32_t> Tokenizer::spm_encode_text(const std::string& text) const {
    if (text.empty()) {
        return {};
    }
    static constexpr const char kSpmSpace[] = "\xE2\x96\x81";
    std::string norm;
    norm.reserve(text.size() + 16);
    if (add_space_prefix_ && text[0] != '\n' && text[0] != ' ') {
        norm.append(kSpmSpace);
    }
    for (char c : text) {
        if (c == ' ') {
            norm.append(kSpmSpace);
        } else {
            norm.push_back(c);
        }
    }

    const size_t n = norm.size();
    std::vector<double> best(n + 1, -1e30);
    std::vector<int32_t> prev_pos(n + 1, -1);
    std::vector<int32_t> chosen_id(n + 1, -1);
    best[0] = 0.0;

    const size_t max_len = std::max<size_t>(max_spm_piece_len_, 16);
    for (size_t i = 0; i < n; ++i) {
        if (best[i] <= -1e29) {
            continue;
        }
        const size_t limit = std::min(n - i, max_len);
        bool matched = false;
        for (size_t len = 1; len <= limit; ++len) {
            auto it = token_to_id_.find(norm.substr(i, len));
            if (it != token_to_id_.end()) {
                const int32_t id = it->second;
                if (static_cast<size_t>(id) < token_types_.size() && token_types_[id] == 3) {
                    continue;
                }
                const double sc = (static_cast<size_t>(id) < scores_.size())
                    ? static_cast<double>(scores_[id]) - 1e-4
                    : -1.0;
                const double cand = best[i] + sc;
                if (cand > best[i + len]) {
                    best[i + len] = cand;
                    prev_pos[i + len] = static_cast<int32_t>(i);
                    chosen_id[i + len] = id;
                }
                matched = true;
            }
        }
        if (!matched || best[i + 1] <= -1e29) {
            char hexbuf[8];
            std::snprintf(hexbuf, sizeof(hexbuf), "<0x%02X>", static_cast<unsigned char>(norm[i]));
            auto bit = token_to_id_.find(hexbuf);
            const int32_t bid = (bit != token_to_id_.end()) ? bit->second : 0;
            const double cand = best[i] - 50.0;
            if (cand > best[i + 1]) {
                best[i + 1] = cand;
                prev_pos[i + 1] = static_cast<int32_t>(i);
                chosen_id[i + 1] = bid;
            }
        }
    }

    std::vector<int32_t> rev;
    for (size_t cur = n; cur > 0;) {
        const int32_t pid = chosen_id[cur];
        const int32_t p = prev_pos[cur];
        if (pid < 0 || p < 0) {
            break;
        }
        rev.push_back(pid);
        cur = static_cast<size_t>(p);
    }
    std::reverse(rev.begin(), rev.end());
    return rev;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    if (kind_ == TokenizerKind::SentencePiece) {
        return spm_encode_text(text);
    }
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
    if (kind_ == TokenizerKind::SentencePiece) {
        const std::string& piece = vocab_[id];
        if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' &&
            piece[5] == '>') {
            unsigned int byte_val = 0;
            if (std::sscanf(piece.c_str(), "<0x%02X>", &byte_val) == 1) {
                return std::string(1, static_cast<char>(byte_val));
            }
        }
        return piece;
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
    std::string raw;
    for (int32_t id : ids) {
        raw.append(decode_token(id));
    }
    if (kind_ != TokenizerKind::SentencePiece) {
        return raw;
    }
    static constexpr const char kSpmSpace[] = "\xE2\x96\x81";
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        if (i + 3 <= raw.size() && std::memcmp(&raw[i], kSpmSpace, 3) == 0) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(raw[i]);
            ++i;
        }
    }
    if (!out.empty() && out[0] == ' ') {
        out.erase(out.begin());
    }
    return out;
}

std::vector<int32_t> Tokenizer::format_chat_prefix(const std::string& system_prompt,
                                                     const std::vector<ChatTurn>& examples) const {
    std::vector<int32_t> ids;
    if (add_bos_token_ && bos_id_ >= 0) {
        ids.push_back(bos_id_);
    }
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
