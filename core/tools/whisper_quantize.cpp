#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "ggml.h"

namespace {

constexpr uint32_t kGgmlFileMagic = 0x67676d6cU;

struct QuantSpec {
    ggml_ftype ftype;
    ggml_type type;
};

bool parse_quant_spec(const std::string& name, QuantSpec& out) {
    static const std::unordered_map<std::string, QuantSpec> kMap = {
        {"q4_0", {GGML_FTYPE_MOSTLY_Q4_0, GGML_TYPE_Q4_0}},
        {"q4_1", {GGML_FTYPE_MOSTLY_Q4_1, GGML_TYPE_Q4_1}},
        {"q5_0", {GGML_FTYPE_MOSTLY_Q5_0, GGML_TYPE_Q5_0}},
        {"q5_1", {GGML_FTYPE_MOSTLY_Q5_1, GGML_TYPE_Q5_1}},
        {"q8_0", {GGML_FTYPE_MOSTLY_Q8_0, GGML_TYPE_Q8_0}},
        {"q4_k", {GGML_FTYPE_MOSTLY_Q4_K, GGML_TYPE_Q4_K}},
        {"q5_k", {GGML_FTYPE_MOSTLY_Q5_K, GGML_TYPE_Q5_K}},
        {"q6_k", {GGML_FTYPE_MOSTLY_Q6_K, GGML_TYPE_Q6_K}},
    };
    std::string lower;
    lower.reserve(name.size());
    for (unsigned char c : name) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    auto it = kMap.find(lower);
    if (it == kMap.end()) {
        return false;
    }
    out = it->second;
    return true;
}

template <typename T>
bool read_val(std::ifstream& in, T& val) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&val), sizeof(T)));
}

template <typename T>
bool write_val(std::ofstream& out, const T& val) {
    return static_cast<bool>(out.write(reinterpret_cast<const char*>(&val), sizeof(T)));
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s <input-f16.bin> <output.bin> <q5_0|q8_0|q4_0|q4_1|q5_1|q4_k|q5_k|q6_k>\n", argv[0]);
        return 1;
    }

    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    const std::string qname = argv[3];

    QuantSpec spec{};
    if (!parse_quant_spec(qname, spec)) {
        std::fprintf(stderr, "Unsupported quant type: %s\n", qname.c_str());
        return 1;
    }

    std::ifstream fin(in_path, std::ios::binary);
    if (!fin) {
        std::fprintf(stderr, "Failed to open input: %s\n", in_path.c_str());
        return 1;
    }

    uint32_t magic = 0;
    if (!read_val(fin, magic) || magic != kGgmlFileMagic) {
        std::fprintf(stderr, "Invalid GGML whisper magic (0x%08x)\n", magic);
        return 1;
    }

    int32_t hparams[11]{};
    for (int i = 0; i < 11; ++i) {
        if (!read_val(fin, hparams[i])) {
            std::fprintf(stderr, "Failed reading hparams\n");
            return 1;
        }
    }
    hparams[10] = (GGML_QNT_VERSION * GGML_QNT_VERSION_FACTOR) + static_cast<int32_t>(spec.ftype);

    int32_t n_mel = 0;
    int32_t n_fft = 0;
    if (!read_val(fin, n_mel) || !read_val(fin, n_fft) || n_mel <= 0 || n_fft <= 0) {
        std::fprintf(stderr, "Invalid mel filter dimensions\n");
        return 1;
    }
    std::vector<float> filters(static_cast<size_t>(n_mel) * static_cast<size_t>(n_fft));
    if (!fin.read(reinterpret_cast<char*>(filters.data()), static_cast<std::streamsize>(filters.size() * sizeof(float)))) {
        std::fprintf(stderr, "Failed reading mel filters\n");
        return 1;
    }

    int32_t n_vocab_file = 0;
    if (!read_val(fin, n_vocab_file) || n_vocab_file <= 0) {
        std::fprintf(stderr, "Invalid vocab count\n");
        return 1;
    }

    struct VocabEntry {
        uint32_t len;
        std::string bytes;
    };
    std::vector<VocabEntry> vocab(static_cast<size_t>(n_vocab_file));
    for (int32_t i = 0; i < n_vocab_file; ++i) {
        uint32_t len = 0;
        if (!read_val(fin, len)) {
            std::fprintf(stderr, "Failed reading vocab len at %d\n", i);
            return 1;
        }
        vocab[i].len = len;
        if (len > 0) {
            vocab[i].bytes.resize(len);
            if (!fin.read(&vocab[i].bytes[0], static_cast<std::streamsize>(len))) {
                std::fprintf(stderr, "Failed reading vocab token at %d\n", i);
                return 1;
            }
        }
    }

    const std::string tmp_path = out_path + ".tmp";
    std::ofstream fout(tmp_path, std::ios::binary);
    if (!fout) {
        std::fprintf(stderr, "Failed to open output: %s\n", tmp_path.c_str());
        return 1;
    }

    write_val(fout, magic);
    for (int i = 0; i < 11; ++i) {
        write_val(fout, hparams[i]);
    }
    write_val(fout, n_mel);
    write_val(fout, n_fft);
    fout.write(reinterpret_cast<const char*>(filters.data()), static_cast<std::streamsize>(filters.size() * sizeof(float)));
    write_val(fout, n_vocab_file);
    for (const auto& entry : vocab) {
        write_val(fout, entry.len);
        if (entry.len > 0) {
            fout.write(entry.bytes.data(), static_cast<std::streamsize>(entry.len));
        }
    }

    ggml_quantize_init(spec.type);
    const int64_t blck_size = ggml_blck_size(spec.type);
    const size_t qtype_size = ggml_type_size(spec.type);

    size_t total_tensors = 0;
    size_t quantized_tensors = 0;
    std::vector<uint8_t> raw_buf;
    std::vector<float> f32_buf;
    std::vector<uint8_t> q_buf;

    while (true) {
        int32_t n_dims = 0;
        int32_t name_len = 0;
        int32_t ttype = 0;
        if (!read_val(fin, n_dims)) {
            break;
        }
        if (!read_val(fin, name_len) || !read_val(fin, ttype)) {
            std::fprintf(stderr, "Truncated tensor header\n");
            return 1;
        }
        if (n_dims <= 0 || n_dims > 4 || name_len <= 0 || ttype < 0 || ttype >= GGML_TYPE_COUNT) {
            std::fprintf(stderr, "Corrupt tensor metadata (n_dims=%d, name_len=%d, ttype=%d)\n", n_dims, name_len, ttype);
            return 1;
        }

        int32_t ne[4] = {1, 1, 1, 1};
        int64_t nelements = 1;
        for (int i = 0; i < n_dims; ++i) {
            if (!read_val(fin, ne[i]) || ne[i] <= 0) {
                std::fprintf(stderr, "Invalid tensor dim\n");
                return 1;
            }
            nelements *= ne[i];
        }

        std::string name(static_cast<size_t>(name_len), '\0');
        if (!fin.read(&name[0], static_cast<std::streamsize>(name_len))) {
            std::fprintf(stderr, "Truncated tensor name\n");
            return 1;
        }

        const auto src_type = static_cast<ggml_type>(ttype);
        const size_t src_bytes = (static_cast<size_t>(nelements) * ggml_type_size(src_type)) /
                                 static_cast<size_t>(ggml_blck_size(src_type));
        raw_buf.resize(src_bytes);
        if (!fin.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(src_bytes))) {
            std::fprintf(stderr, "Truncated tensor data for %s\n", name.c_str());
            return 1;
        }

        ++total_tensors;

        const bool should_quant =
            (n_dims == 2) && (src_type == GGML_TYPE_F16) && ((ne[0] % blck_size) == 0);

        if (should_quant) {
            f32_buf.resize(static_cast<size_t>(nelements));
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(raw_buf.data()),
                                   f32_buf.data(),
                                   nelements);

            const size_t expected_qbytes =
                (static_cast<size_t>(nelements) / static_cast<size_t>(blck_size)) * qtype_size;
            q_buf.resize(expected_qbytes);
            const size_t written = ggml_quantize_chunk(
                spec.type, f32_buf.data(), q_buf.data(), 0, ne[1], ne[0], nullptr);

            const int32_t out_ttype = static_cast<int32_t>(spec.type);
            write_val(fout, n_dims);
            write_val(fout, name_len);
            write_val(fout, out_ttype);
            for (int i = 0; i < n_dims; ++i) {
                write_val(fout, ne[i]);
            }
            fout.write(name.data(), static_cast<std::streamsize>(name_len));
            fout.write(reinterpret_cast<const char*>(q_buf.data()), static_cast<std::streamsize>(written));
            ++quantized_tensors;
        } else {
            write_val(fout, n_dims);
            write_val(fout, name_len);
            write_val(fout, ttype);
            for (int i = 0; i < n_dims; ++i) {
                write_val(fout, ne[i]);
            }
            fout.write(name.data(), static_cast<std::streamsize>(name_len));
            fout.write(reinterpret_cast<const char*>(raw_buf.data()), static_cast<std::streamsize>(src_bytes));
        }
    }

    fout.flush();
    if (!fout) {
        std::fprintf(stderr, "Write error on output file\n");
        return 1;
    }
    fout.close();
    ggml_quantize_free();

    std::error_code ec;
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        std::fprintf(stderr, "Failed moving %s -> %s: %s\n", tmp_path.c_str(), out_path.c_str(), ec.message().c_str());
        return 1;
    }

    const double in_mib = static_cast<double>(std::filesystem::file_size(in_path)) / (1024.0 * 1024.0);
    const double out_mib = static_cast<double>(std::filesystem::file_size(out_path)) / (1024.0 * 1024.0);
    std::printf("Quantized %zu/%zu tensors (%s): %.1f MiB -> %.1f MiB (%s)\n",
                quantized_tensors,
                total_tensors,
                qname.c_str(),
                in_mib,
                out_mib,
                out_path.c_str());
    return 0;
}
