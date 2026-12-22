#include "bonsai_model.hpp"

#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace bonsai {

namespace {

std::once_flag g_ggml_backends_once;

bool read_bool_kv(const struct gguf_context* gguf, const char* key, bool fallback) {
    const int64_t k = gguf_find_key(gguf, key);
    if (k < 0 || gguf_get_kv_type(gguf, k) != GGUF_TYPE_BOOL) return fallback;
    return gguf_get_val_bool(gguf, k);
}

std::string read_str_kv(const struct gguf_context* gguf, const char* key, const char* fallback) {
    const int64_t k = gguf_find_key(gguf, key);
    if (k < 0 || gguf_get_kv_type(gguf, k) != GGUF_TYPE_STRING) return fallback;
    const char* s = gguf_get_val_str(gguf, k);
    return s ? std::string(s) : std::string(fallback);
}

int read_i32_kv(const struct gguf_context* gguf, const char* key, int fallback) {
    const int64_t k = gguf_find_key(gguf, key);
    if (k < 0) return fallback;
    switch (gguf_get_kv_type(gguf, k)) {
        case GGUF_TYPE_UINT32: return static_cast<int>(gguf_get_val_u32(gguf, k));
        case GGUF_TYPE_INT32: return gguf_get_val_i32(gguf, k);
        case GGUF_TYPE_UINT64: return static_cast<int>(gguf_get_val_u64(gguf, k));
        case GGUF_TYPE_INT64: return static_cast<int>(gguf_get_val_i64(gguf, k));
        default: return fallback;
    }
}

float read_f32_kv(const struct gguf_context* gguf, const char* key, float fallback) {
    const int64_t k = gguf_find_key(gguf, key);
    if (k < 0) return fallback;
    switch (gguf_get_kv_type(gguf, k)) {
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(gguf, k);
        case GGUF_TYPE_FLOAT64: return static_cast<float>(gguf_get_val_f64(gguf, k));
        default: return fallback;
    }
}

// Headers come from whatever file the user points at. These keep a bad one from
// dividing by zero, allocating without limit or reading past a buffer.
bool in_range(const char* what, int64_t value, int64_t lo, int64_t hi, std::string& err) {
    if (value >= lo && value <= hi) return true;
    err = std::string("unreasonable ") + what + " in GGUF: " + std::to_string(value);
    return false;
}

bool is_int32_array(const struct gguf_context* gguf, int64_t k) {
    return gguf_get_kv_type(gguf, k) == GGUF_TYPE_ARRAY &&
           gguf_get_arr_type(gguf, k) == GGUF_TYPE_INT32;
}

bool check_hparams(const HParams& hp, std::string& err) {
    constexpr int64_t kWide = 1 << 18;
    bool ok = in_range("embedding length", hp.n_embd, 1, kWide, err) &&
              in_range("feed-forward length", hp.n_ff, 1, kWide, err) &&
              in_range("head count", hp.n_head, 1, 256, err) &&
              in_range("key/value head count", hp.n_head_kv, 1, hp.n_head, err) &&
              in_range("key length", hp.head_k_dim, 1, 4096, err) &&
              in_range("value length", hp.head_v_dim, 1, 4096, err) &&
              in_range("rope dimension count", hp.rope_dim, 0, hp.head_k_dim, err) &&
              in_range("full attention interval", hp.full_attn_interval, 1, 512, err);
    if (ok && hp.arch == Arch::Qwen35) {
        ok = in_range("ssm kernel", hp.ssm_conv_kernel, 2, 64, err) &&
             in_range("ssm state size", hp.ssm_state_size, 1, 1024, err) &&
             in_range("ssm group count", hp.ssm_group_count, 1, 256, err) &&
             in_range("ssm time step rank", hp.ssm_dt_rank, 1, 256, err);
    }
    return ok;
}

struct ggml_tensor* req_tensor(struct ggml_context* ctx, const char* name, std::string& err) {
    struct ggml_tensor* t = ggml_get_tensor(ctx, name);
    if (!t) {
        err = std::string("missing tensor in GGUF: ") + name;
    }
    return t;
}

bool init_backend(Model& m, std::string& err) {
#ifndef _WIN32
    // Avoid NV_coopmat2v precision/blank failures on NVIDIA Vulkan while keeping KHR_coopmat.
    setenv("GGML_VK_DISABLE_COOPMAT2", "1", 0);
#endif
    const char* env_dev = std::getenv("BONSAI_DEVICE");
    const std::string want = env_dev ? env_dev : "";
    const bool force_cpu = (want == "cpu" || want == "CPU");

    if (!force_cpu) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(dev);
            const char* name = ggml_backend_dev_name(dev);
            bool selected = false;
            if (!want.empty()) {
                selected = (name && want == name);
            } else {
                selected = (type == GGML_BACKEND_DEVICE_TYPE_GPU ||
                            type == GGML_BACKEND_DEVICE_TYPE_IGPU);
            }
            if (!selected) continue;

            m.backend = ggml_backend_dev_init(dev, nullptr);
            if (m.backend) {
                m.use_sched = (type != GGML_BACKEND_DEVICE_TYPE_CPU);
                std::fprintf(stderr, "[bonsai] using backend: %s\n", name ? name : "gpu");
                break;
            }
        }
    }

    if (!m.backend) {
        m.backend = ggml_backend_cpu_init();
        if (!m.backend) {
            err = "failed to initialize CPU backend";
            return false;
        }
        ggml_backend_cpu_set_n_threads(m.backend, 8);
        std::fprintf(stderr, "[bonsai] using backend: CPU\n");
    }

    if (m.use_sched) {
        m.cpu_backend = ggml_backend_cpu_init();
        if (m.cpu_backend) {
            ggml_backend_cpu_set_n_threads(m.cpu_backend, 8);
        }
        ggml_backend_t backs[2] = {m.backend, m.cpu_backend};
        int n_backs = m.cpu_backend ? 2 : 1;
        m.sched = ggml_backend_sched_new(backs, nullptr, n_backs, 32768, false, true);
        if (!m.sched) {
            err = "failed to create ggml_backend_sched";
            return false;
        }
    }
    return true;
}

} // namespace

Model::~Model() {
    if (sched) ggml_backend_sched_free(sched);
    if (extra_buf) ggml_backend_buffer_free(extra_buf);
    if (weight_buf) ggml_backend_buffer_free(weight_buf);
    if (extra_ctx) ggml_free(extra_ctx);
    if (meta_ctx) ggml_free(meta_ctx);
    if (cpu_backend) ggml_backend_free(cpu_backend);
    if (backend) ggml_backend_free(backend);
}

bool Model::load(const char* gguf_path, std::string& err) {
    if (!gguf_path || gguf_path[0] == '\0') {
        err = "empty model path";
        return false;
    }

    std::call_once(g_ggml_backends_once, ggml_backend_load_all);
    if (!init_backend(*this, err)) {
        return false;
    }

    struct gguf_init_params gparams = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &meta_ctx,
    };
    struct gguf_context* gguf = gguf_init_from_file(gguf_path, gparams);
    if (!gguf || !meta_ctx) {
        if (gguf) gguf_free(gguf);
        err = std::string("failed to open GGUF file: ") + gguf_path;
        return false;
    }

    const std::string arch_str = read_str_kv(gguf, "general.architecture", "qwen35");
    std::string prefix = arch_str;
    if (arch_str == "qwen35") {
        hp.arch = Arch::Qwen35;
    } else if (arch_str == "qwen3") {
        hp.arch = Arch::Qwen3;
    } else if (arch_str == "qwen2") {
        hp.arch = Arch::Qwen2;
    } else if (arch_str == "llama") {
        hp.arch = Arch::Llama;
    } else {
        gguf_free(gguf);
        err = "unsupported GGUF architecture: " + arch_str;
        return false;
    }

    auto kv_name = [&](const char* suffix) {
        return prefix + "." + suffix;
    };

    const int raw_layers = read_i32_kv(gguf, kv_name("block_count").c_str(), 24);
    const int nextn_layers = (hp.arch == Arch::Qwen35)
        ? read_i32_kv(gguf, kv_name("nextn_predict_layers").c_str(), 0)
        : 0;
    if (!in_range("block count", raw_layers, 1, 512, err) ||
        !in_range("next-token layer count", nextn_layers, 0, raw_layers - 1, err)) {
        gguf_free(gguf);
        return false;
    }
    hp.n_layers = raw_layers - nextn_layers;
    hp.n_embd = read_i32_kv(gguf, kv_name("embedding_length").c_str(), 2048);
    hp.n_ff = read_i32_kv(gguf, kv_name("feed_forward_length").c_str(), 6144);
    hp.n_head = read_i32_kv(gguf, kv_name("attention.head_count").c_str(), 8);
    hp.n_head_kv = read_i32_kv(gguf, kv_name("attention.head_count_kv").c_str(), hp.n_head);
    const int default_head_dim = hp.n_embd / std::max(1, hp.n_head);
    hp.head_k_dim = read_i32_kv(gguf, kv_name("attention.key_length").c_str(), default_head_dim);
    hp.head_v_dim = read_i32_kv(gguf, kv_name("attention.value_length").c_str(), hp.head_k_dim);
    hp.full_attn_interval = read_i32_kv(gguf, kv_name("full_attention_interval").c_str(), 4);
    hp.rope_dim = read_i32_kv(gguf, kv_name("rope.dimension_count").c_str(), hp.head_k_dim);
    hp.rope_freq_base = read_f32_kv(gguf, kv_name("rope.freq_base").c_str(),
                                    (hp.arch == Arch::Llama) ? 10000.0f : 1000000.0f);
    hp.rms_norm_eps = read_f32_kv(gguf, kv_name("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);

    if (hp.arch == Arch::Qwen35) {
        hp.ssm_conv_kernel = read_i32_kv(gguf, kv_name("ssm.conv_kernel").c_str(), 4);
        hp.ssm_state_size = read_i32_kv(gguf, kv_name("ssm.state_size").c_str(), 128);
        hp.ssm_group_count = read_i32_kv(gguf, kv_name("ssm.group_count").c_str(), 16);
        hp.ssm_dt_rank = read_i32_kv(gguf, kv_name("ssm.time_step_rank").c_str(), 16);
        hp.ssm_inner_size = read_i32_kv(gguf, kv_name("ssm.inner_size").c_str(), 2048);
    }

    if (!check_hparams(hp, err) || !tokenizer.load(gguf, err)) {
        gguf_free(gguf);
        return false;
    }

    std::vector<int> sign_widths;
    std::vector<std::vector<float>> sign_data;
    const int64_t sign_key = gguf_find_key(gguf, "prism.hadamard.sign_values");
    hp.has_hadamard = (sign_key >= 0);
    if (hp.has_hadamard) {
        hp.hadamard_block_size = read_i32_kv(gguf, "prism.hadamard.block_size", 512);
        hp.gdn_v_grouped = read_bool_kv(gguf, "prism.hadamard.gdn_v_grouped", false);
        const int64_t wnames_key = gguf_find_key(gguf, "prism.hadamard.weight_names");
        if (wnames_key >= 0 && gguf_get_kv_type(gguf, wnames_key) == GGUF_TYPE_ARRAY &&
            gguf_get_arr_type(gguf, wnames_key) == GGUF_TYPE_STRING) {
            const size_t nwn = gguf_get_arr_n(gguf, wnames_key);
            for (size_t wi = 0; wi < nwn; ++wi) {
                const char* wn = gguf_get_arr_str(gguf, wnames_key, wi);
                if (wn) hadamard_weights.emplace(wn);
            }
        }
        if (read_bool_kv(gguf, "prism.hadamard.tied_output", false)) {
            hadamard_weights.emplace("token_embd.weight");
        }
        const int64_t widths_key = gguf_find_key(gguf, "prism.hadamard.sign_widths");
        if (!is_int32_array(gguf, sign_key) ||
            (widths_key >= 0 && !is_int32_array(gguf, widths_key)) ||
            hp.hadamard_block_size < 2 || hp.hadamard_block_size > 8192 ||
            (hp.hadamard_block_size & (hp.hadamard_block_size - 1)) != 0) {
            gguf_free(gguf);
            err = "malformed prism.hadamard metadata in GGUF";
            return false;
        }
        if (widths_key >= 0 && gguf_get_arr_n(gguf, widths_key) > 0) {
            const size_t nw = gguf_get_arr_n(gguf, widths_key);
            const int32_t* wptr = static_cast<const int32_t*>(gguf_get_arr_data(gguf, widths_key));
            for (size_t wi = 0; wi < nw; ++wi) {
                sign_widths.push_back(wptr[wi]);
            }
        } else {
            sign_widths = {hp.n_embd, hp.n_ff};
        }

        size_t total_needed = 0;
        for (int w : sign_widths) {
            if (sign_widths.size() > 64 || w < 1 || w > (1 << 18) || w % hp.hadamard_block_size != 0) {
                gguf_free(gguf);
                err = "malformed prism.hadamard.sign_widths in GGUF";
                return false;
            }
            total_needed += static_cast<size_t>(w);
        }
        const size_t avail = gguf_get_arr_n(gguf, sign_key);
        if (avail < total_needed) {
            gguf_free(gguf);
            err = "truncated prism.hadamard.sign_values in GGUF";
            return false;
        }
        const int32_t* sign_i32 = static_cast<const int32_t*>(gguf_get_arr_data(gguf, sign_key));
        size_t offset = 0;
        for (int w : sign_widths) {
            std::vector<float> vec(static_cast<size_t>(w));
            for (int i = 0; i < w; ++i) {
                vec[i] = static_cast<float>(sign_i32[offset + static_cast<size_t>(i)]);
            }
            offset += static_cast<size_t>(w);
            sign_data.push_back(std::move(vec));
        }
    }

    // Allocate weight buffer on primary backend and load raw tensor payloads.
    weight_buf = ggml_backend_alloc_ctx_tensors(meta_ctx, backend);
    if (!weight_buf) {
        gguf_free(gguf);
        err = "failed to allocate backend weight buffer";
        return false;
    }

    FILE* fp = std::fopen(gguf_path, "rb");
    if (!fp) {
        gguf_free(gguf);
        err = std::string("failed to reopen GGUF for tensor data: ") + gguf_path;
        return false;
    }
    const size_t data_off = gguf_get_data_offset(gguf);
    const int64_t n_tensors = gguf_get_n_tensors(gguf);
    std::vector<uint8_t> staging;

    for (int64_t ti = 0; ti < n_tensors; ++ti) {
        const char* tname = gguf_get_tensor_name(gguf, ti);
        struct ggml_tensor* t = ggml_get_tensor(meta_ctx, tname);
        if (!t) continue;
        const size_t nbytes = ggml_nbytes(t);
        const size_t offset = data_off + gguf_get_tensor_offset(gguf, ti);
        staging.resize(nbytes);
        if (std::fseek(fp, static_cast<long>(offset), SEEK_SET) != 0 ||
            std::fread(staging.data(), 1, nbytes, fp) != nbytes) {
            std::fclose(fp);
            gguf_free(gguf);
            err = std::string("short read on tensor: ") + tname;
            return false;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
    }
    std::fclose(fp);
    gguf_free(gguf);

    if (hp.has_hadamard) {
        // Create auxiliary tensors for Hadamard matrix & explicit sign vectors.
        struct ggml_init_params ep = {
            /* .mem_size   = */ ggml_tensor_overhead() * (sign_widths.size() + 5),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        extra_ctx = ggml_init(ep);
        const int blk = hp.hadamard_block_size;
        const int lo = blk > 512 ? 64 : blk;
        const int hi = blk / lo;
        hadamard_lo = ggml_new_tensor_2d(extra_ctx, GGML_TYPE_F32, lo, lo);
        if (hi > 1) hadamard_hi = ggml_new_tensor_2d(extra_ctx, GGML_TYPE_F32, hi, hi);
        std::vector<struct ggml_tensor*> sign_tensors;
        for (int w : sign_widths) {
            struct ggml_tensor* st = ggml_new_tensor_1d(extra_ctx, GGML_TYPE_F32, w);
            signs_by_width[w] = st;
            sign_tensors.push_back(st);
        }
        extra_buf = ggml_backend_alloc_ctx_tensors(extra_ctx, backend);
        if (!extra_buf) {
            err = "failed to allocate Hadamard auxiliary buffer";
            return false;
        }

        for (struct ggml_tensor* factor : {hadamard_lo, hadamard_hi}) {
            if (!factor) continue;
            const int n = static_cast<int>(factor->ne[0]);
            std::vector<float> hmat(static_cast<size_t>(n) * n);
            const float hscale = 1.0f / std::sqrt(static_cast<float>(n));
            for (int row = 0; row < n; ++row) {
                for (int col = 0; col < n; ++col) {
                    int parity = __builtin_popcount(static_cast<unsigned int>(row & col)) & 1;
                    hmat[static_cast<size_t>(row) * n + col] = parity ? -hscale : hscale;
                }
            }
            ggml_backend_tensor_set(factor, hmat.data(), 0, hmat.size() * sizeof(float));
        }
        for (size_t wi = 0; wi < sign_tensors.size(); ++wi) {
            ggml_backend_tensor_set(
                sign_tensors[wi], sign_data[wi].data(), 0, sign_data[wi].size() * sizeof(float));
        }
    }

    // Bind named tensor handles.
    token_embd = req_tensor(meta_ctx, "token_embd.weight", err);
    output_norm = req_tensor(meta_ctx, "output_norm.weight", err);
    if (!err.empty()) return false;
    output_weight = ggml_get_tensor(meta_ctx, "output.weight");
    if (!output_weight) {
        output_weight = token_embd;
    }
    // Inference reads one logit per token and embeds every token id.
    const int64_t n_vocab = tokenizer.vocab_size();
    if (token_embd->ne[0] != hp.n_embd || output_weight->ne[0] != hp.n_embd ||
        token_embd->ne[1] < n_vocab || output_weight->ne[1] < n_vocab) {
        err = "GGUF weights do not match its embedding length and vocabulary";
        return false;
    }

    layers.resize(hp.n_layers);
    for (int i = 0; i < hp.n_layers; ++i) {
        auto& lw = layers[i];
        lw.is_full_attn = (hp.arch != Arch::Qwen35) || ((i + 1) % hp.full_attn_interval == 0);
        auto name = [i](const char* suffix) {
            return "blk." + std::to_string(i) + "." + suffix;
        };

        lw.attn_norm = req_tensor(meta_ctx, name("attn_norm.weight").c_str(), err);
        lw.post_attn_norm = ggml_get_tensor(meta_ctx, name("post_attention_norm.weight").c_str());
        if (!lw.post_attn_norm) {
            lw.post_attn_norm = req_tensor(meta_ctx, name("ffn_norm.weight").c_str(), err);
        }
        lw.ffn_gate = req_tensor(meta_ctx, name("ffn_gate.weight").c_str(), err);
        lw.ffn_up = req_tensor(meta_ctx, name("ffn_up.weight").c_str(), err);
        lw.ffn_down = req_tensor(meta_ctx, name("ffn_down.weight").c_str(), err);
        if (!err.empty()) return false;

        if (lw.is_full_attn) {
            lw.attn_q = req_tensor(meta_ctx, name("attn_q.weight").c_str(), err);
            lw.attn_k = req_tensor(meta_ctx, name("attn_k.weight").c_str(), err);
            lw.attn_v = req_tensor(meta_ctx, name("attn_v.weight").c_str(), err);
            lw.attn_q_bias = ggml_get_tensor(meta_ctx, name("attn_q.bias").c_str());
            lw.attn_k_bias = ggml_get_tensor(meta_ctx, name("attn_k.bias").c_str());
            lw.attn_v_bias = ggml_get_tensor(meta_ctx, name("attn_v.bias").c_str());
            if (hp.arch == Arch::Qwen35 || hp.arch == Arch::Qwen3) {
                lw.attn_q_norm = req_tensor(meta_ctx, name("attn_q_norm.weight").c_str(), err);
                lw.attn_k_norm = req_tensor(meta_ctx, name("attn_k_norm.weight").c_str(), err);
            } else {
                lw.attn_q_norm = ggml_get_tensor(meta_ctx, name("attn_q_norm.weight").c_str());
                lw.attn_k_norm = ggml_get_tensor(meta_ctx, name("attn_k_norm.weight").c_str());
            }
            lw.attn_output = req_tensor(meta_ctx, name("attn_output.weight").c_str(), err);
        } else {
            lw.attn_qkv = req_tensor(meta_ctx, name("attn_qkv.weight").c_str(), err);
            lw.attn_gate = req_tensor(meta_ctx, name("attn_gate.weight").c_str(), err);
            lw.ssm_alpha = req_tensor(meta_ctx, name("ssm_alpha.weight").c_str(), err);
            lw.ssm_beta = req_tensor(meta_ctx, name("ssm_beta.weight").c_str(), err);
            lw.ssm_a = req_tensor(meta_ctx, name("ssm_a").c_str(), err);
            lw.ssm_dt_bias = req_tensor(meta_ctx, name("ssm_dt.bias").c_str(), err);
            lw.ssm_conv1d = req_tensor(meta_ctx, name("ssm_conv1d.weight").c_str(), err);
            lw.ssm_norm = req_tensor(meta_ctx, name("ssm_norm.weight").c_str(), err);
            lw.ssm_out = req_tensor(meta_ctx, name("ssm_out.weight").c_str(), err);
            // ggml's conv op accepts any kernel width, but the graph slices its output
            // as if the width were the header's: a mismatch reads past the result.
            if (err.empty()) {
                const int64_t conv_rows = 2 * static_cast<int64_t>(hp.ssm_group_count) * hp.ssm_state_size +
                                          static_cast<int64_t>(hp.ssm_dt_rank) * hp.ssm_state_size;
                const ggml_tensor* c = lw.ssm_conv1d;
                if (c->type != GGML_TYPE_F32 || c->ne[0] != hp.ssm_conv_kernel ||
                    c->ne[1] != conv_rows || c->ne[2] != 1 || c->ne[3] != 1) {
                    err = "ssm_conv1d.weight does not match the header's kernel width and state sizes";
                }
            }
        }
        if (!err.empty()) return false;
    }

    return true;
}

bool Model::is_hadamard_weight(const struct ggml_tensor* t) const {
    if (!hp.has_hadamard || !t) return false;
    if (hadamard_weights.empty()) return true;
    const char* name = ggml_get_name(t);
    return name && hadamard_weights.find(name) != hadamard_weights.end();
}

} // namespace bonsai
