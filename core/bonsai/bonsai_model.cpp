#include "bonsai_model.hpp"

#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace bonsai {

namespace {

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

    ggml_backend_load_all();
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

    hp.n_layers = read_i32_kv(gguf, "qwen35.block_count", 24);
    hp.n_embd = read_i32_kv(gguf, "qwen35.embedding_length", 2048);
    hp.n_ff = read_i32_kv(gguf, "qwen35.feed_forward_length", 6144);
    hp.n_head = read_i32_kv(gguf, "qwen35.attention.head_count", 8);
    hp.n_head_kv = read_i32_kv(gguf, "qwen35.attention.head_count_kv", 2);
    hp.head_k_dim = read_i32_kv(gguf, "qwen35.attention.key_length", 256);
    hp.head_v_dim = read_i32_kv(gguf, "qwen35.attention.value_length", 256);
    hp.full_attn_interval = read_i32_kv(gguf, "qwen35.full_attention_interval", 4);
    hp.rope_dim = read_i32_kv(gguf, "qwen35.rope.dimension_count", 64);
    hp.rope_freq_base = read_f32_kv(gguf, "qwen35.rope.freq_base", 10000000.0f);
    hp.rms_norm_eps = read_f32_kv(gguf, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    hp.ssm_conv_kernel = read_i32_kv(gguf, "qwen35.ssm.conv_kernel", 4);
    hp.ssm_state_size = read_i32_kv(gguf, "qwen35.ssm.state_size", 128);
    hp.ssm_group_count = read_i32_kv(gguf, "qwen35.ssm.group_count", 16);
    hp.ssm_dt_rank = read_i32_kv(gguf, "qwen35.ssm.time_step_rank", 16);
    hp.ssm_inner_size = read_i32_kv(gguf, "qwen35.ssm.inner_size", 2048);
    hp.hadamard_block_size = read_i32_kv(gguf, "prism.hadamard.block_size", 512);

    if (!tokenizer.load(gguf, err)) {
        gguf_free(gguf);
        return false;
    }

    const int64_t sign_key = gguf_find_key(gguf, "prism.hadamard.sign_values");
    if (sign_key < 0 || gguf_get_arr_n(gguf, sign_key) < static_cast<size_t>(hp.n_embd + hp.n_ff)) {
        gguf_free(gguf);
        err = "missing or truncated prism.hadamard.sign_values in GGUF";
        return false;
    }
    const int32_t* sign_i32 = static_cast<const int32_t*>(gguf_get_arr_data(gguf, sign_key));
    std::vector<float> signs_embd_data(hp.n_embd);
    std::vector<float> signs_ffn_data(hp.n_ff);
    for (int i = 0; i < hp.n_embd; ++i) signs_embd_data[i] = static_cast<float>(sign_i32[i]);
    for (int i = 0; i < hp.n_ff; ++i) signs_ffn_data[i] = static_cast<float>(sign_i32[hp.n_embd + i]);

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

    // Create auxiliary tensors for Hadamard matrix & explicit sign vectors.
    struct ggml_init_params ep = {
        /* .mem_size   = */ ggml_tensor_overhead() * 8,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    extra_ctx = ggml_init(ep);
    const int blk = hp.hadamard_block_size;
    hadamard_blk = ggml_new_tensor_2d(extra_ctx, GGML_TYPE_F32, blk, blk);
    signs_embd = ggml_new_tensor_1d(extra_ctx, GGML_TYPE_F32, hp.n_embd);
    signs_ffn = ggml_new_tensor_1d(extra_ctx, GGML_TYPE_F32, hp.n_ff);
    extra_buf = ggml_backend_alloc_ctx_tensors(extra_ctx, backend);
    if (!extra_buf) {
        err = "failed to allocate Hadamard auxiliary buffer";
        return false;
    }

    std::vector<float> hmat(static_cast<size_t>(blk) * blk);
    const float hscale = 1.0f / std::sqrt(static_cast<float>(blk));
    for (int row = 0; row < blk; ++row) {
        for (int col = 0; col < blk; ++col) {
            int parity = __builtin_popcount(static_cast<unsigned int>(row & col)) & 1;
            hmat[static_cast<size_t>(row) * blk + col] = parity ? -hscale : hscale;
        }
    }
    ggml_backend_tensor_set(hadamard_blk, hmat.data(), 0, hmat.size() * sizeof(float));
    ggml_backend_tensor_set(signs_embd, signs_embd_data.data(), 0, signs_embd_data.size() * sizeof(float));
    ggml_backend_tensor_set(signs_ffn, signs_ffn_data.data(), 0, signs_ffn_data.size() * sizeof(float));

    // Bind named tensor handles.
    token_embd = req_tensor(meta_ctx, "token_embd.weight", err);
    output_norm = req_tensor(meta_ctx, "output_norm.weight", err);
    if (!err.empty()) return false;

    layers.resize(hp.n_layers);
    for (int i = 0; i < hp.n_layers; ++i) {
        auto& lw = layers[i];
        lw.is_full_attn = ((i + 1) % hp.full_attn_interval == 0);
        auto name = [i](const char* suffix) {
            return "blk." + std::to_string(i) + "." + suffix;
        };

        lw.attn_norm = req_tensor(meta_ctx, name("attn_norm.weight").c_str(), err);
        lw.post_attn_norm = req_tensor(meta_ctx, name("post_attention_norm.weight").c_str(), err);
        lw.ffn_gate = req_tensor(meta_ctx, name("ffn_gate.weight").c_str(), err);
        lw.ffn_up = req_tensor(meta_ctx, name("ffn_up.weight").c_str(), err);
        lw.ffn_down = req_tensor(meta_ctx, name("ffn_down.weight").c_str(), err);
        if (!err.empty()) return false;

        if (lw.is_full_attn) {
            lw.attn_q = req_tensor(meta_ctx, name("attn_q.weight").c_str(), err);
            lw.attn_k = req_tensor(meta_ctx, name("attn_k.weight").c_str(), err);
            lw.attn_v = req_tensor(meta_ctx, name("attn_v.weight").c_str(), err);
            lw.attn_q_norm = req_tensor(meta_ctx, name("attn_q_norm.weight").c_str(), err);
            lw.attn_k_norm = req_tensor(meta_ctx, name("attn_k_norm.weight").c_str(), err);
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
        }
        if (!err.empty()) return false;
    }

    return true;
}

} // namespace bonsai
