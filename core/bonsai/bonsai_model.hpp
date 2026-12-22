#pragma once

#include "bonsai_tokenizer.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bonsai {

enum class Arch {
    Qwen35,
    Qwen3,
    Qwen2,
    Llama,
};

struct HParams {
    Arch arch = Arch::Qwen35;
    bool has_hadamard = false;
    bool gdn_v_grouped = false;

    int n_layers = 24;
    int n_embd = 2048;
    int n_ff = 6144;
    int n_head = 8;
    int n_head_kv = 2;
    int head_k_dim = 256;
    int head_v_dim = 256;
    int full_attn_interval = 4;
    int rope_dim = 64;
    float rope_freq_base = 10000000.0f;
    float rms_norm_eps = 1e-6f;

    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_group_count = 16;
    int ssm_dt_rank = 16;
    int ssm_inner_size = 2048;

    int hadamard_block_size = 512;
};

struct LayerWeights {
    bool is_full_attn = false;

    struct ggml_tensor* attn_norm = nullptr;
    struct ggml_tensor* post_attn_norm = nullptr;

    // Linear attention (Gated DeltaNet)
    struct ggml_tensor* attn_qkv = nullptr;
    struct ggml_tensor* attn_gate = nullptr;
    struct ggml_tensor* ssm_alpha = nullptr;
    struct ggml_tensor* ssm_beta = nullptr;
    struct ggml_tensor* ssm_a = nullptr;
    struct ggml_tensor* ssm_dt_bias = nullptr;
    struct ggml_tensor* ssm_conv1d = nullptr;
    struct ggml_tensor* ssm_norm = nullptr;
    struct ggml_tensor* ssm_out = nullptr;

    // Full attention
    struct ggml_tensor* attn_q = nullptr;
    struct ggml_tensor* attn_k = nullptr;
    struct ggml_tensor* attn_v = nullptr;
    struct ggml_tensor* attn_q_bias = nullptr;
    struct ggml_tensor* attn_k_bias = nullptr;
    struct ggml_tensor* attn_v_bias = nullptr;
    struct ggml_tensor* attn_q_norm = nullptr;
    struct ggml_tensor* attn_k_norm = nullptr;
    struct ggml_tensor* attn_output = nullptr;

    // SwiGLU FFN
    struct ggml_tensor* ffn_gate = nullptr;
    struct ggml_tensor* ffn_up = nullptr;
    struct ggml_tensor* ffn_down = nullptr;
};

struct Model {
    HParams hp;
    Tokenizer tokenizer;

    struct ggml_context* meta_ctx = nullptr;
    struct ggml_context* extra_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_t cpu_backend = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    ggml_backend_buffer_t extra_buf = nullptr;
    bool use_sched = false;

    struct ggml_tensor* token_embd = nullptr;
    struct ggml_tensor* output_norm = nullptr;
    struct ggml_tensor* output_weight = nullptr;
    // The block transform. Blocks over 512 are two factors (H_4096 = H_64 x H_64),
    // because no GPU backend has a fast transform above 512.
    struct ggml_tensor* hadamard_lo = nullptr;
    struct ggml_tensor* hadamard_hi = nullptr; // null when one factor is enough
    std::unordered_map<int, struct ggml_tensor*> signs_by_width;
    std::unordered_set<std::string> hadamard_weights;

    std::vector<LayerWeights> layers;

    ~Model();
    bool load(const char* gguf_path, std::string& err);
    bool is_hadamard_weight(const struct ggml_tensor* t) const;
};

} // namespace bonsai
