#include "include/bonsai.h"
#include "bonsai_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kMaxSeqLen = 1536;
constexpr size_t kGraphNodes = 32768;

uint64_t fnv1a_update(uint64_t h, const std::string& s) {
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    h ^= 0xFF;
    h *= 1099511628211ULL;
    return h;
}

uint64_t hash_prefix(const std::string& sys, const std::vector<bonsai::ChatTurn>& examples) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, sys);
    for (const auto& ex : examples) {
        h = fnv1a_update(h, ex.user);
        h = fnv1a_update(h, ex.assistant);
    }
    return h;
}

std::vector<bonsai::ChatTurn> convert_turns(const bonsai_turn* examples, int n_examples) {
    std::vector<bonsai::ChatTurn> out;
    if (!examples || n_examples <= 0) return out;
    out.reserve(static_cast<size_t>(n_examples));
    for (int i = 0; i < n_examples; ++i) {
        bonsai::ChatTurn t;
        t.user = examples[i].user ? examples[i].user : "";
        t.assistant = examples[i].assistant ? examples[i].assistant : "";
        out.push_back(std::move(t));
    }
    return out;
}

char* dup_cstr(const std::string& s) {
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (out) {
        std::memcpy(out, s.c_str(), s.size() + 1);
    }
    return out;
}

struct LayerState {
    struct ggml_tensor* conv_state = nullptr; // [conv_k - 1, 6144]
    struct ggml_tensor* ssm_state = nullptr;  // [128, 128, 16, 1]
    struct ggml_tensor* k_cache = nullptr;    // [256, 2, kMaxSeqLen]
    struct ggml_tensor* v_cache = nullptr;    // [256, 2, kMaxSeqLen]
};

struct StateCache {
    struct ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<LayerState> layers;

    ~StateCache() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }

    bool init(const bonsai::Model& m) {
        const auto& hp = m.hp;
        struct ggml_init_params p = {
            /* .mem_size   = */ ggml_tensor_overhead() * static_cast<size_t>(hp.n_layers * 3 + 4),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        ctx = ggml_init(p);
        if (!ctx) return false;

        layers.resize(hp.n_layers);
        const int conv_keep = hp.ssm_conv_kernel - 1;
        const int qk_dim = hp.ssm_group_count * hp.ssm_state_size;
        const int v_dim = hp.ssm_dt_rank * hp.ssm_state_size;
        const int inner_qkv = 2 * qk_dim + v_dim;
        for (int i = 0; i < hp.n_layers; ++i) {
            if (m.layers[i].is_full_attn) {
                layers[i].k_cache = ggml_new_tensor_3d(
                    ctx, GGML_TYPE_F16, hp.head_k_dim, hp.n_head_kv, kMaxSeqLen);
                layers[i].v_cache = ggml_new_tensor_3d(
                    ctx, GGML_TYPE_F16, hp.head_v_dim, hp.n_head_kv, kMaxSeqLen);
            } else {
                layers[i].conv_state = ggml_new_tensor_2d(
                    ctx, GGML_TYPE_F32, conv_keep, inner_qkv);
                layers[i].ssm_state = ggml_new_tensor_4d(
                    ctx, GGML_TYPE_F32, hp.ssm_state_size, hp.ssm_state_size,
                    hp.ssm_dt_rank, 1);
            }
        }

        buf = ggml_backend_alloc_ctx_tensors(ctx, m.backend);
        return buf != nullptr;
    }

    void reset() {
        if (buf) {
            ggml_backend_buffer_clear(buf, 0);
        }
    }

    void copy_from(const StateCache& src) {
        for (size_t i = 0; i < layers.size() && i < src.layers.size(); ++i) {
            if (layers[i].conv_state && src.layers[i].conv_state) {
                ggml_backend_tensor_copy(src.layers[i].conv_state, layers[i].conv_state);
            }
            if (layers[i].ssm_state && src.layers[i].ssm_state) {
                ggml_backend_tensor_copy(src.layers[i].ssm_state, layers[i].ssm_state);
            }
            if (layers[i].k_cache && src.layers[i].k_cache) {
                ggml_backend_tensor_copy(src.layers[i].k_cache, layers[i].k_cache);
            }
            if (layers[i].v_cache && src.layers[i].v_cache) {
                ggml_backend_tensor_copy(src.layers[i].v_cache, layers[i].v_cache);
            }
        }
    }
};

struct ggml_tensor* hadamard_mul(struct ggml_context* ctx, struct ggml_tensor* h, struct ggml_tensor* x) {
    struct ggml_tensor* y = ggml_mul_mat(ctx, h, x);
    y->op_params[1] = GGML_HINT_SRC0_IS_HADAMARD;
    return y;
}

// Transforms every block of a [width, n_tokens] tensor.
struct ggml_tensor* hadamard_blocks(struct ggml_context* ctx,
                                    const bonsai::Model& m,
                                    struct ggml_tensor* x,
                                    int width,
                                    int n_tokens) {
    const int64_t lo = m.hadamard_lo->ne[0];
    struct ggml_tensor* cur = ggml_cont(ctx, x);
    if (!m.hadamard_hi) {
        cur = hadamard_mul(ctx, m.hadamard_lo, ggml_reshape_3d(ctx, cur, lo, width / lo, n_tokens));
        return ggml_reshape_2d(ctx, cur, width, n_tokens);
    }
    // Entry (i, j) of H is the parity of i & j, so the low and high bits of the
    // position transform one after the other.
    const int64_t hi = m.hadamard_hi->ne[0];
    const int64_t rest = width / (lo * hi) * n_tokens;
    cur = hadamard_mul(ctx, m.hadamard_lo, ggml_reshape_3d(ctx, cur, lo, hi, rest));
    cur = ggml_cont(ctx, ggml_transpose(ctx, cur));
    cur = hadamard_mul(ctx, m.hadamard_hi, cur);
    cur = ggml_cont(ctx, ggml_transpose(ctx, cur));
    return ggml_reshape_2d(ctx, cur, width, n_tokens);
}

struct ggml_tensor* hadamard_fwd(struct ggml_context* ctx,
                                  const bonsai::Model& m,
                                  const struct ggml_tensor* w,
                                  struct ggml_tensor* x,
                                  int width,
                                  int n_tokens) {
    if (!m.is_hadamard_weight(w)) return x;
    auto it = m.signs_by_width.find(width);
    if (it == m.signs_by_width.end()) return x;
    return hadamard_blocks(ctx, m, ggml_mul(ctx, x, it->second), width, n_tokens);
}

struct ggml_tensor* hadamard_inv(struct ggml_context* ctx,
                                  const bonsai::Model& m,
                                  struct ggml_tensor* x,
                                  int width,
                                  int n_tokens) {
    if (!m.hp.has_hadamard) return x;
    auto it = m.signs_by_width.find(width);
    if (it == m.signs_by_width.end()) return x;
    return ggml_mul(ctx, hadamard_blocks(ctx, m, x, width, n_tokens), it->second);
}

bool eval_step(const bonsai::Model& m,
               StateCache& cache,
               ggml_gallocr_t cpu_galloc,
               const std::vector<int32_t>& tokens,
               int n_past,
               std::vector<float>& out_logits,
               std::string& err) {
    const int n_tokens = static_cast<int>(tokens.size());
    const int n_kv = n_past + n_tokens;
    const auto& hp = m.hp;
    const float eps = hp.rms_norm_eps;

    struct ggml_init_params p = {
        /* .mem_size   = */ ggml_tensor_overhead() * kGraphNodes +
                            ggml_graph_overhead_custom(kGraphNodes, false),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    struct ggml_context* ctx = ggml_init(p);
    if (!ctx) {
        err = "ggml_init graph context failed";
        return false;
    }

    struct ggml_cgraph* gf = ggml_new_graph_custom(ctx, kGraphNodes, false);

    struct ggml_tensor* inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens);
    struct ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_pos);
    struct ggml_tensor* inp_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_tokens);
    ggml_set_input(inp_mask);

    struct ggml_tensor* cur = ggml_get_rows(ctx, m.token_embd, inp_tokens);
    cur = hadamard_inv(ctx, m, cur, hp.n_embd, n_tokens);

    for (int il = 0; il < hp.n_layers; ++il) {
        const auto& lw = m.layers[il];
        auto& ls = cache.layers[il];

        struct ggml_tensor* norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), lw.attn_norm);

        if (!lw.is_full_attn) {
            const int S = hp.ssm_state_size;
            const int H_qk = hp.ssm_group_count;
            const int H_v = hp.ssm_dt_rank;
            const int qk_dim = H_qk * S;
            const int v_dim = H_v * S;
            const int inner3 = 2 * qk_dim + v_dim;
            const int conv_keep = hp.ssm_conv_kernel - 1;

            struct ggml_tensor* qkv_in = hadamard_fwd(ctx, m, lw.attn_qkv, norm, hp.n_embd, n_tokens);
            struct ggml_tensor* gate_in = m.is_hadamard_weight(lw.attn_qkv) == m.is_hadamard_weight(lw.attn_gate)
                ? qkv_in
                : hadamard_fwd(ctx, m, lw.attn_gate, norm, hp.n_embd, n_tokens);
            struct ggml_tensor* qkv = ggml_mul_mat(ctx, lw.attn_qkv, qkv_in);
            struct ggml_tensor* gate = ggml_mul_mat(ctx, lw.attn_gate, gate_in);
            struct ggml_tensor* alpha = ggml_mul_mat(ctx, lw.ssm_alpha, norm);
            struct ggml_tensor* beta = ggml_sigmoid(ctx, ggml_mul_mat(ctx, lw.ssm_beta, norm));
            struct ggml_tensor* g = ggml_mul(
                ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, lw.ssm_dt_bias)), lw.ssm_a);

            struct ggml_tensor* qkv_t = ggml_cont(ctx, ggml_transpose(ctx, qkv));
            struct ggml_tensor* sx = ggml_concat(ctx, ls.conv_state, qkv_t, 0);
            struct ggml_tensor* next_conv = ggml_view_2d(
                ctx, sx, conv_keep, inner3, sx->nb[1],
                static_cast<size_t>(n_tokens) * sizeof(float));
            struct ggml_tensor* conv_store = ggml_cpy(ctx, next_conv, ls.conv_state);
            ggml_set_output(conv_store);
            ggml_build_forward_expand(gf, conv_store);

            struct ggml_tensor* conv_out = ggml_silu(ctx, ggml_ssm_conv(ctx, sx, lw.ssm_conv1d));
            struct ggml_tensor* q2 = ggml_cont(
                ctx, ggml_view_2d(ctx, conv_out, qk_dim, n_tokens, conv_out->nb[1], 0));
            struct ggml_tensor* k2 = ggml_cont(
                ctx, ggml_view_2d(ctx, conv_out, qk_dim, n_tokens, conv_out->nb[1],
                                  static_cast<size_t>(qk_dim) * sizeof(float)));
            struct ggml_tensor* v2 = ggml_cont(
                ctx, ggml_view_2d(ctx, conv_out, v_dim, n_tokens, conv_out->nb[1],
                                  static_cast<size_t>(2 * qk_dim) * sizeof(float)));

            struct ggml_tensor* q4 = ggml_l2_norm(ctx, ggml_reshape_4d(ctx, q2, S, H_qk, n_tokens, 1), eps);
            struct ggml_tensor* k4 = ggml_l2_norm(ctx, ggml_reshape_4d(ctx, k2, S, H_qk, n_tokens, 1), eps);
            struct ggml_tensor* v4 = ggml_reshape_4d(ctx, v2, S, H_v, n_tokens, 1);
            struct ggml_tensor* g4 = ggml_reshape_4d(ctx, ggml_cont(ctx, g), 1, H_v, n_tokens, 1);
            struct ggml_tensor* b4 = ggml_reshape_4d(ctx, ggml_cont(ctx, beta), 1, H_v, n_tokens, 1);

            struct ggml_tensor* gdn = ggml_gated_delta_net(ctx, q4, k4, v4, g4, b4, ls.ssm_state, 1);
            struct ggml_tensor* attn_out = ggml_cont(ctx, ggml_view_3d(
                ctx, gdn, S, H_v, n_tokens,
                static_cast<size_t>(S) * sizeof(float),
                static_cast<size_t>(S * H_v) * sizeof(float), 0));
            struct ggml_tensor* next_ssm = ggml_view_4d(
                ctx, gdn, S, S, H_v, 1,
                static_cast<size_t>(S) * sizeof(float),
                static_cast<size_t>(S * S) * sizeof(float),
                static_cast<size_t>(S * S * H_v) * sizeof(float),
                static_cast<size_t>(S * H_v * n_tokens) * sizeof(float));
            struct ggml_tensor* ssm_store = ggml_cpy(ctx, next_ssm, ls.ssm_state);
            ggml_set_output(ssm_store);
            ggml_build_forward_expand(gf, ssm_store);

            attn_out = ggml_mul(ctx, ggml_rms_norm(ctx, attn_out, eps), lw.ssm_norm);
            struct ggml_tensor* gate3 = ggml_silu(ctx, ggml_reshape_3d(ctx, gate, S, H_v, n_tokens));
            struct ggml_tensor* gated = ggml_cont(ctx, ggml_mul(ctx, attn_out, gate3));
            if (hp.gdn_v_grouped && H_v > H_qk && m.is_hadamard_weight(lw.ssm_out)) {
                const int rep = H_v / H_qk;
                struct ggml_tensor* x4 = ggml_reshape_4d(ctx, gated, S, H_qk, rep, n_tokens);
                gated = ggml_cont(ctx, ggml_permute(ctx, x4, 0, 2, 1, 3));
            }
            attn_out = ggml_reshape_2d(ctx, gated, v_dim, n_tokens);
            struct ggml_tensor* out_proj = ggml_mul_mat(
                ctx, lw.ssm_out, hadamard_fwd(ctx, m, lw.ssm_out, attn_out, v_dim, n_tokens));
            cur = ggml_add(ctx, cur, out_proj);
        } else {
            const int D = hp.head_k_dim;
            const int H = hp.n_head;
            const int Hkv = hp.n_head_kv;
            const int attn_dim = D * H;
            const int rope_type = (hp.arch == bonsai::Arch::Llama)
                ? GGML_ROPE_TYPE_NORMAL
                : GGML_ROPE_TYPE_NEOX;

            struct ggml_tensor* norm_rot = hadamard_fwd(ctx, m, lw.attn_q, norm, hp.n_embd, n_tokens);
            struct ggml_tensor* q = nullptr;
            struct ggml_tensor* q_gate = nullptr;
            if (hp.arch == bonsai::Arch::Qwen35) {
                struct ggml_tensor* q_full = ggml_reshape_3d(
                    ctx, ggml_mul_mat(ctx, lw.attn_q, norm_rot), D * 2, H, n_tokens);
                q = ggml_cont(
                    ctx, ggml_view_3d(ctx, q_full, D, H, n_tokens, q_full->nb[1], q_full->nb[2], 0));
                q_gate = ggml_sigmoid(ctx, ggml_cont(
                    ctx, ggml_view_3d(ctx, q_full, D, H, n_tokens, q_full->nb[1], q_full->nb[2],
                                      static_cast<size_t>(D) * sizeof(float))));
            } else {
                struct ggml_tensor* qp = ggml_mul_mat(ctx, lw.attn_q, norm_rot);
                if (lw.attn_q_bias) qp = ggml_add(ctx, qp, lw.attn_q_bias);
                q = ggml_reshape_3d(ctx, qp, D, H, n_tokens);
            }

            struct ggml_tensor* k_in = m.is_hadamard_weight(lw.attn_k) == m.is_hadamard_weight(lw.attn_q)
                ? norm_rot
                : hadamard_fwd(ctx, m, lw.attn_k, norm, hp.n_embd, n_tokens);
            struct ggml_tensor* kp = ggml_mul_mat(ctx, lw.attn_k, k_in);
            if (lw.attn_k_bias) kp = ggml_add(ctx, kp, lw.attn_k_bias);
            struct ggml_tensor* k = ggml_reshape_3d(ctx, kp, D, Hkv, n_tokens);

            struct ggml_tensor* v_in = m.is_hadamard_weight(lw.attn_v) == m.is_hadamard_weight(lw.attn_q)
                ? norm_rot
                : hadamard_fwd(ctx, m, lw.attn_v, norm, hp.n_embd, n_tokens);
            struct ggml_tensor* vp = ggml_mul_mat(ctx, lw.attn_v, v_in);
            if (lw.attn_v_bias) vp = ggml_add(ctx, vp, lw.attn_v_bias);
            struct ggml_tensor* v = ggml_reshape_3d(ctx, vp, D, Hkv, n_tokens);

            if (lw.attn_q_norm) {
                q = ggml_mul(ctx, ggml_rms_norm(ctx, q, eps), lw.attn_q_norm);
            }
            if (lw.attn_k_norm) {
                k = ggml_mul(ctx, ggml_rms_norm(ctx, k, eps), lw.attn_k_norm);
            }

            q = ggml_rope_ext(ctx, q, inp_pos, nullptr, hp.rope_dim, rope_type,
                              0, hp.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, inp_pos, nullptr, hp.rope_dim, rope_type,
                              0, hp.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            struct ggml_tensor* k_slot = ggml_view_3d(
                ctx, ls.k_cache, D, Hkv, n_tokens, ls.k_cache->nb[1], ls.k_cache->nb[2],
                static_cast<size_t>(n_past) * ls.k_cache->nb[2]);
            struct ggml_tensor* v_slot = ggml_view_3d(
                ctx, ls.v_cache, D, Hkv, n_tokens, ls.v_cache->nb[1], ls.v_cache->nb[2],
                static_cast<size_t>(n_past) * ls.v_cache->nb[2]);
            struct ggml_tensor* k_store = ggml_cpy(ctx, k, k_slot);
            struct ggml_tensor* v_store = ggml_cpy(ctx, v, v_slot);
            ggml_set_output(k_store);
            ggml_set_output(v_store);
            ggml_build_forward_expand(gf, k_store);
            ggml_build_forward_expand(gf, v_store);

            struct ggml_tensor* k_all = ggml_view_3d(
                ctx, ls.k_cache, D, Hkv, n_kv, ls.k_cache->nb[1], ls.k_cache->nb[2], 0);
            struct ggml_tensor* v_all = ggml_view_3d(
                ctx, ls.v_cache, D, Hkv, n_kv, ls.v_cache->nb[1], ls.v_cache->nb[2], 0);

            struct ggml_tensor* q_p = ggml_permute(ctx, q, 0, 2, 1, 3);     // [D, n_tokens, H]
            struct ggml_tensor* k_p = ggml_permute(ctx, k_all, 0, 2, 1, 3); // [D, n_kv, Hkv]
            struct ggml_tensor* kq = ggml_mul_mat(ctx, k_p, q_p);           // [n_kv, n_tokens, H]
            kq = ggml_soft_max_ext(ctx, kq, inp_mask, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f);

            struct ggml_tensor* v_t = ggml_cont(ctx, ggml_permute(ctx, v_all, 1, 2, 0, 3)); // [n_kv, D, Hkv]
            struct ggml_tensor* kqv = ggml_mul_mat(ctx, v_t, kq);                           // [D, n_tokens, H]
            struct ggml_tensor* attn_out = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3)); // [D, H, n_tokens]
            if (q_gate) {
                attn_out = ggml_cont(ctx, ggml_mul(ctx, attn_out, q_gate));
            }
            attn_out = ggml_reshape_2d(ctx, ggml_cont(ctx, attn_out), attn_dim, n_tokens);
            struct ggml_tensor* out_proj = ggml_mul_mat(
                ctx, lw.attn_output, hadamard_fwd(ctx, m, lw.attn_output, attn_out, attn_dim, n_tokens));
            cur = ggml_add(ctx, cur, out_proj);
        }

        // SwiGLU FFN
        struct ggml_tensor* ffn_norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), lw.post_attn_norm);
        struct ggml_tensor* ffn_rot = hadamard_fwd(ctx, m, lw.ffn_gate, ffn_norm, hp.n_embd, n_tokens);
        struct ggml_tensor* ffn_up_in = (m.is_hadamard_weight(lw.ffn_gate) == m.is_hadamard_weight(lw.ffn_up))
            ? ffn_rot
            : hadamard_fwd(ctx, m, lw.ffn_up, ffn_norm, hp.n_embd, n_tokens);
        struct ggml_tensor* ffn_g = ggml_silu(ctx, ggml_mul_mat(ctx, lw.ffn_gate, ffn_rot));
        struct ggml_tensor* ffn_u = ggml_mul_mat(ctx, lw.ffn_up, ffn_up_in);
        struct ggml_tensor* ffn_h = ggml_mul(ctx, ffn_g, ffn_u);
        struct ggml_tensor* ffn_out = ggml_mul_mat(
            ctx, lw.ffn_down, hadamard_fwd(ctx, m, lw.ffn_down, ffn_h, hp.n_ff, n_tokens));
        cur = ggml_add(ctx, cur, ffn_out);
    }

    struct ggml_tensor* last = ggml_view_1d(
        ctx, cur, hp.n_embd, static_cast<size_t>((n_tokens - 1) * hp.n_embd) * sizeof(float));
    struct ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, last, eps), m.output_norm);
    struct ggml_tensor* logits_in = hadamard_fwd(ctx, m, m.output_weight, out_norm, hp.n_embd, 1);
    struct ggml_tensor* logits = ggml_mul_mat(ctx, m.output_weight, logits_in);
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);

    bool ok = false;
    if (m.use_sched) {
        ggml_backend_sched_reset(m.sched);
        ok = ggml_backend_sched_alloc_graph(m.sched, gf);
    } else {
        ok = ggml_gallocr_alloc_graph(cpu_galloc, gf);
    }
    if (!ok) {
        ggml_free(ctx);
        err = "graph allocation failed";
        return false;
    }

    // Populate graph inputs
    ggml_backend_tensor_set(inp_tokens, tokens.data(), 0, tokens.size() * sizeof(int32_t));
    std::vector<int32_t> pos(n_tokens);
    for (int i = 0; i < n_tokens; ++i) pos[i] = n_past + i;
    ggml_backend_tensor_set(inp_pos, pos.data(), 0, pos.size() * sizeof(int32_t));

    std::vector<float> mask(static_cast<size_t>(n_kv) * n_tokens, 0.0f);
    for (int row = 0; row < n_tokens; ++row) {
        for (int col = n_past + row + 1; col < n_kv; ++col) {
            mask[static_cast<size_t>(row) * n_kv + col] = -std::numeric_limits<float>::infinity();
        }
    }
    ggml_backend_tensor_set(inp_mask, mask.data(), 0, mask.size() * sizeof(float));

    enum ggml_status st = m.use_sched
        ? ggml_backend_sched_graph_compute(m.sched, gf)
        : ggml_backend_graph_compute(m.backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        err = "graph compute failed";
        return false;
    }

    const int n_vocab = m.tokenizer.vocab_size();
    out_logits.resize(n_vocab);
    ggml_backend_tensor_get(logits, out_logits.data(), 0, out_logits.size() * sizeof(float));

    ggml_free(ctx);
    return true;
}

int32_t sample_token(std::vector<float>& logits,
                     const std::vector<int32_t>& recent,
                     float temperature,
                     std::mt19937& rng) {
    if (logits.empty()) return 0;
    if (temperature <= 0.0f) {
        return static_cast<int32_t>(
            std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    const size_t lookback = std::min<size_t>(recent.size(), 16);
    for (size_t i = recent.size() - lookback; i < recent.size(); ++i) {
        const int32_t tok = recent[i];
        if (tok >= 0 && static_cast<size_t>(tok) < logits.size()) {
            logits[tok] = (logits[tok] > 0.0f) ? (logits[tok] / 1.08f) : (logits[tok] * 1.08f);
        }
    }
    const float max_l = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    std::vector<double> probs(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        double p = std::exp((logits[i] - max_l) / temperature);
        probs[i] = p;
        sum += p;
    }
    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (acc >= r) return static_cast<int32_t>(i);
    }
    return static_cast<int32_t>(probs.size() - 1);
}

} // namespace

struct PrefixSlot {
    std::unique_ptr<StateCache> cache;
    uint64_t hash = 0;
    int n_past = 0;
    uint64_t last_used = 0;
    bool valid = false;
};

constexpr size_t kNumPrefixSlots = 4;

struct bonsai_ctx {
    std::unique_ptr<bonsai::Model> model;
    std::unique_ptr<StateCache> cache;
    PrefixSlot prefix_slots[kNumPrefixSlots];
    uint64_t tick = 0;
    int prefix_n_past = 0;
    ggml_gallocr_t cpu_galloc = nullptr;

    ~bonsai_ctx() {
        if (cpu_galloc) ggml_gallocr_free(cpu_galloc);
    }
};

static bool ensure_prefix_cache(bonsai_ctx* ctx,
                                const std::string& sys,
                                const std::vector<bonsai::ChatTurn>& turns,
                                std::string& err) {
    const uint64_t h = hash_prefix(sys, turns);
    ctx->tick += 1;
    for (auto& slot : ctx->prefix_slots) {
        if (slot.valid && slot.hash == h) {
            slot.last_used = ctx->tick;
            ctx->cache->copy_from(*slot.cache);
            ctx->prefix_n_past = slot.n_past;
            return true;
        }
    }

    auto prefix_tokens = ctx->model->tokenizer.format_chat_prefix(sys, turns);
    if (static_cast<int>(prefix_tokens.size()) + 64 > kMaxSeqLen) {
        err = "static prompt prefix exceeds max sequence length 1536";
        return false;
    }

    ctx->cache->reset();
    if (!prefix_tokens.empty()) {
        std::vector<float> dummy_logits;
        if (!eval_step(*ctx->model, *ctx->cache, ctx->cpu_galloc, prefix_tokens, 0, dummy_logits, err)) {
            return false;
        }
    }

    size_t target = 0;
    bool found_empty = false;
    for (size_t i = 0; i < kNumPrefixSlots; ++i) {
        if (!ctx->prefix_slots[i].valid) {
            target = i;
            found_empty = true;
            break;
        }
        if (ctx->prefix_slots[i].last_used < ctx->prefix_slots[target].last_used) {
            target = i;
        }
    }
    (void) found_empty;
    ctx->prefix_slots[target].cache->copy_from(*ctx->cache);
    ctx->prefix_slots[target].hash = h;
    ctx->prefix_slots[target].n_past = static_cast<int>(prefix_tokens.size());
    ctx->prefix_slots[target].last_used = ctx->tick;
    ctx->prefix_slots[target].valid = true;
    ctx->prefix_n_past = static_cast<int>(prefix_tokens.size());
    return true;
}

bonsai_ctx* bonsai_load(const char* gguf_path, char** out_error) {
    if (out_error) *out_error = nullptr;
    auto model = std::make_unique<bonsai::Model>();
    std::string err;
    if (!model->load(gguf_path, err)) {
        if (out_error) *out_error = dup_cstr(err);
        return nullptr;
    }

    auto cache = std::make_unique<StateCache>();
    if (!cache->init(*model)) {
        if (out_error) *out_error = dup_cstr("failed to allocate inference state cache");
        return nullptr;
    }

    auto* ctx = new (std::nothrow) bonsai_ctx();
    if (!ctx) {
        if (out_error) *out_error = dup_cstr("out of memory");
        return nullptr;
    }
    if (!model->use_sched) {
        ctx->cpu_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(model->backend));
    }
    ctx->model = std::move(model);
    ctx->cache = std::move(cache);
    for (size_t i = 0; i < kNumPrefixSlots; ++i) {
        ctx->prefix_slots[i].cache = std::make_unique<StateCache>();
        if (!ctx->prefix_slots[i].cache->init(*ctx->model)) {
            if (out_error) *out_error = dup_cstr("failed to allocate prefix state cache");
            delete ctx;
            return nullptr;
        }
    }
    return ctx;
}

void bonsai_free(bonsai_ctx* ctx) {
    delete ctx;
}

char* bonsai_generate_chat_fewshot(bonsai_ctx* ctx,
                                   const char* system_prompt,
                                   const bonsai_turn* examples,
                                   int n_examples,
                                   const char* user_prompt,
                                   int max_tokens,
                                   float temperature,
                                   double* out_prefill_ms,
                                   double* out_decode_ms,
                                   int* out_tokens,
                                   char** out_error) {
    if (out_error) *out_error = nullptr;
    if (out_prefill_ms) *out_prefill_ms = 0.0;
    if (out_decode_ms) *out_decode_ms = 0.0;
    if (out_tokens) *out_tokens = 0;

    if (!ctx || !ctx->model || !ctx->cache || !ctx->prefix_slots[0].cache) {
        if (out_error) *out_error = dup_cstr("bonsai_ctx is null");
        return nullptr;
    }

    const std::string sys = system_prompt ? system_prompt : "";
    const std::string usr = user_prompt ? user_prompt : "";
    const auto turns = convert_turns(examples, n_examples);
    auto suffix = ctx->model->tokenizer.format_chat_suffix(usr);
    const int limit = std::clamp(max_tokens > 0 ? max_tokens : 256, 1, 512);

    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    if (!ensure_prefix_cache(ctx, sys, turns, err)) {
        if (out_error) *out_error = dup_cstr(err);
        return nullptr;
    }

    if (ctx->prefix_n_past + static_cast<int>(suffix.size()) + limit > kMaxSeqLen) {
        if (out_error) *out_error = dup_cstr("prompt exceeds max sequence length 1536");
        return nullptr;
    }

    std::vector<float> logits;
    if (!eval_step(*ctx->model, *ctx->cache, ctx->cpu_galloc, suffix, ctx->prefix_n_past, logits, err)) {
        if (out_error) *out_error = dup_cstr(err);
        return nullptr;
    }
    auto t1 = std::chrono::steady_clock::now();
    if (out_prefill_ms) {
        *out_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    std::mt19937 rng(42);
    std::vector<int32_t> generated;
    int n_past = ctx->prefix_n_past + static_cast<int>(suffix.size());
    const int32_t eos = ctx->model->tokenizer.eos_id();
    const int32_t im_end = ctx->model->tokenizer.im_end_id();

    auto td0 = std::chrono::steady_clock::now();
    for (int step = 0; step < limit; ++step) {
        int32_t tok = sample_token(logits, generated, temperature, rng);
        if (tok == eos || tok == im_end) {
            break;
        }
        generated.push_back(tok);
        if (!eval_step(*ctx->model, *ctx->cache, ctx->cpu_galloc, {tok}, n_past, logits, err)) {
            if (out_error) *out_error = dup_cstr(err);
            return nullptr;
        }
        n_past += 1;
    }
    auto td1 = std::chrono::steady_clock::now();

    if (out_decode_ms) {
        *out_decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    }
    if (out_tokens) {
        *out_tokens = static_cast<int>(generated.size());
    }

    std::string text = ctx->model->tokenizer.decode_tokens(generated);
    return dup_cstr(text);
}

char* bonsai_generate_chat(bonsai_ctx* ctx,
                           const char* system_prompt,
                           const char* user_prompt,
                           int max_tokens,
                           float temperature,
                           double* out_prefill_ms,
                           double* out_decode_ms,
                           int* out_tokens,
                           char** out_error) {
    return bonsai_generate_chat_fewshot(
        ctx, system_prompt, nullptr, 0, user_prompt,
        max_tokens, temperature, out_prefill_ms, out_decode_ms, out_tokens, out_error);
}

int bonsai_warmup(bonsai_ctx* ctx,
                  const char* system_prompt,
                  const bonsai_turn* examples,
                  int n_examples,
                  char** out_error) {
    if (out_error) *out_error = nullptr;
    if (!ctx || !ctx->model || !ctx->cache || !ctx->prefix_slots[0].cache) {
        if (out_error) *out_error = dup_cstr("bonsai_ctx is null");
        return 1;
    }
    char* err = nullptr;
    char* out = bonsai_generate_chat_fewshot(
        ctx, system_prompt, examples, n_examples,
        "<asr>\n1) hello world\n2) hello world\n</asr>",
        2, 0.0f, nullptr, nullptr, nullptr, &err);
    if (!out) {
        if (out_error) *out_error = err;
        else std::free(err);
        return 2;
    }
    std::free(out);
    return 0;
}

void bonsai_free_string(char* s) {
    std::free(s);
}
