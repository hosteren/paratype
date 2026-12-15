#include "model_loader.hpp"
#include "common.hpp"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <cstring>
#include <vector>
#include <utility>
#include <stdexcept>
namespace pk {

int PromptCfg::resolve_index_or_throw(const std::string& target_lang) const {
    const std::string lang = target_lang.empty() ? default_lang : target_lang;
    int idx = lang_to_index(lang);
    if (idx < 0) {
        std::string sample;
        for (size_t i = 0; i < dict_keys.size() && i < 8; ++i)
            sample += (i ? ", " : "") + dict_keys[i];
        throw std::runtime_error("parakeet: unknown target_lang '" + lang +
                                 "'. Valid examples: " + sample + ", ...");
    }
    return idx;
}

static uint32_t kv_u32(gguf_context* g, const char* k, uint32_t d=0){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : (uint32_t)gguf_get_val_u32(g,id);
}
static int32_t kv_i32(gguf_context* g, const char* k, int32_t d=0){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : gguf_get_val_i32(g,id);
}
static std::vector<int32_t> kv_i32_arr(gguf_context* g, const char* k){
    std::vector<int32_t> out;
    int64_t id = gguf_find_key(g,k);
    if(id>=0 && gguf_get_arr_type(g,id)==GGUF_TYPE_INT32){
        size_t n = gguf_get_arr_n(g,id);
        const int32_t* a = (const int32_t*)gguf_get_arr_data(g,id);
        out.assign(a, a+n);
    }
    return out;
}
static std::vector<std::string> kv_str_arr(gguf_context* g, const char* k){
    std::vector<std::string> out;
    int64_t id = gguf_find_key(g,k);
    if(id>=0 && gguf_get_arr_type(g,id)==GGUF_TYPE_STRING){
        size_t n = gguf_get_arr_n(g,id);
        out.resize(n);
        for(size_t i=0;i<n;++i) out[i] = gguf_get_arr_str(g,id,i);
    }
    return out;
}
static float kv_f32(gguf_context* g, const char* k, float d=0){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : gguf_get_val_f32(g,id);
}
static bool kv_bool(gguf_context* g, const char* k, bool d=false){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : gguf_get_val_bool(g,id);
}
static std::string kv_str(gguf_context* g, const char* k, const std::string& d=""){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : std::string(gguf_get_val_str(g,id));
}
ModelLoader::~ModelLoader(){
    // Free the weight buffer BEFORE the contexts. For the CPU path it is a
    // from_ptr buffer (free_buffer == NULL) that does NOT own its memory
    // (ctx_ does); for the device path it OWNS the device buffer. The device
    // upload path releases ctx_ as soon as the upload completes.
    if(weights_buf_) ggml_backend_buffer_free(weights_buf_);
    if(device_ctx_) ggml_free(device_ctx_);
    if(gguf_) gguf_free(gguf_); if(ctx_) ggml_free(ctx_);
}
bool ModelLoader::realize_weights(ggml_backend_t backend){
    if(weights_buf_) return true;                       // idempotent
    if(!backend || !ctx_){ PK_LOG("realize_weights: null backend/ctx"); return false; }

    if (ggml_backend_is_cpu(backend)) {
        // Fast path: borrow the host ctx memory directly (no copy).
        // The GGUF is loaded with no_alloc=false, so every tensor's data lives
        // in one contiguous ctx mem_buffer. Wrap that exact memory as a CPU
        // backend buffer (zero-copy: ggml_backend_cpu_buffer_from_ptr borrows
        // the ptr) and point every tensor's ->buffer at it, so graphs can
        // reference the loader tensors DIRECTLY as leaves (the gallocr treats
        // data!=NULL tensors as already-allocated and never copies them;
        // reshapes/views resolve at build time). Eliminates per-call recopy.
        void*  base = ggml_get_mem_buffer(ctx_);
        size_t size = ggml_get_mem_size(ctx_);
        weights_buf_ = ggml_backend_cpu_buffer_from_ptr(base, size);
        if(!weights_buf_){ PK_LOG("realize_weights: buffer_from_ptr failed"); return false; }
        for(auto& kv : tensors_) kv.second->buffer = weights_buf_;
        return true;
    }

    // Device path (CUDA/Metal/Vulkan/...): weights must live in a backend buffer.
    // ctx_ was created no_alloc=false (host-resident data), which
    // ggml_backend_alloc_ctx_tensors rejects (it asserts the ctx is no_alloc).
    // So mirror every weight into a no_alloc=true ctx, allocate THAT on the
    // backend, upload each tensor's bytes from the host source, and repoint the
    // name->tensor map at the device tensors. The host context is only a staging
    // allocation and can be released after all uploads complete.
    const size_t n = tensors_.size();
    struct ggml_init_params dp = {
        /*.mem_size  =*/ ggml_tensor_overhead() * (n + 8),
        /*.mem_buffer=*/ nullptr,
        /*.no_alloc  =*/ true,
    };
    device_ctx_ = ggml_init(dp);
    if(!device_ctx_){ PK_LOG("realize_weights: device ctx init failed"); return false; }

    std::vector<std::pair<ggml_tensor*, const void*>> ups; ups.reserve(n);
    std::unordered_map<std::string, ggml_tensor*> devmap; devmap.reserve(n);
    for (auto& kv : tensors_) {
        ggml_tensor* s = kv.second;
        ggml_tensor* d = ggml_new_tensor(device_ctx_, s->type, GGML_MAX_DIMS, s->ne);
        ggml_set_name(d, kv.first.c_str());
        devmap.emplace(kv.first, d);
        ups.emplace_back(d, s->data);   // host source (valid in ctx_ mem buffer)
    }
    weights_buf_ = ggml_backend_alloc_ctx_tensors(device_ctx_, backend);
    if(!weights_buf_){ PK_LOG("realize_weights: alloc_ctx_tensors failed"); return false; }
    for (auto& pr : ups)
        ggml_backend_tensor_set(pr.first, pr.second, 0, ggml_nbytes(pr.first));
    tensors_.swap(devmap);   // graphs now reference the device-resident tensors

    // The device tensors and their backend buffer own everything needed for
    // inference. Keeping the no_alloc=false loader context alive retained a
    // second full copy of every model weight (notably ~708 MiB for the 0.6B Q5_K
    // model) for the lifetime of the process.
    ggml_free(ctx_);
    ctx_ = nullptr;
    return true;
}
bool ModelLoader::load(const std::string& path){
    struct gguf_init_params p{ /*no_alloc*/false, /*ctx*/&ctx_ };
    gguf_ = gguf_init_from_file(path.c_str(), p);
    if(!gguf_){ PK_LOG("gguf open failed: %s", path.c_str()); return false; }

    std::string arch = kv_str(gguf_, "stt.parakeet.head_kind");
    if (arch.empty()) arch = kv_str(gguf_, "parakeet.arch");
    if (arch.empty() || arch == "tdt") arch = "tdt";
    cfg_.arch = arch;

    cfg_.feat_in     = kv_u32(gguf_, "stt.frontend.num_mels", kv_u32(gguf_, "parakeet.encoder.feat_in", 128));
    cfg_.d_model     = kv_u32(gguf_, "stt.parakeet.encoder.d_model", kv_u32(gguf_, "parakeet.encoder.d_model", 1024));
    cfg_.n_layers    = kv_u32(gguf_, "stt.parakeet.encoder.n_layers", kv_u32(gguf_, "parakeet.encoder.n_layers", 24));
    cfg_.n_heads     = kv_u32(gguf_, "stt.parakeet.encoder.n_heads", kv_u32(gguf_, "parakeet.encoder.n_heads", 8));
    cfg_.ff_dim      = kv_u32(gguf_, "stt.parakeet.encoder.d_ff", kv_u32(gguf_, "parakeet.encoder.ff_dim", 4096));
    cfg_.conv_kernel = kv_u32(gguf_, "stt.parakeet.encoder.conv_kernel", kv_u32(gguf_, "parakeet.encoder.conv_kernel", 9));
    cfg_.conv_norm_type = kv_str(gguf_, "stt.parakeet.encoder.conv_norm_type", kv_str(gguf_, "parakeet.encoder.conv_norm_type", "batch_norm"));
    cfg_.subsampling_factor = kv_u32(gguf_, "stt.parakeet.encoder.subsampling_factor", kv_u32(gguf_, "parakeet.encoder.subsampling_factor", 8));
    cfg_.subsampling_conv_channels = kv_u32(gguf_, "stt.parakeet.encoder.subsampling_channels", kv_u32(gguf_, "parakeet.encoder.subsampling_conv_channels", 256));
    cfg_.xscaling    = kv_bool(gguf_, "stt.parakeet.encoder.xscaling", kv_bool(gguf_, "parakeet.encoder.xscaling", false));
    cfg_.pos_emb_max_len = kv_u32(gguf_, "stt.parakeet.encoder.pos_emb_max_len", kv_u32(gguf_, "parakeet.encoder.pos_emb_max_len", 5000));
    cfg_.att_context_left  = kv_i32(gguf_, "stt.parakeet.encoder.att_context_left", kv_i32(gguf_, "parakeet.encoder.att_context_left", -1));
    cfg_.att_context_right = kv_i32(gguf_, "stt.parakeet.encoder.att_context_right", kv_i32(gguf_, "parakeet.encoder.att_context_right", -1));
    cfg_.att_context_style = kv_str(gguf_, "stt.parakeet.encoder.att_context_style", kv_str(gguf_, "parakeet.encoder.att_context_style", "regular"));
    cfg_.causal_downsampling = kv_bool(gguf_, "stt.parakeet.encoder.causal_downsampling", kv_bool(gguf_, "parakeet.encoder.causal_downsampling", false));
    cfg_.conv_causal = kv_bool(gguf_, "stt.parakeet.encoder.conv_causal", kv_bool(gguf_, "parakeet.encoder.conv_causal", false));
    cfg_.use_bias = kv_bool(gguf_, "stt.parakeet.encoder.use_bias", kv_bool(gguf_, "parakeet.encoder.use_bias", false));

    cfg_.prompt.present = kv_bool(gguf_, "parakeet.prompt.present", false);
    if(cfg_.prompt.present){
        cfg_.prompt.num_prompts  = kv_u32(gguf_, "parakeet.prompt.num_prompts", 0);
        cfg_.prompt.default_lang = kv_str(gguf_, "parakeet.prompt.default_lang", "");
        cfg_.prompt.dict_keys = kv_str_arr(gguf_, "parakeet.prompt.dictionary.keys");
        cfg_.prompt.dict_vals = kv_i32_arr(gguf_, "parakeet.prompt.dictionary.values");
    }
    if(cfg_.att_context_style != "regular"){
        StreamingCfg& s = cfg_.streaming;
        s.chunk_size = kv_i32_arr(gguf_, "parakeet.streaming.chunk_size");
        s.shift_size = kv_i32_arr(gguf_, "parakeet.streaming.shift_size");
        s.pre_encode_cache_size = kv_i32_arr(gguf_, "parakeet.streaming.pre_encode_cache_size");
        s.cache_drop_size = kv_i32(gguf_, "parakeet.streaming.cache_drop_size", 0);
        s.last_channel_cache_size = kv_i32(gguf_, "parakeet.streaming.last_channel_cache_size", 0);
        s.valid_out_len = kv_i32(gguf_, "parakeet.streaming.valid_out_len", 0);
        s.drop_extra_pre_encoded = kv_i32(gguf_, "parakeet.streaming.drop_extra_pre_encoded", 0);
        s.present = true;
    }
    cfg_.sample_rate = kv_u32(gguf_, "stt.frontend.sample_rate", kv_u32(gguf_, "parakeet.preprocessor.sample_rate", 16000));
    cfg_.n_mels      = kv_u32(gguf_, "stt.frontend.num_mels", kv_u32(gguf_, "parakeet.preprocessor.n_mels", 128));
    cfg_.n_fft       = kv_u32(gguf_, "stt.frontend.n_fft", kv_u32(gguf_, "parakeet.preprocessor.n_fft", 512));
    cfg_.win_length  = kv_u32(gguf_, "stt.frontend.win_length", kv_u32(gguf_, "parakeet.preprocessor.win_length", 400));
    cfg_.hop_length  = kv_u32(gguf_, "stt.frontend.hop_length", kv_u32(gguf_, "parakeet.preprocessor.hop_length", 160));
    cfg_.preemph     = kv_f32(gguf_, "stt.frontend.pre_emphasis", kv_f32(gguf_, "parakeet.preprocessor.preemph", 0.97f));
    cfg_.mag_power   = kv_f32(gguf_, "parakeet.preprocessor.mag_power", 2.0f);
    cfg_.normalize   = kv_str(gguf_, "stt.frontend.normalize", kv_str(gguf_, "parakeet.preprocessor.normalize", "per_feature"));
    cfg_.log_zero_guard = kv_f32(gguf_, "parakeet.preprocessor.log_zero_guard", 0.0f);

    cfg_.pred_hidden = kv_u32(gguf_, "stt.parakeet.predictor.hidden", kv_u32(gguf_, "parakeet.decoder.pred_hidden", 640));
    cfg_.pred_rnn_layers = kv_u32(gguf_, "stt.parakeet.predictor.n_layers", kv_u32(gguf_, "parakeet.decoder.pred_rnn_layers", 2));
    cfg_.joint_hidden = kv_u32(gguf_, "stt.parakeet.joint.hidden", kv_u32(gguf_, "parakeet.joint.joint_hidden", 640));
    cfg_.joint_activation = kv_str(gguf_, "stt.parakeet.joint.activation", kv_str(gguf_, "parakeet.joint.activation", "relu"));
    cfg_.max_symbols = kv_u32(gguf_, "stt.parakeet.tdt.max_symbols", kv_u32(gguf_, "parakeet.decoding.max_symbols", 10));
    cfg_.vocab_size  = kv_u32(gguf_, "stt.parakeet.predictor.vocab", kv_u32(gguf_, "parakeet.vocab_size", 8193));
    cfg_.blank_id    = kv_u32(gguf_, "tokenizer.ggml.blank_token_id", kv_u32(gguf_, "parakeet.blank_id", 8192));

    // durations array
    {
        int64_t id = gguf_find_key(gguf_, "stt.parakeet.tdt.durations");
        if (id < 0) id = gguf_find_key(gguf_, "parakeet.tdt.durations");
        if (id >= 0 && gguf_get_arr_type(gguf_, id) == GGUF_TYPE_INT32) {
            size_t n = gguf_get_arr_n(gguf_, id);
            const int32_t* a = (const int32_t*)gguf_get_arr_data(gguf_, id);
            cfg_.tdt_durations.assign(a, a + n);
        } else {
            cfg_.tdt_durations = {0, 1, 2, 3, 4};
        }
    }

    // tokenizer pieces
    {
        int64_t id = gguf_find_key(gguf_, "tokenizer.ggml.tokens");
        if (id < 0) id = gguf_find_key(gguf_, "parakeet.tokenizer.pieces");
        if (id >= 0 && gguf_get_arr_type(gguf_, id) == GGUF_TYPE_STRING) {
            size_t n = gguf_get_arr_n(gguf_, id);
            cfg_.tokenizer_pieces.resize(n);
            for (size_t i = 0; i < n; ++i)
                cfg_.tokenizer_pieces[i] = gguf_get_arr_str(gguf_, id, i);
            cfg_.vocab_size = (uint32_t)(n > 0 ? n - 1 : 0);
            cfg_.blank_id = (uint32_t)(n > 0 ? n - 1 : 0);
        }
    }

    // tensors
    const int64_t nt = gguf_get_n_tensors(gguf_);
    for(int64_t i=0;i<nt;++i){ const char* nm = gguf_get_tensor_name(gguf_,i);
        ggml_tensor* t = ggml_get_tensor(ctx_, nm); if(t) tensors_[nm]=t; }
    return cfg_.d_model>0 && cfg_.vocab_size>0 && header_is_sane();
}

// Header values come from the model file and size buffers later, so they are
// checked here with real tests (an assert() is compiled out of the release build).
bool ModelLoader::header_is_sane() const {
    auto bad = [](const char* what) { PK_LOG("rejecting model: %s", what); return false; };
    const ParakeetConfig& c = cfg_;
    const auto pow2 = [](uint32_t v) { return v != 0 && (v & (v - 1)) == 0; };
    if (!pow2(c.n_fft) || c.n_fft < 16 || c.n_fft > 16384) return bad("n_fft must be a power of two from 16 to 16384");
    if (c.win_length < 1 || c.win_length > c.n_fft) return bad("win_length must be from 1 to n_fft");
    if (c.hop_length < 1 || c.hop_length > c.n_fft) return bad("hop_length must be from 1 to n_fft");
    if (c.n_mels < 1 || c.n_mels > 1024) return bad("n_mels must be from 1 to 1024");
    if (c.sample_rate < 1000 || c.sample_rate > 384000) return bad("sample_rate is out of range");
    if (c.vocab_size > (1u << 20)) return bad("vocab_size is out of range");
    bool advances = false;
    for (int32_t d : c.tdt_durations) {
        if (d < 0 || d > (1 << 16)) return bad("a TDT duration is negative or too large");
        advances = advances || d > 0;
    }
    if (!c.tdt_durations.empty() && !advances) return bad("no TDT duration moves forward");
    if (c.prompt.present) {
        if (c.prompt.num_prompts < 1 || c.prompt.num_prompts > 4096) return bad("num_prompts is out of range");
        if (c.prompt.dict_keys.size() != c.prompt.dict_vals.size()) return bad("prompt dictionary keys and values differ in length");
        for (int32_t v : c.prompt.dict_vals)
            if (v < 0 || (uint32_t)v >= c.prompt.num_prompts) return bad("a prompt dictionary value is out of range");
    }
    return true;
}

ggml_tensor* ModelLoader::tensor(const std::string& n) const {
    auto it = tensors_.find(n);
    if (it != tensors_.end()) return it->second;

    // Alias mappings
    // 1. Pre-encode conv mapping
    if (n.rfind("encoder.pre_encode.", 0) == 0) {
        std::string mapped = "enc.pre_encode." + n.substr(19);
        it = tensors_.find(mapped);
        if (it != tensors_.end()) return it->second;
    }
    // 2. Encoder blocks mapping
    if (n.rfind("encoder.layers.", 0) == 0) {
        size_t dot_pos = n.find('.', 15);
        if (dot_pos != std::string::npos) {
            std::string layer_num = n.substr(15, dot_pos - 15);
            std::string rest = n.substr(dot_pos + 1);

            std::string prefix = "enc.blocks." + layer_num + ".";
            std::string mapped;
            if (rest.rfind("norm_feed_forward1.", 0) == 0) {
                mapped = prefix + "norm_ff1." + rest.substr(19);
            } else if (rest.rfind("norm_self_att.", 0) == 0) {
                mapped = prefix + "norm_attn." + rest.substr(14);
            } else if (rest.rfind("norm_conv.", 0) == 0) {
                mapped = prefix + "norm_conv." + rest.substr(10);
            } else if (rest.rfind("norm_feed_forward2.", 0) == 0) {
                mapped = prefix + "norm_ff2." + rest.substr(19);
            } else if (rest.rfind("norm_out.", 0) == 0) {
                mapped = prefix + "norm_out." + rest.substr(9);
            } else if (rest.rfind("feed_forward1.", 0) == 0) {
                mapped = prefix + "ff1." + rest.substr(14);
            } else if (rest.rfind("feed_forward2.", 0) == 0) {
                mapped = prefix + "ff2." + rest.substr(14);
            } else if (rest.rfind("self_attn.", 0) == 0) {
                mapped = prefix + "attn." + rest.substr(10);
            } else if (rest.rfind("conv.pointwise_conv1.", 0) == 0) {
                mapped = prefix + "conv.pointwise1." + rest.substr(21);
            } else if (rest.rfind("conv.depthwise_conv.", 0) == 0) {
                mapped = prefix + "conv.depthwise." + rest.substr(20);
            } else if (rest.rfind("conv.batch_norm.", 0) == 0) {
                mapped = prefix + "conv.bn." + rest.substr(16);
            } else if (rest.rfind("conv.pointwise_conv2.", 0) == 0) {
                mapped = prefix + "conv.pointwise2." + rest.substr(21);
            } else {
                mapped = prefix + rest;
            }
            it = tensors_.find(mapped);
            if (it != tensors_.end()) return it->second;
        }
    }
    // 3. Decoder / Predictor mapping
    if (n == "decoder.prediction.embed.weight" || n == "decoder.embed.weight" || n == "pred.embed.weight") {
        it = tensors_.find("pred.embed.weight");
        if (it != tensors_.end()) return it->second;
    }
    if (n.find("weight_ih") != std::string::npos || n.find("w_ih") != std::string::npos || n.find(".Wx") != std::string::npos) {
        for (int l = 0; l < 4; ++l) {
            std::string target = "_l" + std::to_string(l);
            std::string dot_target = "." + std::to_string(l) + ".";
            if (n.find(target) != std::string::npos || n.find(dot_target) != std::string::npos || n.find(std::to_string(l)) != std::string::npos) {
                it = tensors_.find("pred.lstm." + std::to_string(l) + ".Wx");
                if (it != tensors_.end()) return it->second;
            }
        }
    }
    if (n.find("weight_hh") != std::string::npos || n.find("w_hh") != std::string::npos || n.find(".Wh") != std::string::npos) {
        for (int l = 0; l < 4; ++l) {
            std::string target = "_l" + std::to_string(l);
            std::string dot_target = "." + std::to_string(l) + ".";
            if (n.find(target) != std::string::npos || n.find(dot_target) != std::string::npos || n.find(std::to_string(l)) != std::string::npos) {
                it = tensors_.find("pred.lstm." + std::to_string(l) + ".Wh");
                if (it != tensors_.end()) return it->second;
            }
        }
    }
    if (n.find("bias_ih") != std::string::npos) {
        for (int l = 0; l < 4; ++l) {
            std::string target = "_l" + std::to_string(l);
            std::string dot_target = "." + std::to_string(l) + ".";
            if (n.find(target) != std::string::npos || n.find(dot_target) != std::string::npos || n.find(std::to_string(l)) != std::string::npos) {
                it = tensors_.find("pred.lstm." + std::to_string(l) + ".bias");
                if (it != tensors_.end()) return it->second;
            }
        }
    }
    if (n.find("bias_hh") != std::string::npos) {
        return nullptr; // combined in bias_ih (pred.lstm.X.bias)
    }

    // 4. Joint network mapping
    if (n == "joint.joint_net.2.weight" || n == "joint.out.weight") {
        it = tensors_.find("joint.out.weight");
        if (it != tensors_.end()) return it->second;
    }
    if (n == "joint.joint_net.2.bias" || n == "joint.out.bias") {
        it = tensors_.find("joint.out.bias");
        if (it != tensors_.end()) return it->second;
    }

    return nullptr;
}
}
