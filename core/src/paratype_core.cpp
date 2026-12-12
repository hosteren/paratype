#include "paratype_core.h"
#include "parakeet_capi.h"
#include "bonsai.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

struct paratype_engine {
    parakeet_ctx* ctx = nullptr;
};

namespace {

char* dup_cstr(const char* s) {
    if (!s) {
        return nullptr;
    }
    size_t len = std::strlen(s);
    char* out = static_cast<char*>(std::malloc(len + 1));
    if (out) {
        std::memcpy(out, s, len + 1);
    }
    return out;
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(now - start).count();
}

} // namespace

const char* paratype_core_version(void) {
    return "0.1.0-ggml";
}

paratype_engine_t* paratype_core_open(const char* gguf_path,
                                      double* out_load_ms,
                                      char** out_error) {
    if (out_error) {
        *out_error = nullptr;
    }
    if (out_load_ms) {
        *out_load_ms = 0.0;
    }
    if (!gguf_path || gguf_path[0] == '\0') {
        if (out_error) {
            *out_error = dup_cstr("gguf_path is empty");
        }
        return nullptr;
    }

#ifndef _WIN32
    // Work around NVIDIA Vulkan NV_coopmat2v producing blank outputs on
    // Parakeet FastConformer Q8_0 layers while keeping KHR_coopmat fast path.
    setenv("GGML_VK_DISABLE_COOPMAT2", "1", 0);
#if defined(GGML_USE_VULKAN) && !defined(GGML_USE_CUDA)
    // Parakeet FastConformer hits a GGML Vulkan blank-transcript bug on
    // longer real-world audio clips; CPU is ~150-370ms with 0 MB VRAM
    // while Ternary-Bonsai stays on Vulkan0 (~150 tok/s).
    setenv("PARAKEET_DEVICE", "cpu", 0);
#endif
#endif

    auto t0 = std::chrono::steady_clock::now();
    parakeet_ctx* ctx = parakeet_capi_load(gguf_path);
    double ms = elapsed_ms(t0);
    if (out_load_ms) {
        *out_load_ms = ms;
    }

    if (!ctx) {
        if (out_error) {
            *out_error = dup_cstr("failed to load GGUF model");
        }
        return nullptr;
    }

    auto* eng = new (std::nothrow) paratype_engine();
    if (!eng) {
        parakeet_capi_free(ctx);
        if (out_error) {
            *out_error = dup_cstr("out of memory");
        }
        return nullptr;
    }
    eng->ctx = ctx;
    return eng;
}

void paratype_core_close(paratype_engine_t* engine) {
    if (!engine) {
        return;
    }
    if (engine->ctx) {
        parakeet_capi_free(engine->ctx);
        engine->ctx = nullptr;
    }
    delete engine;
}

paratype_result_t paratype_core_transcribe_pcm(paratype_engine_t* engine,
                                               const float* samples,
                                               int n_samples,
                                               int sample_rate,
                                               const char* lang) {
    paratype_result_t res{nullptr, nullptr, 0.0, 1};
    if (!engine || !engine->ctx) {
        res.error = dup_cstr("engine handle is null");
        return res;
    }
    if (!samples || n_samples <= 0) {
        res.error = dup_cstr("PCM buffer is empty");
        return res;
    }

    auto t0 = std::chrono::steady_clock::now();
    char* text = parakeet_capi_transcribe_pcm_lang(
        engine->ctx, samples, n_samples, sample_rate, 0, lang);
    if (!text && lang && lang[0] != '\0') {
        text = parakeet_capi_transcribe_pcm_lang(
            engine->ctx, samples, n_samples, sample_rate, 0, nullptr);
    }
    res.transcribe_ms = elapsed_ms(t0);

    if (!text) {
        const char* err = parakeet_capi_last_error(engine->ctx);
        res.error = dup_cstr((err && err[0]) ? err : "transcription failed");
        res.code = 2;
        return res;
    }

    res.text = text;
    res.code = 0;
    return res;
}

paratype_result_t paratype_core_transcribe_pcm_nbest_json(paratype_engine_t* engine,
                                                          const float* samples,
                                                          int n_samples,
                                                          int sample_rate,
                                                          int beam_size,
                                                          int nbest,
                                                          const char* lang) {
    paratype_result_t res{nullptr, nullptr, 0.0, 1};
    if (!engine || !engine->ctx) {
        res.error = dup_cstr("engine handle is null");
        return res;
    }
    if (!samples || n_samples <= 0) {
        res.error = dup_cstr("PCM buffer is empty");
        return res;
    }
    if (beam_size < 1) beam_size = 6;
    if (nbest < 1) nbest = 3;
    if (nbest > beam_size) nbest = beam_size;

    auto t0 = std::chrono::steady_clock::now();
    char* json = parakeet_capi_transcribe_pcm_nbest_json(
        engine->ctx, samples, n_samples, sample_rate, beam_size, nbest, 1, lang);
    if (!json && lang && lang[0] != '\0') {
        json = parakeet_capi_transcribe_pcm_nbest_json(
            engine->ctx, samples, n_samples, sample_rate, beam_size, nbest, 1, nullptr);
    }
    res.transcribe_ms = elapsed_ms(t0);

    if (!json) {
        const char* err = parakeet_capi_last_error(engine->ctx);
        res.error = dup_cstr((err && err[0]) ? err : "nbest transcription failed");
        res.code = 2;
        return res;
    }

    res.text = json;
    res.code = 0;
    return res;
}

paratype_result_t paratype_core_transcribe_wav(paratype_engine_t* engine,
                                               const char* wav_path,
                                               const char* lang) {
    paratype_result_t res{nullptr, nullptr, 0.0, 1};
    if (!engine || !engine->ctx) {
        res.error = dup_cstr("engine handle is null");
        return res;
    }
    if (!wav_path || wav_path[0] == '\0') {
        res.error = dup_cstr("wav_path is empty");
        return res;
    }

    auto t0 = std::chrono::steady_clock::now();
    char* text = parakeet_capi_transcribe_path_lang(
        engine->ctx, wav_path, 0, lang);
    res.transcribe_ms = elapsed_ms(t0);

    if (!text) {
        const char* err = parakeet_capi_last_error(engine->ctx);
        res.error = dup_cstr((err && err[0]) ? err : "transcription failed");
        res.code = 2;
        return res;
    }

    res.text = text;
    res.code = 0;
    return res;
}

void paratype_core_free_string(char* s) {
    parakeet_capi_free_string(s);
}

void paratype_core_free_result(paratype_result_t* res) {
    if (!res) {
        return;
    }
    if (res->text) {
        parakeet_capi_free_string(res->text);
        res->text = nullptr;
    }
    if (res->error) {
        std::free(res->error);
        res->error = nullptr;
    }
}

struct paratype_flow {
    bonsai_ctx* ctx = nullptr;
};

paratype_flow_t* paratype_flow_open(const char* gguf_path,
                                    double* out_load_ms,
                                    char** out_error) {
    if (out_error) *out_error = nullptr;
    if (out_load_ms) *out_load_ms = 0.0;
    if (!gguf_path || gguf_path[0] == '\0') {
        if (out_error) *out_error = dup_cstr("gguf_path is empty");
        return nullptr;
    }
    auto t0 = std::chrono::steady_clock::now();
    char* b_err = nullptr;
    bonsai_ctx* ctx = bonsai_load(gguf_path, &b_err);
    if (out_load_ms) *out_load_ms = elapsed_ms(t0);
    if (!ctx) {
        if (out_error) *out_error = b_err ? b_err : dup_cstr("failed to load Flow GGUF");
        else bonsai_free_string(b_err);
        return nullptr;
    }
    auto* f = new (std::nothrow) paratype_flow();
    if (!f) {
        bonsai_free(ctx);
        if (out_error) *out_error = dup_cstr("out of memory");
        return nullptr;
    }
    f->ctx = ctx;
    return f;
}

void paratype_flow_close(paratype_flow_t* flow) {
    if (!flow) return;
    if (flow->ctx) {
        bonsai_free(flow->ctx);
        flow->ctx = nullptr;
    }
    delete flow;
}

paratype_result_t paratype_flow_clean_fewshot(paratype_flow_t* flow,
                                              const char* system_prompt,
                                              const paratype_flow_turn_t* examples,
                                              int n_examples,
                                              const char* raw_text,
                                              int max_tokens) {
    paratype_result_t res{nullptr, nullptr, 0.0, 1};
    if (!flow || !flow->ctx) {
        res.error = dup_cstr("flow handle is null");
        return res;
    }
    if (!raw_text || raw_text[0] == '\0') {
        res.text = dup_cstr("");
        res.code = 0;
        return res;
    }

    std::vector<bonsai_turn> b_turns;
    if (examples && n_examples > 0) {
        b_turns.resize(static_cast<size_t>(n_examples));
        for (int i = 0; i < n_examples; ++i) {
            b_turns[static_cast<size_t>(i)].user = examples[i].user;
            b_turns[static_cast<size_t>(i)].assistant = examples[i].assistant;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    char* b_err = nullptr;
    char* out = bonsai_generate_chat_fewshot(
        flow->ctx,
        system_prompt,
        b_turns.empty() ? nullptr : b_turns.data(),
        static_cast<int>(b_turns.size()),
        raw_text,
        max_tokens > 0 ? max_tokens : 256,
        0.0f,
        nullptr,
        nullptr,
        nullptr,
        &b_err);
    res.transcribe_ms = elapsed_ms(t0);
    if (!out) {
        res.error = b_err ? b_err : dup_cstr("flow inference failed");
        res.code = 2;
        return res;
    }
    res.text = out;
    res.code = 0;
    return res;
}

int paratype_flow_warmup(paratype_flow_t* flow,
                         const char* system_prompt,
                         const paratype_flow_turn_t* examples,
                         int n_examples,
                         char** out_error) {
    if (out_error) *out_error = nullptr;
    if (!flow || !flow->ctx) {
        if (out_error) *out_error = dup_cstr("flow handle is null");
        return 1;
    }
    std::vector<bonsai_turn> b_turns;
    if (examples && n_examples > 0) {
        b_turns.resize(static_cast<size_t>(n_examples));
        for (int i = 0; i < n_examples; ++i) {
            b_turns[static_cast<size_t>(i)].user = examples[i].user;
            b_turns[static_cast<size_t>(i)].assistant = examples[i].assistant;
        }
    }
    return bonsai_warmup(
        flow->ctx,
        system_prompt,
        b_turns.empty() ? nullptr : b_turns.data(),
        static_cast<int>(b_turns.size()),
        out_error);
}

paratype_result_t paratype_flow_clean(paratype_flow_t* flow,
                                      const char* system_prompt,
                                      const char* raw_text,
                                      int max_tokens) {
    return paratype_flow_clean_fewshot(
        flow, system_prompt, nullptr, 0, raw_text, max_tokens);
}
