#include "paratype_core.h"
#include "parakeet_capi.h"
#include "backend.hpp"
#include "audio_io.hpp"
#include "bonsai.h"
#include "transcription_json.hpp"
#include "whisper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <thread>
#include <vector>

enum class AsrBackend {
    Parakeet,
    Whisper,
};

struct paratype_engine {
    AsrBackend backend = AsrBackend::Parakeet;
    parakeet_ctx* ctx = nullptr;
    struct whisper_context* wctx = nullptr;
};

namespace {

std::atomic<int> g_whisper_beam_size{1};
std::atomic<float> g_whisper_temp_inc{0.0f};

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

void whisper_quiet_log(enum ggml_log_level level, const char* text, void* /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN ||
        std::getenv("PARATYPE_WHISPER_DEBUG") != nullptr) {
        // Messages can quote bytes from a model file (a tensor name, say): keep
        // control characters out of the user's terminal and logs.
        for (const char* p = text; *p; ++p) {
            const unsigned char c = (unsigned char)*p;
            std::fputc((c < 0x20 && c != '\n') || c == 0x7f ? '?' : c, stderr);
        }
    }
}

bool is_gguf_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    char magic[4] = {};
    in.read(magic, 4);
    return in.gcount() == 4 && magic[0] == 'G' && magic[1] == 'G' &&
           magic[2] == 'U' && magic[3] == 'F';
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string wrap_single_nbest_json(const std::string& text, int beam_size) {
    return std::string("{\"beam_size\":") + std::to_string(beam_size) +
           ",\"hypotheses\":[{\"text\":\"" + json_escape(text) +
           "\",\"score\":0.0,\"normalized_score\":0.0}]}";
}

// Parakeet (FastConformer + TDT) can decode a whole utterance as blank when the
// lead-in is (near) digital silence, which noise-suppressed and Bluetooth mics
// produce. A fixed-seed TPDF dither of ~1e-4 RMS (-80 dBFS) gives the mel
// front end a noise floor without audibly changing speech.
void dither_pcm(float* samples, int n_samples) {
    constexpr float kAmplitude = 2.45e-4f;
    uint32_t state = 0x9E3779B9u;
    auto uniform = [&state]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < n_samples; ++i) {
        const float a = uniform();
        samples[i] += (a - uniform()) * kAmplitude;
    }
}

std::vector<float> dithered_copy(const float* samples, int n_samples) {
    std::vector<float> out(samples, samples + n_samples);
    dither_pcm(out.data(), n_samples);
    return out;
}

std::string trim_ascii(std::string s) {
    auto not_space = [](unsigned char c) {
        return c != ' ' && c != '\t' && c != '\r' && c != '\n';
    };
    auto first = std::find_if(s.begin(), s.end(), not_space);
    if (first == s.end()) {
        return "";
    }
    auto last = std::find_if(s.rbegin(), s.rend(), not_space).base();
    return std::string(first, last);
}

bool transcribe_whisper_16k(struct whisper_context* wctx,
                            const float* samples,
                            int n_samples,
                            int sample_rate,
                            const char* lang,
                            const char* initial_prompt,
                            std::string& out_text,
                            std::string& out_err) {
    std::vector<float> buf;
    const float* pcm_ptr = samples;
    int pcm_len = n_samples;
    if (sample_rate > 0 && sample_rate != WHISPER_SAMPLE_RATE) {
        std::vector<float> raw(samples, samples + n_samples);
        buf = pk::resample_linear(raw, sample_rate, WHISPER_SAMPLE_RATE);
        if (buf.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            out_err = "resampled PCM buffer exceeds int range";
            return false;
        }
        pcm_ptr = buf.data();
        pcm_len = static_cast<int>(buf.size());
    }

    int pad_ms = 0;
    if (const char* pad_env = std::getenv("PARATYPE_WHISPER_PAD_MS")) {
        char* end = nullptr;
        const long parsed = std::strtol(pad_env, &end, 10);
        if (end != pad_env) {
            pad_ms = static_cast<int>(std::clamp(parsed, 0L, 2000L));
        }
    }
    std::vector<float> padded;
    if (pad_ms > 0) {
        const size_t lead_samples = static_cast<size_t>(pad_ms) * (WHISPER_SAMPLE_RATE / 1000);
        const size_t tail_samples = static_cast<size_t>(pad_ms + 100) * (WHISPER_SAMPLE_RATE / 1000);
        const size_t max_int = static_cast<size_t>(std::numeric_limits<int>::max());
        if (pcm_len < 0 || static_cast<size_t>(pcm_len) > max_int - lead_samples - tail_samples) {
            out_err = "padded PCM buffer exceeds int range";
            return false;
        }
        const size_t total = lead_samples + static_cast<size_t>(pcm_len) + tail_samples;
        padded.assign(total, 0.0f);
        std::copy(pcm_ptr, pcm_ptr + pcm_len, padded.begin() + static_cast<std::ptrdiff_t>(lead_samples));
        pcm_ptr = padded.data();
        pcm_len = static_cast<int>(total);
    }

    int beam_size = std::clamp(g_whisper_beam_size.load(std::memory_order_relaxed), 1, 10);
    if (const char* b_env = std::getenv("PARATYPE_WHISPER_BEAM_SIZE")) {
        const int parsed = std::atoi(b_env);
        if (parsed >= 1 && parsed <= 10) {
            beam_size = parsed;
        }
    }
    whisper_full_params wp = whisper_full_default_params(
        (beam_size <= 1) ? WHISPER_SAMPLING_GREEDY : WHISPER_SAMPLING_BEAM_SEARCH);
    if (beam_size <= 1) {
        wp.greedy.best_of = 1;
    } else {
        wp.beam_search.beam_size = beam_size;
    }
    wp.temperature_inc = std::max(0.0f, g_whisper_temp_inc.load(std::memory_order_relaxed));
    if (const char* ti_env = std::getenv("PARATYPE_WHISPER_TEMP_INC")) {
        wp.temperature_inc = std::strtof(ti_env, nullptr);
    }
    if (const char* ns_env = std::getenv("PARATYPE_WHISPER_NO_SPEECH_THOLD")) {
        wp.no_speech_thold = std::strtof(ns_env, nullptr);
    }
    if (const char* et_env = std::getenv("PARATYPE_WHISPER_ENTROPY_THOLD")) {
        wp.entropy_thold = std::strtof(et_env, nullptr);
    }
    wp.no_timestamps = true;
    wp.no_context = true;
    const char* ss_env = std::getenv("PARATYPE_WHISPER_SINGLE_SEGMENT");
    wp.single_segment = (ss_env && std::strcmp(ss_env, "1") == 0);
    wp.print_progress = false;
    wp.print_realtime = false;
    wp.print_special = false;
    wp.print_timestamps = false;
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    wp.n_threads = std::clamp(hw > 0 ? hw : 4, 1, 8);
    wp.detect_language = false;
    if (lang && lang[0] != '\0' && std::strcmp(lang, "auto") != 0) {
        wp.language = lang;
    } else {
        wp.language = "auto";
    }
    if (initial_prompt && initial_prompt[0] != '\0') {
        wp.initial_prompt = initial_prompt;
    }

    if (whisper_full(wctx, wp, pcm_ptr, pcm_len) != 0) {
        out_err = "whisper_full transcription failed";
        return false;
    }

    const int n_seg = whisper_full_n_segments(wctx);
    std::string combined;
    for (int i = 0; i < n_seg; ++i) {
        const char* seg = whisper_full_get_segment_text(wctx, i);
        if (!seg) {
            continue;
        }
        std::string piece = trim_ascii(seg);
        if (piece.empty()) {
            continue;
        }
        if (!combined.empty()) {
            combined.push_back(' ');
        }
        combined.append(piece);
    }
    out_text = trim_ascii(combined);
    return true;
}

} // namespace

void paratype_core_dither_pcm(float* samples, int n_samples) {
    if (samples && n_samples > 0) {
        dither_pcm(samples, n_samples);
    }
}

const char* paratype_core_version(void) {
    return "0.1.0-ggml";
}

const char* paratype_core_engine_backend(const paratype_engine_t* engine) {
    if (!engine) {
        return "unknown";
    }
    return (engine->backend == AsrBackend::Whisper) ? "whisper" : "parakeet";
}

void paratype_core_set_whisper_params(int beam_size, float temperature_inc) {
    g_whisper_beam_size.store(std::clamp(beam_size, 1, 10), std::memory_order_relaxed);
    g_whisper_temp_inc.store(std::clamp(temperature_inc, 0.0f, 1.0f), std::memory_order_relaxed);
}

paratype_engine_t* paratype_core_open(const char* gguf_path,
                                      double* out_load_ms,
                                      char** out_error) try {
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
    // while Whisper and Ternary-Bonsai stay on Vulkan0.
    setenv("PARAKEET_DEVICE", "cpu", 0);
#endif
#endif

    auto t0 = std::chrono::steady_clock::now();
    if (is_gguf_file(gguf_path)) {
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
        eng->backend = AsrBackend::Parakeet;
        eng->ctx = ctx;
        return eng;
    }

    whisper_log_set(whisper_quiet_log, nullptr);
    whisper_context_params cparams = whisper_context_default_params();
    const char* wdev = std::getenv("PARATYPE_WHISPER_DEVICE");
    const bool allow_gpu = !(wdev && std::strcmp(wdev, "cpu") == 0);
    const char* fa_env = std::getenv("PARATYPE_WHISPER_FLASH_ATTN");
    const bool use_fa = !(fa_env && std::strcmp(fa_env, "0") == 0);
    cparams.use_gpu = allow_gpu;
    cparams.flash_attn = use_fa;

    struct whisper_context* wctx = whisper_init_from_file_with_params(gguf_path, cparams);
    if (!wctx && cparams.use_gpu) {
        cparams.use_gpu = false;
        cparams.flash_attn = false;
        wctx = whisper_init_from_file_with_params(gguf_path, cparams);
    }
    double ms = elapsed_ms(t0);
    if (out_load_ms) {
        *out_load_ms = ms;
    }
    if (!wctx) {
        if (out_error) {
            *out_error = dup_cstr("failed to load Whisper GGML model");
        }
        return nullptr;
    }
    auto* eng = new (std::nothrow) paratype_engine();
    if (!eng) {
        whisper_free(wctx);
        if (out_error) {
            *out_error = dup_cstr("out of memory");
        }
        return nullptr;
    }
    eng->backend = AsrBackend::Whisper;
    eng->wctx = wctx;
    return eng;
} catch (const std::exception& e) {
    if (out_error) *out_error = dup_cstr(e.what());
    return nullptr;
} catch (...) {
    if (out_error) *out_error = dup_cstr("unknown C++ error while loading the model");
    return nullptr;
}

void paratype_core_close(paratype_engine_t* engine) {
    if (!engine) {
        return;
    }
    if (engine->ctx) {
        parakeet_capi_free(engine->ctx);
        engine->ctx = nullptr;
    }
    if (engine->wctx) {
        whisper_free(engine->wctx);
        engine->wctx = nullptr;
    }
    delete engine;
}

paratype_result_t paratype_core_transcribe_pcm_prompt(paratype_engine_t* engine,
                                                      const float* samples,
                                                      int n_samples,
                                                      int sample_rate,
                                                      const char* lang,
                                                      const char* initial_prompt) try {
    paratype_result_t res{nullptr, nullptr, 0.0, 1};
    if (!engine || (!engine->ctx && !engine->wctx)) {
        res.error = dup_cstr("engine handle is null");
        return res;
    }
    if (!samples || n_samples <= 0) {
        res.error = dup_cstr("PCM buffer is empty");
        return res;
    }

    auto t0 = std::chrono::steady_clock::now();
    if (engine->backend == AsrBackend::Whisper) {
        std::string text;
        std::string err;
        if (!transcribe_whisper_16k(
                engine->wctx, samples, n_samples, sample_rate, lang, initial_prompt, text, err)) {
            res.transcribe_ms = elapsed_ms(t0);
            res.error = dup_cstr(err.c_str());
            res.code = 2;
            return res;
        }
        res.transcribe_ms = elapsed_ms(t0);
        res.text = dup_cstr(text.c_str());
        res.code = 0;
        return res;
    }

    const std::vector<float> pcm = dithered_copy(samples, n_samples);
    samples = pcm.data();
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
} catch (const std::exception& e) {
    return paratype_result_t{nullptr, dup_cstr(e.what()), 0.0, 3};
} catch (...) {
    return paratype_result_t{nullptr, dup_cstr("unknown C++ error"), 0.0, 3};
}

paratype_result_t paratype_core_transcribe_pcm(paratype_engine_t* engine,
                                               const float* samples,
                                               int n_samples,
                                               int sample_rate,
                                               const char* lang) {
    return paratype_core_transcribe_pcm_prompt(
        engine, samples, n_samples, sample_rate, lang, nullptr);
}

paratype_result_t paratype_core_transcribe_pcm_preview(paratype_engine_t* engine,
                                                       const float* samples,
                                                       int n_samples,
                                                       int sample_rate,
                                                       const char* lang,
                                                       const int* cancel) {
    if (cancel && __atomic_load_n(cancel, __ATOMIC_RELAXED) != 0) {
        return paratype_result_t{nullptr, dup_cstr("cancelled"), 0.0, 4};
    }
    const pk::CancelScope scope(cancel);
    return paratype_core_transcribe_pcm(engine, samples, n_samples, sample_rate, lang);
}

paratype_result_t paratype_core_transcribe_pcm_nbest_prompt_json(paratype_engine_t* engine,
                                                                 const float* samples,
                                                                 int n_samples,
                                                                 int sample_rate,
                                                                 int beam_size,
                                                                 int nbest,
                                                                 const char* lang,
                                                                 const char* initial_prompt) try {
    paratype_result_t res{nullptr, nullptr, 0.0, 1};
    if (!engine || (!engine->ctx && !engine->wctx)) {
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
    if (engine->backend == AsrBackend::Whisper) {
        std::string text;
        std::string err;
        if (!transcribe_whisper_16k(
                engine->wctx, samples, n_samples, sample_rate, lang, initial_prompt, text, err)) {
            res.transcribe_ms = elapsed_ms(t0);
            res.error = dup_cstr(err.c_str());
            res.code = 2;
            return res;
        }
        res.transcribe_ms = elapsed_ms(t0);
        res.text = dup_cstr(wrap_single_nbest_json(text, 5).c_str());
        res.code = 0;
        return res;
    }

    const std::vector<float> pcm = dithered_copy(samples, n_samples);
    samples = pcm.data();
    char* json = parakeet_capi_transcribe_pcm_nbest_json(
        engine->ctx, samples, n_samples, sample_rate, beam_size, nbest, 1, lang);
    if (!json && lang && lang[0] != '\0') {
        json = parakeet_capi_transcribe_pcm_nbest_json(
            engine->ctx, samples, n_samples, sample_rate, beam_size, nbest, 1, nullptr);
    }
    if (!json) {
        // Fallback for non-TDT models (e.g. RNN-T Ekko v1 Tiny) without double encoding.
        char* greedy = parakeet_capi_transcribe_pcm_lang(
            engine->ctx, samples, n_samples, sample_rate, 0, lang);
        if (!greedy && lang && lang[0] != '\0') {
            greedy = parakeet_capi_transcribe_pcm_lang(
                engine->ctx, samples, n_samples, sample_rate, 0, nullptr);
        }
        if (greedy) {
            std::string wrapped = wrap_single_nbest_json(greedy, 1);
            parakeet_capi_free_string(greedy);
            res.transcribe_ms = elapsed_ms(t0);
            res.text = dup_cstr(wrapped.c_str());
            res.code = 0;
            return res;
        }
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
} catch (const std::exception& e) {
    return paratype_result_t{nullptr, dup_cstr(e.what()), 0.0, 3};
} catch (...) {
    return paratype_result_t{nullptr, dup_cstr("unknown C++ error"), 0.0, 3};
}

paratype_result_t paratype_core_transcribe_pcm_nbest_json(paratype_engine_t* engine,
                                                          const float* samples,
                                                          int n_samples,
                                                          int sample_rate,
                                                          int beam_size,
                                                          int nbest,
                                                          const char* lang) {
    return paratype_core_transcribe_pcm_nbest_prompt_json(
        engine, samples, n_samples, sample_rate, beam_size, nbest, lang, nullptr);
}

paratype_result_t paratype_core_transcribe_pcm_words_json(paratype_engine_t* engine,
                                                          const float* samples,
                                                          int n_samples,
                                                          int sample_rate,
                                                          const char* lang,
                                                          const char* initial_prompt) try {
    paratype_result_t res{nullptr, nullptr, 0.0, 1};
    if (!engine || (!engine->ctx && !engine->wctx)) {
        res.error = dup_cstr("engine handle is null");
        return res;
    }
    if (!samples || n_samples <= 0) {
        res.error = dup_cstr("PCM buffer is empty");
        return res;
    }

    auto t0 = std::chrono::steady_clock::now();
    if (engine->backend == AsrBackend::Whisper) {
        std::string text;
        std::string err;
        if (!transcribe_whisper_16k(
                engine->wctx, samples, n_samples, sample_rate, lang, initial_prompt, text, err)) {
            res.transcribe_ms = elapsed_ms(t0);
            res.error = dup_cstr(err.c_str());
            res.code = 2;
            return res;
        }
        const int n_seg = whisper_full_n_segments(engine->wctx);
        const whisper_token eot = whisper_token_eot(engine->wctx);
        std::string words_json;
        words_json.reserve(text.size() * 4 + 32);
        std::string cur_word;
        float cur_min_p = 1.0f;
        bool has_word = false;
        auto flush_word = [&]() {
            if (cur_word.empty()) {
                return;
            }
            if (has_word) {
                words_json.push_back(',');
            }
            words_json += "{\"w\":\"";
            words_json += json_escape(cur_word);
            words_json += "\",\"conf\":";
            const float safe_p = std::isfinite(cur_min_p) ? std::clamp(cur_min_p, 0.0f, 1.0f) : 0.0f;
            pk::append_json_float(words_json, 4, safe_p);
            words_json.push_back('}');
            has_word = true;
            cur_word.clear();
            cur_min_p = 1.0f;
        };
        for (int s = 0; s < n_seg; ++s) {
            const int n_tok = whisper_full_n_tokens(engine->wctx, s);
            for (int t = 0; t < n_tok; ++t) {
                const whisper_token_data data = whisper_full_get_token_data(engine->wctx, s, t);
                if (data.id >= eot) {
                    continue;
                }
                const char* raw_tok = whisper_full_get_token_text(engine->wctx, s, t);
                if (!raw_tok) {
                    continue;
                }
                const float prob = std::clamp(data.p, 0.0f, 1.0f);
                for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw_tok); *p; ++p) {
                    if (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
                        flush_word();
                    } else {
                        cur_word.push_back(static_cast<char>(*p));
                        cur_min_p = std::min(cur_min_p, prob);
                    }
                }
            }
            flush_word();
        }
        std::string payload = std::string("{\"text\":\"") + json_escape(text) +
                              "\",\"words\":[" + words_json + "]}";
        res.transcribe_ms = elapsed_ms(t0);
        res.text = dup_cstr(payload.c_str());
        res.code = 0;
        return res;
    }

    const std::vector<float> pcm = dithered_copy(samples, n_samples);
    const int n_clips = 1;
    const int lengths[1] = {n_samples};
    char* arr_json = parakeet_capi_transcribe_pcm_batch_json_lang(
        engine->ctx, pcm.data(), lengths, n_clips, sample_rate, 0, lang);
    if (!arr_json && lang && lang[0] != '\0') {
        arr_json = parakeet_capi_transcribe_pcm_batch_json_lang(
            engine->ctx, pcm.data(), lengths, n_clips, sample_rate, 0, nullptr);
    }
    if (arr_json) {
        std::string trimmed = trim_ascii(arr_json);
        parakeet_capi_free_string(arr_json);
        // Unwrap the single-element JSON array `[ {...} ]` into `{...}`.
        if (trimmed.size() >= 2 && trimmed.front() == '[' && trimmed.back() == ']') {
            trimmed = trim_ascii(trimmed.substr(1, trimmed.size() - 2));
        }
        res.transcribe_ms = elapsed_ms(t0);
        res.text = dup_cstr(trimmed.c_str());
        res.code = 0;
        return res;
    }

    // Fallback for Parakeet models that do not emit batch word JSON.
    char* text = parakeet_capi_transcribe_pcm_lang(
        engine->ctx, pcm.data(), n_samples, sample_rate, 0, lang);
    if (!text && lang && lang[0] != '\0') {
        text = parakeet_capi_transcribe_pcm_lang(
            engine->ctx, pcm.data(), n_samples, sample_rate, 0, nullptr);
    }
    res.transcribe_ms = elapsed_ms(t0);
    if (!text) {
        const char* err = parakeet_capi_last_error(engine->ctx);
        res.error = dup_cstr((err && err[0]) ? err : "words transcription failed");
        res.code = 2;
        return res;
    }
    std::string payload = std::string("{\"text\":\"") + json_escape(text) + "\",\"words\":[]}";
    parakeet_capi_free_string(text);
    res.text = dup_cstr(payload.c_str());
    res.code = 0;
    return res;
} catch (const std::exception& e) {
    return paratype_result_t{nullptr, dup_cstr(e.what()), 0.0, 3};
} catch (...) {
    return paratype_result_t{nullptr, dup_cstr("unknown C++ error"), 0.0, 3};
}

paratype_result_t paratype_core_transcribe_wav(paratype_engine_t* engine,
                                               const char* wav_path,
                                               const char* lang) try {
    paratype_result_t res{nullptr, nullptr, 0.0, 1};
    if (!engine || (!engine->ctx && !engine->wctx)) {
        res.error = dup_cstr("engine handle is null");
        return res;
    }
    if (!wav_path || wav_path[0] == '\0') {
        res.error = dup_cstr("wav_path is empty");
        return res;
    }

    pk::Audio audio;
    if (!pk::load_audio_16k_mono(wav_path, audio)) {
        res.error = dup_cstr("failed to load WAV file");
        res.code = 2;
        return res;
    }
    return paratype_core_transcribe_pcm(engine,
                                        audio.samples.data(),
                                        static_cast<int>(audio.samples.size()),
                                        audio.sample_rate,
                                        lang);
} catch (const std::exception& e) {
    return paratype_result_t{nullptr, dup_cstr(e.what()), 0.0, 3};
} catch (...) {
    return paratype_result_t{nullptr, dup_cstr("unknown C++ error"), 0.0, 3};
}

struct paratype_stream {
    parakeet_stream* inner = nullptr;
};

int paratype_core_supports_streaming(const paratype_engine_t* engine) try {
    if (!engine || engine->backend != AsrBackend::Parakeet || !engine->ctx) {
        return 0;
    }
    parakeet_stream* probe = parakeet_capi_stream_begin_lang(engine->ctx, nullptr);
    if (!probe) {
        return 0;
    }
    parakeet_capi_stream_free(probe);
    return 1;
} catch (...) {
    return 0;
}

paratype_stream_t* paratype_core_stream_open(paratype_engine_t* engine,
                                             const char* lang,
                                             char** out_error) try {
    if (out_error) {
        *out_error = nullptr;
    }
    if (!engine || engine->backend != AsrBackend::Parakeet || !engine->ctx) {
        if (out_error) {
            *out_error = dup_cstr("loaded model does not support incremental streaming");
        }
        return nullptr;
    }
    const char* target_lang = (lang && lang[0] != '\0') ? lang : nullptr;
    parakeet_stream* inner = parakeet_capi_stream_begin_lang(engine->ctx, target_lang);
    if (!inner) {
        if (out_error) {
            const char* msg = parakeet_capi_last_error(engine->ctx);
            *out_error = dup_cstr((msg && msg[0] != '\0') ? msg : "streaming unsupported for this model");
        }
        return nullptr;
    }
    auto* wrap = new (std::nothrow) paratype_stream_t{};
    if (!wrap) {
        parakeet_capi_stream_free(inner);
        if (out_error) {
            *out_error = dup_cstr("out of memory");
        }
        return nullptr;
    }
    wrap->inner = inner;
    return wrap;
} catch (const std::exception& e) {
    if (out_error) {
        *out_error = dup_cstr(e.what());
    }
    return nullptr;
} catch (...) {
    if (out_error) {
        *out_error = dup_cstr("unknown C++ error");
    }
    return nullptr;
}

paratype_result_t paratype_core_stream_feed(paratype_stream_t* stream,
                                            const float* samples,
                                            int n_samples,
                                            int sample_rate,
                                            int* out_events) try {
    if (out_events) {
        *out_events = 0;
    }
    paratype_result_t res{nullptr, nullptr, 0.0, 1};
    if (!stream || !stream->inner) {
        res.error = dup_cstr("stream handle is null");
        return res;
    }
    if (!samples || n_samples <= 0) {
        res.text = dup_cstr("");
        res.code = 0;
        return res;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> buf = dithered_copy(samples, n_samples);
    if (sample_rate > 0 && sample_rate != 16000) {
        buf = pk::resample_linear(buf, sample_rate, 16000);
    }
    if (buf.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        res.error = dup_cstr("resampled stream buffer exceeds int range");
        res.code = 2;
        return res;
    }
    int ev = 0;
    char* text = parakeet_capi_stream_feed(stream->inner, buf.data(), static_cast<int>(buf.size()), &ev);
    res.transcribe_ms = elapsed_ms(t0);
    if (!text) {
        res.error = dup_cstr("stream feed failed");
        res.code = 2;
        return res;
    }
    if (out_events) {
        *out_events = ev;
    }
    res.text = text;
    res.code = 0;
    return res;
} catch (const std::exception& e) {
    return paratype_result_t{nullptr, dup_cstr(e.what()), 0.0, 3};
} catch (...) {
    return paratype_result_t{nullptr, dup_cstr("unknown C++ error"), 0.0, 3};
}

paratype_result_t paratype_core_stream_finalize(paratype_stream_t* stream) try {
    paratype_result_t res{nullptr, nullptr, 0.0, 1};
    if (!stream || !stream->inner) {
        res.error = dup_cstr("stream handle is null");
        return res;
    }
    auto t0 = std::chrono::steady_clock::now();
    char* text = parakeet_capi_stream_finalize(stream->inner);
    res.transcribe_ms = elapsed_ms(t0);
    if (!text) {
        res.error = dup_cstr("stream finalize failed");
        res.code = 2;
        return res;
    }
    res.text = text;
    res.code = 0;
    return res;
} catch (const std::exception& e) {
    return paratype_result_t{nullptr, dup_cstr(e.what()), 0.0, 3};
} catch (...) {
    return paratype_result_t{nullptr, dup_cstr("unknown C++ error"), 0.0, 3};
}

void paratype_core_stream_close(paratype_stream_t* stream) {
    if (!stream) {
        return;
    }
    if (stream->inner) {
        parakeet_capi_stream_free(stream->inner);
        stream->inner = nullptr;
    }
    delete stream;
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
                                    char** out_error) try {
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
} catch (const std::exception& e) {
    if (out_error) *out_error = dup_cstr(e.what());
    return nullptr;
} catch (...) {
    if (out_error) *out_error = dup_cstr("unknown C++ error while loading the model");
    return nullptr;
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
                                              int max_tokens) try {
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
} catch (const std::exception& e) {
    return paratype_result_t{nullptr, dup_cstr(e.what()), 0.0, 3};
} catch (...) {
    return paratype_result_t{nullptr, dup_cstr("unknown C++ error"), 0.0, 3};
}

int paratype_flow_warmup(paratype_flow_t* flow,
                         const char* system_prompt,
                         const paratype_flow_turn_t* examples,
                         int n_examples,
                         char** out_error) try {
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
} catch (const std::exception& e) {
    if (out_error) *out_error = dup_cstr(e.what());
    return 3;
} catch (...) {
    if (out_error) *out_error = dup_cstr("unknown C++ error");
    return 3;
}

paratype_result_t paratype_flow_clean(paratype_flow_t* flow,
                                      const char* system_prompt,
                                      const char* raw_text,
                                      int max_tokens) {
    return paratype_flow_clean_fewshot(
        flow, system_prompt, nullptr, 0, raw_text, max_tokens);
}
