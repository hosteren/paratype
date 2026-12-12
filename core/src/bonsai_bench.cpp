#include "bonsai.h"

#include <chrono>
#include <cstdio>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <bonsai.gguf> <messy dictation text> [system_prompt]\n", argv[0]);
        return 2;
    }

    const char* model_path = argv[1];
    const char* user_text = argv[2];
    const char* sys_prompt = (argc >= 4 && argv[3][0] != '\0') ? argv[3]
        : "Clean up dictated speech: remove filler words (like um, uh, ah, eh, alltså, liksom) "
          "and false starts, apply speaker self-corrections (keep only the corrected wording), and "
          "fix capitalization and punctuation. Keep the exact meaning, technical terms, and "
          "original language—never translate. Output ONLY the final cleaned text without quotes or "
          "commentary.";

    char* err = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    bonsai_ctx* ctx = bonsai_load(model_path, &err);
    double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    if (!ctx) {
        std::fprintf(stderr, "Load failed: %s\n", err ? err : "unknown error");
        bonsai_free_string(err);
        return 1;
    }

    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int tokens = 0;
    char* out = bonsai_generate_chat(
        ctx, sys_prompt, user_text, 128, 0.0f,
        &prefill_ms, &decode_ms, &tokens, &err);
    if (!out) {
        std::fprintf(stderr, "Inference failed: %s\n", err ? err : "unknown error");
        bonsai_free_string(err);
        bonsai_free(ctx);
        return 1;
    }

    double tok_s = (decode_ms > 0.0) ? (tokens * 1000.0 / decode_ms) : 0.0;
    std::printf("load_ms=%.1f prefill_ms=%.1f decode_ms=%.1f tokens=%d tok_per_s=%.1f\n",
                load_ms, prefill_ms, decode_ms, tokens, tok_s);
    std::printf("output=%s\n", out);

    bonsai_free_string(out);
    bonsai_free(ctx);
    return 0;
}
