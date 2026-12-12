#include "paratype_core.h"

#include <cstdio>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <audio.wav> [lang]\n", argv[0]);
        return 2;
    }
    const char* model_path = argv[1];
    const char* wav_path = argv[2];
    const char* lang = (argc >= 4) ? argv[3] : "";

    double load_ms = 0.0;
    char* err = nullptr;
    paratype_engine_t* engine = paratype_core_open(model_path, &load_ms, &err);
    if (!engine) {
        std::fprintf(stderr, "Failed to open model (%s): %s\n",
                     model_path, err ? err : "unknown error");
        paratype_core_free_string(err);
        return 1;
    }

    paratype_result_t res = paratype_core_transcribe_wav(engine, wav_path, lang);
    if (res.code != 0) {
        std::fprintf(stderr, "Transcription failed: %s\n",
                     res.error ? res.error : "unknown error");
        paratype_core_free_result(&res);
        paratype_core_close(engine);
        return 1;
    }

    std::printf("core_version=%s load_ms=%.1f transcribe_ms=%.1f\n",
                paratype_core_version(), load_ms, res.transcribe_ms);
    std::printf("transcript=%s\n", res.text ? res.text : "");

    paratype_core_free_result(&res);
    paratype_core_close(engine);
    return 0;
}
