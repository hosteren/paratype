// Header values in a Parakeet model must be refused when it loads. Each case
// writes a metadata-only GGUF with one value changed and checks ModelLoader::load.
// Built on request (target parakeet-header-test) and run by scripts/sanitize-loader.sh.
#include "model_loader.hpp"
#include "transcription_json.hpp"
#include "ggml.h"
#include "gguf.h"

#include <clocale>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

static int failures = 0;

static bool loads(const std::function<void(gguf_context*)>& change) {
    gguf_context* g = gguf_init_empty();
    gguf_set_val_u32(g, "parakeet.encoder.d_model", 8);
    change(g);
    const std::string path = "parakeet-header-test.gguf";
    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    pk::ModelLoader ml;
    const bool ok = ml.load(path);
    std::remove(path.c_str());
    return ok;
}

static void expect(const char* name, bool want, const std::function<void(gguf_context*)>& change) {
    const bool got = loads(change);
    std::printf("%-44s %s\n", name, got == want ? "ok" : "FAILED");
    if (got != want) ++failures;
}

int main() {
    auto u32 = [](const char* key, uint32_t v) {
        return [=](gguf_context* g) { gguf_set_val_u32(g, key, v); };
    };
    auto i32s = [](const char* key, std::vector<int32_t> v) {
        return [=](gguf_context* g) { gguf_set_arr_data(g, key, GGUF_TYPE_INT32, v.data(), v.size()); };
    };
    expect("unchanged header", true, [](gguf_context*) {});
    expect("n_fft not a power of two", false, u32("parakeet.preprocessor.n_fft", 500));
    expect("n_fft far too large", false, u32("parakeet.preprocessor.n_fft", 1u << 30));
    expect("window longer than n_fft", false, u32("parakeet.preprocessor.win_length", 4096));
    expect("zero hop length", false, u32("parakeet.preprocessor.hop_length", 0));
    expect("absurd mel count", false, u32("parakeet.preprocessor.n_mels", 100000));
    expect("negative TDT duration", false, i32s("parakeet.tdt.durations", {0, -1, 2}));
    expect("no TDT duration moves forward", false, i32s("parakeet.tdt.durations", {0, 0}));
    expect("prompt value past the prompt count", false, [&](gguf_context* g) {
        gguf_set_val_bool(g, "parakeet.prompt.present", true);
        gguf_set_val_u32(g, "parakeet.prompt.num_prompts", 4);
        const char* keys[] = {"en"};
        gguf_set_arr_str(g, "parakeet.prompt.dictionary.keys", keys, 1);
        int32_t vals[] = {1000000};
        gguf_set_arr_data(g, "parakeet.prompt.dictionary.values", GGUF_TYPE_INT32, vals, 1);
    });
    expect("prompt keys and values differ in length", false, [&](gguf_context* g) {
        gguf_set_val_bool(g, "parakeet.prompt.present", true);
        gguf_set_val_u32(g, "parakeet.prompt.num_prompts", 4);
        const char* keys[] = {"en", "da"};
        gguf_set_arr_str(g, "parakeet.prompt.dictionary.keys", keys, 2);
        int32_t vals[] = {1};
        gguf_set_arr_data(g, "parakeet.prompt.dictionary.values", GGUF_TYPE_INT32, vals, 1);
    });
    // GTK switches the process to the user's locale. JSON has to keep its decimal point.
    const char* comma = nullptr;
    for (const char* name : {"da_DK.UTF-8", "de_DE.UTF-8", "fr_FR.UTF-8"}) {
        if (!comma) comma = std::setlocale(LC_NUMERIC, name);
    }
    std::string number;
    pk::append_json_float(number, 3, -0.0804f);
    std::printf("%-44s %s\n", comma ? "JSON numbers under a decimal comma" : "JSON numbers (no comma locale here)",
                number == "-0.080" ? "ok" : "FAILED");
    if (number != "-0.080") ++failures;

    std::printf("%d failed\n", failures);
    return failures == 0 ? 0 : 1;
}
