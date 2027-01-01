#ifndef PARATYPE_CORE_H
#define PARATYPE_CORE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct paratype_engine paratype_engine_t;

typedef struct paratype_result {
    char* text;
    char* error;
    double transcribe_ms;
    int code; /* 0 = ok, non-zero = error */
} paratype_result_t;

/* Human-readable version and build info. Static string; do not free. */
const char* paratype_core_version(void);

/* Add a fixed-seed ~-80 dBFS noise floor in place. Applied internally to all
   Parakeet input; exposed for tests. */
void paratype_core_dither_pcm(float* samples, int n_samples);

/* Load a GGUF Parakeet model into an opaque engine handle. Returns NULL on error. */
paratype_engine_t* paratype_core_open(const char* gguf_path,
                                      double* out_load_ms,
                                      char** out_error);

/* Release an engine loaded via paratype_core_open. Safe on NULL. */
void paratype_core_close(paratype_engine_t* engine);

/* Returns "parakeet", "whisper", or "unknown". Static string; do not free. */
const char* paratype_core_engine_backend(const paratype_engine_t* engine);

/* Configure runtime Whisper decoding defaults (`beam_size` 1..=10, `temperature_inc` >= 0.0).
   Environment variables PARATYPE_WHISPER_BEAM_SIZE / PARATYPE_WHISPER_TEMP_INC override if set. */
void paratype_core_set_whisper_params(int beam_size, float temperature_inc);

/* Transcribe mono float32 PCM samples (resampled internally if sample_rate != 16000).
   `lang` may be NULL or "" for auto / default, or e.g. "en", "da", "de".
   Always release returned buffers via paratype_core_free_result. */
paratype_result_t paratype_core_transcribe_pcm(paratype_engine_t* engine,
                                               const float* samples,
                                               int n_samples,
                                               int sample_rate,
                                               const char* lang);

/* Like paratype_core_transcribe_pcm, for text that is only shown while someone speaks.
   Set `*cancel` to non-zero from any thread to stop it early with an error, so that the
   real transcription does not have to wait. Only Parakeet models on the CPU stop early. */
paratype_result_t paratype_core_transcribe_pcm_preview(paratype_engine_t* engine,
                                                       const float* samples,
                                                       int n_samples,
                                                       int sample_rate,
                                                       const char* lang,
                                                       const int* cancel);

/* Transcribe mono float32 PCM samples with an optional initial prompt / hotwords
   (used by Whisper backend; ignored on Parakeet). */
paratype_result_t paratype_core_transcribe_pcm_prompt(paratype_engine_t* engine,
                                                      const float* samples,
                                                      int n_samples,
                                                      int sample_rate,
                                                      const char* lang,
                                                      const char* initial_prompt);

/* Transcribe mono float32 PCM samples and return N-best ranked hypotheses JSON.
   `beam_size >= nbest >= 1`. Always release via paratype_core_free_result. */
paratype_result_t paratype_core_transcribe_pcm_nbest_json(paratype_engine_t* engine,
                                                          const float* samples,
                                                          int n_samples,
                                                          int sample_rate,
                                                          int beam_size,
                                                          int nbest,
                                                          const char* lang);

/* Same as paratype_core_transcribe_pcm_nbest_json, plus optional initial_prompt hotwords. */
paratype_result_t paratype_core_transcribe_pcm_nbest_prompt_json(paratype_engine_t* engine,
                                                                 const float* samples,
                                                                 int n_samples,
                                                                 int sample_rate,
                                                                 int beam_size,
                                                                 int nbest,
                                                                 const char* lang,
                                                                 const char* initial_prompt);

/* Transcribe mono float32 PCM samples and return word-level confidence JSON:
   {"text":"...","words":[{"w":"...","conf":0.9123}, ...]}.
   Always release via paratype_core_free_result. */
paratype_result_t paratype_core_transcribe_pcm_words_json(paratype_engine_t* engine,
                                                          const float* samples,
                                                          int n_samples,
                                                          int sample_rate,
                                                          const char* lang,
                                                          const char* initial_prompt);

/* Transcribe a WAV file directly from disk. Release via paratype_core_free_result. */
paratype_result_t paratype_core_transcribe_wav(paratype_engine_t* engine,
                                               const char* wav_path,
                                               const char* lang);

/* Cache-aware streaming API (supported by streaming Parakeet/Nemotron RNN-T models
   such as parakeet_realtime_eou_120m-v1). Non-streaming models return 0 / error cleanly. */
#define PARATYPE_STREAM_EVENT_EOU 1
#define PARATYPE_STREAM_EVENT_EOB 2

typedef struct paratype_stream paratype_stream_t;

/* Returns 1 if the loaded engine supports incremental cache-aware streaming, 0 otherwise. */
int paratype_core_supports_streaming(const paratype_engine_t* engine);

/* Open a streaming session borrowing `engine` (engine must outlive the stream). */
paratype_stream_t* paratype_core_stream_open(paratype_engine_t* engine,
                                             const char* lang,
                                             char** out_error);

/* Feed mono float32 PCM (resampled to 16 kHz if needed). Sets `*out_events` bitmask
   (PARATYPE_STREAM_EVENT_EOU | PARATYPE_STREAM_EVENT_EOB) when non-NULL. */
paratype_result_t paratype_core_stream_feed(paratype_stream_t* stream,
                                            const float* samples,
                                            int n_samples,
                                            int sample_rate,
                                            int* out_events);

/* Flush trailing audio and return any remaining finalized text. */
paratype_result_t paratype_core_stream_finalize(paratype_stream_t* stream);

/* Release a streaming session opened via paratype_core_stream_open. Safe on NULL. */
void paratype_core_stream_close(paratype_stream_t* stream);

/* Free strings allocated inside paratype_result_t or out_error. Safe on NULL. */
void paratype_core_free_string(char* s);
void paratype_core_free_result(paratype_result_t* res);

typedef struct paratype_flow paratype_flow_t;

typedef struct paratype_flow_turn {
    const char* user;
    const char* assistant;
} paratype_flow_turn_t;

/* Load an in-process Ternary-Bonsai GGUF Flow cleanup model. Returns NULL on error. */
paratype_flow_t* paratype_flow_open(const char* gguf_path,
                                    double* out_load_ms,
                                    char** out_error);

/* Release a Flow engine loaded via paratype_flow_open. Safe on NULL. */
void paratype_flow_close(paratype_flow_t* flow);

/* Run local Flow cleanup generation. Always free result with paratype_core_free_result. */
paratype_result_t paratype_flow_clean(paratype_flow_t* flow,
                                      const char* system_prompt,
                                      const char* raw_text,
                                      int max_tokens);

/* Run local Flow cleanup generation with multi-turn few-shot examples and prefix cache. */
paratype_result_t paratype_flow_clean_fewshot(paratype_flow_t* flow,
                                              const char* system_prompt,
                                              const paratype_flow_turn_t* examples,
                                              int n_examples,
                                              const char* raw_text,
                                              int max_tokens);

/* Prefill and snapshot the static Flow prompt prefix and compile shaders. */
int paratype_flow_warmup(paratype_flow_t* flow,
                         const char* system_prompt,
                         const paratype_flow_turn_t* examples,
                         int n_examples,
                         char** out_error);

#ifdef __cplusplus
}
#endif

#endif /* PARATYPE_CORE_H */
