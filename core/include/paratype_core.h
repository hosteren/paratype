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

/* Load a GGUF Parakeet model into an opaque engine handle. Returns NULL on error. */
paratype_engine_t* paratype_core_open(const char* gguf_path,
                                      double* out_load_ms,
                                      char** out_error);

/* Release an engine loaded via paratype_core_open. Safe on NULL. */
void paratype_core_close(paratype_engine_t* engine);

/* Transcribe mono float32 PCM samples (resampled internally if sample_rate != 16000).
   `lang` may be NULL or "" for auto / default, or e.g. "en", "sv", "de".
   Always release returned buffers via paratype_core_free_result. */
paratype_result_t paratype_core_transcribe_pcm(paratype_engine_t* engine,
                                               const float* samples,
                                               int n_samples,
                                               int sample_rate,
                                               const char* lang);

/* Transcribe a WAV file directly from disk. Release via paratype_core_free_result. */
paratype_result_t paratype_core_transcribe_wav(paratype_engine_t* engine,
                                               const char* wav_path,
                                               const char* lang);

/* Free strings allocated inside paratype_result_t or out_error. Safe on NULL. */
void paratype_core_free_string(char* s);
void paratype_core_free_result(paratype_result_t* res);

typedef struct paratype_flow paratype_flow_t;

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

#ifdef __cplusplus
}
#endif

#endif /* PARATYPE_CORE_H */
