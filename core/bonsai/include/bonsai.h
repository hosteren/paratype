#ifndef PARATYPE_BONSAI_H
#define PARATYPE_BONSAI_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bonsai_ctx bonsai_ctx;

typedef struct bonsai_turn {
    const char* user;
    const char* assistant;
} bonsai_turn;

/* Load a Qwen3.5 / Ternary-Bonsai GGUF model.
   Selects Vulkan0/CUDA0 by default unless BONSAI_DEVICE=cpu is set.
   Returns NULL and populates *out_error (free with bonsai_free_string) on failure. */
bonsai_ctx* bonsai_load(const char* gguf_path, char** out_error);

/* Free a loaded Bonsai context. Safe on NULL. */
void bonsai_free(bonsai_ctx* ctx);

/* Generate a non-thinking ChatML completion.
   Returns malloc'd UTF-8 text (free with bonsai_free_string) or NULL on error. */
char* bonsai_generate_chat(bonsai_ctx* ctx,
                           const char* system_prompt,
                           const char* user_prompt,
                           int max_tokens,
                           float temperature,
                           double* out_prefill_ms,
                           double* out_decode_ms,
                           int* out_tokens,
                           char** out_error);

/* Generate a non-thinking ChatML completion with optional multi-turn few-shot
   examples and automatic static-prefix SSM/KV state caching. */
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
                                   char** out_error);

/* Prefill and snapshot the static (system + few-shot) prefix state and compile
   backend shaders with a 1-token dummy step. Returns 0 on success. */
int bonsai_warmup(bonsai_ctx* ctx,
                  const char* system_prompt,
                  const bonsai_turn* examples,
                  int n_examples,
                  char** out_error);

/* Free strings returned by bonsai_*. Safe on NULL. */
void bonsai_free_string(char* s);

#ifdef __cplusplus
}
#endif

#endif /* PARATYPE_BONSAI_H */
