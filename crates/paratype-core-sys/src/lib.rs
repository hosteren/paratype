use std::ffi::{c_char, c_double, c_float, c_int, CStr, CString};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::AtomicI32;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[repr(C)]
struct ParatypeEngineOpaque {
    _private: [u8; 0],
}

#[repr(C)]
struct ParatypeFlowOpaque {
    _private: [u8; 0],
}

#[repr(C)]
struct ParatypeStreamOpaque {
    _private: [u8; 0],
}

const PARATYPE_STREAM_EVENT_EOU: c_int = 1;
const PARATYPE_STREAM_EVENT_EOB: c_int = 2;

#[repr(C)]
struct ParatypeFlowTurnRaw {
    user: *const c_char,
    assistant: *const c_char,
}

#[repr(C)]
struct ParatypeResultRaw {
    text: *mut c_char,
    error: *mut c_char,
    transcribe_ms: c_double,
    code: c_int,
}

extern "C" {
    fn paratype_core_version() -> *const c_char;
    fn paratype_core_dither_pcm(samples: *mut c_float, n_samples: c_int);
    fn paratype_core_engine_backend(engine: *const ParatypeEngineOpaque) -> *const c_char;
    fn paratype_core_set_whisper_params(beam_size: c_int, temperature_inc: c_float);
    fn paratype_core_open(
        gguf_path: *const c_char,
        out_load_ms: *mut c_double,
        out_error: *mut *mut c_char,
    ) -> *mut ParatypeEngineOpaque;
    fn paratype_core_close(engine: *mut ParatypeEngineOpaque);
    fn paratype_core_transcribe_pcm(
        engine: *mut ParatypeEngineOpaque,
        samples: *const c_float,
        n_samples: c_int,
        sample_rate: c_int,
        lang: *const c_char,
    ) -> ParatypeResultRaw;
    fn paratype_core_transcribe_pcm_preview(
        engine: *mut ParatypeEngineOpaque,
        samples: *const c_float,
        n_samples: c_int,
        sample_rate: c_int,
        lang: *const c_char,
        cancel: *const c_int,
    ) -> ParatypeResultRaw;
    fn paratype_core_transcribe_pcm_prompt(
        engine: *mut ParatypeEngineOpaque,
        samples: *const c_float,
        n_samples: c_int,
        sample_rate: c_int,
        lang: *const c_char,
        initial_prompt: *const c_char,
    ) -> ParatypeResultRaw;
    fn paratype_core_transcribe_pcm_nbest_prompt_json(
        engine: *mut ParatypeEngineOpaque,
        samples: *const c_float,
        n_samples: c_int,
        sample_rate: c_int,
        beam_size: c_int,
        nbest: c_int,
        lang: *const c_char,
        initial_prompt: *const c_char,
    ) -> ParatypeResultRaw;
    fn paratype_core_transcribe_pcm_words_json(
        engine: *mut ParatypeEngineOpaque,
        samples: *const c_float,
        n_samples: c_int,
        sample_rate: c_int,
        lang: *const c_char,
        initial_prompt: *const c_char,
    ) -> ParatypeResultRaw;
    fn paratype_core_transcribe_wav(
        engine: *mut ParatypeEngineOpaque,
        wav_path: *const c_char,
        lang: *const c_char,
    ) -> ParatypeResultRaw;
    fn paratype_core_supports_streaming(engine: *const ParatypeEngineOpaque) -> c_int;
    fn paratype_core_stream_open(
        engine: *mut ParatypeEngineOpaque,
        lang: *const c_char,
        out_error: *mut *mut c_char,
    ) -> *mut ParatypeStreamOpaque;
    fn paratype_core_stream_feed(
        stream: *mut ParatypeStreamOpaque,
        samples: *const c_float,
        n_samples: c_int,
        sample_rate: c_int,
        out_events: *mut c_int,
    ) -> ParatypeResultRaw;
    fn paratype_core_stream_finalize(stream: *mut ParatypeStreamOpaque) -> ParatypeResultRaw;
    fn paratype_core_stream_close(stream: *mut ParatypeStreamOpaque);
    fn paratype_core_free_string(s: *mut c_char);
    fn paratype_core_free_result(res: *mut ParatypeResultRaw);
    fn paratype_flow_open(
        gguf_path: *const c_char,
        out_load_ms: *mut c_double,
        out_error: *mut *mut c_char,
    ) -> *mut ParatypeFlowOpaque;
    fn paratype_flow_close(flow: *mut ParatypeFlowOpaque);
    fn paratype_flow_clean(
        flow: *mut ParatypeFlowOpaque,
        system_prompt: *const c_char,
        raw_text: *const c_char,
        max_tokens: c_int,
    ) -> ParatypeResultRaw;
    fn paratype_flow_clean_fewshot(
        flow: *mut ParatypeFlowOpaque,
        system_prompt: *const c_char,
        examples: *const ParatypeFlowTurnRaw,
        n_examples: c_int,
        raw_text: *const c_char,
        max_tokens: c_int,
    ) -> ParatypeResultRaw;
    fn paratype_flow_warmup(
        flow: *mut ParatypeFlowOpaque,
        system_prompt: *const c_char,
        examples: *const ParatypeFlowTurnRaw,
        n_examples: c_int,
        out_error: *mut *mut c_char,
    ) -> c_int;
}

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid path or string contains interior NUL byte: {0}")]
    InvalidString(#[from] std::ffi::NulError),
    #[error("empty audio buffer")]
    EmptyAudio,
    #[error("failed to load model: {0}")]
    LoadFailed(String),
    #[error("transcription failed: {0}")]
    TranscribeFailed(String),
    #[error("engine lock poisoned")]
    LockPoisoned,
}

#[derive(Debug, Clone)]
pub struct TranscribeOutput {
    pub text: String,
    pub transcribe_ms: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct NBestHypothesis {
    pub text: String,
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub normalized_score: f64,
}

#[derive(Debug, Clone)]
pub struct NBestOutput {
    pub hypotheses: Vec<NBestHypothesis>,
    pub transcribe_ms: f64,
}

#[derive(Debug, Deserialize)]
struct NBestPayload {
    #[serde(default)]
    hypotheses: Vec<NBestHypothesis>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordConfidence {
    pub w: String,
    #[serde(default = "default_word_conf")]
    pub conf: f32,
}

fn default_word_conf() -> f32 {
    1.0
}

#[derive(Debug, Clone)]
pub struct WordsOutput {
    pub text: String,
    pub words: Vec<WordConfidence>,
    pub avg_conf: f32,
    pub min_conf: f32,
    pub transcribe_ms: f64,
}

#[derive(Debug, Deserialize)]
struct WordsPayload {
    #[serde(default)]
    text: String,
    #[serde(default)]
    words: Vec<WordConfidence>,
}

fn parse_words_payload(raw_json: &str, transcribe_ms: f64) -> Option<WordsOutput> {
    let trimmed = raw_json.trim();
    let payload: WordsPayload = if trimmed.starts_with('[') {
        let mut arr: Vec<WordsPayload> = serde_json::from_str(trimmed).ok()?;
        if arr.is_empty() {
            return None;
        }
        arr.remove(0)
    } else {
        serde_json::from_str(trimmed).ok()?
    };
    let (avg_conf, min_conf) = if payload.words.is_empty() {
        (1.0, 1.0)
    } else {
        let mut sum = 0.0f32;
        let mut min_c = 1.0f32;
        for w in &payload.words {
            let c = w.conf.clamp(0.0, 1.0);
            sum += c;
            min_c = min_c.min(c);
        }
        (sum / payload.words.len() as f32, min_c)
    };
    Some(WordsOutput {
        text: payload.text.trim().to_string(),
        words: payload.words,
        avg_conf,
        min_conf,
        transcribe_ms,
    })
}

struct Handle(NonNull<ParatypeEngineOpaque>);

// SAFETY: `paratype_engine_t` is protected by an internal `Mutex` so no two
// calls ever enter the underlying GGML backend graph simultaneously.
unsafe impl Send for Handle {}

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { paratype_core_close(self.0.as_ptr()) };
    }
}

pub struct Engine {
    handle: Mutex<Handle>,
    pub load_ms: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamDelta {
    pub text: String,
    pub eou: bool,
    pub eob: bool,
}

/// RAII wrapper around `paratype_stream_t`. Holds `Arc<Engine>` so the parent
/// engine always outlives the stream, and locks `engine.handle` on every call.
pub struct StreamSession {
    engine: std::sync::Arc<Engine>,
    raw: NonNull<ParatypeStreamOpaque>,
}

// SAFETY: Every C API call acquires `engine.handle` mutex, serializing access
// to the underlying GGML context and stream session.
unsafe impl Send for StreamSession {}

impl Drop for StreamSession {
    fn drop(&mut self) {
        let _guard = self.engine.handle.lock();
        unsafe { paratype_core_stream_close(self.raw.as_ptr()) };
    }
}

impl StreamSession {
    pub fn feed(&mut self, samples: &[f32], sample_rate: u32) -> Result<StreamDelta, CoreError> {
        if samples.is_empty() {
            return Ok(StreamDelta::default());
        }
        let _guard = self
            .engine
            .handle
            .lock()
            .map_err(|_| CoreError::LockPoisoned)?;
        let n = c_int::try_from(samples.len()).unwrap_or(c_int::MAX);
        let sr = c_int::try_from(sample_rate).unwrap_or(16_000);
        let mut events: c_int = 0;
        let mut raw = unsafe {
            paratype_core_stream_feed(self.raw.as_ptr(), samples.as_ptr(), n, sr, &mut events)
        };
        let out = extract_result(&mut raw)?;
        Ok(StreamDelta {
            text: out.text,
            eou: (events & PARATYPE_STREAM_EVENT_EOU) != 0,
            eob: (events & PARATYPE_STREAM_EVENT_EOB) != 0,
        })
    }

    pub fn finalize(self) -> Result<String, CoreError> {
        let _guard = self
            .engine
            .handle
            .lock()
            .map_err(|_| CoreError::LockPoisoned)?;
        let mut raw = unsafe { paratype_core_stream_finalize(self.raw.as_ptr()) };
        extract_result(&mut raw).map(|o| o.text)
    }
}

pub fn version() -> &'static str {
    let ptr = unsafe { paratype_core_version() };
    if ptr.is_null() {
        return "unknown";
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("unknown")
}

/// Adds the same fixed-seed noise floor the core applies to Parakeet input.
pub fn dither_pcm(samples: &mut [f32]) {
    let n = c_int::try_from(samples.len()).unwrap_or(c_int::MAX);
    unsafe { paratype_core_dither_pcm(samples.as_mut_ptr(), n) };
}

pub fn set_whisper_params(beam_size: u8, temperature_inc: f32) {
    let clamped_beam = c_int::from(beam_size.clamp(1, 10));
    let clamped_ti = if temperature_inc.is_finite() {
        temperature_inc.clamp(0.0, 1.0)
    } else {
        0.0
    };
    unsafe { paratype_core_set_whisper_params(clamped_beam, clamped_ti) };
}

impl Engine {
    pub fn open(gguf_path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let path_str = gguf_path.as_ref().to_string_lossy();
        let c_path = CString::new(path_str.as_ref())?;
        let mut load_ms: c_double = 0.0;
        let mut err_ptr: *mut c_char = std::ptr::null_mut();

        let raw = unsafe { paratype_core_open(c_path.as_ptr(), &mut load_ms, &mut err_ptr) };
        let non_null = match NonNull::new(raw) {
            Some(ptr) => {
                if !err_ptr.is_null() {
                    unsafe { paratype_core_free_string(err_ptr) };
                }
                ptr
            }
            None => {
                let msg = if err_ptr.is_null() {
                    "unknown model load failure".to_string()
                } else {
                    let s = unsafe { CStr::from_ptr(err_ptr) }
                        .to_string_lossy()
                        .into_owned();
                    unsafe { paratype_core_free_string(err_ptr) };
                    s
                };
                return Err(CoreError::LoadFailed(msg));
            }
        };

        Ok(Self {
            handle: Mutex::new(Handle(non_null)),
            load_ms,
        })
    }

    pub fn backend_name(&self) -> String {
        let Ok(guard) = self.handle.lock() else {
            return "unknown".to_string();
        };
        let ptr = unsafe { paratype_core_engine_backend(guard.0.as_ptr()) };
        if ptr.is_null() {
            return "unknown".to_string();
        }
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    pub fn supports_streaming(&self) -> bool {
        let Ok(guard) = self.handle.lock() else {
            return false;
        };
        unsafe { paratype_core_supports_streaming(guard.0.as_ptr()) != 0 }
    }

    pub fn open_stream(
        self: &std::sync::Arc<Self>,
        lang: Option<&str>,
    ) -> Result<StreamSession, CoreError> {
        let c_lang = match lang.map(str::trim).filter(|s| !s.is_empty()) {
            Some(l) => Some(CString::new(l)?),
            None => None,
        };
        let lang_ptr = c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        let guard = self.handle.lock().map_err(|_| CoreError::LockPoisoned)?;
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let raw = unsafe { paratype_core_stream_open(guard.0.as_ptr(), lang_ptr, &mut err_ptr) };
        drop(guard);
        match NonNull::new(raw) {
            Some(ptr) => {
                if !err_ptr.is_null() {
                    unsafe { paratype_core_free_string(err_ptr) };
                }
                Ok(StreamSession {
                    engine: std::sync::Arc::clone(self),
                    raw: ptr,
                })
            }
            None => {
                let msg = if err_ptr.is_null() {
                    "streaming unsupported for this model".to_string()
                } else {
                    let s = unsafe { CStr::from_ptr(err_ptr) }
                        .to_string_lossy()
                        .into_owned();
                    unsafe { paratype_core_free_string(err_ptr) };
                    s
                };
                Err(CoreError::TranscribeFailed(msg))
            }
        }
    }

    pub fn transcribe_pcm(
        &self,
        samples: &[f32],
        sample_rate: u32,
        lang: Option<&str>,
    ) -> Result<TranscribeOutput, CoreError> {
        self.transcribe_pcm_with_prompt(samples, sample_rate, lang, None)
    }

    /// Text to show while someone is still speaking. Setting `cancel` to non-zero stops
    /// it, so the real transcription gets the model at once.
    pub fn transcribe_pcm_preview(
        &self,
        samples: &[f32],
        sample_rate: u32,
        lang: Option<&str>,
        cancel: &AtomicI32,
    ) -> Result<TranscribeOutput, CoreError> {
        if samples.is_empty() {
            return Err(CoreError::EmptyAudio);
        }
        let c_lang = match lang {
            Some(l) if !l.trim().is_empty() => Some(CString::new(l.trim())?),
            _ => None,
        };
        let guard = self.handle.lock().map_err(|_| CoreError::LockPoisoned)?;
        // SAFETY: every pointer outlives the call; C++ only reads `cancel`, atomically.
        let mut raw = unsafe {
            paratype_core_transcribe_pcm_preview(
                guard.0.as_ptr(),
                samples.as_ptr(),
                c_int::try_from(samples.len()).unwrap_or(c_int::MAX),
                c_int::try_from(sample_rate).unwrap_or(16_000),
                c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                cancel.as_ptr(),
            )
        };
        extract_result(&mut raw)
    }

    pub fn transcribe_pcm_with_prompt(
        &self,
        samples: &[f32],
        sample_rate: u32,
        lang: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<TranscribeOutput, CoreError> {
        if samples.is_empty() {
            return Err(CoreError::EmptyAudio);
        }
        let c_lang = match lang {
            Some(l) if !l.trim().is_empty() => Some(CString::new(l.trim())?),
            _ => None,
        };
        let c_prompt = match initial_prompt {
            Some(p) if !p.trim().is_empty() => Some(CString::new(p.trim())?),
            _ => None,
        };
        let lang_ptr = c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        let prompt_ptr = c_prompt.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());

        let guard = self.handle.lock().map_err(|_| CoreError::LockPoisoned)?;
        let n_samples = c_int::try_from(samples.len()).unwrap_or(c_int::MAX);
        let sr = c_int::try_from(sample_rate).unwrap_or(16_000);

        let mut raw = unsafe {
            paratype_core_transcribe_pcm_prompt(
                guard.0.as_ptr(),
                samples.as_ptr(),
                n_samples,
                sr,
                lang_ptr,
                prompt_ptr,
            )
        };
        extract_result(&mut raw)
    }

    pub fn transcribe_pcm_nbest(
        &self,
        samples: &[f32],
        sample_rate: u32,
        beam_size: u8,
        nbest: u8,
        lang: Option<&str>,
    ) -> Result<NBestOutput, CoreError> {
        self.transcribe_pcm_nbest_with_prompt(samples, sample_rate, beam_size, nbest, lang, None)
    }

    pub fn transcribe_pcm_nbest_with_prompt(
        &self,
        samples: &[f32],
        sample_rate: u32,
        beam_size: u8,
        nbest: u8,
        lang: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<NBestOutput, CoreError> {
        if samples.is_empty() {
            return Err(CoreError::EmptyAudio);
        }
        let beam = i32::from(beam_size.max(1));
        let keep = i32::from(nbest.max(1)).min(beam);
        let c_lang = match lang {
            Some(l) if !l.trim().is_empty() => Some(CString::new(l.trim())?),
            _ => None,
        };
        let c_prompt = match initial_prompt {
            Some(p) if !p.trim().is_empty() => Some(CString::new(p.trim())?),
            _ => None,
        };
        let lang_ptr = c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        let prompt_ptr = c_prompt.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());

        let guard = self.handle.lock().map_err(|_| CoreError::LockPoisoned)?;
        let n_samples = c_int::try_from(samples.len()).unwrap_or(c_int::MAX);
        let sr = c_int::try_from(sample_rate).unwrap_or(16_000);

        let mut raw = unsafe {
            paratype_core_transcribe_pcm_nbest_prompt_json(
                guard.0.as_ptr(),
                samples.as_ptr(),
                n_samples,
                sr,
                beam,
                keep,
                lang_ptr,
                prompt_ptr,
            )
        };
        let first_ms = raw.transcribe_ms;
        match extract_result(&mut raw) {
            Ok(out) => match serde_json::from_str::<NBestPayload>(&out.text) {
                Ok(parsed) => {
                    let hypotheses = deduplicate_hypotheses(parsed.hypotheses);
                    if !hypotheses.is_empty() {
                        return Ok(NBestOutput {
                            hypotheses,
                            transcribe_ms: out.transcribe_ms,
                        });
                    }
                }
                Err(err) => eprintln!("[paratype] n-best unreadable, transcribing again: {err}"),
            },
            Err(err) => eprintln!("[paratype] n-best failed, transcribing again: {err}"),
        }

        // Fall back transparently to greedy 1-best if beam search failed or produced invalid JSON.
        let mut greedy = unsafe {
            paratype_core_transcribe_pcm(
                guard.0.as_ptr(),
                samples.as_ptr(),
                n_samples,
                sr,
                lang_ptr,
            )
        };
        let out = extract_result(&mut greedy)?;
        let hyps = if out.text.trim().is_empty() {
            Vec::new()
        } else {
            vec![NBestHypothesis {
                text: out.text,
                score: 0.0,
                normalized_score: 0.0,
            }]
        };
        Ok(NBestOutput {
            hypotheses: hyps,
            transcribe_ms: first_ms + out.transcribe_ms,
        })
    }

    pub fn transcribe_pcm_words_with_prompt(
        &self,
        samples: &[f32],
        sample_rate: u32,
        lang: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<WordsOutput, CoreError> {
        if samples.is_empty() {
            return Err(CoreError::EmptyAudio);
        }
        let c_lang = match lang {
            Some(l) if !l.trim().is_empty() => Some(CString::new(l.trim())?),
            _ => None,
        };
        let c_prompt = match initial_prompt {
            Some(p) if !p.trim().is_empty() => Some(CString::new(p.trim())?),
            _ => None,
        };
        let lang_ptr = c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        let prompt_ptr = c_prompt.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());

        let guard = self.handle.lock().map_err(|_| CoreError::LockPoisoned)?;
        let n_samples = c_int::try_from(samples.len()).unwrap_or(c_int::MAX);
        let sr = c_int::try_from(sample_rate).unwrap_or(16_000);

        let mut raw = unsafe {
            paratype_core_transcribe_pcm_words_json(
                guard.0.as_ptr(),
                samples.as_ptr(),
                n_samples,
                sr,
                lang_ptr,
                prompt_ptr,
            )
        };
        let first_ms = raw.transcribe_ms;
        if let Ok(out) = extract_result(&mut raw) {
            if let Some(parsed) = parse_words_payload(&out.text, out.transcribe_ms) {
                return Ok(parsed);
            }
            eprintln!("[paratype] words JSON parse failed, falling back to plain transcription");
        }
        drop(guard);

        // Fallback cleanly to plain transcription with empty word confidences.
        let out = self.transcribe_pcm_with_prompt(samples, sample_rate, lang, initial_prompt)?;
        Ok(WordsOutput {
            text: out.text.trim().to_string(),
            words: Vec::new(),
            avg_conf: 1.0,
            min_conf: 1.0,
            transcribe_ms: first_ms + out.transcribe_ms,
        })
    }

    pub fn transcribe_wav(
        &self,
        wav_path: impl AsRef<Path>,
        lang: Option<&str>,
    ) -> Result<TranscribeOutput, CoreError> {
        let c_path = CString::new(wav_path.as_ref().to_string_lossy().as_ref())?;
        let c_lang = match lang {
            Some(l) if !l.trim().is_empty() => Some(CString::new(l.trim())?),
            _ => None,
        };
        let lang_ptr = c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());

        let guard = self.handle.lock().map_err(|_| CoreError::LockPoisoned)?;
        let mut raw =
            unsafe { paratype_core_transcribe_wav(guard.0.as_ptr(), c_path.as_ptr(), lang_ptr) };
        extract_result(&mut raw)
    }
}

fn extract_result(raw: &mut ParatypeResultRaw) -> Result<TranscribeOutput, CoreError> {
    if raw.code != 0 {
        let msg = if raw.error.is_null() {
            "unknown C++ core error".to_string()
        } else {
            unsafe { CStr::from_ptr(raw.error) }
                .to_string_lossy()
                .into_owned()
        };
        unsafe { paratype_core_free_result(raw) };
        return Err(CoreError::TranscribeFailed(msg));
    }

    let text = if raw.text.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(raw.text) }
            .to_string_lossy()
            .trim()
            .to_string()
    };
    let transcribe_ms = raw.transcribe_ms;
    unsafe { paratype_core_free_result(raw) };
    Ok(TranscribeOutput {
        text,
        transcribe_ms,
    })
}

struct FlowHandle(NonNull<ParatypeFlowOpaque>);

// SAFETY: `paratype_flow_t` is guarded by `Mutex` so GGML graph & state cache access
// is strictly serialized.
unsafe impl Send for FlowHandle {}

impl Drop for FlowHandle {
    fn drop(&mut self) {
        unsafe { paratype_flow_close(self.0.as_ptr()) };
    }
}

pub struct FlowEngine {
    handle: Mutex<FlowHandle>,
    pub load_ms: f64,
}

impl FlowEngine {
    pub fn open(gguf_path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let path_str = gguf_path.as_ref().to_string_lossy();
        let c_path = CString::new(path_str.as_ref())?;
        let mut load_ms: c_double = 0.0;
        let mut err_ptr: *mut c_char = std::ptr::null_mut();

        let raw = unsafe { paratype_flow_open(c_path.as_ptr(), &mut load_ms, &mut err_ptr) };
        let non_null = match NonNull::new(raw) {
            Some(ptr) => {
                if !err_ptr.is_null() {
                    unsafe { paratype_core_free_string(err_ptr) };
                }
                ptr
            }
            None => {
                let msg = if err_ptr.is_null() {
                    "unknown Flow model load failure".to_string()
                } else {
                    let s = unsafe { CStr::from_ptr(err_ptr) }
                        .to_string_lossy()
                        .into_owned();
                    unsafe { paratype_core_free_string(err_ptr) };
                    s
                };
                return Err(CoreError::LoadFailed(msg));
            }
        };

        Ok(Self {
            handle: Mutex::new(FlowHandle(non_null)),
            load_ms,
        })
    }

    pub fn clean_chat(
        &self,
        system_prompt: &str,
        raw_text: &str,
        max_tokens: i32,
    ) -> Result<TranscribeOutput, CoreError> {
        let c_sys = CString::new(system_prompt)?;
        let c_raw = CString::new(raw_text)?;
        let guard = self.handle.lock().map_err(|_| CoreError::LockPoisoned)?;
        let mut raw = unsafe {
            paratype_flow_clean(guard.0.as_ptr(), c_sys.as_ptr(), c_raw.as_ptr(), max_tokens)
        };
        extract_result(&mut raw)
    }

    pub fn clean_chat_fewshot(
        &self,
        system_prompt: &str,
        examples: &[(String, String)],
        raw_text: &str,
        max_tokens: i32,
    ) -> Result<TranscribeOutput, CoreError> {
        let c_sys = CString::new(system_prompt)?;
        let c_raw = CString::new(raw_text)?;
        let mut owned_turns: Vec<(CString, CString)> = Vec::with_capacity(examples.len());
        for (u, a) in examples {
            owned_turns.push((CString::new(u.as_str())?, CString::new(a.as_str())?));
        }
        let raw_turns: Vec<ParatypeFlowTurnRaw> = owned_turns
            .iter()
            .map(|(u, a)| ParatypeFlowTurnRaw {
                user: u.as_ptr(),
                assistant: a.as_ptr(),
            })
            .collect();
        let turns_ptr = if raw_turns.is_empty() {
            std::ptr::null()
        } else {
            raw_turns.as_ptr()
        };
        let n_turns = c_int::try_from(raw_turns.len()).unwrap_or(0);

        let guard = self.handle.lock().map_err(|_| CoreError::LockPoisoned)?;
        let mut raw = unsafe {
            paratype_flow_clean_fewshot(
                guard.0.as_ptr(),
                c_sys.as_ptr(),
                turns_ptr,
                n_turns,
                c_raw.as_ptr(),
                max_tokens,
            )
        };
        extract_result(&mut raw)
    }

    pub fn warmup(
        &self,
        system_prompt: &str,
        examples: &[(String, String)],
    ) -> Result<(), CoreError> {
        let c_sys = CString::new(system_prompt)?;
        let mut owned_turns: Vec<(CString, CString)> = Vec::with_capacity(examples.len());
        for (u, a) in examples {
            owned_turns.push((CString::new(u.as_str())?, CString::new(a.as_str())?));
        }
        let raw_turns: Vec<ParatypeFlowTurnRaw> = owned_turns
            .iter()
            .map(|(u, a)| ParatypeFlowTurnRaw {
                user: u.as_ptr(),
                assistant: a.as_ptr(),
            })
            .collect();
        let turns_ptr = if raw_turns.is_empty() {
            std::ptr::null()
        } else {
            raw_turns.as_ptr()
        };
        let n_turns = c_int::try_from(raw_turns.len()).unwrap_or(0);

        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let guard = self.handle.lock().map_err(|_| CoreError::LockPoisoned)?;
        let rc = unsafe {
            paratype_flow_warmup(
                guard.0.as_ptr(),
                c_sys.as_ptr(),
                turns_ptr,
                n_turns,
                &mut err_ptr,
            )
        };
        if rc == 0 {
            if !err_ptr.is_null() {
                unsafe { paratype_core_free_string(err_ptr) };
            }
            Ok(())
        } else {
            let msg = if err_ptr.is_null() {
                "warmup failed".to_string()
            } else {
                let s = unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { paratype_core_free_string(err_ptr) };
                s
            };
            Err(CoreError::TranscribeFailed(msg))
        }
    }
}

pub fn deduplicate_hypotheses(raw: Vec<NBestHypothesis>) -> Vec<NBestHypothesis> {
    let mut out: Vec<NBestHypothesis> = Vec::with_capacity(raw.len());
    for mut item in raw {
        let trimmed = item.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        item.text = trimmed.to_string();
        if !out.iter().any(|existing| existing.text == item.text) {
            out.push(item);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_non_empty_core_version() {
        let v = version();
        assert!(!v.is_empty());
        assert!(v.contains("ggml"));
        set_whisper_params(1, 0.0);
        set_whisper_params(5, 0.2);
        set_whisper_params(1, 0.0);
    }

    #[test]
    fn dither_lifts_digital_silence_without_audible_change() {
        let mut silence = vec![0.0f32; 16_000];
        dither_pcm(&mut silence);
        let rms = (silence.iter().map(|s| s * s).sum::<f32>() / 16_000.0).sqrt();
        assert!((5e-5..2e-4).contains(&rms), "rms={rms}");
        assert!(silence.iter().all(|s| s.abs() < 3e-4));

        let mut again = vec![0.0f32; 16_000];
        dither_pcm(&mut again);
        assert_eq!(silence, again, "dither must be deterministic");
    }

    #[test]
    fn open_rejects_empty_path() {
        let err = Engine::open("").err().expect("empty path must fail");
        assert!(matches!(err, CoreError::LoadFailed(_)));
    }

    #[test]
    fn flow_open_rejects_empty_path() {
        let err = FlowEngine::open("").err().expect("empty path must fail");
        assert!(matches!(err, CoreError::LoadFailed(_)));
    }

    #[test]
    fn deduplicates_nbest_hypotheses_preserving_rank_order() {
        let raw = vec![
            NBestHypothesis {
                text: " Linking Park ".to_string(),
                score: -0.25,
                normalized_score: -0.04,
            },
            NBestHypothesis {
                text: "Linkin Park".to_string(),
                score: -2.12,
                normalized_score: -0.35,
            },
            NBestHypothesis {
                text: "Linkin Park".to_string(),
                score: -3.93,
                normalized_score: -0.65,
            },
            NBestHypothesis {
                text: " ".to_string(),
                score: -5.0,
                normalized_score: -1.0,
            },
        ];
        let dedup = deduplicate_hypotheses(raw);
        assert_eq!(dedup.len(), 2);
        assert_eq!(dedup[0].text, "Linking Park");
        assert_eq!(dedup[1].text, "Linkin Park");
    }

    #[test]
    fn parses_word_confidence_object_and_array_payloads() {
        let obj = r#"{"text":"hello world","words":[{"w":"hello","conf":0.95},{"w":"world","conf":0.55}]}"#;
        let parsed = parse_words_payload(obj, 42.0).expect("object json");
        assert_eq!(parsed.text, "hello world");
        assert_eq!(parsed.words.len(), 2);
        assert!((parsed.avg_conf - 0.75).abs() < 1e-4);
        assert!((parsed.min_conf - 0.55).abs() < 1e-4);
        assert_eq!(parsed.transcribe_ms, 42.0);

        let arr = format!("[{obj}]");
        let parsed_arr = parse_words_payload(&arr, 10.0).expect("array json");
        assert_eq!(parsed_arr.words, parsed.words);

        let empty_words = r#"{"text":"hej","words":[]}"#;
        let parsed_empty = parse_words_payload(empty_words, 5.0).expect("empty words");
        assert_eq!(parsed_empty.avg_conf, 1.0);
        assert_eq!(parsed_empty.min_conf, 1.0);
        assert!(parse_words_payload("[]", 1.0).is_none());
    }
}
