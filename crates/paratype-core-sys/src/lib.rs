use std::ffi::{c_char, c_double, c_float, c_int, CStr, CString};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Mutex;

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
struct ParatypeResultRaw {
    text: *mut c_char,
    error: *mut c_char,
    transcribe_ms: c_double,
    code: c_int,
}

extern "C" {
    fn paratype_core_version() -> *const c_char;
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
    fn paratype_core_transcribe_wav(
        engine: *mut ParatypeEngineOpaque,
        wav_path: *const c_char,
        lang: *const c_char,
    ) -> ParatypeResultRaw;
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

pub fn version() -> &'static str {
    let ptr = unsafe { paratype_core_version() };
    if ptr.is_null() {
        return "unknown";
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("unknown")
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

    pub fn transcribe_pcm(
        &self,
        samples: &[f32],
        sample_rate: u32,
        lang: Option<&str>,
    ) -> Result<TranscribeOutput, CoreError> {
        if samples.is_empty() {
            return Err(CoreError::EmptyAudio);
        }
        let c_lang = match lang {
            Some(l) if !l.trim().is_empty() => Some(CString::new(l.trim())?),
            _ => None,
        };
        let lang_ptr = c_lang.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());

        let guard = self.handle.lock().map_err(|_| CoreError::LockPoisoned)?;
        let n_samples = c_int::try_from(samples.len()).unwrap_or(c_int::MAX);
        let sr = c_int::try_from(sample_rate).unwrap_or(16_000);

        let mut raw = unsafe {
            paratype_core_transcribe_pcm(
                guard.0.as_ptr(),
                samples.as_ptr(),
                n_samples,
                sr,
                lang_ptr,
            )
        };
        extract_result(&mut raw)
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_non_empty_core_version() {
        let v = version();
        assert!(!v.is_empty());
        assert!(v.contains("ggml"));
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
}
