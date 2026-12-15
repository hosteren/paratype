//! Hostile Whisper model headers must be refused when the model is opened, not
//! trusted until a dictation overruns a buffer. The files are header-only: a valid
//! one is built first, and each case changes one thing in it.

use std::path::PathBuf;

use paratype_core_sys::Engine;

struct Header {
    n_vocab: i32,
    n_audio_ctx: i32,
    n_audio_state: i32,
    n_audio_head: i32,
    n_audio_layer: i32,
    n_text_ctx: i32,
    n_text_state: i32,
    n_text_head: i32,
    n_text_layer: i32,
    n_mels: i32,
    filters_n_mel: i32,
    filters_n_fft: i32,
    /// Floats actually stored for the mel filters; a lie if it differs from the header.
    filter_floats: usize,
}

impl Header {
    fn valid() -> Self {
        Header {
            n_vocab: 51865, // multilingual: the special tokens are added after the listed ones
            n_audio_ctx: 8,
            n_audio_state: 4,
            n_audio_head: 1,
            n_audio_layer: 1,
            n_text_ctx: 64,
            n_text_state: 4,
            n_text_head: 1,
            n_text_layer: 1,
            n_mels: 80,
            filters_n_mel: 80,
            filters_n_fft: 201,
            filter_floats: 80 * 201,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(0x6767_6d6c_u32.to_le_bytes()); // "ggml"
        for v in [
            self.n_vocab,
            self.n_audio_ctx,
            self.n_audio_state,
            self.n_audio_head,
            self.n_audio_layer,
            self.n_text_ctx,
            self.n_text_state,
            self.n_text_head,
            self.n_text_layer,
            self.n_mels,
            0, // ftype: f32
            self.filters_n_mel,
            self.filters_n_fft,
        ] {
            out.extend(v.to_le_bytes());
        }
        for _ in 0..self.filter_floats {
            out.extend(0.0_f32.to_le_bytes());
        }
        out.extend(4_i32.to_le_bytes());
        for token in ["a", "b", "c", "d"] {
            out.extend((token.len() as u32).to_le_bytes());
            out.extend(token.as_bytes());
        }
        out
    }
}

fn opens(name: &str, header: &Header) -> bool {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("paratype-whisper-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.bin"));
    std::fs::write(&path, header.bytes()).unwrap();
    let opened = Engine::open(&path).is_ok();
    std::fs::remove_file(path).unwrap();
    opened
}

#[test]
fn the_unchanged_header_opens() {
    assert!(opens("control", &Header::valid()));
}

#[test]
fn mel_filter_count_that_disagrees_with_the_header() {
    let mut h = Header::valid();
    h.filters_n_mel = 81;
    h.filter_floats = 81 * 201;
    assert!(!opens("mel-count", &h));
}

#[test]
fn mel_filter_width_that_is_not_the_fft_size() {
    let mut h = Header::valid();
    h.filters_n_fft = 4000;
    h.filter_floats = 80 * 4000;
    assert!(!opens("mel-width", &h));
}

#[test]
fn mel_filters_that_the_file_does_not_contain() {
    let mut h = Header::valid();
    h.filter_floats = 10;
    assert!(!opens("short-filters", &h));
}

#[test]
fn text_context_too_small_for_the_prompt() {
    let mut h = Header::valid();
    h.n_text_ctx = 2;
    assert!(!opens("tiny-context", &h));
}

#[test]
fn attention_heads_that_do_not_divide_the_width() {
    let mut h = Header::valid();
    h.n_audio_head = 3;
    assert!(!opens("heads", &h));
    let mut h = Header::valid();
    h.n_text_head = 0;
    assert!(!opens("no-heads", &h));
}
