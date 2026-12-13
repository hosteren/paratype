//! Regression: Parakeet TDT returned an empty transcript for clips with a
//! near-digital-silent lead-in. Needs a real model, so it is ignored by default:
//!
//! PARATYPE_TEST_MODEL=parakeet.gguf PARATYPE_TEST_WAV=clip.wav \
//!   cargo test -p paratype-core-sys --test parakeet_quiet_leadin -- --ignored

use paratype_core_sys::Engine;

#[test]
#[ignore = "needs PARATYPE_TEST_MODEL and PARATYPE_TEST_WAV"]
fn quiet_leadin_clip_is_not_blank() {
    let model = std::env::var("PARATYPE_TEST_MODEL").expect("PARATYPE_TEST_MODEL");
    let wav = std::env::var("PARATYPE_TEST_WAV").expect("PARATYPE_TEST_WAV");
    let engine = Engine::open(model).expect("load model");
    let out = engine.transcribe_wav(wav, None).expect("transcribe");
    assert!(
        out.text.split_whitespace().count() > 3,
        "blank/truncated transcript: {:?}",
        out.text
    );
}
