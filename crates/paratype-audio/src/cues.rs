//! Procedural zero-asset audio cues played asynchronously on start/stop/error.
//!
//! Uses tiny raised-cosine-windowed sine chimes written to temporary WAV files
//! and handed to `pw-play` / `paplay` on a detached thread so capture is never
//! blocked and Bluetooth profiles are never switched.

use std::f32::consts::PI;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use crate::command_exists;

const SAMPLE_RATE: u32 = 16_000;
const AMPLITUDE: f32 = 0.16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CueKind {
    Start,
    Stop,
    RewriteStart,
    Error,
}

fn push_tone_sweep(out: &mut Vec<f32>, f_start: f32, f_end: f32, duration_ms: u32) {
    let n = ((SAMPLE_RATE as u64 * u64::from(duration_ms)) / 1000).max(1) as usize;
    let mut phase = 0.0f32;
    for i in 0..n {
        let t = i as f32 / (n - 1).max(1) as f32;
        let freq = f_start + (f_end - f_start) * t;
        // Raised-cosine envelope eliminates clicks at start/end.
        let env = 0.5 * (1.0 - (2.0 * PI * t).cos());
        phase += 2.0 * PI * freq / SAMPLE_RATE as f32;
        out.push(phase.sin() * env * AMPLITUDE);
    }
}

fn push_silence(out: &mut Vec<f32>, duration_ms: u32) {
    let n = ((SAMPLE_RATE as u64 * u64::from(duration_ms)) / 1000) as usize;
    out.resize(out.len() + n, 0.0);
}

fn encode_wav_i16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    buf.extend_from_slice(&2u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let pcm = (clamped * i16::MAX as f32).round() as i16;
        buf.extend_from_slice(&pcm.to_le_bytes());
    }
    buf
}

/// Synthesizes a soft 16 kHz mono 16-bit PCM WAV chime in memory.
pub fn synthesize_cue_wav(kind: CueKind) -> Vec<u8> {
    let mut samples = Vec::with_capacity(2048);
    match kind {
        CueKind::Start => push_tone_sweep(&mut samples, 440.0, 587.33, 65),
        CueKind::Stop => push_tone_sweep(&mut samples, 587.33, 440.0, 65),
        CueKind::RewriteStart => push_tone_sweep(&mut samples, 523.25, 659.25, 75),
        CueKind::Error => {
            push_tone_sweep(&mut samples, 260.0, 240.0, 55);
            push_silence(&mut samples, 35);
            push_tone_sweep(&mut samples, 240.0, 210.0, 60);
        }
    }
    encode_wav_i16(&samples, SAMPLE_RATE)
}

static CUE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Plays a synthesized cue asynchronously on a detached thread.
/// Silently does nothing if neither `pw-play` nor `paplay` is available.
pub fn play_cue_async(kind: CueKind) {
    let player = if command_exists("pw-play") {
        "pw-play"
    } else if command_exists("paplay") {
        "paplay"
    } else {
        return;
    };
    let wav = synthesize_cue_wav(kind);
    let seq = CUE_SEQ.fetch_add(1, Ordering::Relaxed);
    thread::spawn(move || {
        let dir = std::env::var_os("XDG_RUNTIME_DIR")
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_dir())
            .map(|p| p.join("paratype"))
            .unwrap_or_else(std::env::temp_dir);
        if dir != std::env::temp_dir() {
            let _ = std::fs::create_dir_all(&dir);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
            }
        }
        let path = dir.join(format!("paratype-cue-{}-{seq}.wav", std::process::id()));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let Ok(mut file) = opts.open(&path) else {
            return;
        };
        let wrote = file.write_all(&wav);
        drop(file);
        if wrote.is_ok() {
            let _ = Command::new(player)
                .arg(&path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        let _ = std::fs::remove_file(&path);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesizes_valid_wav_with_nonzero_energy() {
        for kind in [
            CueKind::Start,
            CueKind::Stop,
            CueKind::RewriteStart,
            CueKind::Error,
        ] {
            let wav = synthesize_cue_wav(kind);
            assert!(wav.len() > 44);
            assert_eq!(&wav[0..4], b"RIFF");
            assert_eq!(&wav[8..12], b"WAVE");
            assert_eq!(&wav[12..16], b"fmt ");
            assert_eq!(&wav[36..40], b"data");
            let data = &wav[44..];
            let peak = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes([b[0], b[1]]).unsigned_abs())
                .max()
                .unwrap_or(0);
            assert!(peak > 500, "cue {kind:?} peak too low: {peak}");
        }
    }
}
