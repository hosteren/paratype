use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Sample, SampleFormat, Stream};
use thiserror::Error;

pub const METER_BARS: usize = 20;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("no audio input device found")]
    NoInputDevice,
    #[error("failed to query input config: {0}")]
    ConfigError(String),
    #[error("failed to start input stream: {0}")]
    StreamError(String),
    #[error("audio buffer lock poisoned")]
    LockPoisoned,
}

#[derive(Debug, Clone)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone)]
pub struct CapturedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub peak_rms: f32,
    pub duration_secs: f32,
}

#[derive(Debug, Clone)]
pub struct MeterSnapshot {
    pub bars: [f32; METER_BARS],
    pub current_rms: f32,
    pub peak_rms: f32,
    pub active_secs: f32,
}

impl Default for MeterSnapshot {
    fn default() -> Self {
        Self {
            bars: [0.0; METER_BARS],
            current_rms: 0.0,
            peak_rms: 0.0,
            active_secs: 0.0,
        }
    }
}

struct CaptureShared {
    pcm: Vec<f32>,
    bars: [f32; METER_BARS],
    bar_cursor: usize,
    current_rms: f32,
    peak_rms: f32,
    sample_rate: u32,
}

pub struct AudioRecorder {
    shared: Arc<Mutex<CaptureShared>>,
    recording: Arc<AtomicBool>,
    stream: Stream,
}

pub fn list_input_devices() -> Result<Vec<AudioDeviceInfo>, AudioError> {
    let host = cpal::default_host();
    let default_name = host.default_input_device().and_then(|d| d.name().ok());
    let devices = host
        .input_devices()
        .map_err(|e| AudioError::ConfigError(e.to_string()))?;

    let mut out = Vec::new();
    for dev in devices {
        if let Ok(name) = dev.name() {
            let is_default = default_name.as_deref() == Some(name.as_str());
            out.push(AudioDeviceInfo { name, is_default });
        }
    }
    Ok(out)
}

impl AudioRecorder {
    pub fn start(preferred_device: Option<&str>) -> Result<Self, AudioError> {
        let host = cpal::default_host();
        let device = match preferred_device.filter(|s| !s.trim().is_empty()) {
            Some(wanted) => host
                .input_devices()
                .map_err(|e| AudioError::ConfigError(e.to_string()))?
                .find(|d| d.name().map(|n| n == wanted).unwrap_or(false))
                .or_else(|| host.default_input_device())
                .ok_or(AudioError::NoInputDevice)?,
            None => host
                .default_input_device()
                .ok_or(AudioError::NoInputDevice)?,
        };

        let supported = device
            .default_input_config()
            .map_err(|e| AudioError::ConfigError(e.to_string()))?;
        let sample_rate = supported.sample_rate().0;
        let channels = supported.channels() as usize;
        let sample_format = supported.sample_format();
        let stream_config: cpal::StreamConfig = supported.into();

        let shared = Arc::new(Mutex::new(CaptureShared {
            pcm: Vec::with_capacity(sample_rate as usize * 15),
            bars: [0.0; METER_BARS],
            bar_cursor: 0,
            current_rms: 0.0,
            peak_rms: 0.0,
            sample_rate,
        }));
        let recording = Arc::new(AtomicBool::new(true));

        let shared_cb = Arc::clone(&shared);
        let rec_cb = Arc::clone(&recording);
        let err_fn = |err| {
            eprintln!("paratype-audio stream error: {err}");
        };

        let stream = match sample_format {
            SampleFormat::F32 => device.build_input_stream(
                &stream_config,
                move |data: &[f32], _| {
                    if rec_cb.load(Ordering::Relaxed) {
                        push_interleaved(&shared_cb, data, channels);
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::I16 => device.build_input_stream(
                &stream_config,
                move |data: &[i16], _| {
                    if rec_cb.load(Ordering::Relaxed) {
                        let f: Vec<f32> = data.iter().map(|s| s.to_sample::<f32>()).collect();
                        push_interleaved(&shared_cb, &f, channels);
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::U16 => device.build_input_stream(
                &stream_config,
                move |data: &[u16], _| {
                    if rec_cb.load(Ordering::Relaxed) {
                        let f: Vec<f32> = data.iter().map(|s| s.to_sample::<f32>()).collect();
                        push_interleaved(&shared_cb, &f, channels);
                    }
                },
                err_fn,
                None,
            ),
            other => {
                return Err(AudioError::ConfigError(format!(
                    "unsupported sample format: {other:?}"
                )))
            }
        }
        .map_err(|e| AudioError::StreamError(e.to_string()))?;

        stream
            .play()
            .map_err(|e| AudioError::StreamError(e.to_string()))?;

        Ok(Self {
            shared,
            recording,
            stream,
        })
    }

    pub fn snapshot(&self) -> MeterSnapshot {
        let Ok(guard) = self.shared.lock() else {
            return MeterSnapshot::default();
        };
        let mut ordered = [0.0f32; METER_BARS];
        for (idx, slot) in ordered.iter_mut().enumerate() {
            let src = (guard.bar_cursor + idx) % METER_BARS;
            *slot = guard.bars[src];
        }
        MeterSnapshot {
            bars: ordered,
            current_rms: guard.current_rms,
            peak_rms: guard.peak_rms,
            active_secs: guard.pcm.len() as f32 / guard.sample_rate.max(1) as f32,
        }
    }

    pub fn stop(self) -> Result<CapturedAudio, AudioError> {
        self.recording.store(false, Ordering::Release);
        drop(self.stream);
        let mut guard = self.shared.lock().map_err(|_| AudioError::LockPoisoned)?;
        let samples = std::mem::take(&mut guard.pcm);
        let duration_secs = samples.len() as f32 / guard.sample_rate.max(1) as f32;
        Ok(CapturedAudio {
            samples,
            sample_rate: guard.sample_rate,
            peak_rms: guard.peak_rms,
            duration_secs,
        })
    }
}

pub fn downmix_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

pub fn passes_noise_gate(captured: &CapturedAudio, min_secs: f32, min_peak_rms: f32) -> bool {
    captured.duration_secs >= min_secs
        && captured.peak_rms >= min_peak_rms
        && !captured.samples.is_empty()
}

fn push_interleaved(shared: &Arc<Mutex<CaptureShared>>, data: &[f32], channels: usize) {
    let mono = downmix_mono(data, channels);
    if mono.is_empty() {
        return;
    }
    let rms = compute_rms(&mono);
    if let Ok(mut guard) = shared.lock() {
        guard.pcm.extend_from_slice(&mono);
        guard.current_rms = rms;
        if rms > guard.peak_rms {
            guard.peak_rms = rms;
        }
        let norm = (rms * 7.5).clamp(0.05, 1.0);
        let cursor = guard.bar_cursor;
        guard.bars[cursor] = norm;
        guard.bar_cursor = (cursor + 1) % METER_BARS;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_downmix_averages_channels() {
        let interleaved = vec![0.8, 0.2, -0.4, 0.4];
        let mono = downmix_mono(&interleaved, 2);
        assert_eq!(mono.len(), 2);
        assert!((mono[0] - 0.5).abs() < 1e-6);
        assert!(mono[1].abs() < 1e-6);
    }

    #[test]
    fn noise_gate_filters_short_or_silent_clips() {
        let silent = CapturedAudio {
            samples: vec![0.0005; 16000],
            sample_rate: 16000,
            peak_rms: 0.0005,
            duration_secs: 1.0,
        };
        assert!(!passes_noise_gate(&silent, 0.2, 0.005));

        let too_short = CapturedAudio {
            samples: vec![0.2; 1600],
            sample_rate: 16000,
            peak_rms: 0.2,
            duration_secs: 0.1,
        };
        assert!(!passes_noise_gate(&too_short, 0.2, 0.005));

        let speech = CapturedAudio {
            samples: vec![0.15; 16000],
            sample_rate: 16000,
            peak_rms: 0.15,
            duration_secs: 1.0,
        };
        assert!(passes_noise_gate(&speech, 0.2, 0.005));
    }
}
