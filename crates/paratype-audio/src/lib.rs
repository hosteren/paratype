use std::env;
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Sample, SampleFormat, Stream};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod chunker;
pub mod cues;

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone)]
pub struct CapturedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub peak_rms: f32,
    pub mean_rms: f32,
    pub max_abs: f32,
    pub duration_secs: f32,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BluetoothHfpProfile {
    #[default]
    Auto,
    Msbc,
    Cvsd,
}

pub fn is_bluetooth_source(id: &str) -> bool {
    let t = id.trim();
    t.starts_with("bluez_input") || t.starts_with("bluez_capture")
}

/// Maps a PipeWire/Pulse BlueZ source name (e.g. `bluez_input.C0:86:B3:B6:90:18`
/// or `bluez_input.C0_86_B3_B6_90_18.0`) to its `bluez_card.<MAC>` name.
pub fn bluez_card_from_source(source_id: &str) -> Option<String> {
    let trimmed = source_id.trim();
    let rest = trimmed
        .strip_prefix("bluez_input.")
        .or_else(|| trimmed.strip_prefix("bluez_capture_internal."))
        .or_else(|| trimmed.strip_prefix("bluez_capture."))?;
    let base = match rest.rsplit_once('.') {
        Some((head, tail)) if !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()) => head,
        _ => rest,
    };
    if base.is_empty() {
        return None;
    }
    Some(format!("bluez_card.{}", base.replace(':', "_")))
}

/// `pactl` translates its field names, so it is always read in the C locale.
fn pactl() -> Command {
    let mut cmd = Command::new("pactl");
    cmd.env("LC_ALL", "C");
    cmd
}

pub fn resolve_default_source_id() -> Option<String> {
    if !command_exists("pactl") {
        return None;
    }
    let out = pactl().args(["get-default-source"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn query_card_active_profile(card: &str) -> Option<String> {
    let out = pactl().args(["list", "cards"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut in_card = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("Card #") {
            in_card = false;
        } else if let Some(name) = t.strip_prefix("Name:") {
            in_card = name.trim() == card;
        } else if in_card {
            if let Some(prof) = t.strip_prefix("Active Profile:") {
                return Some(prof.trim().to_string());
            }
        }
    }
    None
}

fn set_card_profile(card: &str, profile: &str) -> bool {
    pactl()
        .args(["set-card-profile", card, profile])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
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

enum CaptureBackend {
    PipeWire {
        child: Child,
        reader: Option<JoinHandle<()>>,
    },
    Cpal(Stream),
}

pub struct AudioRecorder {
    shared: Arc<Mutex<CaptureShared>>,
    recording: Arc<AtomicBool>,
    backend: CaptureBackend,
    device_label: String,
}

pub(crate) fn command_exists(bin: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| dir.join(bin).is_file())
}

pub fn parse_pactl_sources(raw: &str, default_source: &str) -> Vec<AudioDeviceInfo> {
    let default_trimmed = default_source.trim();
    let mut out = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_desc: Option<String> = None;

    let flush = |name_opt: &mut Option<String>,
                 desc_opt: &mut Option<String>,
                 out: &mut Vec<AudioDeviceInfo>| {
        if let Some(id) = name_opt.take() {
            let desc = desc_opt.take().unwrap_or_else(|| id.clone());
            if !id.ends_with(".monitor") {
                let is_default = !default_trimmed.is_empty() && id == default_trimmed;
                out.push(AudioDeviceInfo {
                    id,
                    name: desc,
                    is_default,
                });
            }
        } else {
            *desc_opt = None;
        }
    };

    for line in raw.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("Source #") {
            flush(&mut cur_name, &mut cur_desc, &mut out);
        } else if let Some(val) = trimmed.strip_prefix("Name:") {
            cur_name = Some(val.trim().to_string());
        } else if let Some(val) = trimmed.strip_prefix("Description:") {
            cur_desc = Some(val.trim().to_string());
        }
    }
    flush(&mut cur_name, &mut cur_desc, &mut out);

    out.sort_by(|a, b| b.is_default.cmp(&a.is_default).then(a.name.cmp(&b.name)));
    out
}

/// Parses `pactl list sources` output, keeping only `.monitor` sources for meeting capture.
pub fn parse_pactl_monitor_sources(raw: &str, default_sink: &str) -> Vec<AudioDeviceInfo> {
    let preferred = if default_sink.trim().is_empty() {
        String::new()
    } else {
        format!("{}.monitor", default_sink.trim())
    };
    let mut out = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_desc: Option<String> = None;

    let flush = |name_opt: &mut Option<String>,
                 desc_opt: &mut Option<String>,
                 out: &mut Vec<AudioDeviceInfo>| {
        if let Some(id) = name_opt.take() {
            let desc = desc_opt.take().unwrap_or_else(|| id.clone());
            if id.ends_with(".monitor") {
                let is_default = !preferred.is_empty() && id == preferred;
                out.push(AudioDeviceInfo {
                    id,
                    name: desc,
                    is_default,
                });
            }
        } else {
            *desc_opt = None;
        }
    };

    for line in raw.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("Source #") {
            flush(&mut cur_name, &mut cur_desc, &mut out);
        } else if let Some(val) = trimmed.strip_prefix("Name:") {
            cur_name = Some(val.trim().to_string());
        } else if let Some(val) = trimmed.strip_prefix("Description:") {
            cur_desc = Some(val.trim().to_string());
        }
    }
    flush(&mut cur_name, &mut cur_desc, &mut out);

    out.sort_by(|a, b| b.is_default.cmp(&a.is_default).then(a.name.cmp(&b.name)));
    out
}

/// Returns the `.monitor` source corresponding to the current default sink, if present.
pub fn default_monitor_source() -> Option<String> {
    if !command_exists("pactl") {
        return None;
    }
    let sink = default_sink()?;
    let wanted = format!("{sink}.monitor");
    let out = pactl().args(["list", "short", "sources"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .any(|line| line.split('\t').nth(1) == Some(wanted.as_str()))
        .then_some(wanted)
}

/// The output sound goes to right now.
pub fn default_sink() -> Option<String> {
    let out = pactl().arg("get-default-sink").output().ok()?;
    let name = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !name.is_empty()).then_some(name)
}

pub fn sink_exists(name: &str) -> bool {
    let out = pactl().args(["list", "short", "sinks"]).output();
    out.is_ok_and(|out| {
        let text = String::from_utf8_lossy(&out.stdout);
        text.lines().any(|l| l.split('\t').nth(1) == Some(name))
    })
}

pub fn list_input_devices() -> Result<Vec<AudioDeviceInfo>, AudioError> {
    if command_exists("pactl") {
        let default_source = pactl()
            .args(["get-default-source"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();

        if let Ok(out) = pactl().args(["list", "sources"]).output() {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                let parsed = parse_pactl_sources(&text, &default_source);
                if !parsed.is_empty() {
                    return Ok(parsed);
                }
            }
        }
    }

    let host = cpal::default_host();
    let default_name = host.default_input_device().and_then(|d| d.name().ok());
    let devices = host
        .input_devices()
        .map_err(|e| AudioError::ConfigError(e.to_string()))?;

    let mut out = Vec::new();
    for dev in devices {
        if let Ok(name) = dev.name() {
            let is_default = default_name.as_deref() == Some(name.as_str());
            out.push(AudioDeviceInfo {
                id: name.clone(),
                name,
                is_default,
            });
        }
    }
    Ok(out)
}

fn spawn_pipewire_capture(
    wanted: Option<&str>,
    shared: Arc<Mutex<CaptureShared>>,
    running: Arc<AtomicBool>,
    gate: Option<Arc<AtomicBool>>,
    frames_seen: Option<Arc<AtomicU64>>,
) -> Result<(Child, JoinHandle<()>, String), AudioError> {
    let use_pw = command_exists("pw-record");
    let mut cmd = if use_pw {
        let mut c = Command::new("pw-record");
        c.args([
            "--raw",
            "--format=f32",
            "--rate=16000",
            "--channels=1",
            "--media-role=Communication",
            "--latency=40ms",
        ]);
        if let Some(dev) = wanted {
            c.arg(format!("--target={dev}"));
        }
        c.arg("-");
        c
    } else {
        let mut c = Command::new("parecord");
        c.args([
            "--raw",
            "--format=float32le",
            "--rate=16000",
            "--channels=1",
        ]);
        if wanted.is_some_and(is_bluetooth_source) {
            c.arg("--property=media.role=Communication");
        } else {
            c.arg("--latency-msec=40");
        }
        if let Some(dev) = wanted {
            c.arg(format!("--device={dev}"));
        }
        c
    };
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let bin_name = if use_pw { "pw-record" } else { "parecord" };
    let mut child = cmd
        .spawn()
        .map_err(|e| AudioError::StreamError(format!("{bin_name}: {e}")))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| AudioError::StreamError(format!("{bin_name} missing stdout")))?;
    let label = wanted.unwrap_or("@DEFAULT_SOURCE@").to_string();
    if let Some(err_pipe) = child.stderr.take() {
        let stderr_label = label.clone();
        thread::spawn(move || {
            for line in BufReader::new(err_pipe).lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    eprintln!("[paratype-audio] {bin_name} ({stderr_label}): {trimmed}");
                }
            }
        });
    }

    let reader = thread::spawn(move || {
        let mut raw = [0u8; 2560]; // 640 f32 samples = 40 ms @ 16 kHz
        let mut rem: Vec<u8> = Vec::with_capacity(4);
        let mut samples: Vec<f32> = Vec::with_capacity(640);
        while running.load(Ordering::Acquire) {
            match stdout.read(&mut raw) {
                Ok(0) => break,
                Ok(n) => {
                    rem.extend_from_slice(&raw[..n]);
                    let usable = (rem.len() / 4) * 4;
                    if usable >= 4 {
                        samples.clear();
                        for &chunk in rem[..usable].as_chunks::<4>().0 {
                            samples.push(f32::from_le_bytes(chunk));
                        }
                        if let Some(counter) = &frames_seen {
                            counter.fetch_add(samples.len() as u64, Ordering::AcqRel);
                        }
                        push_pcm_chunk(&shared, gate.as_deref(), &samples, 1);
                        rem.drain(..usable);
                    }
                }
                Err(_) => break,
            }
        }
    });

    Ok((child, reader, label))
}

fn graceful_stop_child(child: &mut Child) {
    let pid = child.id().to_string();
    let _ = Command::new("kill")
        .args(["-TERM", &pid])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let deadline = Instant::now() + Duration::from_millis(150);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(15)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
        }
    }
}

fn build_captured_audio(shared: &Arc<Mutex<CaptureShared>>) -> Result<CapturedAudio, AudioError> {
    let mut guard = shared.lock().map_err(|_| AudioError::LockPoisoned)?;
    let samples = std::mem::take(&mut guard.pcm);
    let duration_secs = samples.len() as f32 / guard.sample_rate.max(1) as f32;
    let mean_rms = compute_rms(&samples);
    let max_abs = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let peak_rms = guard.peak_rms;
    guard.peak_rms = 0.0;
    guard.current_rms = 0.0;
    guard.bars = [0.0; METER_BARS];
    guard.bar_cursor = 0;
    Ok(CapturedAudio {
        samples,
        sample_rate: guard.sample_rate,
        peak_rms,
        mean_rms,
        max_abs,
        duration_secs,
    })
}

fn snapshot_shared(shared: &Arc<Mutex<CaptureShared>>) -> MeterSnapshot {
    let Ok(guard) = shared.lock() else {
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

/// How much audio the live preview re-reads. Without a limit every preview copies
/// and transcribes the whole recording again.
pub const PREVIEW_SECS: u32 = 30;

fn snapshot_tail(shared: &Arc<Mutex<CaptureShared>>) -> (Vec<f32>, u32) {
    let Ok(guard) = shared.lock() else {
        return (Vec::new(), 16_000);
    };
    let keep = (guard.sample_rate * PREVIEW_SECS) as usize;
    let from = guard.pcm.len().saturating_sub(keep);
    (guard.pcm[from..].to_vec(), guard.sample_rate)
}

pub struct WarmBluetoothMic {
    device_id: String,
    hfp_profile: BluetoothHfpProfile,
    card_restore: Option<(String, String)>,
    shared: Arc<Mutex<CaptureShared>>,
    running: Arc<AtomicBool>,
    capturing: Arc<AtomicBool>,
    child: Child,
    reader: Option<JoinHandle<()>>,
    last_active: Instant,
}

impl WarmBluetoothMic {
    pub fn open(device_id: &str, hfp_profile: BluetoothHfpProfile) -> Result<Self, AudioError> {
        const SAMPLE_RATE: u32 = 16_000;
        let card_restore = if let Some(card) = bluez_card_from_source(device_id) {
            let prev = query_card_active_profile(&card);
            let candidates: [&str; 2] = match hfp_profile {
                // Wideband mSBC first. Pick CVSD in Settings if a headset gives
                // static on mSBC (seen with Intel AX211 + Shokz OpenRun).
                BluetoothHfpProfile::Auto | BluetoothHfpProfile::Msbc => {
                    ["headset-head-unit", "headset-head-unit-cvsd"]
                }
                BluetoothHfpProfile::Cvsd => ["headset-head-unit-cvsd", "headset-head-unit"],
            };
            let mut switched_to = None;
            for prof in candidates {
                if set_card_profile(&card, prof) {
                    switched_to = Some(prof);
                    break;
                }
            }
            if let Some(target) = switched_to {
                eprintln!("[paratype-audio] switched {card} -> {target}");
            }
            prev.filter(|p| !p.starts_with("headset-head-unit"))
                .map(|p| (card, p))
        } else {
            None
        };

        let shared = Arc::new(Mutex::new(CaptureShared {
            pcm: Vec::with_capacity(SAMPLE_RATE as usize * 15),
            bars: [0.0; METER_BARS],
            bar_cursor: 0,
            current_rms: 0.0,
            peak_rms: 0.0,
            sample_rate: SAMPLE_RATE,
        }));
        let running = Arc::new(AtomicBool::new(true));
        let capturing = Arc::new(AtomicBool::new(false));
        let frames_seen = Arc::new(AtomicU64::new(0));
        let (mut child, reader, _) = spawn_pipewire_capture(
            Some(device_id),
            Arc::clone(&shared),
            Arc::clone(&running),
            Some(Arc::clone(&capturing)),
            Some(Arc::clone(&frames_seen)),
        )?;

        let deadline = Instant::now() + Duration::from_millis(2500);
        while Instant::now() < deadline {
            if frames_seen.load(Ordering::Acquire) > 0 {
                break;
            }
            if let Ok(Some(status)) = child.try_wait() {
                if let Some((ref card, ref prev)) = card_restore {
                    let _ = set_card_profile(card, prev);
                }
                return Err(AudioError::StreamError(format!(
                    "bluetooth capture exited early ({status})"
                )));
            }
            thread::sleep(Duration::from_millis(25));
        }
        // Discard initial A2DP -> HFP click/static transient frames while gate is closed.
        thread::sleep(Duration::from_millis(250));

        eprintln!(
            "[paratype-audio] warm bluetooth mic ready ({device_id}, codec={hfp_profile:?}, frames={})",
            frames_seen.load(Ordering::Relaxed)
        );
        Ok(Self {
            device_id: device_id.to_string(),
            hfp_profile,
            card_restore,
            shared,
            running,
            capturing,
            child,
            reader: Some(reader),
            last_active: Instant::now(),
        })
    }

    pub fn device_id(&self) -> &str {
        &self.device_id
    }

    pub fn hfp_profile(&self) -> BluetoothHfpProfile {
        self.hfp_profile
    }

    pub fn is_alive(&mut self) -> bool {
        self.running.load(Ordering::Acquire) && matches!(self.child.try_wait(), Ok(None))
    }

    pub fn idle_elapsed(&self) -> Duration {
        self.last_active.elapsed()
    }

    pub fn begin_capture(&mut self) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.pcm.clear();
            guard.bars = [0.0; METER_BARS];
            guard.bar_cursor = 0;
            guard.current_rms = 0.0;
            guard.peak_rms = 0.0;
        }
        self.last_active = Instant::now();
        self.capturing.store(true, Ordering::Release);
    }

    pub fn end_capture(&mut self) -> Result<CapturedAudio, AudioError> {
        self.capturing.store(false, Ordering::Release);
        self.last_active = Instant::now();
        build_captured_audio(&self.shared)
    }

    pub fn snapshot(&self) -> MeterSnapshot {
        snapshot_shared(&self.shared)
    }

    /// The last [`PREVIEW_SECS`] of the capture so far.
    pub fn pcm_snapshot(&self) -> (Vec<f32>, u32) {
        snapshot_tail(&self.shared)
    }

    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.capturing.store(false, Ordering::Release);
        if self.running.swap(false, Ordering::AcqRel) {
            eprintln!(
                "[paratype-audio] closing warm bluetooth mic ({})",
                self.device_id
            );
            graceful_stop_child(&mut self.child);
            if let Some(handle) = self.reader.take() {
                let _ = handle.join();
            }
            if let Some((card, prev)) = self.card_restore.take() {
                let _ = set_card_profile(&card, &prev);
            }
        }
    }
}

impl Drop for WarmBluetoothMic {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

impl AudioRecorder {
    pub fn start(preferred_device: Option<&str>) -> Result<Self, AudioError> {
        let wanted = preferred_device.map(str::trim).filter(|s| !s.is_empty());

        if command_exists("pw-record") || command_exists("parecord") {
            return Self::start_pipewire(wanted);
        }
        Self::start_cpal(wanted)
    }

    fn start_pipewire(wanted: Option<&str>) -> Result<Self, AudioError> {
        const SAMPLE_RATE: u32 = 16_000;
        let shared = Arc::new(Mutex::new(CaptureShared {
            pcm: Vec::with_capacity(SAMPLE_RATE as usize * 15),
            bars: [0.0; METER_BARS],
            bar_cursor: 0,
            current_rms: 0.0,
            peak_rms: 0.0,
            sample_rate: SAMPLE_RATE,
        }));
        let recording = Arc::new(AtomicBool::new(true));
        let (child, reader, device_label) = spawn_pipewire_capture(
            wanted,
            Arc::clone(&shared),
            Arc::clone(&recording),
            None,
            None,
        )?;

        Ok(Self {
            shared,
            recording,
            backend: CaptureBackend::PipeWire {
                child,
                reader: Some(reader),
            },
            device_label,
        })
    }

    fn start_cpal(wanted: Option<&str>) -> Result<Self, AudioError> {
        let host = cpal::default_host();
        let device = match wanted {
            Some(target) => host
                .input_devices()
                .map_err(|e| AudioError::ConfigError(e.to_string()))?
                .find(|d| d.name().map(|n| n == target).unwrap_or(false))
                .or_else(|| host.default_input_device())
                .ok_or(AudioError::NoInputDevice)?,
            None => host
                .default_input_device()
                .ok_or(AudioError::NoInputDevice)?,
        };

        let device_label = device.name().unwrap_or_else(|_| "default".to_string());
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
            backend: CaptureBackend::Cpal(stream),
            device_label,
        })
    }

    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    pub fn snapshot(&self) -> MeterSnapshot {
        snapshot_shared(&self.shared)
    }

    /// The last [`PREVIEW_SECS`] of the capture so far.
    pub fn pcm_snapshot(&self) -> (Vec<f32>, u32) {
        snapshot_tail(&self.shared)
    }

    pub fn stop(self) -> Result<CapturedAudio, AudioError> {
        self.recording.store(false, Ordering::Release);
        match self.backend {
            CaptureBackend::PipeWire { mut child, reader } => {
                graceful_stop_child(&mut child);
                if let Some(handle) = reader {
                    let _ = handle.join();
                }
            }
            CaptureBackend::Cpal(stream) => {
                drop(stream);
            }
        }

        build_captured_audio(&self.shared)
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

fn push_pcm_chunk(
    shared: &Arc<Mutex<CaptureShared>>,
    gate: Option<&AtomicBool>,
    data: &[f32],
    channels: usize,
) {
    if let Some(flag) = gate {
        if !flag.load(Ordering::Acquire) {
            return;
        }
    }
    let mut mono = downmix_mono(data, channels);
    if mono.is_empty() {
        return;
    }
    for s in &mut mono {
        *s = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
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

fn push_interleaved(shared: &Arc<Mutex<CaptureShared>>, data: &[f32], channels: usize) {
    push_pcm_chunk(shared, None, data, channels);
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
            mean_rms: 0.0005,
            max_abs: 0.0005,
            duration_secs: 1.0,
        };
        assert!(!passes_noise_gate(&silent, 0.2, 0.005));

        let too_short = CapturedAudio {
            samples: vec![0.2; 1600],
            sample_rate: 16000,
            peak_rms: 0.2,
            mean_rms: 0.2,
            max_abs: 0.2,
            duration_secs: 0.1,
        };
        assert!(!passes_noise_gate(&too_short, 0.2, 0.005));

        let speech = CapturedAudio {
            samples: vec![0.15; 16000],
            sample_rate: 16000,
            peak_rms: 0.15,
            mean_rms: 0.15,
            max_abs: 0.15,
            duration_secs: 1.0,
        };
        assert!(passes_noise_gate(&speech, 0.2, 0.005));
    }

    #[test]
    fn detects_bluetooth_pipewire_sources() {
        assert!(is_bluetooth_source("bluez_input.C0:86:B3:B6:90:18"));
        assert!(is_bluetooth_source("bluez_input.C0_86_B3_B6_90_18"));
        assert!(!is_bluetooth_source("alsa_input.usb-SteelSeries_Arctis_7"));
    }

    #[test]
    fn warm_gate_discards_idle_frames_and_buffers_active_capture() {
        let shared = Arc::new(Mutex::new(CaptureShared {
            pcm: Vec::new(),
            bars: [0.0; METER_BARS],
            bar_cursor: 0,
            current_rms: 0.0,
            peak_rms: 0.0,
            sample_rate: 16_000,
        }));
        let gate = AtomicBool::new(false);
        push_pcm_chunk(&shared, Some(&gate), &[0.5, -0.5, 0.25], 1);
        assert!(shared.lock().unwrap().pcm.is_empty());

        gate.store(true, Ordering::Release);
        push_pcm_chunk(&shared, Some(&gate), &[0.4, -0.4], 1);
        let captured = build_captured_audio(&shared).unwrap();
        assert_eq!(captured.samples.len(), 2);
        assert!((captured.peak_rms - 0.4).abs() < 1e-6);
        assert!(shared.lock().unwrap().pcm.is_empty());
    }

    #[test]
    fn live_preview_reads_only_the_recent_audio() {
        let shared = Arc::new(Mutex::new(CaptureShared {
            pcm: (0..400).map(|i| i as f32).collect(),
            bars: [0.0; METER_BARS],
            bar_cursor: 0,
            current_rms: 0.0,
            peak_rms: 0.0,
            sample_rate: 10,
        }));
        let (tail, rate) = snapshot_tail(&shared);
        assert_eq!((tail.len(), tail[0], rate), (300, 100.0, 10));
    }

    #[test]
    fn maps_bluez_source_ids_to_card_names() {
        assert_eq!(
            bluez_card_from_source("bluez_input.C0:86:B3:B6:90:18").as_deref(),
            Some("bluez_card.C0_86_B3_B6_90_18")
        );
        assert_eq!(
            bluez_card_from_source("bluez_input.C0_86_B3_B6_90_18.0").as_deref(),
            Some("bluez_card.C0_86_B3_B6_90_18")
        );
        assert!(bluez_card_from_source("alsa_input.usb-SteelSeries").is_none());
    }

    #[test]
    fn sanitizes_nan_and_out_of_range_pcm_samples() {
        let shared = Arc::new(Mutex::new(CaptureShared {
            pcm: Vec::new(),
            bars: [0.0; METER_BARS],
            bar_cursor: 0,
            current_rms: 0.0,
            peak_rms: 0.0,
            sample_rate: 16_000,
        }));
        push_pcm_chunk(&shared, None, &[1.317, -2.5, f32::NAN, 0.25], 1);
        let captured = build_captured_audio(&shared).unwrap();
        assert_eq!(captured.samples, vec![1.0, -1.0, 0.0, 0.25]);
    }

    #[test]
    fn parses_pactl_sources_and_filters_monitors() {
        let sample = "\
Source #50
\tName: alsa_output.usb-SteelSeries.mono-chat.monitor
\tDescription: Monitor of SteelSeries Arctis 7 Chat
Source #52
\tName: alsa_input.usb-SteelSeries.mono-chat
\tDescription: SteelSeries Arctis 7 Chat
Source #1940
\tName: bluez_input.C0:86:B3:B6:90:18
\tDescription: OpenRun by Shokz
";
        let list = parse_pactl_sources(sample, "bluez_input.C0:86:B3:B6:90:18");
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].id, "bluez_input.C0:86:B3:B6:90:18");
        assert_eq!(list[0].name, "OpenRun by Shokz");
        assert!(list[0].is_default);
        assert_eq!(list[1].id, "alsa_input.usb-SteelSeries.mono-chat");
        assert!(!list[1].is_default);
    }

    #[test]
    fn parses_pactl_monitor_sources() {
        let sample = "\
Source #50
\tName: alsa_output.usb-SteelSeries.mono-chat.monitor
\tDescription: Monitor of SteelSeries Arctis 7 Chat
Source #52
\tName: alsa_input.usb-SteelSeries.mono-chat
\tDescription: SteelSeries Arctis 7 Chat
Source #60
\tName: alsa_output.pci-0000.analog-stereo.monitor
\tDescription: Monitor of Built-in Audio
";
        let list = parse_pactl_monitor_sources(sample, "alsa_output.pci-0000.analog-stereo");
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].id, "alsa_output.pci-0000.analog-stereo.monitor");
        assert!(list[0].is_default);
        assert_eq!(list[1].id, "alsa_output.usb-SteelSeries.mono-chat.monitor");
        assert!(!list[1].is_default);
    }
}
