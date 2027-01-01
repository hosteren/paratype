//! Bot-free dual-track PipeWire meeting recorder ("Paratype Meet").
//!
//! Captures the user's microphone (**Me**) and the default output sink's
//! `.monitor` source (**Others**) simultaneously, chunks each track at quiet
//! pauses, transcribes locally, and merges segments chronologically into a
//! private (`0o600`) Markdown file under `~/.local/share/paratype/meetings/`.

use std::fs::{DirBuilder, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use paratype_audio::chunker::{split_at_pauses, ChunkConfig};
use paratype_audio::{default_monitor_source, AudioRecorder};
use paratype_core_sys::{Engine, FlowEngine};
use paratype_inject::{
    ask_server, compute_flow_max_tokens, strip_thinking_blocks, FlowBackend, FlowPromptPack,
};
use serde::{Deserialize, Serialize};

use crate::config::AppConfig;
use crate::history;
use crate::pipeline::recognise;
use crate::sleeper::Sleeper;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeetingSegment {
    pub start_secs: f32,
    pub speaker: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeetingRecord {
    pub id: u64,
    pub title: String,
    pub duration_secs: f32,
    pub has_system_track: bool,
    pub segments: Vec<MeetingSegment>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub summary: String,
}

pub struct MeetingSession {
    mic: AudioRecorder,
    monitor: Option<AudioRecorder>,
    started: Instant,
    pub has_system_track: bool,
}

impl MeetingSession {
    pub fn start(preferred_mic: Option<&str>) -> Result<Self, String> {
        let mic = AudioRecorder::start(preferred_mic).map_err(|e| e.to_string())?;
        let monitor =
            default_monitor_source().and_then(|src| match AudioRecorder::start(Some(&src)) {
                Ok(rec) => {
                    eprintln!("[paratype] meeting system track active ({src})");
                    Some(rec)
                }
                Err(err) => {
                    eprintln!("[paratype] meeting system track unavailable ({src}): {err}");
                    None
                }
            });
        let has_system_track = monitor.is_some();
        eprintln!(
            "[paratype] meeting started (mic_only={})",
            !has_system_track
        );
        Ok(Self {
            mic,
            monitor,
            started: Instant::now(),
            has_system_track,
        })
    }

    pub fn elapsed_secs(&self) -> f32 {
        self.started.elapsed().as_secs_f32()
    }

    pub fn stop_captured(self) -> Result<CapturedMeeting, String> {
        let duration_secs = self.elapsed_secs();
        let mic_audio = self.mic.stop().map_err(|e| e.to_string())?;
        let mon_audio = self.monitor.and_then(|m| m.stop().ok());
        Ok(CapturedMeeting {
            duration_secs,
            has_system_track: self.has_system_track,
            mic_samples: mic_audio.samples,
            mic_rate: mic_audio.sample_rate,
            mon_samples: mon_audio.as_ref().map(|a| a.samples.clone()),
            mon_rate: mon_audio.map(|a| a.sample_rate).unwrap_or(16_000),
        })
    }
}

pub struct CapturedMeeting {
    pub duration_secs: f32,
    pub has_system_track: bool,
    pub mic_samples: Vec<f32>,
    pub mic_rate: u32,
    pub mon_samples: Option<Vec<f32>>,
    pub mon_rate: u32,
}

pub fn transcribe_and_save(
    captured: CapturedMeeting,
    cfg: &AppConfig,
    engine: Option<&Arc<Sleeper<Engine>>>,
) -> Result<(PathBuf, MeetingRecord), String> {
    let eng = match engine {
        Some(s) => Some(s.get()?),
        None => None,
    };
    let eng_ref = eng.as_deref();

    let mut segments =
        transcribe_track(cfg, eng_ref, &captured.mic_samples, captured.mic_rate, "Me");
    if let Some(mon_samples) = &captured.mon_samples {
        segments.extend(transcribe_track(
            cfg,
            eng_ref,
            mon_samples,
            captured.mon_rate,
            "Others",
        ));
    }
    segments.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));

    let id = history::next_id();
    let stamp = history::format_timestamp_short(id);
    let record = MeetingRecord {
        id,
        title: format!("Meeting Transcript — {stamp}"),
        duration_secs: captured.duration_secs,
        has_system_track: captured.has_system_track,
        segments,
        summary: String::new(),
    };
    let md_path = save_meeting(&dir(), &record).map_err(|e| e.to_string())?;
    eprintln!(
        "[paratype] meeting saved path={} segments={}",
        md_path.display(),
        record.segments.len()
    );
    if cfg.save_history {
        let full_text = format_meeting_markdown(&record.title, &record.segments);
        let entry = history::HistoryEntry {
            id,
            kind: history::EntryKind::Meeting,
            profile: cfg.active_profile_label(),
            flow_mode: "meeting".to_string(),
            app_id: "meeting".to_string(),
            duration_secs: captured.duration_secs,
            word_count: history::count_words(&full_text),
            raw_asr: String::new(),
            final_text: full_text,
            original_selection: None,
            said: String::new(),
            recording_wav: None,
        };
        let _ = history::append(&history::path(), &entry, cfg.history_max_entries);
    }
    Ok((md_path, record))
}

pub fn dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from(".local/share"))
        .join("paratype/meetings")
}

fn chunk_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

fn transcribe_track(
    cfg: &AppConfig,
    engine: Option<&Engine>,
    samples: &[f32],
    sample_rate: u32,
    speaker: &str,
) -> Vec<MeetingSegment> {
    if samples.is_empty() {
        return Vec::new();
    }
    let chunk_cfg = ChunkConfig {
        target_secs: 20.0,
        max_secs: 25.0,
        min_search_secs: 12.0,
        silence_window_ms: 300,
        pad_secs: 0.1,
    };
    let mut out = Vec::new();
    for chunk in split_at_pauses(samples, sample_rate, &chunk_cfg) {
        if chunk_rms(chunk.samples) < cfg.min_peak_rms {
            continue;
        }
        if let Ok((hyps, _)) = recognise(cfg, engine, chunk.samples, sample_rate) {
            if let Some(text) = hyps.into_iter().next() {
                let trimmed = text.trim().to_string();
                if !trimmed.is_empty() {
                    out.push(MeetingSegment {
                        start_secs: chunk.start_secs,
                        speaker: speaker.to_string(),
                        text: trimmed,
                    });
                }
            }
        }
    }
    out
}

pub fn format_mm_ss(secs: f32) -> String {
    let total = secs.max(0.0).floor() as u64;
    format!("{:02}:{:02}", total / 60, total % 60)
}

pub fn format_meeting_markdown(title: &str, segments: &[MeetingSegment]) -> String {
    let mut sorted: Vec<&MeetingSegment> = segments.iter().collect();
    sorted.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));
    let mut out = format!("# {title}\n\n");
    if sorted.is_empty() {
        out.push_str("_No speech detected._\n");
        return out;
    }
    for seg in sorted {
        out.push_str(&format!(
            "- [{}] **{}:** {}\n",
            format_mm_ss(seg.start_secs),
            seg.speaker,
            seg.text.trim()
        ));
    }
    out
}

pub fn save_meeting(folder: &Path, record: &MeetingRecord) -> std::io::Result<PathBuf> {
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(folder)?;
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(record.id / 1000, |d| d.as_secs());
    let stem = format!("meeting-{secs}-{}", record.id % 1000);
    let md_path = folder.join(format!("{stem}.md"));
    let json_path = folder.join(format!("{stem}.json"));

    let mut md = format_meeting_markdown(&record.title, &record.segments);
    if !record.summary.trim().is_empty() {
        md.push_str("\n## Summary\n\n");
        md.push_str(record.summary.trim());
        md.push('\n');
    }
    write_private(&md_path, md.as_bytes())?;
    let json = serde_json::to_vec_pretty(record).map_err(std::io::Error::other)?;
    write_private(&json_path, &json)?;
    Ok(md_path)
}

fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?
        .write_all(bytes)
}

pub fn summarize_meeting(
    cfg: &AppConfig,
    flow_engine: Option<&Arc<Sleeper<FlowEngine>>>,
    transcript_md: &str,
) -> Result<String, String> {
    let body: String = transcript_md.trim().chars().take(12_000).collect();
    if body.is_empty() {
        return Err("transcript is empty".to_string());
    }
    let pack = FlowPromptPack {
        system: "Summarize this meeting transcript clearly in Markdown with three short sections: Summary, Decisions, and Action Items. Keep the transcript's language.".to_string(),
        examples: Vec::new(),
    };
    let max_tokens = compute_flow_max_tokens(&cfg.flow, &body).max(384);
    let raw = if cfg.flow.backend != FlowBackend::Http {
        let loaded = match flow_engine {
            Some(s) => Some(s.get()?),
            None if Path::new(&cfg.flow_model_path).exists() => Some(Arc::new(
                FlowEngine::open(&cfg.flow_model_path).map_err(|e| e.to_string())?,
            )),
            None => None,
        };
        if let Some(flow) = loaded {
            flow.clean_chat_fewshot(&pack.system, &pack.examples, &body, max_tokens as i32)
                .map_err(|e| e.to_string())?
                .text
        } else if cfg.flow.backend == FlowBackend::InProcess {
            return Err("no local cleanup model available to summarize".to_string());
        } else {
            let mut patient = cfg.flow.clone();
            patient.timeout_ms = patient.timeout_ms.max(60_000);
            ask_server(&patient, &pack, &body, max_tokens).map_err(|e| e.to_string())?
        }
    } else {
        let mut patient = cfg.flow.clone();
        patient.timeout_ms = patient.timeout_ms.max(60_000);
        ask_server(&patient, &pack, &body, max_tokens).map_err(|e| e.to_string())?
    };
    let clean = strip_thinking_blocks(&raw).trim().to_string();
    if clean.is_empty() {
        return Err("the model returned an empty summary".to_string());
    }
    Ok(clean)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn merges_and_formats_meeting_markdown_chronologically() {
        let segs = vec![
            MeetingSegment {
                start_secs: 72.4,
                speaker: "Others".to_string(),
                text: "CI is green on Wayland.".to_string(),
            },
            MeetingSegment {
                start_secs: 4.2,
                speaker: "Me".to_string(),
                text: "Let's review the release checklist.".to_string(),
            },
        ];
        let md = format_meeting_markdown("Weekly Sync", &segs);
        let me_pos = md.find("[00:04] **Me:** Let's review").unwrap();
        let ot_pos = md.find("[01:12] **Others:** CI is green").unwrap();
        assert!(me_pos < ot_pos);
    }

    #[test]
    fn saves_meeting_files_privately() {
        let folder = std::env::temp_dir().join(format!("paratype-meet-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let rec = MeetingRecord {
            id: 1234,
            title: "Standup".to_string(),
            duration_secs: 60.0,
            has_system_track: true,
            segments: vec![MeetingSegment {
                start_secs: 1.0,
                speaker: "Me".to_string(),
                text: "Hello team.".to_string(),
            }],
            summary: String::new(),
        };
        let md_path = save_meeting(&folder, &rec).unwrap();
        assert_eq!(
            std::fs::metadata(&folder).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(&md_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let json_path = md_path.with_extension("json");
        assert!(json_path.is_file());
        let _ = std::fs::remove_dir_all(&folder);
    }
}
