//! Opt-in local dictation history and usage statistics.
//!
//! Stored privately as JSONL at `~/.local/share/paratype/history.jsonl`
//! (`0o700` directory, `0o600` file). Never enabled unless the user turns on
//! `save_history`, and never uploaded anywhere.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

static LAST_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    #[default]
    Dictation,
    Rewrite,
    Meeting,
}

impl EntryKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dictation => "dictation",
            Self::Rewrite => "rewrite",
            Self::Meeting => "meeting",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub id: u64,
    #[serde(default)]
    pub kind: EntryKind,
    #[serde(default)]
    pub profile: String,
    #[serde(default)]
    pub flow_mode: String,
    #[serde(default)]
    pub app_id: String,
    #[serde(default)]
    pub duration_secs: f32,
    #[serde(default)]
    pub word_count: usize,
    #[serde(default)]
    pub raw_asr: String,
    #[serde(default)]
    pub final_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_selection: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub said: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recording_wav: Option<String>,
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryStats {
    pub total_entries: usize,
    pub total_words: usize,
    pub total_audio_secs: f32,
    pub avg_wpm: f32,
    pub estimated_mins_saved: f32,
    pub current_streak_days: usize,
    pub longest_streak_days: usize,
    pub by_profile: BTreeMap<String, usize>,
    pub by_mode: BTreeMap<String, usize>,
}

pub fn dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from(".local/share"))
        .join("paratype")
}

pub fn path() -> PathBuf {
    dir().join("history.jsonl")
}

pub fn next_id() -> u64 {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64);
    let mut prev = LAST_ID.load(Ordering::Relaxed);
    loop {
        let candidate = now_ms.max(prev.saturating_add(1));
        match LAST_ID.compare_exchange_weak(prev, candidate, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return candidate,
            Err(actual) => prev = actual,
        }
    }
}

pub fn count_words(text: &str) -> usize {
    text.split_whitespace().count()
}

fn ensure_private_dir(file_path: &Path) -> std::io::Result<()> {
    if let Some(parent) = file_path.parent() {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)?;
    }
    Ok(())
}

fn write_all_atomic(file_path: &Path, entries: &[HistoryEntry]) -> std::io::Result<()> {
    ensure_private_dir(file_path)?;
    let temp = file_path.with_extension(format!("jsonl.tmp-{}", std::process::id()));
    let mut body = Vec::new();
    for entry in entries {
        serde_json::to_writer(&mut body, entry).map_err(std::io::Error::other)?;
        body.push(b'\n');
    }
    let res = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&temp)
        .and_then(|mut f| {
            f.write_all(&body)?;
            f.sync_all()
        })
        .and_then(|()| fs::rename(&temp, file_path));
    if res.is_err() {
        let _ = fs::remove_file(&temp);
    }
    res
}

pub fn load_all(file_path: &Path) -> Vec<HistoryEntry> {
    let Ok(file) = fs::File::open(file_path) else {
        return Vec::new();
    };
    BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| serde_json::from_str::<HistoryEntry>(&line).ok())
        .collect()
}

/// Appends one entry and prunes oldest records beyond `max_entries` (when `> 0`).
pub fn append(file_path: &Path, entry: &HistoryEntry, max_entries: usize) -> std::io::Result<()> {
    let mut entries = load_all(file_path);
    entries.push(entry.clone());
    if max_entries > 0 && entries.len() > max_entries {
        let drop_n = entries.len() - max_entries;
        entries.drain(0..drop_n);
    }
    write_all_atomic(file_path, &entries)
}

/// Returns matching entries newest-first, capped at `limit` (0 = unlimited).
pub fn search<'a>(entries: &'a [HistoryEntry], query: &str, limit: usize) -> Vec<&'a HistoryEntry> {
    let needle = query.trim().to_lowercase();
    let iter = entries.iter().rev().filter(|e| {
        if needle.is_empty() {
            return true;
        }
        e.final_text.to_lowercase().contains(&needle)
            || e.raw_asr.to_lowercase().contains(&needle)
            || e.said.to_lowercase().contains(&needle)
            || e.app_id.to_lowercase().contains(&needle)
            || e.profile.to_lowercase().contains(&needle)
    });
    if limit > 0 {
        iter.take(limit).collect()
    } else {
        iter.collect()
    }
}

pub fn update_said(file_path: &Path, id: u64, said: &str) -> std::io::Result<bool> {
    let mut entries = load_all(file_path);
    let Some(entry) = entries.iter_mut().find(|e| e.id == id) else {
        return Ok(false);
    };
    entry.said = said.to_string();
    write_all_atomic(file_path, &entries)?;
    Ok(true)
}

pub fn delete(file_path: &Path, id: u64) -> std::io::Result<bool> {
    let mut entries = load_all(file_path);
    let before = entries.len();
    entries.retain(|e| e.id != id);
    if entries.len() == before {
        return Ok(false);
    }
    write_all_atomic(file_path, &entries)?;
    Ok(true)
}

pub fn clear(file_path: &Path) -> std::io::Result<()> {
    if file_path.exists() {
        fs::remove_file(file_path)?;
    }
    Ok(())
}

pub fn export_json(file_path: &Path, out_path: &Path) -> std::io::Result<usize> {
    let entries = load_all(file_path);
    let json = serde_json::to_vec_pretty(&entries).map_err(std::io::Error::other)?;
    ensure_private_dir(out_path)?;
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(out_path)?
        .write_all(&json)?;
    Ok(entries.len())
}

pub fn compute_stats(entries: &[HistoryEntry], baseline_wpm: f32) -> HistoryStats {
    compute_stats_at(
        entries,
        baseline_wpm,
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() / 86_400) as i64,
    )
}

pub fn compute_stats_at(
    entries: &[HistoryEntry],
    baseline_wpm: f32,
    today_epoch_day: i64,
) -> HistoryStats {
    let mut stats = HistoryStats {
        total_entries: entries.len(),
        ..HistoryStats::default()
    };
    let mut days = BTreeSet::<i64>::new();
    for entry in entries {
        let words = if entry.word_count > 0 {
            entry.word_count
        } else {
            count_words(&entry.final_text)
        };
        stats.total_words += words;
        stats.total_audio_secs += entry.duration_secs.max(0.0);
        if !entry.profile.is_empty() {
            *stats.by_profile.entry(entry.profile.clone()).or_insert(0) += 1;
        }
        if !entry.flow_mode.is_empty() {
            *stats.by_mode.entry(entry.flow_mode.clone()).or_insert(0) += 1;
        }
        days.insert((entry.id / 86_400_000) as i64);
    }
    if stats.total_audio_secs > 0.0 {
        stats.avg_wpm = (stats.total_words as f32) / (stats.total_audio_secs / 60.0);
    }
    let typing_wpm = baseline_wpm.max(1.0);
    let typing_mins = (stats.total_words as f32) / typing_wpm;
    let voice_mins = stats.total_audio_secs / 60.0;
    stats.estimated_mins_saved = (typing_mins - voice_mins).max(0.0);

    // Longest streak across sorted unique UTC epoch days.
    let mut prev_day: Option<i64> = None;
    let mut run = 0usize;
    for &day in &days {
        if prev_day == Some(day - 1) {
            run += 1;
        } else {
            run = 1;
        }
        if run > stats.longest_streak_days {
            stats.longest_streak_days = run;
        }
        prev_day = Some(day);
    }

    // Current streak anchored at today or yesterday.
    let mut cursor = if days.contains(&today_epoch_day) {
        today_epoch_day
    } else if days.contains(&(today_epoch_day - 1)) {
        today_epoch_day - 1
    } else {
        return stats;
    };
    while days.contains(&cursor) {
        stats.current_streak_days += 1;
        cursor -= 1;
    }
    stats
}

pub fn format_timestamp_short(id_ms: u64) -> String {
    let stamp = paratype_inject::LocalStamp::from_parts(1970, 1, 1, 0, 0);
    let _ = stamp;
    let secs = (id_ms / 1000) as i64;
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let hour = tod / 3600;
    let min = (tod % 3600) / 60;
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02} {hour:02}:{min:02}")
}

/// Howard Hinnant's civil-from-days algorithm (UTC, zero dependencies).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (y + i64::from(m <= 2), m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn sample_entry(id: u64, text: &str, dur: f32) -> HistoryEntry {
        HistoryEntry {
            id,
            kind: EntryKind::Dictation,
            profile: "EU·Parakeet".to_string(),
            flow_mode: "clean".to_string(),
            app_id: "kitty".to_string(),
            duration_secs: dur,
            word_count: count_words(text),
            raw_asr: text.to_lowercase(),
            final_text: text.to_string(),
            original_selection: None,
            said: String::new(),
            recording_wav: None,
        }
    }

    #[test]
    fn persists_privately_prunes_searches_updates_and_exports() {
        let dir = std::env::temp_dir().join(format!("paratype-hist-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let file = dir.join("history.jsonl");
        let day_ms = 86_400_000u64;

        append(&file, &sample_entry(day_ms * 100, "First note", 2.0), 2).unwrap();
        append(&file, &sample_entry(day_ms * 101, "Second alpha", 3.0), 2).unwrap();
        append(&file, &sample_entry(day_ms * 102, "Third beta", 4.0), 2).unwrap();

        assert_eq!(
            fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o600
        );

        let all = load_all(&file);
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].final_text, "Second alpha");
        assert_eq!(all[1].final_text, "Third beta");

        let hits = search(&all, "ALPHA", 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, day_ms * 101);

        assert!(update_said(&file, day_ms * 102, "Third beta corrected").unwrap());
        let all = load_all(&file);
        assert_eq!(all[1].said, "Third beta corrected");

        let exported = dir.join("export.json");
        assert_eq!(export_json(&file, &exported).unwrap(), 2);
        assert!(exported.is_file());

        assert!(delete(&file, day_ms * 101).unwrap());
        assert_eq!(load_all(&file).len(), 1);
        clear(&file).unwrap();
        assert!(!file.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn computes_wpm_time_saved_and_streaks() {
        let day_ms = 86_400_000u64;
        let entries = vec![
            sample_entry(day_ms * 10 + 1000, &"word ".repeat(90), 30.0), // 90 words in 0.5m
            sample_entry(day_ms * 11 + 1000, &"word ".repeat(45), 15.0), // 45 words in 0.25m
            sample_entry(day_ms * 12 + 1000, &"word ".repeat(45), 15.0), // 45 words in 0.25m
        ];
        let stats = compute_stats_at(&entries, 45.0, 12);
        assert_eq!(stats.total_entries, 3);
        assert_eq!(stats.total_words, 180);
        assert!((stats.total_audio_secs - 60.0).abs() < 1e-3);
        assert!((stats.avg_wpm - 180.0).abs() < 1e-2);
        // 180 words at 45 WPM = 4.0 min typing - 1.0 min voice = 3.0 min saved
        assert!((stats.estimated_mins_saved - 3.0).abs() < 1e-2);
        assert_eq!(stats.current_streak_days, 3);
        assert_eq!(stats.longest_streak_days, 3);
        assert_eq!(stats.by_profile.get("EU·Parakeet"), Some(&3));
    }
}
