//! Opt-in local copies of what was dictated, for debugging and calibration.
//! Each clip is a WAV plus a JSON note, readable only by the user. Nothing here
//! is ever sent anywhere.

use std::fs::{self, DirBuilder, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use paratype_inject::encode_wav_pcm16;
use serde::{Deserialize, Serialize};

/// Oldest clips beyond this are deleted.
const KEEP: usize = 1000;

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Note {
    pub device: String,
    pub bluetooth_codec: String,
    pub duration_secs: f32,
    pub peak_rms: f32,
    pub model: String,
    /// What the recogniser heard. Empty if the clip was dropped or blank.
    pub heard: String,
    /// What was pasted, after cleanup.
    pub typed: String,
    /// What was actually said. Filled in by a correction, or by hand.
    pub said: String,
}

pub fn dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from(".local/share"))
        .join("paratype/recordings")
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

/// Stores a clip and returns the path of its WAV file.
pub fn store(dir: &Path, samples: &[f32], rate: u32, note: &Note) -> std::io::Result<PathBuf> {
    DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let wav = dir.join(format!("{millis}.wav"));
    write_private(&wav, &encode_wav_pcm16(samples, rate))?;
    write_note(&wav, note)?;
    prune(dir, KEEP);
    Ok(wav)
}

fn write_note(wav: &Path, note: &Note) -> std::io::Result<()> {
    let json = serde_json::to_vec_pretty(note).map_err(std::io::Error::other)?;
    write_private(&wav.with_extension("json"), &json)
}

pub fn read_note(wav: &Path) -> Note {
    fs::read(wav.with_extension("json"))
        .ok()
        .and_then(|raw| serde_json::from_slice(&raw).ok())
        .unwrap_or_default()
}

pub fn update(wav: &Path, change: impl FnOnce(&mut Note)) {
    let mut note = read_note(wav);
    change(&mut note);
    if let Err(err) = write_note(wav, &note) {
        eprintln!("[paratype] could not update recording note: {err}");
    }
}

/// WAV files, oldest first.
pub fn list(dir: &Path) -> Vec<PathBuf> {
    let mut clips: Vec<PathBuf> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "wav"))
        .collect();
    clips.sort();
    clips
}

fn prune(dir: &Path, keep: usize) {
    let clips = list(dir);
    for old in clips.iter().take(clips.len().saturating_sub(keep)) {
        let _ = fs::remove_file(old);
        let _ = fs::remove_file(old.with_extension("json"));
    }
}

/// Reads 16-bit PCM or 32-bit float WAV files; channels are averaged to mono.
pub fn load_wav(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    let bad = || "not a 16-bit PCM or 32-bit float WAV file".to_string();
    if raw.len() < 12 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Err(bad());
    }
    let (mut format, mut at) = (None, 12);
    while at + 8 <= raw.len() {
        let id = &raw[at..at + 4];
        let size = u32::from_le_bytes([raw[at + 4], raw[at + 5], raw[at + 6], raw[at + 7]]);
        let body = &raw[at + 8..raw.len().min(at + 8 + size as usize)];
        if id == b"fmt " && body.len() >= 16 {
            let word = |i: usize| u16::from_le_bytes([body[i], body[i + 1]]);
            let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            format = Some((word(0), word(2), rate, word(14)));
        } else if id == b"data" {
            let (samples, channels, rate): (Vec<f32>, u16, u32) = match format {
                Some((1, channels @ 1.., rate, 16)) => {
                    let pcm = body.as_chunks::<2>().0.iter();
                    let pcm = pcm.map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0);
                    (pcm.collect(), channels, rate)
                }
                Some((3, channels @ 1.., rate, 32)) => {
                    let floats = body.as_chunks::<4>().0.iter();
                    let floats = floats.map(|&b| f32::from_le_bytes(b));
                    (floats.collect(), channels, rate)
                }
                _ => return Err(bad()),
            };
            let mono = samples
                .chunks(usize::from(channels))
                .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
                .collect();
            return Ok((mono, rate));
        }
        at += 8 + size as usize + (size as usize % 2);
    }
    Err(bad())
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// Word edits needed to turn `heard` into `said`, and the words in `said`.
pub fn word_errors(said: &str, heard: &str) -> (usize, usize) {
    let (reference, got) = (words(said), words(heard));
    let mut row: Vec<usize> = (0..=got.len()).collect();
    for (i, want) in reference.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, have) in got.iter().enumerate() {
            let cost = diagonal + usize::from(want != have);
            diagonal = row[j + 1];
            row[j + 1] = cost.min(row[j] + 1).min(row[j + 1] + 1);
        }
    }
    (row[got.len()], reference.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_float_wav_as_mono() {
        let mut wav = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        for part in [16u32, 0x0002_0003, 16_000, 128_000, 0x0020_0008] {
            wav.extend(part.to_le_bytes());
        }
        wav.extend(b"data");
        wav.extend(8u32.to_le_bytes());
        wav.extend([0.5f32, -0.25].map(f32::to_le_bytes).concat());
        let path = std::env::temp_dir().join(format!("paratype-float-{}.wav", std::process::id()));
        fs::write(&path, wav).unwrap();
        let read = load_wav(&path);
        fs::remove_file(&path).unwrap();
        assert_eq!(read.unwrap(), (vec![0.125], 16_000));
    }
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn stores_privately_reads_back_and_prunes() {
        let dir = std::env::temp_dir().join(format!("paratype-rec-{}", std::process::id()));
        let note = Note {
            heard: "hej".to_string(),
            ..Note::default()
        };
        let wav = store(&dir, &[0.0, 0.5, -0.5], 16_000, &note).unwrap();
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!((mode(&dir), mode(&wav)), (0o700, 0o600));
        let (samples, rate) = load_wav(&wav).unwrap();
        assert_eq!((samples.len(), rate), (3, 16_000));
        assert!((samples[1] - 0.5).abs() < 0.001);
        update(&wav, |n| n.said = "hej med dig".to_string());
        assert_eq!(read_note(&wav).heard, "hej");
        prune(&dir, 0);
        assert!(list(&dir).is_empty() && !wav.with_extension("json").exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn counts_word_errors_ignoring_case_and_punctuation() {
        assert_eq!(word_errors("Hej, med dig!", "hej med dig"), (0, 3));
        assert_eq!(
            word_errors("send the invoice", "send a invoice now"),
            (2, 3)
        );
    }
}
