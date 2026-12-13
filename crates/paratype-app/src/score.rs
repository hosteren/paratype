//! Word error rates. The model factory's evidence is tied to this file and the
//! engine: change how scoring works and every recorded result goes stale.

use std::fs;
use std::path::{Path, PathBuf};

use paratype_core_sys::Engine;
use paratype_inject::{collapse_loop, transcribe_via_api};
use serde_json::{json, Value};

use crate::commands::{loaded_config, open_engine, print_json, split, usage};
use crate::config::AppConfig;
use crate::recordings;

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

/// The engine's output before any repetition loop is cut out, so a model that
/// loops cannot hide it from the score.
fn raw_heard(cfg: &AppConfig, engine: Option<&Engine>, wav: &Path) -> Result<String, String> {
    let (samples, rate) = recordings::load_wav(wav)?;
    let lang = cfg.effective_asr_language();
    match engine {
        Some(engine) => engine
            .transcribe_pcm(&samples, rate, lang)
            .map(|out| out.text)
            .map_err(|e| e.to_string()),
        None => transcribe_via_api(&cfg.stt, &samples, rate, lang).map_err(|e| e.to_string()),
    }
}

#[derive(serde::Deserialize)]
struct Clip {
    wav: PathBuf,
    text: String,
    #[serde(default)]
    lang: String,
}

/// Word error rates for a model over a list of clips with known text. Uses the
/// configured provider and language, and no personal vocabulary, so results
/// compare models and nothing else.
pub fn score(args: &[String]) -> i32 {
    const USAGE: &str = "score <clips.jsonl> [--model <path>]";
    let (_, rest) = split(args, "--json");
    let loaded = loaded_config();
    let mut cfg = AppConfig {
        model_path: loaded.model_path,
        stt: loaded.stt,
        ..AppConfig::default()
    };
    let mut manifest = None;
    let mut words = rest.iter();
    while let Some(word) = words.next() {
        match *word {
            "--model" => match words.next() {
                Some(model) => cfg.model_path = (*model).to_string(),
                None => return usage(USAGE),
            },
            path => manifest = Some(PathBuf::from(path)),
        }
    }
    let Some(manifest) = manifest else {
        return usage(USAGE);
    };
    let clips: Result<Vec<Clip>, String> = fs::read_to_string(&manifest)
        .map_err(|e| e.to_string())
        .and_then(|raw| {
            raw.lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str(l).map_err(|e| e.to_string()))
                .collect()
        });
    let clips = match clips {
        Ok(clips) if !clips.is_empty() => clips,
        Ok(_) => {
            eprintln!("{}: no clips", manifest.display());
            return 1;
        }
        Err(err) => {
            eprintln!("{}: {err}", manifest.display());
            return 1;
        }
    };
    let engine = match open_engine(&cfg) {
        Ok(engine) => engine,
        Err(code) => return code,
    };
    let mut totals: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let mut failed = 0;
    let mut loops = 0;
    for clip in &clips {
        let mut text = match raw_heard(&cfg, engine.as_ref(), &clip.wav) {
            Ok(text) => text,
            Err(err) => {
                eprintln!("{}: {err}", clip.wav.display());
                failed += 1;
                continue;
            }
        };
        if let Some(collapsed) = collapse_loop(&text) {
            loops += 1;
            text = collapsed;
        }
        let (errors, words) = word_errors(&clip.text, &text);
        for group in ["all", clip.lang.as_str()] {
            if !group.is_empty() {
                let entry = totals.entry(group.to_string()).or_default();
                entry.0 += errors;
                entry.1 += words;
            }
        }
    }
    let groups: serde_json::Map<String, Value> = totals
        .into_iter()
        .map(|(name, (errors, words))| {
            let wer = 100.0 * errors as f64 / words.max(1) as f64;
            (
                name,
                json!({ "errors": errors, "words": words, "wer": wer }),
            )
        })
        .collect();
    print_json(&json!({
        "model": cfg.model_path,
        "clips": clips.len(),
        "failed": failed,
        "loops": loops,
        "wer": groups,
    }));
    i32::from(failed > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_word_errors_ignoring_case_and_punctuation() {
        assert_eq!(word_errors("Hej, med dig!", "hej med dig"), (0, 3));
        assert_eq!(
            word_errors("send the invoice", "send a invoice now"),
            (2, 3)
        );
    }
}
