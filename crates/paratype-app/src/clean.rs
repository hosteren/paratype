//! `paratype clean`: runs test cases through the cleanup the app uses, so models and
//! prompts are compared on what people get. `scripts/bench-cleanup.py` scores it.

use std::fs;
use std::path::Path;

use paratype_core_sys::FlowEngine;
use paratype_inject::{CleanupMode, FlowConfig, PhoneticHint, PromptSet};
use serde_json::json;

use crate::commands::{loaded_config, usage};
use crate::config::prompts_path;
use crate::pipeline::clean_locally;

#[derive(serde::Deserialize)]
struct Case {
    id: String,
    #[serde(default = "clean_mode")]
    mode: CleanupMode,
    #[serde(default)]
    languages: Vec<String>,
    /// What speech recognition wrote, best guess first.
    heard: Vec<String>,
    /// Pairs of misheard and right spelling.
    #[serde(default)]
    hints: Vec<(String, String)>,
}

fn clean_mode() -> CleanupMode {
    CleanupMode::Clean
}

pub fn clean(args: &[String]) -> i32 {
    const USAGE: &str = "clean <cases.jsonl> [--model <file.gguf>] [--prompts <file.toml>]";
    let mut model = loaded_config().flow_model_path;
    let mut prompts = prompts_path();
    let mut file = None;
    let mut words = args.iter();
    while let Some(word) = words.next() {
        match (word.as_str(), file.is_some()) {
            ("--model", _) => match words.next() {
                Some(path) => model.clone_from(path),
                None => return usage(USAGE),
            },
            ("--prompts", _) => match words.next() {
                Some(path) => prompts = path.into(),
                None => return usage(USAGE),
            },
            (path, false) if !path.starts_with("--") => file = Some(path.to_string()),
            _ => return usage(USAGE),
        }
    }
    let Some(file) = file else {
        return usage(USAGE);
    };
    match run(&file, &model, &prompts) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("{}", paratype_inject::displayable(&err));
            1
        }
    }
}

fn run(file: &str, model: &str, prompts: &Path) -> Result<(), String> {
    let raw = fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let cases: Vec<Case> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .map_err(|e| format!("{file}: {e}"))?;
    let (prompts, problem) = PromptSet::load(prompts);
    if let Some(problem) = problem {
        return Err(problem);
    }
    let engine = FlowEngine::open(model).map_err(|e| format!("cannot load {model}: {e}"))?;
    let mut cfg = FlowConfig {
        prompts,
        ..FlowConfig::default()
    };
    for case in cases {
        cfg.mode = case.mode;
        let heard: Vec<&str> = case.heard.iter().map(String::as_str).collect();
        let hints: Vec<PhoneticHint> = case
            .hints
            .into_iter()
            .map(|(heard, canonical)| PhoneticHint {
                heard,
                canonical,
                score: 1.0,
            })
            .collect();
        let (out, decision) = clean_locally(&engine, &cfg, &case.languages, &heard, &hints)
            .map_err(|e| format!("{}: {e}", case.id))?;
        println!(
            "{}",
            json!({
                "id": case.id,
                "text": decision.text,
                "model_wrote": out.text,
                "check": decision.reason,
                "ms": (out.transcribe_ms * 10.0).round() / 10.0,
            })
        );
    }
    Ok(())
}
