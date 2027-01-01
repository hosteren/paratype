//! `paratype clean`: runs test cases through the cleanup the app uses, so models and
//! prompts are compared on what people get. `scripts/bench-cleanup.py` scores it.

use std::fs;
use std::path::Path;

use paratype_core_sys::FlowEngine;
use paratype_inject::{
    retrieve_phonetic_hints, should_skip_adaptive_flow, CleanupMode, FlowConfig, FlowVerifyMode,
    PhoneticHint, PromptSet,
};
use serde_json::json;

use crate::commands::{loaded_config, usage};
use crate::config::prompts_path;
use crate::pipeline::{clean_locally_with_uncertainty, verify_cleanup};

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
    #[serde(default)]
    uncertain: Vec<String>,
    #[serde(default)]
    avg_conf: Option<f32>,
    #[serde(default)]
    min_conf: Option<f32>,
}

fn clean_mode() -> CleanupMode {
    CleanupMode::Clean
}

struct CleanOpts {
    confidence_hints: bool,
    adaptive_gating: bool,
    adaptive_min_conf: f32,
    rover_alignment: bool,
    verify: FlowVerifyMode,
}

pub fn clean(args: &[String]) -> i32 {
    const USAGE: &str = "clean <cases.jsonl> [--model <file.gguf>] [--prompts <file.toml>] [--confidence-hints] [--adaptive-gating] [--adaptive-min-conf <f32>] [--rover] [--verify <off|diff|restt>]";
    let mut model = loaded_config().flow_model_path;
    let mut prompts = prompts_path();
    let mut file = None;
    let mut opts = CleanOpts {
        confidence_hints: false,
        adaptive_gating: false,
        adaptive_min_conf: 0.90,
        rover_alignment: false,
        verify: FlowVerifyMode::Off,
    };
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
            ("--confidence-hints", _) => opts.confidence_hints = true,
            ("--adaptive-gating", _) => opts.adaptive_gating = true,
            ("--rover", _) => opts.rover_alignment = true,
            ("--adaptive-min-conf", _) => match words.next().and_then(|s| s.parse::<f32>().ok()) {
                Some(v) => opts.adaptive_min_conf = v.clamp(0.0, 1.0),
                None => return usage(USAGE),
            },
            ("--verify", _) => match words.next().map(|s| s.to_ascii_lowercase()).as_deref() {
                Some("off") => opts.verify = FlowVerifyMode::Off,
                Some("diff") => opts.verify = FlowVerifyMode::Diff,
                Some("restt") => opts.verify = FlowVerifyMode::Restt,
                _ => return usage(USAGE),
            },
            (path, false) if !path.starts_with("--") => file = Some(path.to_string()),
            _ => return usage(USAGE),
        }
    }
    let Some(file) = file else {
        return usage(USAGE);
    };
    match run(&file, &model, &prompts, &opts) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("{}", paratype_inject::displayable(&err));
            1
        }
    }
}

fn run(file: &str, model: &str, prompts: &Path, opts: &CleanOpts) -> Result<(), String> {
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
        confidence_hints: opts.confidence_hints,
        adaptive_gating: opts.adaptive_gating,
        adaptive_min_conf: opts.adaptive_min_conf,
        rover_alignment: opts.rover_alignment,
        ..FlowConfig::default()
    };
    for case in cases {
        cfg.mode = case.mode;
        let heard: Vec<&str> = case.heard.iter().map(String::as_str).collect();
        let mut hints: Vec<PhoneticHint> = case
            .hints
            .into_iter()
            .map(|(heard, canonical)| PhoneticHint {
                heard,
                canonical,
                score: 1.0,
            })
            .collect();
        if hints.is_empty() && !cfg.vocabulary.is_empty() {
            hints = retrieve_phonetic_hints(&heard, &cfg.vocabulary, 5);
        }
        let fallback = heard.first().copied().unwrap_or_default().to_string();
        if should_skip_adaptive_flow(cfg.mode, &heard, &hints, case.avg_conf, case.min_conf, &cfg) {
            println!(
                "{}",
                json!({
                    "id": case.id,
                    "text": fallback,
                    "model_wrote": fallback,
                    "check": "adaptive_skip",
                    "verify": "skipped",
                    "adaptive_skip": true,
                    "ms": 0.0,
                })
            );
            continue;
        }
        let (out, decision) = clean_locally_with_uncertainty(
            &engine,
            &cfg,
            &case.languages,
            &heard,
            &hints,
            &case.uncertain,
        )
        .map_err(|e| format!("{}: {e}", case.id))?;
        let verify_verdict =
            verify_cleanup(opts.verify, cfg.mode, &fallback, &decision.text, &hints);
        let final_text = if verify_verdict.passed {
            decision.text
        } else {
            fallback
        };
        println!(
            "{}",
            json!({
                "id": case.id,
                "text": final_text,
                "model_wrote": out.text,
                "check": decision.reason,
                "verify": verify_verdict.reason,
                "adaptive_skip": false,
                "ms": (out.transcribe_ms * 10.0).round() / 10.0,
            })
        );
    }
    Ok(())
}
