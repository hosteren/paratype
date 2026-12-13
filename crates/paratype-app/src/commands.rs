//! The command line for people and agents. Every command that reports something
//! takes `--json`. Exit codes: 0 ok, 1 failed, 2 wrong usage, 3 not running.

use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use gtk4::gio;
use gtk4::gio::prelude::*;
use paratype_core_sys::Engine;
use paratype_hotkey::diagnose_input_permissions;
use paratype_inject::{collapse_loop, diagnose_inject, transcribe_via_api, SttProvider};
use serde_json::{json, Value};

use crate::config::{config_path, load, save, AppConfig};
use crate::{recognise, recordings};

pub const APP_ID: &str = "tech.trolle.Paratype";

const NOT_RUNNING: i32 = 3;

fn loaded_config() -> AppConfig {
    let (mut cfg, warning) = load(&config_path());
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    cfg.ensure_discovered_profiles();
    cfg
}

/// Splits `--flag` style switches from the other arguments.
fn split<'a>(args: &'a [String], flag: &str) -> (bool, Vec<&'a str>) {
    let found = args.iter().any(|a| a == flag);
    let rest = args.iter().map(String::as_str).filter(|a| *a != flag);
    (found, rest.collect())
}

fn print_json(value: &Value) {
    println!("{value:#}");
}

fn usage(text: &str) -> i32 {
    eprintln!("usage: paratype {text}");
    2
}

/// A handle to the running app on the session bus, if there is one.
fn running() -> Option<gio::Application> {
    let app = gio::Application::new(Some(APP_ID), gio::ApplicationFlags::default());
    app.register(None::<&gio::Cancellable>).ok()?;
    app.is_remote().then_some(app)
}

fn is_recording(app: &gio::Application) -> bool {
    app.action_state("recording")
        .and_then(|v| v.get::<bool>())
        .unwrap_or(false)
}

pub fn status(args: &[String]) -> i32 {
    let (as_json, _) = split(args, "--json");
    let app = running();
    let recording = app.as_ref().is_some_and(is_recording);
    if as_json {
        print_json(&json!({ "running": app.is_some(), "recording": recording }));
    } else if app.is_none() {
        println!("not running");
    } else {
        println!("running{}", if recording { ", recording" } else { "" });
    }
    if app.is_some() {
        0
    } else {
        NOT_RUNNING
    }
}

/// `toggle`, `start` or `stop`. Bind `paratype toggle` to a desktop shortcut to
/// dictate without giving anything access to the keyboard.
pub fn control(verb: &str) -> i32 {
    let Some(app) = running() else {
        eprintln!("paratype is not running: start it first");
        return NOT_RUNNING;
    };
    app.activate_action(verb, None);
    if let Some(bus) = app.dbus_connection() {
        if let Err(err) = bus.flush_sync(None::<&gio::Cancellable>) {
            eprintln!("could not reach the running app: {err}");
            return 1;
        }
    }
    0
}

pub fn doctor(args: &[String]) -> i32 {
    let (as_json, _) = split(args, "--json");
    let (cfg, warning) = load(&config_path());
    let keys = diagnose_input_permissions();
    let inject = diagnose_inject();
    let devices = paratype_audio::list_input_devices().unwrap_or_default();
    let tools = [
        ("wl-copy", inject.has_wl_copy),
        ("wl-paste", inject.has_wl_paste),
        ("wtype", inject.has_wtype),
        ("ydotool", inject.has_ydotool),
        ("xsel", inject.has_xsel),
        ("xdotool", inject.has_xdotool),
    ];
    let model_found = Path::new(&cfg.model_path).is_file();
    let speech_ready = cfg.stt.provider == SttProvider::Api || model_found;
    let report = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "core_version": paratype_core_sys::version(),
        "config_path": config_path(),
        "config_warning": warning,
        "speech_provider": if cfg.stt.provider == SttProvider::Api { "api" } else { "local" },
        "model_path": cfg.model_path,
        "model_found": model_found,
        "display_server": format!("{:?}", inject.display_server),
        "paste_tools": tools.iter().filter(|t| t.1).map(|t| t.0).collect::<Vec<_>>(),
        "keyboards_readable": keys.readable_keyboards,
        "keyboards_denied": keys.denied_devices,
        "hint": keys.hint,
        "microphones": devices.iter().map(|d| json!({
            "name": d.name, "id": d.id, "default": d.is_default,
        })).collect::<Vec<_>>(),
        "running": running().is_some(),
        "ready": speech_ready && !devices.is_empty(),
    });
    if as_json {
        print_json(&report);
    } else if let Value::Object(map) = &report {
        for (key, value) in map {
            match value {
                Value::String(s) => println!("{key:<20} {s}"),
                Value::Null => {}
                other => println!("{key:<20} {other}"),
            }
        }
    }
    i32::from(!(speech_ready && !devices.is_empty()))
}

/// The model for local recognition; none when speech goes to a server.
fn open_engine(cfg: &AppConfig) -> Result<Option<Engine>, i32> {
    if cfg.stt.provider == SttProvider::Api {
        return Ok(None);
    }
    Engine::open(&cfg.model_path).map(Some).map_err(|err| {
        eprintln!("cannot load {}: {err}", cfg.model_path);
        1
    })
}

/// A file's transcript, through the same path as a live dictation.
fn heard(cfg: &AppConfig, engine: Option<&Engine>, wav: &Path) -> Result<String, String> {
    let (samples, rate) = recordings::load_wav(wav)?;
    let (hypotheses, _) = recognise(cfg, engine, &samples, rate)?;
    Ok(hypotheses.into_iter().next().unwrap_or_default())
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

/// Transcribes audio files and prints the text. Nothing is typed or stored.
pub fn transcribe(args: &[String]) -> i32 {
    let (as_json, rest) = split(args, "--json");
    let mut cfg = loaded_config();
    let mut files = Vec::new();
    let mut words = rest.iter();
    while let Some(word) = words.next() {
        match *word {
            "--model" => match words.next() {
                Some(model) => cfg.model_path = (*model).to_string(),
                None => return usage("transcribe <file.wav>… [--model <path>] [--json]"),
            },
            file => files.push(PathBuf::from(file)),
        }
    }
    if files.is_empty() {
        return usage("transcribe <file.wav>… [--model <path>] [--json]");
    }
    let engine = match open_engine(&cfg) {
        Ok(engine) => engine,
        Err(code) => return code,
    };
    let mut failed = false;
    let mut results = Vec::new();
    for file in files {
        let text = heard(&cfg, engine.as_ref(), &file);
        match text {
            Ok(text) => {
                if !as_json {
                    println!("{text}");
                }
                results.push(json!({ "file": file, "text": text }));
            }
            Err(err) => {
                failed = true;
                eprintln!("{}: {err}", file.display());
                results.push(json!({ "file": file, "error": err }));
            }
        }
    }
    if as_json {
        print_json(&Value::Array(results));
    }
    i32::from(failed)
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
        let (errors, words) = recordings::word_errors(&clip.text, &text);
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

/// Keys whose value decides where audio or text is sent.
const SENDS_DATA: &[&str] = &["stt.provider", "stt.url", "flow.backend", "flow.endpoint"];

fn redact(value: &mut toml::Value) {
    if let toml::Value::Table(table) = value {
        for (key, item) in table.iter_mut() {
            if key == "api_key" && item.as_str().is_some_and(|s| !s.is_empty()) {
                *item = toml::Value::String("(set, hidden)".to_string());
            } else {
                redact(item);
            }
        }
    }
}

/// Returns `cfg` with one dotted key changed, checked against the config types.
fn with_value(cfg: &AppConfig, key: &str, raw: &str) -> Result<AppConfig, String> {
    let mut root = toml::Value::try_from(cfg).map_err(|e| e.to_string())?;
    let mut slot = &mut root;
    for part in key.split('.') {
        slot = slot
            .get_mut(part)
            .ok_or_else(|| format!("no setting named {key:?}: see `paratype config get`"))?;
    }
    let bad = |kind: &str| format!("{key} needs {kind}, got {raw:?}");
    *slot = match slot {
        toml::Value::String(_) => toml::Value::String(raw.to_string()),
        toml::Value::Boolean(_) => {
            toml::Value::Boolean(raw.parse().map_err(|_| bad("true or false"))?)
        }
        toml::Value::Integer(_) => {
            toml::Value::Integer(raw.parse().map_err(|_| bad("a whole number"))?)
        }
        toml::Value::Float(_) => toml::Value::Float(raw.parse().map_err(|_| bad("a number"))?),
        toml::Value::Array(_) => toml::Value::Array(
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| toml::Value::String(s.to_string()))
                .collect(),
        ),
        _ => return Err(format!("{key} is a group: set one of its values")),
    };
    root.try_into().map_err(|e: toml::de::Error| e.to_string())
}

pub fn config(args: &[String]) -> i32 {
    const USAGE: &str = "config get [key] [--json] | set <key> <value> [--allow-remote] | path";
    let (as_json, rest) = split(args, "--json");
    let allow_remote = rest.contains(&"--allow-remote");
    let rest: Vec<&str> = rest
        .into_iter()
        .filter(|a| *a != "--allow-remote")
        .collect();
    match rest.as_slice() {
        ["path"] => {
            println!("{}", config_path().display());
            0
        }
        ["get", keys @ ..] if keys.len() <= 1 => {
            let mut value = match toml::Value::try_from(load(&config_path()).0) {
                Ok(value) => value,
                Err(err) => {
                    eprintln!("{err}");
                    return 1;
                }
            };
            redact(&mut value);
            for part in keys.first().iter().flat_map(|k| k.split('.')) {
                let Some(next) = value.get(part) else {
                    eprintln!("no setting named {:?}", keys[0]);
                    return 1;
                };
                value = next.clone();
            }
            if as_json {
                print_json(&serde_json::to_value(&value).unwrap_or(Value::Null));
            } else if let toml::Value::Table(table) = &value {
                print!("{}", toml::to_string_pretty(table).unwrap_or_default());
            } else {
                println!("{value}");
            }
            0
        }
        ["set", key, raw] => {
            if key.ends_with("api_key") {
                eprintln!(
                    "a key on the command line ends up in shell history: set {key}_env to the \
                     name of an environment variable, or use Settings"
                );
                return 2;
            }
            let (current, warning) = load(&config_path());
            if let Some(warning) = warning {
                eprintln!("{warning}");
                return 1;
            }
            let next = match with_value(&current, key, raw) {
                Ok(next) => next,
                Err(err) => {
                    eprintln!("{err}");
                    return 1;
                }
            };
            let remote = SENDS_DATA.contains(key) && !matches!(*raw, "local" | "in_process");
            if remote && !allow_remote {
                eprintln!(
                    "{key} decides where your audio or text is sent. Nothing changed; add \
                     --allow-remote if you mean it."
                );
                return 1;
            }
            if let Err(err) = save(&config_path(), &next) {
                eprintln!("{err}");
                return 1;
            }
            println!("{key} = {raw}");
            if running().is_some() {
                println!(
                    "Restart Paratype to apply. Saving in its Settings window would undo this."
                );
            }
            0
        }
        _ => usage(USAGE),
    }
}

pub fn models(args: &[String]) -> i32 {
    let (as_json, rest) = split(args, "--json");
    if rest != ["list"] {
        return usage("models list [--json]");
    }
    let cfg = loaded_config();
    if as_json {
        let list: Vec<Value> = cfg
            .asr_profiles
            .iter()
            .map(|p| {
                json!({
                    "name": p.name, "path": p.model_path, "language": p.language,
                    "active": p.model_path == cfg.model_path,
                })
            })
            .collect();
        print_json(&Value::Array(list));
    } else {
        for p in &cfg.asr_profiles {
            let mark = if p.model_path == cfg.model_path {
                "*"
            } else {
                " "
            };
            println!("{mark} {:<24} {}", p.name, p.model_path);
        }
    }
    0
}

fn clip_name(wav: &Path) -> String {
    wav.file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

pub fn recordings_command(args: &[String]) -> i32 {
    const USAGE: &str = "recordings list [--json] | review | delete <name|all>";
    let (as_json, rest) = split(args, "--json");
    let clips = recordings::list(&recordings::dir());
    match rest.as_slice() {
        ["list"] => {
            if as_json {
                let list: Vec<Value> = clips
                    .iter()
                    .map(|wav| {
                        let mut v =
                            serde_json::to_value(recordings::read_note(wav)).unwrap_or_default();
                        v["name"] = Value::String(clip_name(wav));
                        v["wav"] = json!(wav);
                        v
                    })
                    .collect();
                print_json(&Value::Array(list));
            } else {
                for wav in &clips {
                    let note = recordings::read_note(wav);
                    println!(
                        "{}  {:>5.1}s  {}",
                        clip_name(wav),
                        note.duration_secs,
                        note.heard
                    );
                }
            }
            0
        }
        ["review"] => review(&clips),
        ["delete", which] => {
            let mut removed = 0;
            for wav in clips
                .iter()
                .filter(|w| *which == "all" || clip_name(w) == *which)
            {
                if fs::remove_file(wav).is_ok() {
                    let _ = fs::remove_file(wav.with_extension("json"));
                    removed += 1;
                }
            }
            println!("deleted {removed}");
            i32::from(removed == 0 && *which != "all")
        }
        _ => usage(USAGE),
    }
}

/// Plays each unchecked clip and asks what was really said.
fn review(clips: &[PathBuf]) -> i32 {
    let mut lines = std::io::stdin().lock().lines();
    let todo: Vec<&PathBuf> = clips
        .iter()
        .filter(|w| recordings::read_note(w).said.is_empty())
        .collect();
    println!(
        "{} clips to check. Type what you said, `.` if what was heard is right,\n\
         Enter to skip, `q` to stop.",
        todo.len()
    );
    for wav in todo {
        let note = recordings::read_note(wav);
        println!("\nheard: {}", note.heard);
        if Command::new("pw-play").arg(wav).status().is_err() {
            eprintln!("could not play the clip (pw-play)");
        }
        print!("said : ");
        let _ = std::io::stdout().flush();
        let Some(Ok(answer)) = lines.next() else {
            break;
        };
        let said = match answer.trim() {
            "q" => break,
            "" => continue,
            "." => note.heard.clone(),
            other => other.to_string(),
        };
        recordings::update(wav, |n| n.said = said);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_set_checks_names_and_types() {
        let base = AppConfig::default();
        let changed = with_value(&base, "flow.mode", "clean").unwrap();
        assert_ne!(changed.flow.mode, base.flow.mode);
        assert!(
            !with_value(&base, "preserve_clipboard", "false")
                .unwrap()
                .preserve_clipboard
        );
        assert!(with_value(&base, "flow.mode", "shouting").is_err());
        assert!(with_value(&base, "no_such_key", "1").is_err());
        assert!(with_value(&base, "whisper_beam_size", "many").is_err());
    }

    #[test]
    fn printed_config_hides_keys() {
        let mut cfg = AppConfig::default();
        cfg.stt.api_key = "sk-secret".to_string();
        let mut value = toml::Value::try_from(cfg).unwrap();
        redact(&mut value);
        assert!(!value.to_string().contains("sk-secret"));
    }
}
