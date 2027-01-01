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
use paratype_inject::{diagnose_inject, SttProvider};
use serde_json::{json, Value};

use crate::config::{config_path, load, save, AppConfig};
use crate::{recognise, recordings};

pub const APP_ID: &str = "tech.trolle.Paratype";

const NOT_RUNNING: i32 = 3;

pub(crate) fn loaded_config() -> AppConfig {
    let (mut cfg, warning) = load(&config_path());
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    cfg.ensure_discovered_profiles();
    cfg
}

/// Splits `--flag` style switches from the other arguments.
pub(crate) fn split<'a>(args: &'a [String], flag: &str) -> (bool, Vec<&'a str>) {
    let found = args.iter().any(|a| a == flag);
    let rest = args.iter().map(String::as_str).filter(|a| *a != flag);
    (found, rest.collect())
}

pub(crate) fn print_json(value: &Value) {
    println!("{value:#}");
}

pub(crate) fn usage(text: &str) -> i32 {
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

/// `paratype annotate [screen|window|region] | list [--json] | show <id>`
pub fn annotate(args: &[String]) -> i32 {
    const USAGE: &str = "annotate [screen|window|region] | list [--json] | show <id>";
    let (as_json, rest) = split(args, "--json");
    match rest.as_slice() {
        [] => send("annotate", Some(&"screen".to_variant())),
        [mode @ ("screen" | "window" | "region" | "area")] => {
            send("annotate", Some(&mode.to_variant()))
        }
        ["list"] => {
            let items = crate::annotate::list_bundles(&crate::annotate::dir(), 50);
            if as_json {
                let arr: Vec<Value> = items
                    .into_iter()
                    .map(|(dir, m)| {
                        json!({
                            "id": m.id,
                            "created_ms": m.created_ms,
                            "target_window": m.target_window,
                            "duration_secs": m.duration_secs,
                            "transcript": m.transcript,
                            "stroke_count": m.strokes.len(),
                            "bundle_dir": dir,
                            "summary_path": dir.join("summary.md"),
                        })
                    })
                    .collect();
                print_json(&Value::Array(arr));
            } else {
                for (dir, m) in items {
                    let fallback = dir.to_string_lossy();
                    println!(
                        "{}  {}  {}",
                        crate::history::format_timestamp_short(m.created_ms),
                        m.id,
                        paratype_inject::displayable(if m.transcript.is_empty() {
                            fallback.as_ref()
                        } else {
                            &m.transcript
                        })
                    );
                }
            }
            0
        }
        ["show", id] => {
            let found = crate::annotate::list_bundles(&crate::annotate::dir(), 500)
                .into_iter()
                .find(|(_, m)| m.id == *id);
            let Some((dir, m)) = found else {
                eprintln!("annotation not found: {id}");
                return 1;
            };
            if as_json {
                print_json(&serde_json::to_value(&m).unwrap_or_default());
            } else {
                let raw_summary = if crate::annotate::is_safe_bundle_rel_path(&m.summary_file) {
                    fs::read_to_string(dir.join(&m.summary_file))
                        .unwrap_or_else(|_| crate::annotate::format_annotation_summary(&m))
                } else {
                    crate::annotate::format_annotation_summary(&m)
                };
                let safe: String = raw_summary
                    .chars()
                    .filter(|&c| c == '\n' || c == '\t' || !c.is_control())
                    .collect();
                print!("{safe}");
            }
            0
        }
        _ => usage(USAGE),
    }
}

/// Starts/stops a dual-track meeting recording on the running daemon, checks
/// status, or summarizes a saved Markdown transcript.
pub fn meet(args: &[String]) -> i32 {
    const USAGE: &str = "meet start | stop | status | summarize <file.md>";
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["start"] => send("meet", Some(&"start".to_variant())),
        ["stop"] => send("meet", Some(&"stop".to_variant())),
        ["status"] => match running() {
            Some(app) => {
                let active = app
                    .action_state("meeting")
                    .and_then(|v| v.get::<bool>())
                    .unwrap_or(false);
                println!("{}", if active { "recording meeting" } else { "idle" });
                0
            }
            None => {
                println!("not running");
                NOT_RUNNING
            }
        },
        ["summarize", file] => {
            let text = match fs::read_to_string(file) {
                Ok(t) => t,
                Err(err) => {
                    eprintln!("{file}: {err}");
                    return 1;
                }
            };
            let cfg = loaded_config();
            match crate::meeting::summarize_meeting(&cfg, None, &text) {
                Ok(summary) => {
                    println!("{summary}");
                    0
                }
                Err(err) => {
                    eprintln!("{err}");
                    1
                }
            }
        }
        _ => usage(USAGE),
    }
}

/// Triggers re-pasting the most recent dictation (via daemon if running, or
/// newest local history entry when `save_history` is enabled).
pub fn repaste() -> i32 {
    if running().is_some() {
        return send("repaste", None);
    }
    let cfg = loaded_config();
    if !cfg.save_history {
        eprintln!("paratype is not running and local history is disabled");
        return NOT_RUNNING;
    }
    let entries = crate::history::load_all(&crate::history::path());
    let Some(last) = entries.last() else {
        eprintln!("no saved history entries to re-paste");
        return 1;
    };
    match paratype_inject::inject_text_with_options(&last.final_text, cfg.preserve_clipboard, true)
    {
        Ok(backend) => {
            eprintln!("[paratype] repasted via backend={backend}");
            0
        }
        Err(err) => {
            eprintln!("{err}");
            1
        }
    }
}

/// `toggle`, `start` or `stop`. Bind `paratype toggle` to a desktop shortcut to
/// dictate without giving anything access to the keyboard.
pub fn control(verb: &str) -> i32 {
    send(verb, None)
}

/// Triggers voice rewrite on the running daemon (`start` | `stop` | `toggle`),
/// or runs a headless rewrite directly on the primary selection for `<instruction>`.
pub fn rewrite(args: &[String]) -> i32 {
    let (from_clipboard, rest) = split(args, "--from-clipboard");
    match rest.as_slice() {
        [] | ["toggle"] => send("rewrite", Some(&"toggle".to_variant())),
        ["start"] => send("rewrite", Some(&"start".to_variant())),
        ["stop"] => send("rewrite", Some(&"stop".to_variant())),
        words => {
            let instruction = words.join(" ");
            let selection = match paratype_inject::command_mode::read_selection(from_clipboard) {
                Ok(sel) => sel,
                Err(err) => {
                    eprintln!("{err}");
                    return 1;
                }
            };
            let cfg = loaded_config();
            let (text, ms) = match crate::rewrite_selection_headless(&cfg, &selection, &instruction)
            {
                Ok(out) => out,
                Err(err) => {
                    eprintln!("{err}");
                    return 1;
                }
            };
            match paratype_inject::inject_text_with_options(&text, cfg.preserve_clipboard, true) {
                Ok(backend) => {
                    eprintln!("[paratype] rewrite backend={backend} flow={ms:.1}ms");
                    0
                }
                Err(err) => {
                    eprintln!("{err}");
                    1
                }
            }
        }
    }
}

fn send(verb: &str, what: Option<&gtk4::glib::Variant>) -> i32 {
    let Some(app) = running() else {
        eprintln!("paratype is not running: start it first");
        return NOT_RUNNING;
    };
    app.activate_action(verb, what);
    if let Some(bus) = app.dbus_connection() {
        if let Err(err) = bus.flush_sync(None::<&gio::Cancellable>) {
            eprintln!("could not reach the running app: {err}");
            return 1;
        }
    }
    0
}

/// Switches the running app to another speech profile: `next` or a name.
pub fn profile(args: &[String]) -> i32 {
    let (allow_remote, rest) = split(args, "--allow-remote");
    let [wanted] = rest.as_slice() else {
        return usage("profile next | <name> [--allow-remote]");
    };
    let name = if *wanted == "next" { "" } else { *wanted };
    if !name.is_empty() {
        let mut cfg = loaded_config();
        // Ticking a server for quick switching was a yes to using it.
        let ticked = cfg.quick_profiles.iter().any(|q| q == name);
        if let Err(err) = cfg.select_profile(name) {
            eprintln!("{err}");
            return 1;
        }
        if cfg.stt.provider == SttProvider::Api && !ticked && !allow_remote {
            eprintln!(
                "{name} sends your audio to {}. Nothing changed; add --allow-remote if you mean it.",
                cfg.stt.url
            );
            return 1;
        }
    }
    send("profile", Some(&name.to_variant()))
}

pub fn doctor(args: &[String]) -> i32 {
    let (as_json, _) = split(args, "--json");
    let (mut cfg, warning) = load(&config_path());
    // As at startup, so this reports the model that would really be used.
    cfg.ensure_discovered_profiles();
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
        "audio_sent_to": (cfg.stt.provider == SttProvider::Api).then_some(&cfg.stt.url),
        "text_sent_to": crate::text_leaves(&cfg, Path::new(&cfg.flow_model_path).is_file())
            .then_some(&cfg.flow.endpoint),
        "microphone_missing": (!cfg.audio_device.is_empty())
            .then(|| crate::mic_instead_of(&cfg.audio_device, &devices))
            .flatten()
            .map(|_| &cfg.audio_device),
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
pub(crate) fn open_engine(cfg: &AppConfig) -> Result<Option<Engine>, i32> {
    if cfg.stt.provider == SttProvider::Api {
        return Ok(None);
    }
    paratype_core_sys::set_whisper_params(cfg.whisper_beam_size, cfg.whisper_temp_inc);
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

/// Transcribes audio files and prints the text. Nothing is typed or stored.
pub fn transcribe(args: &[String]) -> i32 {
    const USAGE: &str =
        "transcribe <file.wav>… [--model <path>] [--lang <lang>] [--words] [--nbest] [--json]";
    let (as_json, rest) = split(args, "--json");
    let mut cfg = loaded_config();
    let mut files = Vec::new();
    let mut with_words = false;
    let mut with_nbest = false;
    let mut words = rest.iter();
    while let Some(word) = words.next() {
        match *word {
            "--model" => match words.next() {
                Some(model) => cfg.use_file(model),
                None => return usage(USAGE),
            },
            "--lang" => match words.next() {
                Some(lang) => {
                    cfg.language = (*lang).to_string();
                    cfg.profile.clear();
                }
                None => return usage(USAGE),
            },
            "--words" => with_words = true,
            "--nbest" => with_nbest = true,
            file => files.push(PathBuf::from(file)),
        }
    }
    if files.is_empty() {
        return usage(USAGE);
    }
    let engine = match open_engine(&cfg) {
        Ok(engine) => engine,
        Err(code) => return code,
    };
    let mut failed = false;
    let mut results = Vec::new();
    for file in files {
        let outcome = if with_words || with_nbest {
            recordings::load_wav(&file).and_then(|(samples, rate)| {
                let lang = cfg.effective_asr_language();
                let eng = engine.as_ref().ok_or("no local engine loaded")?;
                let mut text = String::new();
                let mut ms = 0.0;
                let mut avg_conf = None;
                let mut min_conf = None;
                let mut word_list = None;
                let mut hypotheses = None;
                if with_words {
                    let wout = eng
                        .transcribe_pcm_words_with_prompt(&samples, rate, lang, None)
                        .map_err(|e| e.to_string())?;
                    text = wout.text;
                    ms += wout.transcribe_ms;
                    if !wout.words.is_empty() {
                        avg_conf = Some(wout.avg_conf);
                        min_conf = Some(wout.min_conf);
                    }
                    word_list = Some(wout.words);
                }
                if with_nbest {
                    let nb = eng
                        .transcribe_pcm_nbest_with_prompt(&samples, rate, 6, 3, lang, None)
                        .map_err(|e| e.to_string())?;
                    ms += nb.transcribe_ms;
                    if text.is_empty() {
                        text = nb
                            .hypotheses
                            .first()
                            .map(|h| h.text.clone())
                            .unwrap_or_default();
                    }
                    hypotheses = Some(
                        nb.hypotheses
                            .into_iter()
                            .map(|h| h.text)
                            .collect::<Vec<_>>(),
                    );
                }
                let mut obj = json!({
                    "file": file,
                    "text": text,
                    "ms": (ms * 10.0).round() / 10.0,
                });
                if let Some(a) = avg_conf {
                    obj["avg_conf"] = json!(a);
                }
                if let Some(m) = min_conf {
                    obj["min_conf"] = json!(m);
                }
                if let Some(w) = word_list {
                    obj["words"] = json!(w);
                }
                if let Some(h) = hypotheses {
                    obj["hypotheses"] = json!(h);
                }
                Ok((text, obj))
            })
        } else {
            heard(&cfg, engine.as_ref(), &file)
                .map(|text| (text.clone(), json!({ "file": file, "text": text })))
        };
        match outcome {
            Ok((text, obj)) => {
                if !as_json {
                    println!("{}", paratype_inject::displayable(&text));
                }
                results.push(obj);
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

/// Keys whose value decides where audio or text is sent.
const SENDS_DATA: &[&str] = &["stt.provider", "stt.url", "flow.backend", "flow.endpoint"];

fn redact(value: &mut toml::Value) {
    if let toml::Value::Array(items) = value {
        items.iter_mut().for_each(redact);
    } else if let toml::Value::Table(table) = value {
        for (key, item) in table.iter_mut() {
            if (key == "api_key" || key == "token") && item.as_str().is_some_and(|s| !s.is_empty())
            {
                *item = toml::Value::String("(set, hidden)".to_string());
            } else {
                redact(item);
            }
        }
    }
}

/// `with_value`, with the speech profile kept in step.
fn changed(cfg: &AppConfig, key: &str, raw: &str) -> Result<AppConfig, String> {
    let mut next = with_value(cfg, key, raw)?;
    if key == "profile" {
        next.select_profile(raw)?;
    } else {
        next.follow_edits(cfg);
    }
    Ok(next)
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
    const USAGE: &str =
        "config get [key] [--json] | set <key> <value> [--allow-remote] [--allow-exec] | path";
    let (as_json, rest) = split(args, "--json");
    let allow_remote = rest.contains(&"--allow-remote");
    let allow_exec = rest.contains(&"--allow-exec");
    let rest: Vec<&str> = rest
        .into_iter()
        .filter(|a| *a != "--allow-remote" && *a != "--allow-exec")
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
            } else if let toml::Value::String(text) = &value {
                // Bare, so a script can use it as it is.
                println!("{text}");
            } else {
                println!("{value}");
            }
            0
        }
        ["set", key, raw] => {
            if key.ends_with("api_key") || key.ends_with("token") {
                eprintln!(
                    "a key or token on the command line ends up in shell history: configure it \
                     via an environment variable or Settings"
                );
                return 2;
            }
            let (mut current, warning) = load(&config_path());
            if let Some(warning) = warning {
                eprintln!("{warning}");
                return 1;
            }
            if matches!(*key, "profile" | "language") {
                current.ensure_discovered_profiles();
            }
            let next = match changed(&current, key, raw) {
                Ok(next) => next,
                Err(err) => {
                    eprintln!("{err}");
                    return 1;
                }
            };
            if *key == "flow.transform_command" && !raw.trim().is_empty() && !allow_exec {
                eprintln!(
                    "flow.transform_command runs an external program after each dictation. \
                     Nothing changed; add --allow-exec if you mean it."
                );
                return 1;
            }
            let stays = matches!(*raw, "local" | "in_process" | "in-process");
            let to_server = *key == "profile" && next.stt.provider == SttProvider::Api;
            let remote = to_server || (SENDS_DATA.contains(key) && !stays);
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
                    "Restart Paratype to apply (for a speech profile, `paratype profile <name>` does \
                     not need that). Saving in its Settings window would undo this."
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
                    "server": p.server().map(|s| &s.url), "active": p.name == cfg.profile,
                })
            })
            .collect();
        print_json(&Value::Array(list));
    } else {
        for p in &cfg.asr_profiles {
            let mark = if p.name == cfg.profile { "*" } else { " " };
            let place = p.server().map_or(&p.model_path, |s| &s.url);
            println!("{mark} {:<24} {place}", p.name);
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
                        paratype_inject::displayable(&note.heard)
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
        println!("\nheard: {}", paratype_inject::displayable(&note.heard));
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

/// `paratype history list [--limit N] | search <q> | stats | export <file> | clear [--json]`
pub fn history_command(args: &[String]) -> i32 {
    const USAGE: &str =
        "history list [--limit N] | search <query> | stats | export <file> | clear [--json]";
    let (as_json, rest) = split(args, "--json");
    let file = crate::history::path();
    let cfg = loaded_config();
    match rest.as_slice() {
        ["list"] | ["list", "--limit", _] => {
            let limit = match rest.as_slice() {
                ["list", "--limit", n] => n.parse::<usize>().unwrap_or(50),
                _ => 50,
            };
            let all = crate::history::load_all(&file);
            let hits = crate::history::search(&all, "", limit);
            print_history_hits(&hits, as_json);
            0
        }
        ["search", query @ ..] if !query.is_empty() => {
            let q = query.join(" ");
            let all = crate::history::load_all(&file);
            let hits = crate::history::search(&all, &q, 100);
            print_history_hits(&hits, as_json);
            0
        }
        ["stats"] => {
            let all = crate::history::load_all(&file);
            let stats = crate::history::compute_stats(&all, f32::from(cfg.baseline_typing_wpm));
            if as_json {
                print_json(&serde_json::to_value(&stats).unwrap_or_default());
            } else {
                println!(
                    "entries: {}\nwords: {}\naudio_secs: {:.1}\navg_wpm: {:.1}\nest_mins_saved: {:.1}\nstreak_days: {} (longest {})",
                    stats.total_entries,
                    stats.total_words,
                    stats.total_audio_secs,
                    stats.avg_wpm,
                    stats.estimated_mins_saved,
                    stats.current_streak_days,
                    stats.longest_streak_days
                );
            }
            0
        }
        ["export", out] => match crate::history::export_json(&file, Path::new(out)) {
            Ok(n) => {
                if as_json {
                    print_json(&json!({ "exported": n, "path": out }));
                } else {
                    println!("exported {n} entries to {out}");
                }
                0
            }
            Err(err) => {
                eprintln!("{err}");
                1
            }
        },
        ["clear"] => match crate::history::clear(&file) {
            Ok(()) => {
                if as_json {
                    print_json(&json!({ "cleared": true }));
                } else {
                    println!("cleared");
                }
                0
            }
            Err(err) => {
                eprintln!("{err}");
                1
            }
        },
        _ => usage(USAGE),
    }
}

fn print_history_hits(hits: &[&crate::history::HistoryEntry], as_json: bool) {
    if as_json {
        print_json(&serde_json::to_value(hits).unwrap_or_default());
    } else {
        for e in hits {
            println!(
                "{}  {}  {:<9}  {}",
                crate::history::format_timestamp_short(e.id),
                e.id,
                e.kind.as_str(),
                paratype_inject::displayable(&e.final_text)
            );
        }
    }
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
    fn choosing_a_profile_by_name_brings_its_server() {
        let mut base = AppConfig::default();
        base.asr_profiles.push(crate::config::AsrProfile {
            name: "Server".to_string(),
            model_path: String::new(),
            language: "en".to_string(),
            stt: Some(paratype_inject::SttConfig {
                provider: SttProvider::Api,
                ..Default::default()
            }),
        });
        let next = changed(&base, "profile", "Server").unwrap();
        assert_eq!(next.stt.provider, SttProvider::Api);
        assert_eq!(next.profile, "Server");
        assert!(changed(&base, "profile", "Nobody").is_err());
        let back = changed(&next, "stt.provider", "local").unwrap();
        assert_eq!(back.profile, "");
    }

    #[test]
    fn printed_config_hides_keys() {
        let mut cfg = AppConfig::default();
        cfg.stt.api_key = "sk-secret".to_string();
        cfg.local_api.token = "tok-secret".to_string();
        cfg.asr_profiles.push(crate::config::AsrProfile {
            name: "Server".to_string(),
            model_path: String::new(),
            language: "en".to_string(),
            stt: Some(cfg.stt.clone()),
        });
        let mut value = toml::Value::try_from(cfg).unwrap();
        redact(&mut value);
        let dumped = value.to_string();
        assert!(!dumped.contains("sk-secret"));
        assert!(!dumped.contains("tok-secret"));
    }

    #[test]
    fn transform_command_config_roundtrips_and_defaults_empty() {
        let cfg = AppConfig::default();
        assert!(cfg.flow.transform_command.is_empty());
        let next = with_value(&cfg, "flow.transform_command", "cat").unwrap();
        assert_eq!(next.flow.transform_command, "cat");
    }
}
