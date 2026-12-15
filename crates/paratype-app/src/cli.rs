//! `paratype theme …`: the tools a person or agent needs to write a HUD theme.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use gtk4::gdk::Display;
use gtk4::gio::ApplicationFlags;
use gtk4::prelude::*;
use gtk4::{Application, CssProvider, STYLE_PROVIDER_PRIORITY_APPLICATION};
use paratype_audio::METER_BARS;
use paratype_core_sys::Engine;

use crate::config::{config_path, load, PillPosition, PreviewSize, PreviewStyle, ThemeMode};
use crate::pill::{PillPhase, PillWidgets};
use crate::recordings;
use crate::theme::{self, Theme};

pub const HELP: &str = "\
paratype                     start the dictation HUD
paratype --version
paratype doctor              is everything needed in place?
paratype status | toggle | start | stop     control the running app
paratype transcribe <file.wav>…             print what was said (nothing is typed)
paratype config get [key] | set <key> <value> | path
paratype models list
paratype recordings list | review | delete <name|all>
paratype replay [model]      transcribe kept recordings again and score them
paratype score <clips.jsonl> [--model m]    word error rates for a model

Add --json for machine-readable output. See docs/CLI.md.

paratype theme list                  built-in and user themes
paratype theme check <file|name>     validate a theme (syntax, colours, contrast)
paratype theme preview <file|name>   show the HUD with sample content
    --light                          use the light palette
    --state ready|recording|error    HUD state to show (default: recording)
    --png <out.png>                  write a screenshot and exit
";

/// A path to a `.toml` file, otherwise a theme name.
fn resolve(spec: &str) -> Result<Theme, String> {
    if spec.ends_with(".toml") {
        let raw = std::fs::read_to_string(spec).map_err(|e| format!("{spec}: {e}"))?;
        Theme::parse(&raw).map_err(|e| format!("{spec}:\n{e}"))
    } else {
        theme::load(spec, &theme::user_theme_dir())
    }
}

/// An error message with its line breaks but without terminal control characters:
/// it can quote text from a theme file that someone else wrote.
fn printable(text: &str) -> String {
    text.chars()
        .filter(|c| *c == '\n' || !c.is_control())
        .collect()
}

/// Returns the process exit code.
pub fn theme_command(args: &[String]) -> i32 {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["list"] => {
            let dir = theme::user_theme_dir();
            for id in theme::list_ids(&dir) {
                match theme::load(&id, &dir) {
                    Ok(t) => println!(
                        "{id:<16} {} — {}",
                        paratype_inject::displayable(&t.name),
                        paratype_inject::displayable(&t.description)
                    ),
                    Err(_) => println!("{id:<16} (invalid: run `paratype theme check {id}`)"),
                }
            }
            0
        }
        ["check", spec] => match resolve(spec) {
            Ok(t) => {
                println!("ok: {}", paratype_inject::displayable(&t.name));
                0
            }
            Err(err) => {
                eprintln!("{}", printable(&err));
                1
            }
        },
        ["preview", spec, options @ ..] => match preview_options(options).and_then(|opts| {
            let theme = resolve(spec)?;
            preview(theme, opts)
        }) {
            Ok(()) => 0,
            Err(err) => {
                eprintln!("{}", printable(&err));
                1
            }
        },
        _ => {
            eprint!("{HELP}");
            2
        }
    }
}

/// Runs every kept clip through a model, so changes can be compared without
/// speaking again. Returns the process exit code.
pub fn replay(model: Option<&str>) -> i32 {
    let cfg = load(&config_path()).0;
    let clips = recordings::list(&recordings::dir());
    if clips.is_empty() {
        eprintln!(
            "no recordings in {}: turn them on in Settings → Advanced",
            recordings::dir().display()
        );
        return 1;
    }
    let model = model.unwrap_or(&cfg.model_path);
    let engine = match Engine::open(model) {
        Ok(engine) => engine,
        Err(err) => {
            eprintln!("cannot load {model}: {err}");
            return 1;
        }
    };
    let (mut errors, mut total) = (0, 0);
    for wav in clips {
        let note = recordings::read_note(&wav);
        let heard = recordings::load_wav(&wav).and_then(|(samples, rate)| {
            let (hypotheses, _) = crate::recognise(&cfg, Some(&engine), &samples, rate)?;
            Ok(hypotheses.first().map_or("", |h| h.trim()).to_string())
        });
        println!(
            "{}  {:.1}s rms={:.3} {}",
            wav.file_name().unwrap_or_default().to_string_lossy(),
            note.duration_secs,
            note.peak_rms,
            note.bluetooth_codec
        );
        match heard {
            Ok(heard) => {
                println!("  now : {}", paratype_inject::displayable(&heard));
                if heard != note.heard {
                    println!("  was : {}", paratype_inject::displayable(&note.heard));
                }
                if !note.said.is_empty() {
                    println!("  said: {}", paratype_inject::displayable(&note.said));
                    let (e, n) = crate::score::word_errors(&note.said, &heard);
                    errors += e;
                    total += n;
                }
            }
            Err(err) => println!("  failed: {err}"),
        }
    }
    if total > 0 {
        println!(
            "word error rate {:.1}% over {total} reference words",
            100.0 * errors as f64 / total as f64
        );
    } else {
        println!("fill in \"said\" in the .json files to get a word error rate");
    }
    0
}

struct PreviewOptions {
    mode: ThemeMode,
    phase: PillPhase,
    png: Option<PathBuf>,
}

fn preview_options(mut words: &[&str]) -> Result<PreviewOptions, String> {
    let mut opts = PreviewOptions {
        mode: ThemeMode::Dark,
        phase: PillPhase::Recording,
        png: None,
    };
    loop {
        match words {
            [] => return Ok(opts),
            ["--light", rest @ ..] => {
                opts.mode = ThemeMode::Light;
                words = rest;
            }
            ["--state", state, rest @ ..] => {
                opts.phase = match *state {
                    "ready" => PillPhase::Ready,
                    "recording" => PillPhase::Recording,
                    "error" => PillPhase::Error,
                    other => return Err(format!("unknown state {other:?}")),
                };
                words = rest;
            }
            ["--png", path, rest @ ..] => {
                opts.png = Some(PathBuf::from(path));
                words = rest;
            }
            [other, ..] => return Err(format!("unknown option {other:?}")),
        }
    }
}

fn preview(theme: Theme, opts: PreviewOptions) -> Result<(), String> {
    let app = Application::builder()
        .flags(ApplicationFlags::NON_UNIQUE)
        .build();
    let failed = Rc::new(Cell::new(false));
    let failed_in_app = Rc::clone(&failed);
    let PreviewOptions { mode, phase, png } = opts;

    app.connect_activate(move |app| {
        let provider = CssProvider::new();
        provider.load_from_string(&theme.css(mode));
        if let Some(display) = Display::default() {
            gtk4::style_context_add_provider_for_display(
                &display,
                &provider,
                STYLE_PROVIDER_PRIORITY_APPLICATION,
            );
        }
        let pill = PillWidgets::build(
            app,
            PillPosition::Floating,
            Rc::new(|| {}),
            Rc::new(|| {}),
            Rc::new(|| {}),
            Rc::new(|_| {}),
        );
        pill.apply_theme(&theme, mode);
        pill.set_flair(PreviewStyle::Theme, PreviewSize::Standard);
        let (status, telemetry) = match phase {
            PillPhase::Ready => ("✓ Ready · Hold Alt+Super", "132 ms"),
            PillPhase::Error => ("✕ Mic error: no input device", "audio err"),
            _ => ("● Listening…", "2.4 s"),
        };
        pill.set_state(phase, status, telemetry);
        pill.set_preview(
            PreviewStyle::Theme,
            "",
            Some("Send the invoice before five, and copy in the team."),
            phase == PillPhase::Recording,
        );
        let mut bars = [0.0f32; METER_BARS];
        for (i, bar) in bars.iter_mut().enumerate() {
            *bar = 0.15 + 0.75 * ((i as f32 * 0.9).sin() * (i as f32 * 0.37).cos()).abs();
        }
        pill.update_bars(bars);
        pill.window.present();

        if let Some(path) = png.clone() {
            let app = app.clone();
            let window = pill.window.clone();
            let failed = Rc::clone(&failed_in_app);
            gtk4::glib::timeout_add_local_once(Duration::from_millis(700), move || {
                if let Err(err) = screenshot(&window, &path) {
                    eprintln!("screenshot failed: {err}");
                    failed.set(true);
                } else {
                    println!("wrote {}", path.display());
                }
                app.quit();
            });
        }
    });

    app.run_with_args::<&str>(&[]);
    if failed.get() {
        Err("preview failed".to_string())
    } else {
        Ok(())
    }
}

fn screenshot(window: &gtk4::Window, path: &Path) -> Result<(), String> {
    let child = window.child().ok_or("empty window")?;
    let (width, height) = (child.width(), child.height());
    if width == 0 || height == 0 {
        return Err("window was not mapped".to_string());
    }
    let paintable = gtk4::WidgetPaintable::new(Some(&child));
    let snapshot = gtk4::Snapshot::new();
    paintable.snapshot(&snapshot, f64::from(width), f64::from(height));
    let node = snapshot.to_node().ok_or("nothing was drawn")?;
    let renderer = window
        .native()
        .and_then(|n| n.renderer())
        .ok_or("no renderer")?;
    renderer
        .render_texture(&node, None)
        .save_to_png(path)
        .map_err(|e| e.to_string())
}
