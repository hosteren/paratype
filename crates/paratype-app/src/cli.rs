//! `paratype theme …`: the tools a person or agent needs to write a HUD theme.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use gtk4::gdk::Display;
use gtk4::gio::ApplicationFlags;
use gtk4::prelude::*;
use gtk4::{Application, CssProvider, STYLE_PROVIDER_PRIORITY_APPLICATION};
use paratype_core_sys::Engine;

use crate::config::{config_path, load, PillPosition, PreviewSize, PreviewStyle, ThemeMode};
use crate::look_page::sample_bars;
use crate::pill::{PillPhase, PillWidgets};
use crate::recordings;
use crate::theme::{self, Theme};

pub const HELP: &str = "\
paratype                     start the dictation HUD
paratype --version
paratype doctor              is everything needed in place?
paratype status | toggle | start | stop     control the running app
paratype repaste                            re-paste the last dictation
paratype rewrite [start|stop|toggle|<cmd>]  rewrite selected text by voice or instruction
paratype meet start | stop | status | summarize <file.md>
paratype annotate [screen|window|region] | list | show <id>
paratype mcp                                run read-only stdio MCP server for agents
paratype profile next | <name>              switch speech profile in the running app
paratype transcribe <file.wav>…             print what was said (nothing is typed)
paratype config get [key] | set <key> <value> | path
paratype models list
paratype history list | search <q> | stats | export <file> | clear
paratype recordings list | review | delete <name|all>
paratype replay [model]      transcribe kept recordings again and score them
paratype score <clips.jsonl> [--model m]    word error rates for a model
paratype clean <cases.jsonl> [--model m] [--prompts p]    run cleanup on test cases
paratype settings --png <folder>            pictures of every Settings page

Add --json for machine-readable output. See docs/CLI.md.

paratype theme list                  built-in and user themes
paratype theme new <id> [name]       copy a theme to your theme folder to edit
paratype theme add <file.toml>       check a theme file and add it to Settings
paratype theme describe <sentence>   have your cleanup model make three themes
paratype theme check <file|name>     validate a theme (syntax, colours, contrast)
paratype theme preview <file|name>   show the HUD; follows your edits as you save
    --light                          use the light palette
    --state recording                ready, recording, thinking, done, error or all
    --png <out.png>                  write a screenshot and exit
";

/// The text of a user theme or built-in, to start a new one from.
fn source(id: &str) -> Result<String, String> {
    let file = theme::user_theme_dir().join(format!("{id}.toml"));
    theme::load(id, &theme::user_theme_dir())?;
    if file.is_file() {
        return std::fs::read_to_string(file).map_err(|e| e.to_string());
    }
    let builtin = theme::BUILTIN.iter().find(|(name, _)| *name == id);
    Ok(builtin
        .map(|(_, raw)| (*raw).to_string())
        .unwrap_or_default())
}

fn add(id: &str, raw: Result<String, String>) -> i32 {
    match raw.and_then(|raw| theme::install(id, &raw, &theme::user_theme_dir())) {
        Ok(file) => {
            println!("wrote {}", file.display());
            println!("look: paratype theme preview {id} --state all");
            println!("use:  Settings → Look");
            0
        }
        Err(err) => {
            eprintln!("{}", printable(&err));
            1
        }
    }
}

fn describe(wish: &str, cfg: &crate::config::AppConfig) -> i32 {
    let made = match crate::pipeline::describe_look(cfg, None, wish) {
        Ok(made) => made,
        Err(err) => {
            eprintln!("{}", printable(&err));
            return 1;
        }
    };
    made.into_iter()
        .map(|raw| {
            let id = crate::maker::free_id(&raw, &theme::list_ids(&theme::user_theme_dir()));
            add(&id, Ok(raw))
        })
        .max()
        .unwrap_or(1)
}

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
        ["new", id] => add(id, source(theme::DEFAULT_THEME)),
        ["new", id, from] => add(id, source(from)),
        ["add", file] => {
            let path = Path::new(file);
            let id = path.file_stem().unwrap_or_default().to_string_lossy();
            let raw = std::fs::read_to_string(path).map_err(|e| format!("{file}: {e}"));
            add(&id, raw)
        }
        ["describe", wish] => describe(wish, &load(&config_path()).0),
        ["describe", wish, "--model", model] => {
            let mut cfg = load(&config_path()).0;
            cfg.flow.backend = paratype_inject::FlowBackend::InProcess;
            cfg.flow_model_path = (*model).to_string();
            describe(wish, &cfg)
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
            preview(spec, theme, opts)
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
    let mut cfg = load(&config_path()).0;
    let clips = recordings::list(&recordings::dir());
    if clips.is_empty() {
        eprintln!(
            "no recordings in {}: turn them on in Settings → Advanced",
            recordings::dir().display()
        );
        return 1;
    }
    if let Some(model) = model {
        cfg.use_file(model);
    }
    let model = &cfg.model_path;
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
    phases: Vec<PillPhase>,
    png: Option<PathBuf>,
}

fn preview_options(mut words: &[&str]) -> Result<PreviewOptions, String> {
    let mut opts = PreviewOptions {
        mode: ThemeMode::Dark,
        phases: vec![PillPhase::Recording],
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
                opts.phases = match *state {
                    "ready" => vec![PillPhase::Ready],
                    "recording" => vec![PillPhase::Recording],
                    "thinking" => vec![PillPhase::Transcribing],
                    "done" => vec![PillPhase::Done],
                    "error" => vec![PillPhase::Error],
                    "all" => vec![
                        PillPhase::Ready,
                        PillPhase::Recording,
                        PillPhase::Transcribing,
                        PillPhase::Done,
                        PillPhase::Error,
                    ],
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

fn sample_pill(app: &Application, phase: PillPhase) -> PillWidgets {
    let pill = PillWidgets::build(
        app,
        PillPosition::Floating,
        Rc::new(|| {}),
        Rc::new(|| {}),
        Rc::new(|| {}),
        Rc::new(|_| {}),
    );
    pill.set_flair(PreviewStyle::Theme, PreviewSize::Standard);
    pill.set_preview(
        PreviewStyle::Theme,
        "",
        Some("Send the invoice before five, and copy in the team."),
        phase == PillPhase::Recording,
    );
    pill
}

fn sample_state(pill: &PillWidgets, phase: PillPhase) {
    let (status, telemetry) = match phase {
        PillPhase::Ready => ("✓ Ready · Hold Alt+Super", "132 ms"),
        PillPhase::Recording => ("● Listening…", "2.4 s"),
        PillPhase::Transcribing => ("● Transcribing…", "2.4 s"),
        PillPhase::Done => ("✓ [wl-copy] Send the invoice…", "132 ms"),
        PillPhase::Error => ("✕ Mic error: no input device", "audio err"),
    };
    pill.set_state(phase, status, telemetry);
}

/// When the theme's file last changed. `None` for a built-in.
fn saved_at(spec: &str) -> Option<std::time::SystemTime> {
    let file = if spec.ends_with(".toml") {
        PathBuf::from(spec)
    } else {
        theme::user_theme_dir().join(format!("{spec}.toml"))
    };
    std::fs::metadata(file).ok()?.modified().ok()
}

fn preview(spec: &str, theme: Theme, opts: PreviewOptions) -> Result<(), String> {
    let app = Application::builder()
        .flags(ApplicationFlags::NON_UNIQUE)
        .build();
    let failed = Rc::new(Cell::new(false));
    let failed_in_app = Rc::clone(&failed);
    let PreviewOptions { mode, phases, png } = opts;
    let spec = spec.to_string();

    app.connect_activate(move |app| {
        let provider = CssProvider::new();
        if let Some(display) = Display::default() {
            gtk4::style_context_add_provider_for_display(
                &display,
                &provider,
                STYLE_PROVIDER_PRIORITY_APPLICATION,
            );
        }
        let pills: Vec<(PillPhase, PillWidgets)> = phases
            .iter()
            .map(|phase| (*phase, sample_pill(app, *phase)))
            .collect();
        let dress = move |theme: &Theme, pills: &[(PillPhase, PillWidgets)]| {
            provider.load_from_string(&theme.css(mode));
            for (phase, pill) in pills {
                pill.apply_theme(theme, mode);
                sample_state(pill, *phase);
            }
        };
        dress(&theme, &pills);

        let window = pills[0].1.window.clone();
        if pills.len() > 1 {
            // One picture of every state, so nothing is judged from a single look.
            let sheet = gtk4::Box::new(gtk4::Orientation::Vertical, 14);
            sheet.set_margin_top(12);
            sheet.set_margin_bottom(12);
            sheet.set_margin_start(12);
            sheet.set_margin_end(12);
            for (_, pill) in &pills {
                let child = pill.window.child();
                pill.window.set_child(None::<&gtk4::Widget>);
                if let Some(child) = child {
                    sheet.append(&child);
                }
            }
            window.set_child(Some(&sheet));
        }
        window.present();

        let started = Instant::now();
        let still = png.is_some();
        let mut seen = saved_at(&spec);
        let spec = spec.clone();
        gtk4::glib::timeout_add_local(Duration::from_millis(35), move || {
            let time = started.elapsed().as_secs_f32();
            for (phase, pill) in &pills {
                if *phase == PillPhase::Recording {
                    pill.update_bars(sample_bars(if still { 0.0 } else { time }));
                }
                pill.animate();
            }
            let now = saved_at(&spec);
            if now != seen {
                seen = now;
                match resolve(&spec) {
                    Ok(theme) => {
                        dress(&theme, &pills);
                        println!("reloaded");
                    }
                    Err(err) => eprintln!("{}", printable(&err)),
                }
            }
            gtk4::glib::ControlFlow::Continue
        });

        if let Some(path) = png.clone() {
            let app = app.clone();
            let failed = Rc::clone(&failed_in_app);
            gtk4::glib::timeout_add_local_once(Duration::from_millis(1100), move || {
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

/// `paratype settings --png <folder>`: a picture of every Settings page, for the
/// documentation and for checking a change by eye. Nothing is recorded or saved.
pub fn settings_pictures(args: &[String]) -> i32 {
    let [flag, folder] = args else {
        return crate::commands::usage("settings --png <folder>");
    };
    if flag != "--png" {
        return crate::commands::usage("settings --png <folder>");
    }
    let folder = PathBuf::from(folder);
    if let Err(err) = std::fs::create_dir_all(&folder) {
        eprintln!("{}: {err}", folder.display());
        return 1;
    }
    let app = Application::builder()
        .flags(ApplicationFlags::NON_UNIQUE)
        .build();
    app.connect_activate(move |app| {
        let cfg = load(&config_path()).0;
        let provider = CssProvider::new();
        let theme = crate::active_theme(&cfg).0;
        provider.load_from_string(&theme.css(cfg.theme));
        if let Some(display) = Display::default() {
            gtk4::style_context_add_provider_for_display(
                &display,
                &provider,
                STYLE_PROVIDER_PRIORITY_APPLICATION,
            );
        }
        let state = Rc::new(std::cell::RefCell::new(crate::settings::resting_state(cfg)));
        let (tx, _) = std::sync::mpsc::channel();
        let no_bar = Rc::new(std::cell::RefCell::new(None));
        let (window, stack) =
            crate::settings::show_settings_window(app, state, &provider, no_bar, tx);
        let pages: Vec<String> = [
            "general", "models", "words", "rules", "history", "prompts", "look", "advanced",
        ]
        .map(String::from)
        .into();
        let (app, folder, step) = (app.clone(), folder.clone(), Cell::new(0));
        gtk4::glib::timeout_add_local(Duration::from_millis(500), move || {
            let n = step.replace(step.get() + 1);
            if n > 0 {
                let path = folder.join(format!("{}.png", pages[n - 1]));
                match screenshot(&window, &path) {
                    Ok(()) => println!("wrote {}", path.display()),
                    Err(err) => eprintln!("{}: {err}", path.display()),
                }
            }
            let Some(page) = pages.get(n) else {
                app.quit();
                return gtk4::glib::ControlFlow::Break;
            };
            stack.set_visible_child_name(page);
            gtk4::glib::ControlFlow::Continue
        });
    });
    app.run_with_args::<&str>(&[]);
    0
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
