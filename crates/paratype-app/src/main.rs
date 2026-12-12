mod config;
mod pill;
mod theme;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

use gtk4::gdk::Display;
use gtk4::prelude::*;
use gtk4::{
    Application, Box as GtkBox, Button, CssProvider, DropDown, Entry, Label, Orientation, Switch,
    Window, STYLE_PROVIDER_PRIORITY_APPLICATION,
};
use paratype_audio::{list_input_devices, passes_noise_gate, AudioRecorder, METER_BARS};
use paratype_core_sys::{Engine, FlowEngine};
use paratype_hotkey::{diagnose_input_permissions, spawn_listener, HotkeyEvent, HotkeyMode};
use paratype_inject::{
    build_flow_system_prompt, clean_with_flow_fail_open, diagnose_inject, inject_text,
    strip_thinking_blocks, transcribe_via_larynx, CleanupMode,
};

use crate::config::{config_path, load_or_default, save, AppConfig, PillPosition, ThemeMode};
use crate::pill::{PillPhase, PillWidgets};

enum WorkerMsg {
    Finished {
        text: String,
        stt_ms: f64,
        flow_ms: f64,
        backend: String,
    },
    EmptyOrQuiet,
    Failed(String),
}

struct RuntimeState {
    cfg: AppConfig,
    recorder: Option<AudioRecorder>,
    engine: Option<Arc<Engine>>,
    flow_engine: Option<Arc<FlowEngine>>,
    recording: bool,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--doctor") {
        print_doctor();
        return;
    }

    let app = Application::builder()
        .application_id("tech.trolle.Paratype")
        .build();

    app.connect_activate(build_ui);
    app.run();
}

fn print_doctor() {
    let cfg = load_or_default(&config_path());
    let hk = diagnose_input_permissions();
    let inj = diagnose_inject();
    println!("Paratype Doctor");
    println!("  core_version       : {}", paratype_core_sys::version());
    println!("  config_path        : {}", config_path().display());
    println!("  model_path         : {}", cfg.model_path);
    println!("  flow_model_path    : {}", cfg.flow_model_path);
    println!("  display_server     : {:?}", inj.display_server);
    println!(
        "  inject_tools       : wl-copy={} wl-paste={} wtype={} ydotool={} xsel={} xdotool={}",
        inj.has_wl_copy,
        inj.has_wl_paste,
        inj.has_wtype,
        inj.has_ydotool,
        inj.has_xsel,
        inj.has_xdotool
    );
    println!(
        "  evdev_keyboards    : {} readable / {} denied ({} total)",
        hk.readable_keyboards, hk.denied_devices, hk.total_event_nodes
    );
    if let Some(hint) = hk.hint {
        println!("  action_needed      : {hint}");
    }
    if let Ok(devs) = list_input_devices() {
        for dev in devs {
            let tag = if dev.is_default { " (default)" } else { "" };
            println!("  audio_input        : {}{}", dev.name, tag);
        }
    }
}

fn build_ui(app: &Application) {
    let cfg = load_or_default(&config_path());
    let provider = CssProvider::new();
    provider.load_from_string(theme::build_css(cfg.theme));
    if let Some(display) = Display::default() {
        gtk4::style_context_add_provider_for_display(
            &display,
            &provider,
            STYLE_PROVIDER_PRIORITY_APPLICATION,
        );
    }

    let state = Rc::new(RefCell::new(RuntimeState {
        cfg: cfg.clone(),
        recorder: None,
        engine: None,
        flow_engine: None,
        recording: false,
    }));

    // Try opening local GGML model eagerly if present; do not fail startup if absent.
    if std::path::Path::new(&cfg.model_path).exists() {
        match Engine::open(&cfg.model_path) {
            Ok(eng) => {
                state.borrow_mut().engine = Some(Arc::new(eng));
            }
            Err(err) => {
                eprintln!("paratype: failed initial model load: {err}");
            }
        }
    }
    if cfg.flow.mode != CleanupMode::Off && std::path::Path::new(&cfg.flow_model_path).exists() {
        match FlowEngine::open(&cfg.flow_model_path) {
            Ok(flow) => {
                state.borrow_mut().flow_engine = Some(Arc::new(flow));
            }
            Err(err) => {
                eprintln!("paratype: failed initial Flow model load: {err}");
            }
        }
    }

    let app_for_settings = app.clone();
    let state_for_settings = Rc::clone(&state);
    let provider_for_settings = provider.clone();
    let pill_holder: Rc<RefCell<Option<Rc<PillWidgets>>>> = Rc::new(RefCell::new(None));
    let pill_for_settings = Rc::clone(&pill_holder);

    let open_settings = Rc::new(move || {
        show_settings_window(
            &app_for_settings,
            Rc::clone(&state_for_settings),
            &provider_for_settings,
            Rc::clone(&pill_for_settings),
        );
    });

    let (hk_tx, hk_rx) = mpsc::channel::<HotkeyEvent>();
    let hk_tx_btn = hk_tx.clone();
    let state_for_toggle = Rc::clone(&state);
    let toggle_record = Rc::new(move || {
        let is_rec = state_for_toggle.borrow().recording;
        let ev = if is_rec {
            HotkeyEvent::StopRecording
        } else {
            HotkeyEvent::StartRecording
        };
        let _ = hk_tx_btn.send(ev);
    });

    let app_for_quit = app.clone();
    let quit_app = Rc::new(move || {
        app_for_quit.quit();
    });

    let pill = Rc::new(PillWidgets::build(
        app,
        cfg.pill_position,
        toggle_record,
        open_settings,
        quit_app,
    ));
    pill.set_theme(cfg.theme);
    *pill_holder.borrow_mut() = Some(Rc::clone(&pill));

    let hotkey_label = format_hotkey(&cfg.hotkey);
    if state.borrow().engine.is_some() || cfg.larynx.enabled {
        pill.set_state(
            PillPhase::Ready,
            &format!("✓ Ready · {hotkey_label}"),
            "local",
        );
    } else {
        pill.set_state(
            PillPhase::Error,
            "✕ No model · Open Settings",
            "gguf missing",
        );
    }
    pill.window.present();

    let inj_startup = diagnose_inject();
    eprintln!(
        "[paratype] started: stt={} flow={} display={:?} pos={:?} audio={:?} hotkey={}",
        state.borrow().engine.is_some(),
        state.borrow().flow_engine.is_some(),
        inj_startup.display_server,
        cfg.pill_position,
        if cfg.audio_device.is_empty() {
            "default"
        } else {
            cfg.audio_device.as_str()
        },
        hotkey_label
    );

    let _hk_handle = Arc::new(Mutex::new(spawn_listener(&cfg.hotkey, hk_tx)));
    if let Ok(guard) = _hk_handle.lock() {
        if let Err(err) = &*guard {
            pill.set_state(
                PillPhase::Ready,
                "✓ Click ● (No hotkey perms)",
                "check --doctor",
            );
            eprintln!("[paratype] hotkey listener unavailable: {err}");
        }
    }

    let (work_tx, work_rx) = mpsc::channel::<WorkerMsg>();

    let pill_tick = Rc::clone(&pill);
    let state_tick = Rc::clone(&state);
    gtk4::glib::timeout_add_local(Duration::from_millis(35), move || {
        // Keep handle alive for app lifetime.
        let _keep = &_hk_handle;

        while let Ok(ev) = hk_rx.try_recv() {
            match ev {
                HotkeyEvent::StartRecording => {
                    let mut st = state_tick.borrow_mut();
                    if st.recording {
                        continue;
                    }
                    let preferred = if st.cfg.audio_device.is_empty() {
                        None
                    } else {
                        Some(st.cfg.audio_device.clone())
                    };
                    match AudioRecorder::start(preferred.as_deref()) {
                        Ok(rec) => {
                            eprintln!(
                                "[paratype] recording started (device={})",
                                preferred.as_deref().unwrap_or("default")
                            );
                            st.recorder = Some(rec);
                            st.recording = true;
                            pill_tick.set_state(PillPhase::Recording, "● Listening…", "0.0 s");
                        }
                        Err(err) => {
                            eprintln!("[paratype] mic error: {err}");
                            pill_tick.set_state(
                                PillPhase::Error,
                                &format!("✕ Mic error: {err}"),
                                "audio",
                            );
                        }
                    }
                }
                HotkeyEvent::StopRecording => {
                    let mut st = state_tick.borrow_mut();
                    if !st.recording {
                        continue;
                    }
                    st.recording = false;
                    let Some(rec) = st.recorder.take() else {
                        continue;
                    };
                    let cfg_snap = st.cfg.clone();
                    let engine_snap = st.engine.clone();
                    let flow_snap = st.flow_engine.clone();
                    drop(st);

                    match rec.stop() {
                        Ok(audio) => {
                            eprintln!(
                                "[paratype] capture stopped: duration={:.2}s peak_rms={:.4} samples={} rate={}",
                                audio.duration_secs,
                                audio.peak_rms,
                                audio.samples.len(),
                                audio.sample_rate
                            );
                            if !passes_noise_gate(
                                &audio,
                                cfg_snap.min_audio_secs,
                                cfg_snap.min_peak_rms,
                            ) {
                                eprintln!(
                                    "[paratype] dropped by noise gate (need dur>={:.2}s & rms>={:.4})",
                                    cfg_snap.min_audio_secs, cfg_snap.min_peak_rms
                                );
                                let label = format_hotkey(&cfg_snap.hotkey);
                                pill_tick.update_bars([0.08; METER_BARS]);
                                pill_tick.set_state(
                                    PillPhase::Ready,
                                    &format!("✓ Ready · {label}"),
                                    &format!("quiet {:.3}", audio.peak_rms),
                                );
                                continue;
                            }
                            pill_tick.set_state(
                                PillPhase::Transcribing,
                                "● Transcribing…",
                                &format!("{:.1} s", audio.duration_secs),
                            );
                            let tx = work_tx.clone();
                            thread::spawn(move || {
                                run_pipeline(
                                    cfg_snap,
                                    engine_snap,
                                    flow_snap,
                                    audio.samples,
                                    audio.sample_rate,
                                    tx,
                                );
                            });
                        }
                        Err(err) => {
                            pill_tick.set_state(
                                PillPhase::Error,
                                &format!("✕ Audio stop: {err}"),
                                "audio",
                            );
                        }
                    }
                }
            }
        }

        if state_tick.borrow().recording {
            if let Some(rec) = state_tick.borrow().recorder.as_ref() {
                let snap = rec.snapshot();
                pill_tick.update_bars(snap.bars);
                pill_tick.set_state(
                    PillPhase::Recording,
                    "● Listening…",
                    &format!("{:.1} s", snap.active_secs),
                );
            }
        }

        while let Ok(msg) = work_rx.try_recv() {
            let hotkey_text = format_hotkey(&state_tick.borrow().cfg.hotkey);
            pill_tick.update_bars([0.08; METER_BARS]);
            match msg {
                WorkerMsg::Finished {
                    text,
                    stt_ms,
                    flow_ms,
                    backend,
                } => {
                    let preview = if text.chars().count() > 28 {
                        let clipped: String = text.chars().take(28).collect();
                        format!("✓ {clipped}…")
                    } else {
                        format!("✓ {text}")
                    };
                    let ms_tag = if flow_ms > 0.0 {
                        format!("{:.0}+{:.0} ms · {backend}", stt_ms, flow_ms)
                    } else {
                        format!("{:.0} ms · {backend}", stt_ms)
                    };
                    pill_tick.set_state(PillPhase::Ready, &preview, &ms_tag);
                }
                WorkerMsg::EmptyOrQuiet => {
                    pill_tick.set_state(
                        PillPhase::Ready,
                        &format!("✓ Ready · {hotkey_text}"),
                        "no speech",
                    );
                }
                WorkerMsg::Failed(err) => {
                    pill_tick.set_state(PillPhase::Error, &format!("✕ {err}"), "error");
                }
            }
        }

        gtk4::glib::ControlFlow::Continue
    });
}

fn run_pipeline(
    cfg: AppConfig,
    engine: Option<Arc<Engine>>,
    flow_engine: Option<Arc<FlowEngine>>,
    samples: Vec<f32>,
    sample_rate: u32,
    tx: mpsc::Sender<WorkerMsg>,
) {
    let lang = if cfg.language.trim().is_empty() {
        None
    } else {
        Some(cfg.language.as_str())
    };

    let (raw_text, stt_ms) = if cfg.larynx.enabled {
        let t0 = std::time::Instant::now();
        match transcribe_via_larynx(&cfg.larynx, &samples, sample_rate, lang) {
            Ok(txt) => (txt, t0.elapsed().as_secs_f64() * 1000.0),
            Err(err) => {
                eprintln!("[paratype] larynx STT failed: {err}");
                let _ = tx.send(WorkerMsg::Failed(err.to_string()));
                return;
            }
        }
    } else if let Some(eng) = engine {
        match eng.transcribe_pcm(&samples, sample_rate, lang) {
            Ok(out) => (out.text, out.transcribe_ms),
            Err(err) => {
                eprintln!("[paratype] parakeet STT failed: {err}");
                let _ = tx.send(WorkerMsg::Failed(err.to_string()));
                return;
            }
        }
    } else {
        eprintln!("[paratype] STT aborted: no GGUF model loaded");
        let _ = tx.send(WorkerMsg::Failed("no GGUF model loaded".to_string()));
        return;
    };

    eprintln!(
        "[paratype] stt={:.1}ms chars={} text={:?}",
        stt_ms,
        raw_text.chars().count(),
        raw_text.trim()
    );

    if raw_text.trim().is_empty() {
        let _ = tx.send(WorkerMsg::EmptyOrQuiet);
        return;
    }

    let (cleaned_text, flow_ms) = if cfg.flow.mode == CleanupMode::Off {
        (raw_text.trim().to_string(), 0.0)
    } else if let Some(flow) = flow_engine {
        let sys_prompt = build_flow_system_prompt(cfg.flow.mode, &cfg.flow.vocabulary);
        match flow.clean_chat(&sys_prompt, raw_text.trim(), 256) {
            Ok(out) => {
                let text = strip_thinking_blocks(&out.text);
                eprintln!(
                    "[paratype] flow=in_process ms={:.1} text={:?}",
                    out.transcribe_ms, text
                );
                if text.is_empty() {
                    (raw_text.trim().to_string(), out.transcribe_ms)
                } else {
                    (text, out.transcribe_ms)
                }
            }
            Err(err) => {
                eprintln!("[paratype] in-process Flow failed open: {err}");
                (raw_text.trim().to_string(), 0.0)
            }
        }
    } else {
        let flow_res = clean_with_flow_fail_open(&cfg.flow, &raw_text);
        eprintln!(
            "[paratype] flow=http cleaned={} ms={:.1} fallback={:?}",
            flow_res.cleaned, flow_res.elapsed_ms, flow_res.fallback_reason
        );
        (flow_res.text, flow_res.elapsed_ms)
    };

    match inject_text(&cleaned_text, cfg.preserve_clipboard) {
        Ok(backend) => {
            eprintln!("[paratype] injected via backend={backend}");
            if backend == "wl-copy" {
                eprintln!(
                    "[paratype] note: copied to clipboard without auto-paste (ensure ydotoold has /dev/uinput / input group)"
                );
            }
            let _ = tx.send(WorkerMsg::Finished {
                text: cleaned_text,
                stt_ms,
                flow_ms,
                backend: backend.to_string(),
            });
        }
        Err(err) => {
            eprintln!("[paratype] inject failed: {err}");
            let _ = tx.send(WorkerMsg::Failed(err.to_string()));
        }
    }
}

fn show_settings_window(
    app: &Application,
    state: Rc<RefCell<RuntimeState>>,
    provider: &CssProvider,
    pill_holder: Rc<RefCell<Option<Rc<PillWidgets>>>>,
) {
    let win = Window::builder()
        .application(app)
        .title("Paratype Settings")
        .default_width(480)
        .default_height(460)
        .build();
    win.add_css_class("paratype-settings");

    let cfg = state.borrow().cfg.clone();

    let outer = GtkBox::builder()
        .orientation(Orientation::Vertical)
        .spacing(12)
        .margin_top(16)
        .margin_bottom(16)
        .margin_start(16)
        .margin_end(16)
        .build();

    let heading = Label::new(Some("Paratype — Nordic Paper & Ink"));
    heading.add_css_class("paratype-heading");
    heading.set_halign(gtk4::Align::Start);
    outer.append(&heading);

    let card = GtkBox::builder()
        .orientation(Orientation::Vertical)
        .spacing(10)
        .build();
    card.add_css_class("paratype-card");

    let model_entry = labeled_entry(&card, "Parakeet GGUF path", &cfg.model_path);
    let flow_model_entry = labeled_entry(
        &card,
        "Flow GGUF path (Ternary-Bonsai)",
        &cfg.flow_model_path,
    );
    let audio_entry = labeled_entry(
        &card,
        "Audio input device (blank = default)",
        &cfg.audio_device,
    );
    let lang_entry = labeled_entry(&card, "Language (auto / en / sv / ...)", &cfg.language);
    let keys_entry = labeled_entry(
        &card,
        "Hotkey keys (comma-separated)",
        &cfg.hotkey.keys.join(", "),
    );
    let flow_endpoint_entry =
        labeled_entry(&card, "Flow HTTP fallback endpoint", &cfg.flow.endpoint);

    let pos_row = GtkBox::new(Orientation::Horizontal, 8);
    let pos_lbl = Label::new(Some("Pill position (restart to apply)"));
    pos_lbl.set_hexpand(true);
    pos_lbl.set_halign(gtk4::Align::Start);
    let pos_dropdown =
        DropDown::from_strings(&["Bottom (Overlay)", "Top (Overlay)", "Floating (Draggable)"]);
    pos_dropdown.set_selected(match cfg.pill_position {
        PillPosition::Bottom => 0,
        PillPosition::Top => 1,
        PillPosition::Floating => 2,
    });
    pos_row.append(&pos_lbl);
    pos_row.append(&pos_dropdown);
    card.append(&pos_row);

    let theme_row = GtkBox::new(Orientation::Horizontal, 8);
    let theme_lbl = Label::new(Some("Light theme"));
    theme_lbl.set_hexpand(true);
    theme_lbl.set_halign(gtk4::Align::Start);
    let theme_switch = Switch::builder()
        .active(cfg.theme == ThemeMode::Light)
        .build();
    theme_row.append(&theme_lbl);
    theme_row.append(&theme_switch);
    card.append(&theme_row);

    let flow_row = GtkBox::new(Orientation::Horizontal, 8);
    let flow_lbl = Label::new(Some("Enable Flow Cleanup (Clean mode)"));
    flow_lbl.set_hexpand(true);
    flow_lbl.set_halign(gtk4::Align::Start);
    let flow_switch = Switch::builder()
        .active(cfg.flow.mode != CleanupMode::Off)
        .build();
    flow_row.append(&flow_lbl);
    flow_row.append(&flow_switch);
    card.append(&flow_row);

    let doc_hk = diagnose_input_permissions();
    let doc_inj = diagnose_inject();
    let doctor_lbl = Label::new(Some(&format!(
        "Doctor: {:?} · keyboards={} · wl-copy={} · wtype={} · ydotool={}",
        doc_inj.display_server,
        doc_hk.readable_keyboards,
        doc_inj.has_wl_copy,
        doc_inj.has_wtype,
        doc_inj.has_ydotool
    )));
    doctor_lbl.add_css_class("paratype-mono");
    doctor_lbl.set_wrap(true);
    card.append(&doctor_lbl);

    outer.append(&card);

    let save_btn = Button::with_label("Save & Apply");
    save_btn.add_css_class("paratype-primary");
    let provider_c = provider.clone();
    let win_c = win.clone();
    save_btn.connect_clicked(move |_| {
        let mut next = state.borrow().cfg.clone();
        next.model_path = model_entry.text().to_string();
        next.flow_model_path = flow_model_entry.text().to_string();
        next.audio_device = audio_entry.text().trim().to_string();
        next.language = lang_entry.text().to_string();
        next.pill_position = match pos_dropdown.selected() {
            1 => PillPosition::Top,
            2 => PillPosition::Floating,
            _ => PillPosition::Bottom,
        };
        next.hotkey.keys = keys_entry
            .text()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        next.flow.endpoint = flow_endpoint_entry.text().to_string();
        next.flow.mode = if flow_switch.is_active() {
            CleanupMode::Clean
        } else {
            CleanupMode::Off
        };
        next.theme = if theme_switch.is_active() {
            ThemeMode::Light
        } else {
            ThemeMode::Dark
        };

        provider_c.load_from_string(theme::build_css(next.theme));
        if let Some(pill) = pill_holder.borrow().as_ref() {
            pill.set_theme(next.theme);
        }

        let _ = save(&config_path(), &next);
        if std::path::Path::new(&next.model_path).exists() {
            if let Ok(eng) = Engine::open(&next.model_path) {
                state.borrow_mut().engine = Some(Arc::new(eng));
            }
        }
        if next.flow.mode != CleanupMode::Off
            && std::path::Path::new(&next.flow_model_path).exists()
        {
            if let Ok(flow) = FlowEngine::open(&next.flow_model_path) {
                state.borrow_mut().flow_engine = Some(Arc::new(flow));
            }
        } else if next.flow.mode == CleanupMode::Off {
            state.borrow_mut().flow_engine = None;
        }
        state.borrow_mut().cfg = next;
        win_c.close();
    });
    outer.append(&save_btn);

    win.set_child(Some(&outer));
    win.present();
}

fn labeled_entry(parent: &GtkBox, title: &str, value: &str) -> Entry {
    let lbl = Label::new(Some(title));
    lbl.set_halign(gtk4::Align::Start);
    let entry = Entry::new();
    entry.set_text(value);
    parent.append(&lbl);
    parent.append(&entry);
    entry
}

fn format_hotkey(hk: &paratype_hotkey::HotkeyBinding) -> String {
    let prefix = match hk.mode {
        HotkeyMode::Hold => "Hold",
        HotkeyMode::Toggle => "Toggle",
    };
    let short: Vec<String> = hk
        .keys
        .iter()
        .map(|k| {
            k.replace("KEY_LEFT", "")
                .replace("KEY_RIGHT", "")
                .replace("META", "Super")
                .replace("ALT", "Alt")
        })
        .collect();
    format!("{prefix} {}", short.join("+"))
}
