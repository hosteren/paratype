mod annotate;
mod canvas;
mod clean;
mod cli;
mod commands;
mod config;
mod history;
mod history_page;
mod local_api;
mod look_page;
mod maker;
mod mcp;
mod media;
mod meeting;
mod model_catalog;
mod models_page;
mod onboarding;
mod pill;
mod pipeline;
mod prompts_page;
mod recordings;
mod rules_page;
mod score;
mod server_rows;
mod settings;
mod sleeper;
mod theme;
mod words_page;

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

use gtk4::gdk::Display;
use gtk4::prelude::*;
use gtk4::{
    gio, Application, Box as GtkBox, Button, CheckButton, CssProvider, DropDown, Entry, FlowBox,
    Label, Orientation, PolicyType, ScrolledWindow, Stack, StackSidebar, StackTransitionType,
    Switch, TextView, Window, STYLE_PROVIDER_PRIORITY_APPLICATION, STYLE_PROVIDER_PRIORITY_USER,
};
use paratype_audio::cues::{play_cue_async, CueKind};
use paratype_audio::{
    is_bluetooth_source, list_input_devices, passes_noise_gate, resolve_default_source_id,
    AudioDeviceInfo, AudioRecorder, BluetoothHfpProfile, CapturedAudio, WarmBluetoothMic,
    METER_BARS,
};
use paratype_core_sys::{CoreError, Engine, FlowEngine, TranscribeOutput};
use paratype_hotkey::{
    diagnose_input_permissions, spawn_multi_listener, BindingKind, HotkeyEvent, HotkeyMode,
};
use paratype_inject::{
    active_window, apply_exact_aliases, apply_snippets, ask_server, build_whisper_initial_prompt,
    clean_hypotheses_with_http_uncertainty_fail_open, collapse_loop, compute_flow_max_tokens,
    copy_to_clipboard, diagnose_inject, effective_speculative_mode, encode_wav_pcm16,
    format_flow_user_prompt_for_config, inject_text_with_options, is_cleartext_remote,
    learn_correction, leaves_this_machine, log_text, match_app_rule, phonetic,
    retrieve_phonetic_hints, rover::strip_unresolved_brackets, should_skip_adaptive_flow,
    should_skip_llm_fast_path_with_limit, strip_thinking_blocks, transcribe_via_api,
    verify_llm_output, ActiveWindow, CleanupMode, FlowBackend, FlowConfig, FlowPromptPack,
    FlowSpeculativeMode, FlowVerifyMode, GuardrailDecision, LocalStamp, PhoneticHint, SttProvider,
};

use crate::config::{
    config_path, flair_css_path, load, prompts_path, save, save_prompts, AppConfig, PillPosition,
    PreviewSize, PreviewStyle, ThemeMode,
};
use crate::media::Media;
use crate::pill::{PillPhase, PillWidgets};
pub(crate) use crate::pipeline::recognise;
use crate::pipeline::{
    keep_recording, rewrite_selection_headless, run_pipeline, spawn_worker, write_debug_wav, Job,
    JobKind,
};
use crate::settings::{resting_state, show_settings_window};
use crate::sleeper::Sleeper;

pub(crate) enum WorkerMsg {
    LivePreview(String),
    Finished {
        raw_asr: String,
        text: String,
        stt_ms: f64,
        flow_ms: f64,
        backend: String,
        /// Cleanup did not happen, and why.
        problem: Option<String>,
        original_selection: Option<String>,
    },
    /// The chosen microphone is gone; this one is being used.
    MicInstead(String),
    /// The speech model of the chosen profile finished loading.
    ModelLoaded {
        model_path: String,
        result: Result<Arc<Engine>, String>,
    },
    FlowSwitched {
        model_path: String,
        result: Result<Arc<Sleeper<FlowEngine>>, String>,
    },
    BluetoothMicReady {
        device_id: String,
        result: Result<WarmBluetoothMic, String>,
    },
    MeetingSaved(Result<(PathBuf, usize), String>),
    Repasted(Result<&'static str, String>),
    EmptyOrQuiet,
    Failed(String),
}

pub(crate) struct RuntimeState {
    pub(crate) cfg: AppConfig,
    pub(crate) recorder: Option<AudioRecorder>,
    pub(crate) warm_bt: Option<WarmBluetoothMic>,
    pub(crate) bt_warming: bool,
    pub(crate) bt_pending_capture: bool,
    pub(crate) engine: Option<Arc<Sleeper<Engine>>>,
    pub(crate) flow_engine: Option<Arc<Sleeper<FlowEngine>>>,
    pub(crate) recording: bool,
    /// The microphone in use when it is not the chosen one.
    pub(crate) mic_instead: Option<String>,
    pub(crate) last_preview_poll: Instant,
    pub(crate) last_raw_asr: String,
    pub(crate) last_final_text: String,
    pub(crate) last_recording: Option<PathBuf>,
    pub(crate) pending_window: Option<ActiveWindow>,
    pub(crate) active_rewrite_selection: Option<String>,
    pub(crate) last_history_id: Option<u64>,
    pub(crate) last_app_id: String,
    pub(crate) last_duration_secs: f32,
    pub(crate) meeting_session: Option<meeting::MeetingSession>,
    /// Chosen during a recording. It waits, so that what was started with a local
    /// model never ends up at a server.
    pub(crate) next_profile: Option<String>,
}

pub(crate) fn effective_bt_device_id(audio_device: &str) -> Option<String> {
    let trimmed = audio_device.trim();
    if !trimmed.is_empty() {
        if is_bluetooth_source(trimmed) {
            Some(trimmed.to_string())
        } else {
            None
        }
    } else {
        resolve_default_source_id().filter(|id| is_bluetooth_source(id))
    }
}

fn spawn_bt_warm(
    tx: mpsc::Sender<WorkerMsg>,
    device_id: String,
    hfp_profile: BluetoothHfpProfile,
    hushed: mpsc::Receiver<()>,
) {
    thread::spawn(move || {
        // Players must be paused before their output disappears.
        let _ = hushed.recv_timeout(Duration::from_millis(400));
        let res = WarmBluetoothMic::open(&device_id, hfp_profile).map_err(|e| e.to_string());
        let _ = tx.send(WorkerMsg::BluetoothMicReady {
            device_id,
            result: res,
        });
    });
}

/// Turns a toggle request into the start or stop it means right now.
fn resolve_toggle(event: HotkeyEvent, recording: bool) -> HotkeyEvent {
    match event {
        HotkeyEvent::ToggleRecording if recording => HotkeyEvent::StopRecording,
        HotkeyEvent::ToggleRecording => HotkeyEvent::StartRecording,
        HotkeyEvent::ToggleRewrite if recording => HotkeyEvent::StopRewrite,
        HotkeyEvent::ToggleRewrite => HotkeyEvent::StartRewrite,
        other => other,
    }
}

/// What the bar says while recording. Another microphone than the chosen one is worth
/// knowing for as long as it listens.
fn listening(mic_instead: Option<&str>) -> String {
    match mic_instead {
        Some(mic) => format!("● Chosen mic missing · using {}", clip_chars(mic, 28)),
        None => "● Listening…".to_string(),
    }
}

/// The name of the microphone that is used when `chosen` is not there.
pub(crate) fn mic_instead_of(chosen: &str, devices: &[AudioDeviceInfo]) -> Option<String> {
    if devices.iter().any(|d| d.id == chosen || d.name == chosen) {
        return None;
    }
    let default = devices.iter().find(|d| d.is_default);
    Some(default.map_or_else(|| "the system default".to_string(), |d| d.name.clone()))
}

/// Records with the system's microphone after the chosen headset did not answer.
fn start_fallback(st: &mut RuntimeState) -> bool {
    // Another headset would need the same slow switch that just failed.
    if resolve_default_source_id().is_some_and(|id| is_bluetooth_source(&id)) {
        return false;
    }
    let Ok(recorder) = AudioRecorder::start(None) else {
        return false;
    };
    let devices = list_input_devices().unwrap_or_default();
    let mic = mic_instead_of("", &devices).unwrap_or_default();
    eprintln!("[paratype] chosen microphone missing; recording with {mic:?}");
    st.recorder = Some(recorder);
    st.mic_instead = Some(mic);
    st.recording = true;
    st.last_preview_poll = Instant::now();
    true
}

/// True when this dictation's words, not its sound, will go to another machine.
pub(crate) fn text_leaves(cfg: &AppConfig, has_local_model: bool) -> bool {
    let server = match cfg.flow.backend {
        FlowBackend::Http => true,
        FlowBackend::Auto => !has_local_model,
        FlowBackend::InProcess => false,
    };
    cfg.flow.mode != CleanupMode::Off && server && leaves_this_machine(&cfg.flow.endpoint)
}

fn over_limit(active_secs: f32, max_record_secs: u32) -> bool {
    max_record_secs > 0 && active_secs >= max_record_secs as f32
}

/// What the bar says when Paratype opens. Without keyboard access it is still
/// ready: the button and `paratype toggle` work, which is a supported setup.
fn startup_status(
    theme_broken: bool,
    config_broken: bool,
    model_ready: bool,
    hotkey_ok: bool,
    hotkey_label: &str,
) -> (PillPhase, String, &'static str) {
    let (phase, text, tag) = if theme_broken {
        (
            PillPhase::Error,
            "✕ Theme error: using Paper & Ink",
            "theme",
        )
    } else if config_broken {
        (
            PillPhase::Error,
            "✕ Settings file error: using defaults (see log)",
            "config",
        )
    } else if !model_ready {
        (
            PillPhase::Error,
            "✕ No model · run setup-models.sh --starter",
            "missing",
        )
    } else if !hotkey_ok {
        (PillPhase::Ready, "✓ Ready · click ● to dictate", "click ●")
    } else {
        return (
            PillPhase::Ready,
            format!("✓ Ready · {hotkey_label}"),
            "ready",
        );
    };
    (phase, text.to_string(), tag)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        None => {}
        Some("--doctor" | "doctor") => std::process::exit(commands::doctor(&args[2..])),
        Some("status") => std::process::exit(commands::status(&args[2..])),
        Some(verb @ ("toggle" | "start" | "stop")) => std::process::exit(commands::control(verb)),
        Some("repaste") => std::process::exit(commands::repaste()),
        Some("rewrite") => std::process::exit(commands::rewrite(&args[2..])),
        Some("meet") => std::process::exit(commands::meet(&args[2..])),
        Some("annotate") => std::process::exit(commands::annotate(&args[2..])),
        Some("mcp") => std::process::exit(mcp::run_stdio()),
        Some("profile") => std::process::exit(commands::profile(&args[2..])),
        Some("transcribe") => std::process::exit(commands::transcribe(&args[2..])),
        Some("score") => std::process::exit(score::score(&args[2..])),
        Some("settings") => std::process::exit(cli::settings_pictures(&args[2..])),
        Some("clean") => std::process::exit(clean::clean(&args[2..])),
        Some("config") => std::process::exit(commands::config(&args[2..])),
        Some("models") => std::process::exit(commands::models(&args[2..])),
        Some("history") => std::process::exit(commands::history_command(&args[2..])),
        Some("recordings") => std::process::exit(commands::recordings_command(&args[2..])),
        Some("--version") => return println!("paratype {}", env!("CARGO_PKG_VERSION")),
        Some("theme") => std::process::exit(cli::theme_command(&args[2..])),
        Some("replay") => std::process::exit(cli::replay(args.get(2).map(String::as_str))),
        Some("--help" | "-h") => return print!("{}", cli::HELP),
        Some(other) => {
            eprint!("unknown argument {other:?}\n\n{}", cli::HELP);
            std::process::exit(2);
        }
    }

    let app = Application::builder()
        .application_id(commands::APP_ID)
        .build();

    // A second launch activates the running instance; never build a second HUD
    // (it would add a second hotkey listener and paste everything twice).
    app.connect_activate(|app| match app.windows().first() {
        Some(window) => window.present(),
        None => build_ui(app),
    });
    app.run_with_args::<&str>(&[]);
}

/// Lets `paratype toggle|start|stop|status` reach this instance over the
/// session bus. Returns the state action so it can follow the recording.
fn remote_actions(
    app: &Application,
    tx: &mpsc::Sender<HotkeyEvent>,
    switch_tx: &mpsc::Sender<String>,
    meet_tx: &mpsc::Sender<String>,
    annotate_tx: &mpsc::Sender<String>,
    recording: &Rc<Cell<bool>>,
) -> (gio::SimpleAction, gio::SimpleAction) {
    for verb in ["toggle", "start", "stop"] {
        let action = gio::SimpleAction::new(verb, None);
        let tx = tx.clone();
        let recording = Rc::clone(recording);
        action.connect_activate(move |_, _| {
            let start = verb == "start" || (verb == "toggle" && !recording.get());
            let _ = tx.send(if start {
                HotkeyEvent::StartRecording
            } else {
                HotkeyEvent::StopRecording
            });
        });
        app.add_action(&action);
    }
    let hk_tx_action = tx.clone();
    let hk_tx_repaste = tx.clone();
    let switch = gio::SimpleAction::new("profile", Some(gtk4::glib::VariantTy::STRING));
    let tx = switch_tx.clone();
    switch.connect_activate(move |_, name| {
        let name = name.and_then(|n| n.get::<String>()).unwrap_or_default();
        let _ = tx.send(name);
    });
    app.add_action(&switch);
    let rewrite = gio::SimpleAction::new("rewrite", Some(gtk4::glib::VariantTy::STRING));
    let tx_rw = hk_tx_action;
    let rec_rw = Rc::clone(recording);
    rewrite.connect_activate(move |_, verb| {
        let verb = verb.and_then(|v| v.get::<String>()).unwrap_or_default();
        let start = verb == "start" || (verb != "stop" && !rec_rw.get());
        let _ = tx_rw.send(if start {
            HotkeyEvent::StartRewrite
        } else {
            HotkeyEvent::StopRewrite
        });
    });
    app.add_action(&rewrite);
    let repaste_action = gio::SimpleAction::new("repaste", None);
    let tx_rp = hk_tx_repaste;
    repaste_action.connect_activate(move |_, _| {
        let _ = tx_rp.send(HotkeyEvent::RepasteLast);
    });
    app.add_action(&repaste_action);
    let meet_action = gio::SimpleAction::new("meet", Some(gtk4::glib::VariantTy::STRING));
    let meet_tx_c = meet_tx.clone();
    meet_action.connect_activate(move |_, verb| {
        let verb = verb.and_then(|v| v.get::<String>()).unwrap_or_default();
        let _ = meet_tx_c.send(verb);
    });
    app.add_action(&meet_action);
    let annotate_action = gio::SimpleAction::new("annotate", Some(gtk4::glib::VariantTy::STRING));
    let ann_tx_c = annotate_tx.clone();
    annotate_action.connect_activate(move |_, mode| {
        let mode = mode.and_then(|v| v.get::<String>()).unwrap_or_default();
        let _ = ann_tx_c.send(mode);
    });
    app.add_action(&annotate_action);
    let state = gio::SimpleAction::new_stateful("recording", None, &false.to_variant());
    app.add_action(&state);
    let meeting_state = gio::SimpleAction::new_stateful("meeting", None, &false.to_variant());
    app.add_action(&meeting_state);
    (state, meeting_state)
}

fn build_ui(app: &Application) {
    let (mut cfg, config_warning) = load(&config_path());
    if let Some(warning) = &config_warning {
        eprintln!("[paratype] {warning}");
    }
    cfg.ensure_discovered_profiles();
    warn_cleartext(&cfg);
    paratype_core_sys::set_whisper_params(cfg.whisper_beam_size, cfg.whisper_temp_inc);
    let provider = CssProvider::new();
    let (hud_theme, theme_error) = active_theme(&cfg);
    provider.load_from_string(&hud_theme.css(cfg.theme));
    if let Some(display) = Display::default() {
        gtk4::style_context_add_provider_for_display(
            &display,
            &provider,
            STYLE_PROVIDER_PRIORITY_APPLICATION,
        );

        let flair_file = flair_css_path();
        if flair_file.exists() {
            if let Ok(custom_css) = std::fs::read_to_string(&flair_file) {
                let user_provider = CssProvider::new();
                user_provider.load_from_string(&custom_css);
                gtk4::style_context_add_provider_for_display(
                    &display,
                    &user_provider,
                    STYLE_PROVIDER_PRIORITY_USER,
                );
            }
        }
    }

    let state = Rc::new(RefCell::new(resting_state(cfg.clone())));

    if cfg.stt.provider == SttProvider::Local && std::path::Path::new(&cfg.model_path).exists() {
        match Sleeper::open(&cfg.model_path) {
            Ok(eng) => state.borrow_mut().engine = Some(eng),
            Err(err) => eprintln!("[paratype] failed initial model load: {err}"),
        }
    }
    if cfg.flow.mode != CleanupMode::Off
        && cfg.flow.backend != FlowBackend::Http
        && std::path::Path::new(&cfg.flow_model_path).exists()
    {
        match Sleeper::open(&cfg.flow_model_path) {
            Ok(flow) => {
                spawn_flow_warmup(
                    Arc::clone(&flow),
                    cfg.flow.clone(),
                    cfg.preferred_languages.clone(),
                );
                state.borrow_mut().flow_engine = Some(flow);
            }
            Err(err) => eprintln!("[paratype] failed initial Flow model load: {err}"),
        }
    }

    let (work_tx, work_rx) = mpsc::channel::<WorkerMsg>();
    let app_for_settings = app.clone();
    let state_for_settings = Rc::clone(&state);
    let provider_for_settings = provider.clone();
    let pill_holder: Rc<RefCell<Option<Rc<PillWidgets>>>> = Rc::new(RefCell::new(None));
    let pill_for_settings = Rc::clone(&pill_holder);
    let tx_for_settings = work_tx.clone();

    let open_settings = Rc::new(move || {
        let _ = show_settings_window(
            &app_for_settings,
            Rc::clone(&state_for_settings),
            &provider_for_settings,
            Rc::clone(&pill_for_settings),
            tx_for_settings.clone(),
        );
    });

    let (hk_tx, hk_rx) = mpsc::channel::<HotkeyEvent>();
    // Names of profiles to switch to; empty means the next one.
    let (switch_tx, switch_rx) = mpsc::channel::<String>();
    let (meet_tx, meet_rx) = mpsc::channel::<String>();
    let (annotate_tx, annotate_rx) = mpsc::channel::<String>();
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
    let state_for_quit = Rc::clone(&state);
    let quit_app = Rc::new(move || {
        if let Some(bt) = state_for_quit.borrow_mut().warm_bt.take() {
            bt.shutdown();
        }
        app_for_quit.quit();
    });

    // SIGINT and SIGTERM.
    for signal in [2, 15] {
        let quit = Rc::clone(&quit_app);
        gtk4::glib::unix_signal_add_local(signal, move || {
            quit();
            gtk4::glib::ControlFlow::Break
        });
    }

    let state_for_correct = Rc::clone(&state);
    let pill_for_correct = Rc::clone(&pill_holder);
    let on_correct_speech: Rc<dyn Fn(String)> = Rc::new(move |corrected: String| {
        let mut st = state_for_correct.borrow_mut();
        let learned = learn_correction(&st.last_raw_asr, &st.last_final_text, &corrected);
        for term in &learned.vocab_terms {
            if !st
                .cfg
                .flow
                .vocabulary
                .iter()
                .any(|v| v.eq_ignore_ascii_case(term))
            {
                st.cfg.flow.vocabulary.push(term.clone());
            }
        }
        if let Some(rule) = &learned.replacement_rule {
            if !st
                .cfg
                .flow
                .replacements
                .iter()
                .any(|r| r.eq_ignore_ascii_case(rule))
            {
                st.cfg.flow.replacements.push(rule.clone());
            }
        }
        st.last_final_text = corrected.clone();
        if let Some(wav) = &st.last_recording {
            recordings::update(wav, |note| note.said = corrected.clone());
        }
        if let Some(hist_id) = st.last_history_id {
            let _ = history::update_said(&history::path(), hist_id, &corrected);
        }
        if let Err(err) = save(&config_path(), &st.cfg) {
            eprintln!("[paratype] failed saving learned correction: {err}");
        }
        let _ = copy_to_clipboard(&corrected);
        let style = st.cfg.preview_style;
        let prefix = st.cfg.preview_prefix.clone();
        drop(st);

        let status = if learned.summary.is_empty() {
            "✓ Updated clipboard".to_string()
        } else {
            format!("✓ Learned: {}", clip_chars(&learned.summary, 32))
        };
        eprintln!(
            "[paratype] user correction saved: summary={}",
            log_text(&learned.summary)
        );
        if let Some(p) = pill_for_correct.borrow().as_ref() {
            p.set_preview(style, &prefix, Some(&corrected), false);
            p.set_state(PillPhase::Ready, &status, "learned");
        }
    });

    let preview_busy = Arc::new(AtomicBool::new(false));
    let preview_cancel = Arc::new(AtomicI32::new(0));

    let pill = Rc::new(PillWidgets::build(
        app,
        cfg.pill_position,
        toggle_record,
        open_settings,
        quit_app.clone(),
        on_correct_speech,
    ));
    pill.apply_theme(&hud_theme, cfg.theme);
    pill.set_flair(cfg.preview_style, cfg.preview_size);
    pill.show_profile(&cfg, None);
    {
        let tx = switch_tx.clone();
        pill.profile_btn.connect_clicked(move |_| {
            let _ = tx.send(String::new());
        });
    }
    *pill_holder.borrow_mut() = Some(Rc::clone(&pill));

    let hotkey_label = format_hotkey(&cfg.hotkey);
    pill.window.present();

    let inj_startup = diagnose_inject();
    let backend_name = state
        .borrow()
        .engine
        .as_ref()
        .and_then(|e| e.peek())
        .map_or_else(|| "none".to_string(), |e| e.backend_name());
    eprintln!(
        "[paratype] started: stt={} asr_backend={} profiles={} flow={} display={:?} pos={:?} audio={:?} flair={:?} hotkey={}",
        state.borrow().engine.is_some(),
        backend_name,
        cfg.asr_profiles.len(),
        state.borrow().flow_engine.is_some(),
        inj_startup.display_server,
        cfg.pill_position,
        if cfg.audio_device.is_empty() {
            "default"
        } else {
            cfg.audio_device.as_str()
        },
        cfg.preview_style,
        hotkey_label
    );

    let remote_recording = Rc::new(Cell::new(false));
    let (recording_state, meeting_state) = remote_actions(
        app,
        &hk_tx,
        &switch_tx,
        &meet_tx,
        &annotate_tx,
        &remote_recording,
    );
    struct ApiShared {
        cfg: AppConfig,
        engine: Option<Arc<Sleeper<Engine>>>,
        recording: bool,
    }
    let api_shared = Arc::new(std::sync::Mutex::new(ApiShared {
        cfg: cfg.clone(),
        engine: state.borrow().engine.clone(),
        recording: false,
    }));
    let _local_api_handle = if cfg.local_api.enabled {
        struct CoreLiveStream(paratype_core_sys::StreamSession);
        impl local_api::LiveStreamSession for CoreLiveStream {
            fn feed(
                &mut self,
                samples: &[f32],
                sample_rate: u32,
            ) -> Result<local_api::StreamChunkOutcome, String> {
                let d = self
                    .0
                    .feed(samples, sample_rate)
                    .map_err(|e| e.to_string())?;
                Ok(local_api::StreamChunkOutcome {
                    partial: String::new(),
                    finalized: d.text,
                    eou: d.eou,
                })
            }

            fn finalize(self: Box<Self>) -> Result<String, String> {
                self.0.finalize().map_err(|e| e.to_string())
            }
        }

        let shared_h = Arc::clone(&api_shared);
        let shared_t = Arc::clone(&api_shared);
        let shared_s = Arc::clone(&api_shared);
        let backend = local_api::ApiBackend {
            cfg: cfg.local_api.clone(),
            health: Arc::new(move || {
                let g = shared_h
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                local_api::HealthSnapshot {
                    profile: g.cfg.active_profile_label(),
                    model_loaded: g.engine.as_ref().is_some_and(|e| e.peek().is_some()),
                    recording: g.recording,
                    history_enabled: g.cfg.save_history,
                    is_remote_profile: g.cfg.stt.provider == SttProvider::Api,
                }
            }),
            transcribe: Arc::new(move |samples, rate, lang| {
                let (mut cfg_snap, eng_snap) = {
                    let g = shared_t
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    (g.cfg.clone(), g.engine.clone())
                };
                if let Some(l) = lang.filter(|s| !s.trim().is_empty()) {
                    cfg_snap.language = l.trim().to_string();
                }
                let eng = eng_snap.map(|e| e.get()).transpose()?;
                let (hyps, _) = recognise(&cfg_snap, eng.as_deref(), samples, rate)?;
                Ok(hyps.into_iter().next().unwrap_or_default())
            }),
            stream_factory: Some(Arc::new(move |lang| {
                let (cfg_snap, eng_snap) = {
                    let g = shared_s
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    (g.cfg.clone(), g.engine.clone())
                };
                if cfg_snap.stt.provider != SttProvider::Local {
                    return None;
                }
                let eng = eng_snap?.get().ok()?;
                if !eng.supports_streaming() {
                    return None;
                }
                let eff_lang = lang
                    .filter(|s| !s.trim().is_empty())
                    .or_else(|| cfg_snap.effective_asr_language());
                eng.open_stream(eff_lang)
                    .ok()
                    .map(|s| Box::new(CoreLiveStream(s)) as Box<dyn local_api::LiveStreamSession>)
            })),
            history_path: history::path(),
            discovery_path: Some(local_api::discovery_path()),
        };
        match local_api::spawn_local_api(backend) {
            Ok(h) => Some(h),
            Err(err) => {
                eprintln!("[paratype] local_api failed to start: {err}");
                None
            }
        }
    } else {
        None
    };
    if !config_path().exists() {
        let _ = onboarding::show_onboarding_wizard(app, Rc::clone(&state));
    }
    let hk_tx_limit = hk_tx.clone();
    let mut bindings = vec![(BindingKind::Dictate, cfg.hotkey.clone())];
    if !cfg.rewrite_hotkey.keys.is_empty() {
        bindings.push((BindingKind::Rewrite, cfg.rewrite_hotkey.clone()));
    }
    if !cfg.repaste_hotkey.keys.is_empty() {
        bindings.push((BindingKind::Repaste, cfg.repaste_hotkey.clone()));
    }
    let _hk_handle = spawn_multi_listener(bindings, hk_tx);
    if let Err(err) = &_hk_handle {
        eprintln!("[paratype] hotkey listener unavailable: {err}");
    }
    let model_ready = state.borrow().engine.is_some() || cfg.stt.provider == SttProvider::Api;
    let (phase, status, tag) = startup_status(
        theme_error.is_some(),
        config_warning.is_some(),
        model_ready,
        _hk_handle.is_ok(),
        &hotkey_label,
    );
    pill.set_state(phase, &status, tag);

    let results = work_tx.clone();
    let jobs = spawn_worker(move |job: Job| {
        run_pipeline(job, results.clone());
    });

    let pill_tick = Rc::clone(&pill);
    let state_tick = Rc::clone(&state);
    let app_tick = app.clone();
    let pill_holder_tick = Rc::clone(&pill_holder);
    let media = Rc::new(Media::new());
    let media_at_exit = Rc::clone(&media);
    app.connect_shutdown(move |_| media_at_exit.finish());
    let busy = Cell::new(false);
    let was_meeting = Cell::new(false);
    let last_meet_label = RefCell::new(String::new());
    gtk4::glib::timeout_add_local(Duration::from_millis(35), move || {
        let _keep = (&_hk_handle, &_local_api_handle);
        let now_recording = state_tick.borrow().recording;
        if let Ok(mut g) = api_shared.try_lock() {
            let st_now = state_tick.borrow();
            g.cfg = st_now.cfg.clone();
            g.engine = st_now.engine.clone();
            g.recording = now_recording;
        }
        let now_meeting = state_tick.borrow().meeting_session.is_some();
        if was_meeting.replace(now_meeting) != now_meeting {
            meeting_state.set_state(&now_meeting.to_variant());
        }
        while let Ok(mode) = annotate_rx.try_recv() {
            let cap_mode = annotate::CaptureMode::parse(&mode);
            annotate::show_annotate_overlay(
                &app_tick,
                Rc::clone(&state_tick),
                cap_mode,
                Rc::clone(&pill_holder_tick),
            );
        }
        while let Ok(verb) = meet_rx.try_recv() {
            let mut st = state_tick.borrow_mut();
            let active = st.meeting_session.is_some();
            let want_start = verb == "start" || (verb != "stop" && !active);
            if want_start && !active {
                let preferred =
                    (!st.cfg.audio_device.is_empty()).then_some(st.cfg.audio_device.as_str());
                match meeting::MeetingSession::start(preferred) {
                    Ok(sess) => {
                        let tag = if sess.has_system_track {
                            "mic+sys"
                        } else {
                            "mic only"
                        };
                        st.meeting_session = Some(sess);
                        drop(st);
                        pill_tick.set_state(PillPhase::Recording, "● Meeting · 00:00", tag);
                    }
                    Err(err) => {
                        drop(st);
                        pill_tick.set_state(
                            PillPhase::Error,
                            &format!("✕ Meeting: {err}"),
                            "meet err",
                        );
                    }
                }
            } else if !want_start && active {
                if let Some(sess) = st.meeting_session.take() {
                    let cfg_snap = st.cfg.clone();
                    let eng_snap = st.engine.clone();
                    let tx = work_tx.clone();
                    drop(st);
                    last_meet_label.borrow_mut().clear();
                    pill_tick.set_state(
                        PillPhase::Transcribing,
                        "● Transcribing meeting…",
                        "meeting",
                    );
                    match sess.stop_captured() {
                        Ok(captured) => {
                            thread::spawn(move || {
                                let res = meeting::transcribe_and_save(
                                    captured,
                                    &cfg_snap,
                                    eng_snap.as_ref(),
                                )
                                .map(|(p, r)| (p, r.segments.len()));
                                let _ = tx.send(WorkerMsg::MeetingSaved(res));
                            });
                        }
                        Err(err) => {
                            let _ = tx.send(WorkerMsg::MeetingSaved(Err(err)));
                        }
                    }
                }
            }
        }
        if let Some(sess) = state_tick.borrow().meeting_session.as_ref() {
            let mm_ss = meeting::format_mm_ss(sess.elapsed_secs());
            let mut prev = last_meet_label.borrow_mut();
            if *prev != mm_ss && !now_recording {
                let tag = if sess.has_system_track {
                    "mic+sys"
                } else {
                    "mic only"
                };
                pill_tick.set_state(PillPhase::Recording, &format!("● Meeting · {mm_ss}"), tag);
                *prev = mm_ss;
            }
        }
        // A headset that is still switching gets to finish first.
        let now_busy = now_recording || state_tick.borrow().bt_warming;
        if busy.replace(now_busy) && !now_busy {
            media.resume();
        }
        if remote_recording.replace(now_recording) != now_recording {
            recording_state.set_state(&now_recording.to_variant());
        }

        // Before the recording events: someone who switches to a local model and starts
        // talking at once must not be sent to the server they just left.
        while let Ok(name) = switch_rx.try_recv() {
            ask_for_profile(&mut state_tick.borrow_mut(), &pill_tick, name);
        }
        switch_profile(&mut state_tick.borrow_mut(), &pill_tick, &work_tx);

        while let Ok(ev) = hk_rx.try_recv() {
            let is_recording = state_tick.borrow().recording;
            match resolve_toggle(ev, is_recording) {
                HotkeyEvent::ToggleRecording | HotkeyEvent::ToggleRewrite => {}
                HotkeyEvent::RepasteLast => {
                    let (text, preserve) = {
                        let st = state_tick.borrow();
                        let last = if !st.last_final_text.trim().is_empty() {
                            Some(st.last_final_text.clone())
                        } else if st.cfg.save_history {
                            history::load_all(&history::path())
                                .last()
                                .map(|e| e.final_text.clone())
                        } else {
                            None
                        };
                        (last, st.cfg.preserve_clipboard)
                    };
                    if let Some(text) = text {
                        let tx = work_tx.clone();
                        thread::spawn(move || {
                            let res = inject_text_with_options(&text, preserve, true)
                                .map_err(|e| e.to_string());
                            let _ = tx.send(WorkerMsg::Repasted(res));
                        });
                    } else {
                        pill_tick.set_state(PillPhase::Error, "✕ Nothing to re-paste", "empty");
                    }
                }
                ev @ (HotkeyEvent::StartRecording | HotkeyEvent::StartRewrite) => {
                    let mut st = state_tick.borrow_mut();
                    if st.recording {
                        continue;
                    }
                    let rewrite_sel = if ev == HotkeyEvent::StartRewrite {
                        match paratype_inject::command_mode::read_primary_selection() {
                            Ok(sel) => Some(sel),
                            Err(err) => {
                                if st.cfg.sound_cues {
                                    play_cue_async(CueKind::Error);
                                }
                                let msg = err.to_string();
                                drop(st);
                                pill_tick.set_state(
                                    PillPhase::Error,
                                    &format!("✕ {msg}"),
                                    "rewrite",
                                );
                                continue;
                            }
                        }
                    } else {
                        None
                    };
                    let listening_msg = match &rewrite_sel {
                        Some(sel) => {
                            format!("✎ Rewrite ({} chars) · Listening…", sel.chars().count())
                        }
                        None => "● Listening…".to_string(),
                    };
                    let cue_kind = if rewrite_sel.is_some() {
                        CueKind::RewriteStart
                    } else {
                        CueKind::Start
                    };
                    st.active_rewrite_selection = rewrite_sel;
                    wake_models(&st);
                    st.pending_window =
                        if st.cfg.app_context_enabled && !st.cfg.app_rules.is_empty() {
                            active_window()
                        } else {
                            None
                        };
                    if st.cfg.sound_cues {
                        play_cue_async(cue_kind);
                    }
                    // Set here too: a quick tap starts and stops within one tick.
                    busy.set(true);
                    st.mic_instead = None;
                    let preferred = if st.cfg.audio_device.is_empty() {
                        None
                    } else {
                        Some(st.cfg.audio_device.clone())
                    };
                    if let Some(bt_dev) = effective_bt_device_id(&st.cfg.audio_device) {
                        let hfp_profile = st.cfg.bluetooth_hfp_profile;
                        let reuse = st.warm_bt.as_mut().is_some_and(|bt| {
                            bt.device_id() == bt_dev
                                && bt.hfp_profile() == hfp_profile
                                && bt.is_alive()
                        });
                        if reuse {
                            if let Some(bt) = st.warm_bt.as_mut() {
                                bt.begin_capture();
                            }
                            media.hush(st.cfg.pause_media, false);
                            eprintln!("[paratype] recording started (device={bt_dev})");
                            let style = st.cfg.preview_style;
                            let prefix = st.cfg.preview_prefix.clone();
                            st.recording = true;
                            st.bt_pending_capture = false;
                            st.last_preview_poll = Instant::now();
                            pill_tick.set_preview(style, &prefix, None, true);
                            pill_tick.set_state(PillPhase::Recording, &listening_msg, "0.0 s");
                        } else {
                            if let Some(old) = st.warm_bt.take() {
                                old.shutdown();
                            }
                            st.recording = true;
                            st.bt_pending_capture = true;
                            st.last_preview_poll = Instant::now();
                            if !st.bt_warming {
                                st.bt_warming = true;
                                let hushed = media.hush(st.cfg.pause_media, true);
                                spawn_bt_warm(work_tx.clone(), bt_dev, hfp_profile, hushed);
                            }
                            pill_tick.set_state(
                                PillPhase::Recording,
                                "● Switching BT mic…",
                                "bt sync",
                            );
                        }
                        continue;
                    }

                    if let Some(old) = st.warm_bt.take() {
                        old.shutdown();
                    }
                    match AudioRecorder::start(preferred.as_deref()) {
                        Ok(rec) => {
                            media.hush(st.cfg.pause_media, false);
                            let label = rec.device_label().to_string();
                            st.recorder = Some(rec);
                            eprintln!("[paratype] recording started (device={label})");
                            let style = st.cfg.preview_style;
                            let prefix = st.cfg.preview_prefix.clone();
                            st.recording = true;
                            st.bt_pending_capture = false;
                            st.last_preview_poll = Instant::now();
                            pill_tick.set_preview(style, &prefix, None, true);
                            pill_tick.set_state(PillPhase::Recording, &listening_msg, "0.0 s");
                            // The sound system quietly picks another microphone when the
                            // chosen one is gone. Checked after the start, not to delay it.
                            if let Some(chosen) = preferred {
                                let tx = work_tx.clone();
                                thread::spawn(move || {
                                    let devices = list_input_devices().unwrap_or_default();
                                    if let Some(mic) = mic_instead_of(&chosen, &devices) {
                                        let _ = tx.send(WorkerMsg::MicInstead(mic));
                                    }
                                });
                            }
                        }
                        Err(err) => {
                            st.active_rewrite_selection = None;
                            st.pending_window = None;
                            if st.cfg.sound_cues {
                                play_cue_async(CueKind::Error);
                            }
                            eprintln!("[paratype] mic error: {err}");
                            pill_tick.set_state(
                                PillPhase::Error,
                                &format!("✕ Mic error: {err}"),
                                "audio err",
                            );
                        }
                    }
                }
                HotkeyEvent::StopRecording | HotkeyEvent::StopRewrite => {
                    let mut st = state_tick.borrow_mut();
                    if !st.recording {
                        continue;
                    }
                    st.recording = false;
                    // The words on screen no longer matter; the whole recording does.
                    preview_cancel.store(1, Ordering::Relaxed);
                    if st.bt_pending_capture {
                        st.bt_pending_capture = false;
                        st.active_rewrite_selection = None;
                        st.pending_window = None;
                        if st.cfg.sound_cues {
                            play_cue_async(CueKind::Error);
                        }
                        drop(st);
                        pill_tick.update_bars([0.08; METER_BARS]);
                        pill_tick.set_state(
                            PillPhase::Error,
                            "✕ Headset still switching: hold until Listening",
                            "nothing recorded",
                        );
                        continue;
                    }
                    if st.cfg.sound_cues {
                        play_cue_async(CueKind::Stop);
                    }
                    let cfg_snap = st.cfg.clone();
                    let engine_snap = st.engine.clone();
                    let flow_snap = st.flow_engine.clone();
                    let win_snap = st.pending_window.take();
                    st.last_app_id = win_snap
                        .as_ref()
                        .map(|w| w.app_id.clone())
                        .unwrap_or_default();
                    let job_kind = match st.active_rewrite_selection.take() {
                        Some(selection) => JobKind::Rewrite { selection },
                        None => JobKind::Dictate,
                    };
                    let stop_res = if let Some(rec) = st.recorder.take() {
                        drop(st);
                        rec.stop()
                    } else if let Some(mut bt) = st.warm_bt.take() {
                        let res = bt.end_capture();
                        if cfg_snap.bluetooth_keep_warm {
                            st.warm_bt = Some(bt);
                            drop(st);
                        } else {
                            // Not in the background: a quick next dictation would open the
                            // headset while this one still switches it back.
                            drop(st);
                            bt.shutdown();
                        }
                        res
                    } else {
                        continue;
                    };

                    match stop_res {
                        Ok(audio) => {
                            eprintln!(
                                "[paratype] capture stopped: duration={:.2}s mean_rms={:.4} peak_rms={:.4} max_abs={:.3} samples={} rate={} rss={:.0}MiB",
                                audio.duration_secs,
                                audio.mean_rms,
                                audio.peak_rms,
                                audio.max_abs,
                                audio.samples.len(),
                                audio.sample_rate,
                                read_rss_mib().unwrap_or(0.0)
                            );
                            if std::env::var("PARATYPE_DEBUG_WAV").as_deref() == Ok("1") {
                                write_debug_wav(&audio.samples, audio.sample_rate);
                            }
                            // Kept before the noise gate, so cut-off clips can be studied.
                            let recording = if cfg_snap.save_recordings && !audio.samples.is_empty()
                            {
                                keep_recording(&cfg_snap, &audio)
                            } else {
                                None
                            };
                            state_tick.borrow_mut().last_recording = recording.clone();
                            state_tick.borrow_mut().last_duration_secs = audio.duration_secs;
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
                                pill_tick.set_preview(
                                    cfg_snap.preview_style,
                                    &cfg_snap.preview_prefix,
                                    None,
                                    false,
                                );
                                pill_tick.set_state(
                                    PillPhase::Ready,
                                    &format!("✓ Quiet ({:.3} RMS) · {label}", audio.peak_rms),
                                    "quiet",
                                );
                                continue;
                            }
                            // Say so whenever the audio leaves this machine.
                            let status = if matches!(job_kind, JobKind::Rewrite { .. }) {
                                "✎ Rewriting selection…"
                            } else if cfg_snap.stt.provider == SttProvider::Api {
                                "● Sending to server…"
                            } else if text_leaves(&cfg_snap, flow_snap.is_some()) {
                                "● Sending text to server…"
                            } else {
                                "● Transcribing…"
                            };
                            pill_tick.set_state(
                                PillPhase::Transcribing,
                                status,
                                &format!("{:.1} s", audio.duration_secs),
                            );
                            let _ = jobs.send(Job {
                                cfg: cfg_snap,
                                engine: engine_snap,
                                flow_engine: flow_snap,
                                samples: audio.samples,
                                sample_rate: audio.sample_rate,
                                recording,
                                active_window: win_snap,
                                kind: job_kind,
                            });
                        }
                        Err(err) => {
                            pill_tick.set_state(
                                PillPhase::Error,
                                &format!("✕ Audio stop: {err}"),
                                "audio err",
                            );
                        }
                    }
                }
            }
        }

        // Update meter & kick periodic rolling live-preview while recording.
        {
            let mut st = state_tick.borrow_mut();
            if st.recording {
                let live_enabled = st.cfg.live_preview && st.cfg.preview_style != PreviewStyle::Off;
                let lang = st.cfg.effective_asr_language().map(str::to_string);
                if let Some(engine) = &st.engine {
                    engine.touch();
                }
                if let Some(flow) = &st.flow_engine {
                    flow.touch();
                }
                // No live words until a sleeping model is back.
                let eng_opt = st.engine.as_ref().and_then(|e| e.peek());
                let mut should_poll_preview = false;
                let mut pcm_pair: Option<(Vec<f32>, u32)> = None;

                let meter_opt = st
                    .recorder
                    .as_ref()
                    .map(|r| (r.snapshot(), false))
                    .or_else(|| st.warm_bt.as_ref().map(|b| (b.snapshot(), true)));

                if let Some((snap, is_bt)) = meter_opt {
                    pill_tick.update_bars(snap.bars);
                    if over_limit(snap.active_secs, st.cfg.max_record_secs) {
                        eprintln!("[paratype] recording limit reached; stopping");
                        let _ = hk_tx_limit.send(HotkeyEvent::StopRecording);
                    }
                    pill_tick.set_state(
                        PillPhase::Recording,
                        &listening(st.mic_instead.as_deref()),
                        &format!("{:.1} s", snap.active_secs),
                    );
                    if live_enabled
                        && snap.active_secs >= 0.45
                        && st.last_preview_poll.elapsed() >= Duration::from_millis(900)
                        && eng_opt
                            .as_ref()
                            .is_some_and(|e| e.backend_name() != "whisper")
                        && !preview_busy.swap(true, Ordering::AcqRel)
                    {
                        should_poll_preview = true;
                        pcm_pair = if is_bt {
                            st.warm_bt.as_ref().map(WarmBluetoothMic::pcm_snapshot)
                        } else {
                            st.recorder.as_ref().map(AudioRecorder::pcm_snapshot)
                        };
                    }
                }

                if should_poll_preview {
                    st.last_preview_poll = Instant::now();
                    if let (Some(eng), Some((samples, sr))) = (eng_opt, pcm_pair) {
                        let tx = work_tx.clone();
                        let busy_flag = Arc::clone(&preview_busy);
                        preview_cancel.store(0, Ordering::Relaxed);
                        let cancel = Arc::clone(&preview_cancel);
                        thread::spawn(move || {
                            if let Ok(out) =
                                eng.transcribe_pcm_preview(&samples, sr, lang.as_deref(), &cancel)
                            {
                                if !out.text.trim().is_empty() {
                                    let _ = tx.send(WorkerMsg::LivePreview(out.text));
                                }
                            }
                            busy_flag.store(false, Ordering::Release);
                        });
                    } else {
                        preview_busy.store(false, Ordering::Release);
                    }
                }
            } else {
                if st.cfg.unload_after_mins > 0 {
                    let limit = Duration::from_secs(st.cfg.unload_after_mins * 60);
                    let engine = st.engine.as_ref().and_then(|e| e.rest(limit));
                    let flow = st.flow_engine.as_ref().and_then(|f| f.rest(limit));
                    if engine.is_some() || flow.is_some() {
                        thread::spawn(move || drop((engine, flow)));
                    }
                }
                let idle_limit = Duration::from_secs(st.cfg.bluetooth_idle_secs.max(10));
                let expired = st.cfg.bluetooth_idle_secs > 0
                    && st
                        .warm_bt
                        .as_ref()
                        .is_some_and(|bt| bt.idle_elapsed() >= idle_limit);
                if expired {
                    if let Some(bt) = st.warm_bt.take() {
                        drop(st);
                        // Leaving call mode makes the output disappear once more.
                        let _ = media
                            .hush(false, true)
                            .recv_timeout(Duration::from_millis(400));
                        bt.shutdown();
                        media.resume();
                    }
                }
            }
        }

        while let Ok(msg) = work_rx.try_recv() {
            let st_ref = state_tick.borrow();
            let style = st_ref.cfg.preview_style;
            let prefix = st_ref.cfg.preview_prefix.clone();
            let hotkey_text = format_hotkey(&st_ref.cfg.hotkey);
            let is_rec = st_ref.recording;
            drop(st_ref);

            match msg {
                WorkerMsg::LivePreview(text) => {
                    if is_rec {
                        pill_tick.set_preview(style, &prefix, Some(&text), true);
                    }
                }
                WorkerMsg::Finished {
                    raw_asr,
                    text,
                    stt_ms,
                    flow_ms,
                    backend,
                    problem,
                    original_selection,
                } => {
                    {
                        let mut st_mut = state_tick.borrow_mut();
                        st_mut.last_raw_asr = raw_asr.clone();
                        st_mut.last_final_text = text.clone();
                        if st_mut.cfg.save_history {
                            let id = history::next_id();
                            let entry = history::HistoryEntry {
                                id,
                                kind: if original_selection.is_some() {
                                    history::EntryKind::Rewrite
                                } else {
                                    history::EntryKind::Dictation
                                },
                                profile: st_mut.cfg.active_profile_label(),
                                flow_mode: format!("{:?}", st_mut.cfg.flow.mode).to_lowercase(),
                                app_id: st_mut.last_app_id.clone(),
                                duration_secs: st_mut.last_duration_secs,
                                word_count: history::count_words(&text),
                                raw_asr,
                                final_text: text.clone(),
                                original_selection: original_selection.clone(),
                                said: String::new(),
                                recording_wav: st_mut
                                    .last_recording
                                    .as_ref()
                                    .map(|p| p.to_string_lossy().into_owned()),
                            };
                            if let Err(err) = history::append(
                                &history::path(),
                                &entry,
                                st_mut.cfg.history_max_entries,
                            ) {
                                eprintln!("[paratype] history save failed: {err}");
                            } else {
                                st_mut.last_history_id = Some(id);
                            }
                        }
                    }
                    pill_tick.update_bars([0.08; METER_BARS]);
                    pill_tick.set_preview(style, &prefix, Some(&text), false);
                    let clipped = clip_chars(&text, 34);
                    let ms_tag = if flow_ms > 0.0 {
                        format!("{:.0}+{:.0} ms", stt_ms, flow_ms)
                    } else {
                        format!("{:.0} ms", stt_ms)
                    };
                    let done_label = match &original_selection {
                        Some(orig) => format!(
                            "✎ [{backend}] {}→{} chars",
                            orig.chars().count(),
                            text.chars().count()
                        ),
                        None => format!("✓ [{backend}] {clipped}"),
                    };
                    pill_tick.set_state(PillPhase::Done, &done_label, &ms_tag);
                    // A successful paste needs no popup. Clipboard-only does.
                    if let Some(problem) = problem {
                        pill_tick.set_state(
                            PillPhase::Done,
                            &format!("⚠ Typed without cleanup: {}", clip_chars(&problem, 48)),
                            &ms_tag,
                        );
                    } else if backend != "wl-copy" {
                        pill_tick.hide_status();
                    }
                }
                WorkerMsg::MicInstead(mic) => {
                    eprintln!("[paratype] chosen microphone missing; recording with {mic:?}");
                    state_tick.borrow_mut().mic_instead = Some(mic);
                }
                WorkerMsg::ModelLoaded { model_path, result } => {
                    let st = state_tick.borrow();
                    // Another profile was chosen while this one loaded.
                    if !still_wanted(&st.cfg, &model_path) {
                        continue;
                    }
                    let name = st.cfg.active_profile_label();
                    match result {
                        Ok(engine) => {
                            eprintln!(
                                "[paratype] speech model ready: profile={name:?} backend={} load={:.1}ms",
                                engine.backend_name(),
                                engine.load_ms
                            );
                            // A dictation may have started already; its status matters more.
                            if !st.recording {
                                pill_tick.set_state(
                                    PillPhase::Ready,
                                    &format!("✓ {name} ready"),
                                    &format!("{:.0} ms", engine.load_ms),
                                );
                            }
                        }
                        Err(err) => {
                            eprintln!("[paratype] cannot load {model_path}: {err}");
                            pill_tick.set_state(
                                PillPhase::Error,
                                &format!("✕ Load {name}: {err}"),
                                "err",
                            );
                        }
                    }
                }
                WorkerMsg::FlowSwitched { model_path, result } => match result {
                    Ok(flow) => {
                        let accepted = {
                            let mut st_mut = state_tick.borrow_mut();
                            let still_wanted = st_mut.cfg.flow.mode != CleanupMode::Off
                                && st_mut.cfg.flow.backend != FlowBackend::Http
                                && st_mut.cfg.flow_model_path == model_path;
                            if still_wanted {
                                st_mut.flow_engine = Some(Arc::clone(&flow));
                                Some((
                                    st_mut.cfg.flow.clone(),
                                    st_mut.cfg.preferred_languages.clone(),
                                ))
                            } else {
                                None
                            }
                        };
                        if let Some((flow_cfg, langs)) = accepted {
                            spawn_flow_warmup(flow, flow_cfg, langs);
                            let name = std::path::Path::new(&model_path)
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("Flow");
                            pill_tick.set_state(
                                PillPhase::Ready,
                                &format!("✓ Flow {name}"),
                                "warm",
                            );
                        }
                    }
                    Err(err) => {
                        pill_tick.set_state(
                            PillPhase::Error,
                            &format!("✕ Flow load: {err}"),
                            "err",
                        );
                    }
                },
                WorkerMsg::BluetoothMicReady { device_id, result } => match result {
                    Ok(mut bt) => {
                        let mut start_now = false;
                        let mut style = PreviewStyle::Editorial;
                        let mut prefix = String::new();
                        {
                            let mut st_mut = state_tick.borrow_mut();
                            st_mut.bt_warming = false;
                            let matches_cfg = effective_bt_device_id(&st_mut.cfg.audio_device)
                                .as_deref()
                                == Some(device_id.as_str())
                                && bt.hfp_profile() == st_mut.cfg.bluetooth_hfp_profile;
                            if matches_cfg && (st_mut.cfg.bluetooth_keep_warm || st_mut.recording) {
                                if st_mut.recording && st_mut.bt_pending_capture {
                                    bt.begin_capture();
                                    st_mut.bt_pending_capture = false;
                                    st_mut.last_preview_poll = Instant::now();
                                    start_now = true;
                                    style = st_mut.cfg.preview_style;
                                    prefix = st_mut.cfg.preview_prefix.clone();
                                }
                                if let Some(old) = st_mut.warm_bt.replace(bt) {
                                    drop(st_mut);
                                    old.shutdown();
                                }
                            } else {
                                drop(st_mut);
                                bt.shutdown();
                            }
                        }
                        if start_now {
                            eprintln!("[paratype] recording started (device={device_id})");
                            pill_tick.set_preview(style, &prefix, None, true);
                            pill_tick.set_state(PillPhase::Recording, "● Listening…", "0.0 s");
                        }
                    }
                    Err(err) => {
                        let mut was_pending = false;
                        {
                            let mut st_mut = state_tick.borrow_mut();
                            st_mut.bt_warming = false;
                            if st_mut.bt_pending_capture {
                                st_mut.bt_pending_capture = false;
                                st_mut.recording = false;
                                was_pending = !start_fallback(&mut st_mut);
                            }
                        }
                        eprintln!("[paratype] bluetooth warm error ({device_id}): {err}");
                        if was_pending {
                            pill_tick.set_state(
                                PillPhase::Error,
                                &format!("✕ BT mic: {err}"),
                                "audio err",
                            );
                        }
                    }
                },
                WorkerMsg::MeetingSaved(res) => match res {
                    Ok((path, segs)) => {
                        let name = path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("meeting.md");
                        pill_tick.set_state(
                            PillPhase::Done,
                            &format!("✓ Meeting saved ({segs} lines): {name}"),
                            "saved",
                        );
                    }
                    Err(err) => {
                        pill_tick.set_state(
                            PillPhase::Error,
                            &format!("✕ Meeting save: {err}"),
                            "err",
                        );
                    }
                },
                WorkerMsg::Repasted(res) => match res {
                    Ok(backend) => {
                        eprintln!("[paratype] repasted via backend={backend}");
                        pill_tick.set_state(
                            PillPhase::Done,
                            &format!("✓ Re-pasted [{backend}]"),
                            "repaste",
                        );
                    }
                    Err(err) => {
                        pill_tick.set_state(PillPhase::Error, &format!("✕ Re-paste: {err}"), "err");
                    }
                },
                WorkerMsg::EmptyOrQuiet => {
                    pill_tick.update_bars([0.08; METER_BARS]);
                    pill_tick.set_preview(style, &prefix, None, false);
                    pill_tick.set_state(
                        PillPhase::Ready,
                        &format!("✓ No speech · {hotkey_text}"),
                        "empty",
                    );
                }
                WorkerMsg::Failed(err) => {
                    if state_tick.borrow().cfg.sound_cues {
                        play_cue_async(CueKind::Error);
                    }
                    pill_tick.update_bars([0.08; METER_BARS]);
                    pill_tick.set_state(PillPhase::Error, &format!("✕ {err}"), "error");
                }
            }
        }

        // Again, for a switch that waited for the recording that just ended.
        switch_profile(&mut state_tick.borrow_mut(), &pill_tick, &work_tx);

        let timeout = state_tick.borrow().cfg.status_timeout_secs;
        pill_tick.tick_auto_hide(timeout);
        pill_tick.animate();

        gtk4::glib::ControlFlow::Continue
    });
}

/// The configured theme, or the default plus why the configured one failed.
pub(crate) fn active_theme(cfg: &AppConfig) -> (theme::Theme, Option<String>) {
    match theme::load(&cfg.hud_theme, &theme::user_theme_dir()) {
        Ok(t) => (t, None),
        Err(err) => {
            eprintln!("[paratype] theme {:?}: {err}", cfg.hud_theme);
            (theme::builtin_default(), Some(err))
        }
    }
}

/// Makes the loaded speech model the one the settings ask for. Returns at once: a new
/// model loads in the background, and a dictation started meanwhile waits for it.
/// True when something is loading.
pub(crate) fn load_speech(st: &mut RuntimeState, tx: &mpsc::Sender<WorkerMsg>) -> bool {
    let path = st.cfg.model_path.clone();
    let local = st.cfg.stt.provider == SttProvider::Local;
    if local && st.engine.as_ref().is_some_and(|e| e.is_for(&path)) {
        return false;
    }
    // Freeing a large model takes a moment.
    if let Some(old) = st.engine.take() {
        thread::spawn(move || drop(old));
    }
    if !local {
        return false;
    }
    let engine = Sleeper::<Engine>::asleep_at(&path);
    st.engine = Some(Arc::clone(&engine));
    let tx = tx.clone();
    thread::spawn(move || {
        let result = engine.get();
        let _ = tx.send(WorkerMsg::ModelLoaded {
            model_path: path,
            result,
        });
    });
    true
}

/// Notes which profile to switch to; an empty name means the next one.
fn ask_for_profile(st: &mut RuntimeState, pill: &PillWidgets, name: String) {
    let wanted = if name.is_empty() {
        let from = st.next_profile.as_ref().unwrap_or(&st.cfg.profile);
        st.cfg.next_profile(from).map(str::to_string)
    } else {
        Some(name)
    };
    if wanted.is_none() {
        if !st.recording {
            pill.set_state(
                PillPhase::Ready,
                "Tick two profiles in Settings → Speech first",
                "profile",
            );
        }
        return;
    }
    if st.recording {
        pill.show_profile(&st.cfg, wanted.as_deref());
    }
    st.next_profile = wanted;
}

/// Switches to the profile that was asked for, once nothing is being recorded.
fn switch_profile(st: &mut RuntimeState, pill: &PillWidgets, tx: &mpsc::Sender<WorkerMsg>) {
    if st.recording {
        return;
    }
    let Some(name) = st.next_profile.take() else {
        return;
    };
    let mut next = st.cfg.clone();
    let mut chosen = next.select_profile(&name);
    if chosen.is_ok()
        && next.stt.provider == SttProvider::Local
        && !std::path::Path::new(&next.model_path).is_file()
    {
        chosen = Err(format!("the model file of {name} is missing"));
    }
    if let Err(err) = chosen {
        eprintln!("[paratype] profile not changed: {err}");
        pill.show_profile(&st.cfg, None);
        pill.set_state(
            PillPhase::Error,
            &format!("✕ {}", clip_chars(&err, 60)),
            "profile",
        );
        return;
    }
    st.cfg = next;
    if let Err(err) = save(&config_path(), &st.cfg) {
        eprintln!("[paratype] failed to save config: {err}");
    }
    warn_cleartext(&st.cfg);
    let server = st.cfg.stt.provider == SttProvider::Api;
    eprintln!("[paratype] profile={name:?} server={server}");
    pill.show_profile(&st.cfg, None);
    if load_speech(st, tx) {
        pill.set_state(
            PillPhase::Transcribing,
            &format!("● Loading {name}…"),
            "loading",
        );
    } else if server {
        pill.set_state(
            PillPhase::Ready,
            &format!("✓ {name} · sends to a server"),
            "profile",
        );
    } else {
        pill.set_state(PillPhase::Ready, &format!("✓ {name}"), "profile");
    }
}

/// Whether a model that just finished loading is still the one in use.
fn still_wanted(cfg: &AppConfig, model_path: &str) -> bool {
    cfg.stt.provider == SttProvider::Local && cfg.model_path == model_path
}

pub(crate) fn warn_cleartext(cfg: &AppConfig) {
    if cfg.stt.provider == SttProvider::Api && is_cleartext_remote(&cfg.stt.url) {
        eprintln!("[paratype] warning: audio is sent unencrypted to a non-local http:// URL");
    }
    if cfg.flow.backend == FlowBackend::Http && is_cleartext_remote(&cfg.flow.endpoint) {
        eprintln!("[paratype] warning: text is sent unencrypted to a non-local http:// URL");
    }
}

/// Starts loading sleeping models as soon as a recording starts, so most of the wait
/// passes while the person is still talking.
fn wake_models(st: &RuntimeState) {
    if let Some(engine) = st.engine.clone().filter(|e| e.asleep()) {
        thread::spawn(move || {
            if let Err(err) = engine.get() {
                eprintln!("[paratype] could not wake the speech model: {err}");
            }
        });
    }
    if let Some(flow) = st.flow_engine.clone().filter(|f| f.asleep()) {
        spawn_flow_warmup(
            flow,
            st.cfg.flow.clone(),
            st.cfg.preferred_languages.clone(),
        );
    }
}

pub(crate) fn spawn_flow_warmup(
    flow: Arc<Sleeper<FlowEngine>>,
    cfg: FlowConfig,
    preferred_languages: Vec<String>,
) {
    let mode = cfg.mode;
    if mode == CleanupMode::Off {
        return;
    }
    thread::spawn(move || {
        let flow = match flow.get() {
            Ok(flow) => flow,
            Err(err) => {
                eprintln!("[paratype] could not wake the cleanup model: {err}");
                return;
            }
        };
        let t0 = Instant::now();
        let pack = cfg.prompts.pack(mode, &preferred_languages, &[]);
        match flow.warmup(&pack.system, &pack.examples) {
            Ok(()) => {
                if matches!(mode, CleanupMode::Clean | CleanupMode::Concise)
                    && preferred_languages
                        .iter()
                        .any(|l| l.eq_ignore_ascii_case("da"))
                {
                    let da_pack = cfg
                        .prompts
                        .pack(mode, &preferred_languages, &["Øh skal vi"]);
                    if let Err(err) = flow.warmup(&da_pack.system, &da_pack.examples) {
                        eprintln!("[paratype] danish flow warmup warning: {err}");
                    }
                }
                eprintln!(
                    "[paratype] flow warmup complete in {:.1}ms (mode={:?}, langs={:?})",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    mode,
                    preferred_languages
                );
            }
            Err(err) => eprintln!("[paratype] flow warmup warning: {err}"),
        }
    });
}

fn read_rss_mib() -> Option<f64> {
    let raw = std::fs::read_to_string("/proc/self/statm").ok()?;
    let resident_pages: f64 = raw.split_whitespace().nth(1)?.parse().ok()?;
    Some((resident_pages * 4096.0) / (1024.0 * 1024.0))
}

pub(crate) fn clip_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() > max_chars {
        let head: String = s.chars().take(max_chars).collect();
        format!("{head}…")
    } else {
        s.to_string()
    }
}

pub(crate) fn format_hotkey(hk: &paratype_hotkey::HotkeyBinding) -> String {
    let prefix = match hk.mode {
        HotkeyMode::Hold => "Hold",
        HotkeyMode::Toggle => "Toggle",
        HotkeyMode::Hybrid => "Hybrid",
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
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggle_follows_what_the_app_is_doing() {
        let toggle = HotkeyEvent::ToggleRecording;
        assert_eq!(resolve_toggle(toggle, false), HotkeyEvent::StartRecording);
        assert_eq!(resolve_toggle(toggle, true), HotkeyEvent::StopRecording);
        let stop = HotkeyEvent::StopRecording;
        assert_eq!(resolve_toggle(stop, false), stop);
    }

    #[test]
    fn a_missing_microphone_is_named_only_when_missing() {
        let mic = |id: &str, name: &str, is_default| AudioDeviceInfo {
            id: id.into(),
            name: name.into(),
            is_default,
        };
        let devices = [
            mic("usb-1", "Desk mic", true),
            mic("bt-1", "Headset", false),
        ];
        assert_eq!(mic_instead_of("bt-1", &devices), None);
        assert_eq!(mic_instead_of("Headset", &devices), None);
        assert_eq!(
            mic_instead_of("gone", &devices).as_deref(),
            Some("Desk mic")
        );
        assert!(listening(Some("Desk mic")).contains("using Desk mic"));
    }

    #[test]
    fn text_is_announced_when_it_leaves() {
        let mut cfg = AppConfig::default();
        cfg.flow.mode = CleanupMode::Clean;
        cfg.flow.backend = FlowBackend::Http;
        assert!(
            !text_leaves(&cfg, true),
            "the default address is this machine"
        );
        cfg.flow.endpoint = "https://api.mistral.ai/v1".into();
        assert!(text_leaves(&cfg, true));
        cfg.flow.backend = FlowBackend::Auto;
        assert!(!text_leaves(&cfg, true) && text_leaves(&cfg, false));
        cfg.flow.mode = CleanupMode::Off;
        assert!(!text_leaves(&cfg, false));
    }

    #[test]
    fn recordings_stop_at_the_limit_unless_it_is_off() {
        assert!(!over_limit(299.9, 300));
        assert!(over_limit(300.0, 300));
        assert!(!over_limit(9_000.0, 0));
    }

    #[test]
    fn missing_keyboard_access_does_not_hide_a_missing_model() {
        let (_, text, _) = startup_status(false, false, false, false, "Hold Alt+Super");
        assert!(text.contains("No model"), "{text}");
        let (_, text, _) = startup_status(false, false, true, false, "Hold Alt+Super");
        assert!(text.starts_with("✓ Ready"), "{text}");
    }

    #[test]
    fn jobs_finish_in_order_and_one_panic_does_not_stop_the_worker() {
        let (done_tx, done_rx) = mpsc::channel();
        let jobs = spawn_worker(move |ms: u64| {
            assert!(ms != 1, "deliberate panic");
            thread::sleep(Duration::from_millis(ms));
            done_tx.send(ms).unwrap();
        });
        for ms in [40, 1, 0] {
            jobs.send(ms).unwrap();
        }
        drop(jobs);
        assert_eq!(done_rx.iter().collect::<Vec<_>>(), [40, 0]);
    }
}
