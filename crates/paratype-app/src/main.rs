mod cli;
mod config;
mod pill;
mod theme;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use gtk4::gdk::Display;
use gtk4::prelude::*;
use gtk4::{
    Application, Box as GtkBox, Button, CheckButton, CssProvider, DropDown, Entry, FlowBox, Label,
    Orientation, Stack, StackSwitcher, StackTransitionType, Switch, Window,
    STYLE_PROVIDER_PRIORITY_APPLICATION, STYLE_PROVIDER_PRIORITY_USER,
};
use paratype_audio::{
    is_bluetooth_source, list_input_devices, passes_noise_gate, resolve_default_source_id,
    AudioRecorder, BluetoothHfpProfile, WarmBluetoothMic, METER_BARS,
};
use paratype_core_sys::{Engine, FlowEngine};
use paratype_hotkey::{diagnose_input_permissions, spawn_listener, HotkeyEvent, HotkeyMode};
use paratype_inject::{
    apply_exact_aliases, build_flow_prompt_pack, build_flow_prompt_pack_for_text,
    build_whisper_initial_prompt, clean_hypotheses_with_http_fail_open, compute_flow_max_tokens,
    copy_to_clipboard, diagnose_inject, encode_wav_pcm16, format_flow_user_prompt, inject_text,
    is_cleartext_remote, learn_correction, log_text, retrieve_phonetic_hints,
    should_skip_llm_fast_path_with_limit, transcribe_via_api, verify_llm_output, CleanupMode,
    FlowBackend, SttProvider,
};

use crate::config::{
    config_path, discover_flow_models, flair_css_path, load, save, AppConfig, PillPosition,
    PreviewSize, PreviewStyle, ThemeMode,
};
use crate::pill::{PillPhase, PillWidgets};

enum WorkerMsg {
    LivePreview(String),
    Finished {
        raw_asr: String,
        text: String,
        stt_ms: f64,
        flow_ms: f64,
        backend: String,
    },
    ModelSwitched {
        profile_idx: usize,
        profile_name: String,
        model_path: String,
        language: String,
        result: Result<Arc<Engine>, String>,
    },
    FlowSwitched {
        model_path: String,
        result: Result<Arc<FlowEngine>, String>,
    },
    BluetoothMicReady {
        device_id: String,
        result: Result<WarmBluetoothMic, String>,
    },
    EmptyOrQuiet,
    Failed(String),
}

struct RuntimeState {
    cfg: AppConfig,
    recorder: Option<AudioRecorder>,
    warm_bt: Option<WarmBluetoothMic>,
    bt_warming: bool,
    bt_pending_capture: bool,
    engine: Option<Arc<Engine>>,
    flow_engine: Option<Arc<FlowEngine>>,
    recording: bool,
    last_preview_poll: Instant,
    last_raw_asr: String,
    last_final_text: String,
}

fn effective_bt_device_id(audio_device: &str) -> Option<String> {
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

fn spawn_bt_warm(tx: mpsc::Sender<WorkerMsg>, device_id: String, hfp_profile: BluetoothHfpProfile) {
    thread::spawn(move || {
        let res = WarmBluetoothMic::open(&device_id, hfp_profile).map_err(|e| e.to_string());
        let _ = tx.send(WorkerMsg::BluetoothMicReady {
            device_id,
            result: res,
        });
    });
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        None => {}
        Some("--doctor") => return print_doctor(),
        Some("--version") => return println!("paratype {}", env!("CARGO_PKG_VERSION")),
        Some("theme") => std::process::exit(cli::theme_command(&args[2..])),
        Some("--help" | "-h") => return print!("{}", cli::HELP),
        Some(other) => {
            eprint!("unknown argument {other:?}\n\n{}", cli::HELP);
            std::process::exit(2);
        }
    }

    let app = Application::builder()
        .application_id("tech.trolle.Paratype")
        .build();

    // A second launch activates the running instance; never build a second HUD
    // (it would add a second hotkey listener and paste everything twice).
    app.connect_activate(|app| match app.windows().first() {
        Some(window) => window.present(),
        None => build_ui(app),
    });
    app.run_with_args::<&str>(&[]);
}

fn print_doctor() {
    let (cfg, config_warning) = load(&config_path());
    if let Some(warning) = config_warning {
        println!("  config_warning     : {warning}");
    }
    let hk = diagnose_input_permissions();
    let inj = diagnose_inject();
    println!("Paratype Doctor");
    println!("  core_version       : {}", paratype_core_sys::version());
    println!("  config_path        : {}", config_path().display());
    println!("  flair_css_path     : {}", flair_css_path().display());
    println!("  stt_provider       : {:?}", cfg.stt.provider);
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
            println!("  audio_input        : {} [{}]{}", dev.name, dev.id, tag);
        }
    }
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

    let state = Rc::new(RefCell::new(RuntimeState {
        cfg: cfg.clone(),
        recorder: None,
        warm_bt: None,
        bt_warming: false,
        bt_pending_capture: false,
        engine: None,
        flow_engine: None,
        recording: false,
        last_preview_poll: Instant::now(),
        last_raw_asr: String::new(),
        last_final_text: String::new(),
    }));

    if cfg.stt.provider == SttProvider::Local && std::path::Path::new(&cfg.model_path).exists() {
        match Engine::open(&cfg.model_path) {
            Ok(eng) => state.borrow_mut().engine = Some(Arc::new(eng)),
            Err(err) => eprintln!("[paratype] failed initial model load: {err}"),
        }
    }
    if cfg.flow.mode != CleanupMode::Off
        && cfg.flow.backend != FlowBackend::Http
        && std::path::Path::new(&cfg.flow_model_path).exists()
    {
        match FlowEngine::open(&cfg.flow_model_path) {
            Ok(flow) => {
                let arc = Arc::new(flow);
                spawn_flow_warmup(
                    Arc::clone(&arc),
                    cfg.flow.mode,
                    cfg.preferred_languages.clone(),
                );
                state.borrow_mut().flow_engine = Some(arc);
            }
            Err(err) => eprintln!("[paratype] failed initial Flow model load: {err}"),
        }
    }

    let (work_tx, work_rx) = mpsc::channel::<WorkerMsg>();
    if cfg.bluetooth_keep_warm {
        if let Some(bt_dev) = effective_bt_device_id(&cfg.audio_device) {
            state.borrow_mut().bt_warming = true;
            spawn_bt_warm(work_tx.clone(), bt_dev, cfg.bluetooth_hfp_profile);
        }
    }
    let app_for_settings = app.clone();
    let state_for_settings = Rc::clone(&state);
    let provider_for_settings = provider.clone();
    let pill_holder: Rc<RefCell<Option<Rc<PillWidgets>>>> = Rc::new(RefCell::new(None));
    let pill_for_settings = Rc::clone(&pill_holder);
    let tx_for_settings = work_tx.clone();

    let open_settings = Rc::new(move || {
        show_settings_window(
            &app_for_settings,
            Rc::clone(&state_for_settings),
            &provider_for_settings,
            Rc::clone(&pill_for_settings),
            tx_for_settings.clone(),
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
    let state_for_quit = Rc::clone(&state);
    let quit_app = Rc::new(move || {
        if let Some(bt) = state_for_quit.borrow_mut().warm_bt.take() {
            bt.shutdown();
        }
        app_for_quit.quit();
    });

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
    let switching_model = Arc::new(AtomicBool::new(false));

    let state_for_cycle = Rc::clone(&state);
    let pill_for_cycle = Rc::clone(&pill_holder);
    let tx_for_cycle = work_tx.clone();
    let switching_for_cycle = Arc::clone(&switching_model);
    let on_cycle_profile: Rc<dyn Fn()> = Rc::new(move || {
        if switching_for_cycle.load(Ordering::Acquire) {
            return;
        }
        let mut st = state_for_cycle.borrow_mut();
        st.cfg.ensure_discovered_profiles();
        if st.cfg.asr_profiles.len() <= 1 || st.recording {
            return;
        }
        let next_idx = (st.cfg.active_profile + 1) % st.cfg.asr_profiles.len();
        let next_prof = st.cfg.asr_profiles[next_idx].clone();
        drop(st);

        if switching_for_cycle.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(p) = pill_for_cycle.borrow().as_ref() {
            p.set_state(
                PillPhase::Transcribing,
                &format!("● Loading {}…", next_prof.name),
                "loading",
            );
        }
        let tx = tx_for_cycle.clone();
        let flag = Arc::clone(&switching_for_cycle);
        thread::spawn(move || {
            let res = Engine::open(&next_prof.model_path)
                .map(Arc::new)
                .map_err(|e| e.to_string());
            flag.store(false, Ordering::Release);
            let _ = tx.send(WorkerMsg::ModelSwitched {
                profile_idx: next_idx,
                profile_name: next_prof.name,
                model_path: next_prof.model_path,
                language: next_prof.language,
                result: res,
            });
        });
    });

    let pill = Rc::new(PillWidgets::build(
        app,
        cfg.pill_position,
        toggle_record,
        open_settings,
        quit_app,
        on_correct_speech,
        on_cycle_profile,
    ));
    pill.apply_theme(&hud_theme, cfg.theme);
    pill.set_flair(cfg.preview_style, cfg.preview_size);
    pill.set_profile_label(&cfg.active_profile_label(), cfg.asr_profiles.len() > 1);
    *pill_holder.borrow_mut() = Some(Rc::clone(&pill));

    let hotkey_label = format_hotkey(&cfg.hotkey);
    if config_warning.is_some() {
        pill.set_state(
            PillPhase::Error,
            "✕ Config error: using defaults (see log)",
            "config",
        );
    } else if state.borrow().engine.is_some() || cfg.stt.provider == SttProvider::Api {
        pill.set_state(
            PillPhase::Ready,
            &format!("✓ Ready ({}) · {hotkey_label}", cfg.active_profile_label()),
            "ready",
        );
    } else {
        pill.set_state(
            PillPhase::Error,
            "✕ No model · run setup-models.sh --starter",
            "missing",
        );
    }
    if theme_error.is_some() {
        pill.set_state(
            PillPhase::Error,
            "✕ Theme error: using Paper & Ink",
            "theme",
        );
    }
    pill.window.present();

    let inj_startup = diagnose_inject();
    let backend_name = state
        .borrow()
        .engine
        .as_ref()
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

    let _hk_handle = Arc::new(Mutex::new(spawn_listener(&cfg.hotkey, hk_tx)));
    if let Ok(guard) = _hk_handle.lock() {
        if let Err(err) = &*guard {
            pill.set_state(PillPhase::Ready, "✓ Click ● (No hotkey perms)", "click ●");
            eprintln!("[paratype] hotkey listener unavailable: {err}");
        }
    }

    let pill_tick = Rc::clone(&pill);
    let state_tick = Rc::clone(&state);
    gtk4::glib::timeout_add_local(Duration::from_millis(35), move || {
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
                            eprintln!("[paratype] recording started (device={bt_dev})");
                            let style = st.cfg.preview_style;
                            let prefix = st.cfg.preview_prefix.clone();
                            st.recording = true;
                            st.bt_pending_capture = false;
                            st.last_preview_poll = Instant::now();
                            pill_tick.set_preview(style, &prefix, None, true);
                            pill_tick.set_state(PillPhase::Recording, "● Listening…", "0.0 s");
                        } else {
                            if let Some(old) = st.warm_bt.take() {
                                old.shutdown();
                            }
                            st.recording = true;
                            st.bt_pending_capture = true;
                            st.last_preview_poll = Instant::now();
                            if !st.bt_warming {
                                st.bt_warming = true;
                                spawn_bt_warm(work_tx.clone(), bt_dev, hfp_profile);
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
                            let label = rec.device_label().to_string();
                            st.recorder = Some(rec);
                            eprintln!("[paratype] recording started (device={label})");
                            let style = st.cfg.preview_style;
                            let prefix = st.cfg.preview_prefix.clone();
                            st.recording = true;
                            st.bt_pending_capture = false;
                            st.last_preview_poll = Instant::now();
                            pill_tick.set_preview(style, &prefix, None, true);
                            pill_tick.set_state(PillPhase::Recording, "● Listening…", "0.0 s");
                        }
                        Err(err) => {
                            eprintln!("[paratype] mic error: {err}");
                            pill_tick.set_state(
                                PillPhase::Error,
                                &format!("✕ Mic error: {err}"),
                                "audio err",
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
                    if st.bt_pending_capture {
                        st.bt_pending_capture = false;
                        let hk_label = format_hotkey(&st.cfg.hotkey);
                        let prof_label = st.cfg.active_profile_label();
                        drop(st);
                        pill_tick.update_bars([0.08; METER_BARS]);
                        pill_tick.set_state(
                            PillPhase::Ready,
                            &format!("✓ Ready ({prof_label}) · {hk_label}"),
                            "cancelled",
                        );
                        continue;
                    }
                    let cfg_snap = st.cfg.clone();
                    let engine_snap = st.engine.clone();
                    let flow_snap = st.flow_engine.clone();
                    let stop_res = if let Some(rec) = st.recorder.take() {
                        drop(st);
                        rec.stop()
                    } else if let Some(bt) = st.warm_bt.as_mut() {
                        let res = bt.end_capture();
                        drop(st);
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
                let eng_opt = st.engine.clone();
                let mut should_poll_preview = false;
                let mut pcm_pair: Option<(Vec<f32>, u32)> = None;

                let meter_opt = st
                    .recorder
                    .as_ref()
                    .map(|r| (r.snapshot(), false))
                    .or_else(|| st.warm_bt.as_ref().map(|b| (b.snapshot(), true)));

                if let Some((snap, is_bt)) = meter_opt {
                    pill_tick.update_bars(snap.bars);
                    pill_tick.set_state(
                        PillPhase::Recording,
                        "● Listening…",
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
                        thread::spawn(move || {
                            if let Ok(out) = eng.transcribe_pcm(&samples, sr, lang.as_deref()) {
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
            } else if st.cfg.bluetooth_idle_secs > 0 {
                let idle_limit = Duration::from_secs(st.cfg.bluetooth_idle_secs.max(10));
                let expired = st
                    .warm_bt
                    .as_ref()
                    .is_some_and(|bt| bt.idle_elapsed() >= idle_limit);
                if expired {
                    if let Some(bt) = st.warm_bt.take() {
                        drop(st);
                        bt.shutdown();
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
                } => {
                    {
                        let mut st_mut = state_tick.borrow_mut();
                        st_mut.last_raw_asr = raw_asr;
                        st_mut.last_final_text = text.clone();
                    }
                    pill_tick.update_bars([0.08; METER_BARS]);
                    pill_tick.set_preview(style, &prefix, Some(&text), false);
                    let clipped = clip_chars(&text, 34);
                    let ms_tag = if flow_ms > 0.0 {
                        format!("{:.0}+{:.0} ms", stt_ms, flow_ms)
                    } else {
                        format!("{:.0} ms", stt_ms)
                    };
                    pill_tick.set_state(
                        PillPhase::Ready,
                        &format!("✓ [{backend}] {clipped}"),
                        &ms_tag,
                    );
                }
                WorkerMsg::ModelSwitched {
                    profile_idx,
                    profile_name,
                    model_path,
                    language,
                    result,
                } => match result {
                    Ok(eng) => {
                        let bname = eng.backend_name();
                        let load_ms = eng.load_ms;
                        let switchable;
                        {
                            let mut st_mut = state_tick.borrow_mut();
                            st_mut.engine = Some(eng);
                            st_mut.cfg.active_profile = profile_idx;
                            st_mut.cfg.model_path = model_path;
                            let _ = save(&config_path(), &st_mut.cfg);
                            switchable = st_mut.cfg.asr_profiles.len() > 1;
                        }
                        pill_tick.set_profile_label(&profile_name, switchable);
                        pill_tick.set_state(
                            PillPhase::Ready,
                            &format!("✓ {profile_name} ({bname}, lang={language})"),
                            &format!("{:.0} ms", load_ms),
                        );
                        eprintln!(
                            "[paratype] switched ASR profile={profile_name:?} backend={bname} load={load_ms:.1}ms"
                        );
                    }
                    Err(err) => {
                        pill_tick.set_state(
                            PillPhase::Error,
                            &format!("✕ Load {profile_name}: {err}"),
                            "err",
                        );
                    }
                },
                WorkerMsg::FlowSwitched { model_path, result } => match result {
                    Ok(flow) => {
                        let (mode, langs) = {
                            let mut st_mut = state_tick.borrow_mut();
                            st_mut.flow_engine = Some(Arc::clone(&flow));
                            st_mut.cfg.flow_model_path = model_path.clone();
                            (st_mut.cfg.flow.mode, st_mut.cfg.preferred_languages.clone())
                        };
                        spawn_flow_warmup(flow, mode, langs);
                        let name = std::path::Path::new(&model_path)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("Flow");
                        pill_tick.set_state(PillPhase::Ready, &format!("✓ Flow {name}"), "warm");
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
                                was_pending = true;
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
                    pill_tick.update_bars([0.08; METER_BARS]);
                    pill_tick.set_state(PillPhase::Error, &format!("✕ {err}"), "error");
                }
            }
        }

        let timeout = state_tick.borrow().cfg.status_timeout_secs;
        pill_tick.tick_auto_hide(timeout);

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
    let lang = cfg.effective_asr_language();
    let whisper_prompt = build_whisper_initial_prompt(&cfg.flow.vocabulary, &cfg.flow.replacements);
    let prompt_opt = if whisper_prompt.is_empty() {
        None
    } else {
        Some(whisper_prompt.as_str())
    };

    // API mode is an explicit choice. Local mode never falls back to the network.
    let (hypotheses, stt_ms): (Vec<String>, f64) = if cfg.stt.provider == SttProvider::Api {
        let t0 = std::time::Instant::now();
        match transcribe_via_api(&cfg.stt, &samples, sample_rate, lang) {
            Ok(txt) => (vec![txt], t0.elapsed().as_secs_f64() * 1000.0),
            Err(err) => {
                eprintln!("[paratype] voice API STT failed: {err}");
                let _ = tx.send(WorkerMsg::Failed(err.to_string()));
                return;
            }
        }
    } else if let Some(eng) = engine {
        if cfg.flow.mode != CleanupMode::Off && cfg.flow.nbest_enabled {
            match eng.transcribe_pcm_nbest_with_prompt(
                &samples,
                sample_rate,
                cfg.flow.nbest_beam_size,
                cfg.flow.nbest_count,
                lang,
                prompt_opt,
            ) {
                Ok(out) => (
                    out.hypotheses.into_iter().map(|h| h.text).collect(),
                    out.transcribe_ms,
                ),
                Err(err) => {
                    eprintln!("[paratype] STT nbest failed: {err}");
                    let _ = tx.send(WorkerMsg::Failed(err.to_string()));
                    return;
                }
            }
        } else {
            match eng.transcribe_pcm_with_prompt(&samples, sample_rate, lang, prompt_opt) {
                Ok(out) => (vec![out.text], out.transcribe_ms),
                Err(err) => {
                    eprintln!("[paratype] STT failed: {err}");
                    let _ = tx.send(WorkerMsg::Failed(err.to_string()));
                    return;
                }
            }
        }
    } else {
        eprintln!("[paratype] STT aborted: no GGUF/GGML model loaded");
        let _ = tx.send(WorkerMsg::Failed("no ASR model loaded".to_string()));
        return;
    };

    let raw_asr = hypotheses
        .first()
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    eprintln!(
        "[paratype] stt={:.1}ms hyps={} text={}",
        stt_ms,
        hypotheses.len(),
        log_text(&raw_asr)
    );

    if raw_asr.is_empty() {
        let _ = tx.send(WorkerMsg::EmptyOrQuiet);
        return;
    }

    let aliased_hyps: Vec<String> = hypotheses
        .iter()
        .map(|h| apply_exact_aliases(h.trim(), &cfg.flow.replacements))
        .filter(|h| !h.is_empty())
        .collect();
    let hyp_refs: Vec<&str> = aliased_hyps.iter().map(String::as_str).collect();
    let alias_fallback = hyp_refs
        .first()
        .copied()
        .unwrap_or(raw_asr.as_str())
        .to_string();

    let (cleaned_text, flow_ms) = if cfg.flow.mode == CleanupMode::Off {
        (alias_fallback, 0.0)
    } else {
        let hints = retrieve_phonetic_hints(&hyp_refs, &cfg.flow.vocabulary, 5);
        if cfg.flow.fast_path_bypass
            && should_skip_llm_fast_path_with_limit(
                cfg.flow.mode,
                &hyp_refs,
                &hints,
                cfg.flow.fast_path_max_words as usize,
            )
        {
            eprintln!(
                "[paratype] flow=fast_path_bypass text={}",
                log_text(&alias_fallback)
            );
            (alias_fallback, 0.0)
        } else if cfg.flow.backend != FlowBackend::Http && flow_engine.is_some() {
            let flow = flow_engine.as_ref().expect("checked is_some");
            let pack =
                build_flow_prompt_pack_for_text(cfg.flow.mode, &cfg.preferred_languages, &hyp_refs);
            let user_prompt = format_flow_user_prompt(&hyp_refs, &hints);
            let max_tokens = compute_flow_max_tokens(&cfg.flow, &alias_fallback) as i32;
            match flow.clean_chat_fewshot(&pack.system, &pack.examples, &user_prompt, max_tokens) {
                Ok(out) => {
                    let decision = verify_llm_output(&hyp_refs, &out.text, cfg.flow.mode);
                    eprintln!(
                        "[paratype] flow=in_process ms={:.1} hints={} guardrail={} text={}",
                        out.transcribe_ms,
                        hints.len(),
                        decision.reason,
                        log_text(&decision.text)
                    );
                    (decision.text, out.transcribe_ms)
                }
                Err(err) => {
                    eprintln!("[paratype] in-process Flow failed open: {err}");
                    (alias_fallback, 0.0)
                }
            }
        } else if cfg.flow.backend == FlowBackend::InProcess {
            eprintln!("[paratype] flow=in_process unavailable (not loaded); using raw");
            (alias_fallback, 0.0)
        } else {
            let flow_res = clean_hypotheses_with_http_fail_open(
                &cfg.flow,
                &hyp_refs,
                &cfg.preferred_languages,
            );
            eprintln!(
                "[paratype] flow=http cleaned={} ms={:.1} fallback={:?}",
                flow_res.cleaned, flow_res.elapsed_ms, flow_res.fallback_reason
            );
            (flow_res.text, flow_res.elapsed_ms)
        }
    };

    let final_output = if cfg.append_trailing_space {
        format!("{cleaned_text} ")
    } else {
        cleaned_text
    };

    match inject_text(&final_output, cfg.preserve_clipboard) {
        Ok(backend) => {
            eprintln!("[paratype] injected via backend={backend}");
            if backend == "wl-copy" {
                eprintln!(
                    "[paratype] note: copied to clipboard without auto-paste (ensure ydotoold has /dev/uinput / input group)"
                );
            }
            let _ = tx.send(WorkerMsg::Finished {
                raw_asr,
                text: final_output,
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
    work_tx: mpsc::Sender<WorkerMsg>,
) {
    let win = Window::builder()
        .application(app)
        .title("Paratype Settings")
        .default_width(640)
        .default_height(560)
        .resizable(true)
        .build();
    win.add_css_class("paratype-settings");

    let mut cfg = state.borrow().cfg.clone();
    cfg.ensure_discovered_profiles();

    let outer = GtkBox::builder()
        .orientation(Orientation::Vertical)
        .spacing(12)
        .margin_top(16)
        .margin_bottom(14)
        .margin_start(16)
        .margin_end(16)
        .build();

    let heading = Label::new(Some("Paratype — Nordic Paper & Ink"));
    heading.add_css_class("paratype-heading");
    heading.set_halign(gtk4::Align::Start);
    outer.append(&heading);

    let stack = Stack::builder()
        .transition_type(StackTransitionType::Crossfade)
        .transition_duration(120)
        .vhomogeneous(false)
        .vexpand(true)
        .build();

    let switcher = StackSwitcher::builder().stack(&stack).build();
    switcher.add_css_class("paratype-tabs");
    outer.append(&switcher);
    outer.append(&stack);

    // --- Tab 1: Audio ---
    let audio_card = make_tab_card("Audio & Languages");
    let devices = list_input_devices().unwrap_or_default();
    let mut mic_labels: Vec<String> = vec!["System default".to_string()];
    let mut mic_ids: Vec<String> = vec![String::new()];
    let mut selected_mic: u32 = 0;

    for dev in &devices {
        let suffix = if dev.is_default { " (default)" } else { "" };
        mic_labels.push(format!("{}{suffix}", dev.name));
        mic_ids.push(dev.id.clone());
        if !cfg.audio_device.is_empty()
            && (dev.id == cfg.audio_device || dev.name == cfg.audio_device)
        {
            selected_mic = (mic_ids.len() - 1) as u32;
        }
    }
    let mic_label_refs: Vec<&str> = mic_labels.iter().map(String::as_str).collect();
    let mic_dropdown = DropDown::from_strings(&mic_label_refs);
    mic_dropdown.set_selected(selected_mic);
    labeled_widget(&audio_card, "Microphone source", &mic_dropdown);

    let bt_hint = Label::new(Some(
        "Tip: Bluetooth headsets switch to call mode (HFP) on record; USB/wired mics stay instant.",
    ));
    bt_hint.add_css_class("paratype-mono");
    bt_hint.set_halign(gtk4::Align::Start);
    bt_hint.set_wrap(true);
    audio_card.append(&bt_hint);

    let lang_grid = FlowBox::builder()
        .selection_mode(gtk4::SelectionMode::None)
        .max_children_per_line(4)
        .column_spacing(8)
        .row_spacing(4)
        .build();
    let lang_options: Vec<(&'static str, &'static str)> = vec![
        ("en", "English"),
        ("da", "Danish"),
        ("de", "German"),
        ("sv", "Swedish"),
        ("no", "Norwegian"),
        ("fr", "French"),
        ("es", "Spanish"),
        ("nl", "Dutch"),
        ("it", "Italian"),
        ("pt", "Portuguese"),
        ("pl", "Polish"),
        ("fi", "Finnish"),
    ];
    let mut lang_checks: Vec<(&'static str, CheckButton)> = Vec::with_capacity(lang_options.len());
    for (code, name) in &lang_options {
        let cb = CheckButton::with_label(name);
        let active = cfg
            .preferred_languages
            .iter()
            .any(|l| l.eq_ignore_ascii_case(code));
        cb.set_active(active);
        lang_grid.insert(&cb, -1);
        lang_checks.push((*code, cb));
    }
    labeled_widget(
        &audio_card,
        "Spoken languages (saves compute & guides Flow cleanup)",
        &lang_grid,
    );

    let audio_params_row = GtkBox::builder()
        .orientation(Orientation::Horizontal)
        .spacing(10)
        .homogeneous(true)
        .build();
    let lang_entry = Entry::new();
    lang_entry.set_text(&cfg.language);
    labeled_col(
        &audio_params_row,
        "ASR language override (auto/da/en)",
        &lang_entry,
    );

    let min_rms_entry = Entry::new();
    min_rms_entry.set_text(&format!("{:.4}", cfg.min_peak_rms));
    labeled_col(&audio_params_row, "Noise gate RMS (0.004)", &min_rms_entry);

    let min_secs_entry = Entry::new();
    min_secs_entry.set_text(&format!("{:.2}", cfg.min_audio_secs));
    labeled_col(&audio_params_row, "Min speech (s) (0.25)", &min_secs_entry);
    audio_card.append(&audio_params_row);
    let bt_warm_switch = labeled_switch(
        &audio_card,
        "Keep Bluetooth mic warm (needed for the codec choice below)",
        cfg.bluetooth_keep_warm,
    );
    let bt_row = GtkBox::builder()
        .orientation(Orientation::Horizontal)
        .spacing(10)
        .homogeneous(true)
        .build();
    let bt_codec_dropdown = DropDown::from_strings(&[
        "Auto (mSBC -> CVSD)",
        "mSBC (16 kHz wideband)",
        "CVSD (8 kHz, if Auto sounds like static)",
    ]);
    bt_codec_dropdown.set_selected(match cfg.bluetooth_hfp_profile {
        BluetoothHfpProfile::Auto => 0,
        BluetoothHfpProfile::Msbc => 1,
        BluetoothHfpProfile::Cvsd => 2,
    });
    labeled_col(&bt_row, "Bluetooth HFP codec", &bt_codec_dropdown);
    let bt_idle_entry = Entry::new();
    bt_idle_entry.set_text(&cfg.bluetooth_idle_secs.to_string());
    labeled_col(&bt_row, "BT warm idle (s, 0=stay)", &bt_idle_entry);
    audio_card.append(&bt_row);
    stack.add_titled(&audio_card, Some("audio"), "Audio");

    // --- Tab 2: Hotkey ---
    let hk_card = make_tab_card("Hotkey & Injection");
    let hk_mode_dropdown = DropDown::from_strings(&["Hold (Push-to-Talk)", "Toggle"]);
    hk_mode_dropdown.set_selected(match cfg.hotkey.mode {
        HotkeyMode::Hold => 0,
        HotkeyMode::Toggle => 1,
    });
    labeled_widget(
        &hk_card,
        "Hotkey behavior (restart to rebind)",
        &hk_mode_dropdown,
    );

    let keys_entry = labeled_entry(
        &hk_card,
        "Hotkey keys (comma-separated evdev names)",
        &cfg.hotkey.keys.join(", "),
    );
    let presets = GtkBox::new(Orientation::Horizontal, 6);
    for (label, combo) in [
        ("Alt+Super", "KEY_LEFTALT, KEY_LEFTMETA"),
        ("Right Alt", "KEY_RIGHTALT"),
        ("F8", "KEY_F8"),
    ] {
        let btn = Button::with_label(label);
        btn.add_css_class("paratype-icon-btn");
        let ke = keys_entry.clone();
        btn.connect_clicked(move |_| ke.set_text(combo));
        presets.append(&btn);
    }
    hk_card.append(&presets);

    let clip_switch = labeled_switch(
        &hk_card,
        "Restore clipboard after auto-paste",
        cfg.preserve_clipboard,
    );
    let space_switch = labeled_switch(
        &hk_card,
        "Append trailing space after dictation",
        cfg.append_trailing_space,
    );
    stack.add_titled(&hk_card, Some("hotkey"), "Hotkey");

    // --- Tab 3: HUD ---
    let hud_card = make_tab_card("HUD & Live Transcription Flair");
    let theme_switch = labeled_switch(
        &hud_card,
        "Light theme (Paper)",
        cfg.theme == ThemeMode::Light,
    );
    let live_switch = labeled_switch(
        &hud_card,
        "Show live speech preview while talking",
        cfg.live_preview,
    );

    let hud_row_a = GtkBox::builder()
        .orientation(Orientation::Horizontal)
        .spacing(10)
        .homogeneous(true)
        .build();
    let pos_dropdown =
        DropDown::from_strings(&["Bottom (Overlay)", "Top (Overlay)", "Floating (Draggable)"]);
    pos_dropdown.set_selected(match cfg.pill_position {
        PillPosition::Bottom => 0,
        PillPosition::Top => 1,
        PillPosition::Floating => 2,
    });
    labeled_col(&hud_row_a, "HUD placement (restart)", &pos_dropdown);

    let theme_ids = theme::list_ids(&theme::user_theme_dir());
    let theme_refs: Vec<&str> = theme_ids.iter().map(String::as_str).collect();
    let hud_theme_dropdown = DropDown::from_strings(&theme_refs);
    if let Some(idx) = theme_ids.iter().position(|t| *t == cfg.hud_theme) {
        hud_theme_dropdown.set_selected(idx as u32);
    }
    labeled_widget(
        &hud_card,
        "HUD theme (add your own, see docs/THEMES.md)",
        &hud_theme_dropdown,
    );

    let flair_dropdown = DropDown::from_strings(&[
        "Follow theme",
        "Editorial (Georgia Serif)",
        "Terminal (Mono Green + Cursor)",
        "Typewriter (Mono Amber)",
        "Caption (Bold Sans)",
        "Off (Hide preview strip)",
    ]);
    flair_dropdown.set_selected(match cfg.preview_style {
        PreviewStyle::Theme => 0,
        PreviewStyle::Editorial => 1,
        PreviewStyle::Terminal => 2,
        PreviewStyle::Typewriter => 3,
        PreviewStyle::Caption => 4,
        PreviewStyle::Off => 5,
    });
    labeled_col(&hud_row_a, "Live speech flair style", &flair_dropdown);
    hud_card.append(&hud_row_a);

    let hud_row_b = GtkBox::builder()
        .orientation(Orientation::Horizontal)
        .spacing(10)
        .homogeneous(true)
        .build();
    let size_dropdown =
        DropDown::from_strings(&["Compact (13 px)", "Standard (15 px)", "Large (19 px)"]);
    size_dropdown.set_selected(match cfg.preview_size {
        PreviewSize::Compact => 0,
        PreviewSize::Standard => 1,
        PreviewSize::Large => 2,
    });
    labeled_col(&hud_row_b, "Live speech text size", &size_dropdown);

    let timeout_entry = Entry::new();
    timeout_entry.set_text(&cfg.status_timeout_secs.to_string());
    labeled_col(&hud_row_b, "Status auto-hide (s, 0=keep)", &timeout_entry);
    hud_card.append(&hud_row_b);

    let prefix_entry = labeled_entry(
        &hud_card,
        "Custom flair prefix (e.g. » or > )",
        &cfg.preview_prefix,
    );

    let css_hint = Label::new(Some(&format!(
        "Custom CSS override: {}",
        flair_css_path().display()
    )));
    css_hint.add_css_class("paratype-mono");
    css_hint.set_halign(gtk4::Align::Start);
    css_hint.set_wrap(true);
    hud_card.append(&css_hint);
    stack.add_titled(&hud_card, Some("hud"), "HUD");

    // --- Tab 4: Models ---
    let models_card = make_tab_card("ASR & Flow Models");
    let mut prof_labels: Vec<String> = cfg
        .asr_profiles
        .iter()
        .map(|p| format!("{} ({})", p.name, p.language))
        .collect();
    if prof_labels.is_empty() {
        prof_labels.push("Custom path below".to_string());
    }
    let prof_refs: Vec<&str> = prof_labels.iter().map(String::as_str).collect();
    let prof_dropdown = DropDown::from_strings(&prof_refs);
    if !cfg.asr_profiles.is_empty() {
        prof_dropdown.set_selected(cfg.active_profile.min(cfg.asr_profiles.len() - 1) as u32);
    }
    labeled_widget(&models_card, "Active ASR profile", &prof_dropdown);

    let model_entry = labeled_entry(
        &models_card,
        "ASR model path (.gguf Parakeet/Ekko or .bin Whisper/Edda)",
        &cfg.model_path,
    );
    {
        let me = model_entry.clone();
        let profs = cfg.asr_profiles.clone();
        prof_dropdown.connect_selected_notify(move |dd| {
            let idx = dd.selected() as usize;
            if let Some(p) = profs.get(idx) {
                me.set_text(&p.model_path);
            }
        });
    }

    let whisper_row = GtkBox::builder()
        .orientation(Orientation::Horizontal)
        .spacing(10)
        .homogeneous(true)
        .build();
    let beam_entry = Entry::new();
    beam_entry.set_text(&cfg.whisper_beam_size.to_string());
    labeled_col(
        &whisper_row,
        "Whisper beam size (1=greedy, 5=beam)",
        &beam_entry,
    );
    let temp_inc_entry = Entry::new();
    temp_inc_entry.set_text(&format!("{:.2}", cfg.whisper_temp_inc));
    labeled_col(
        &whisper_row,
        "Whisper temp fallback (0.0–0.4)",
        &temp_inc_entry,
    );
    models_card.append(&whisper_row);

    let flow_backend_dropdown = DropDown::from_strings(&[
        "Auto (In-Process Bonsai if loaded, else HTTP)",
        "In-Process (Ternary-Bonsai GGUF)",
        "HTTP Server (llama-server / Ollama — e.g. Gemma 3 / Qwen3)",
    ]);
    flow_backend_dropdown.set_selected(match cfg.flow.backend {
        FlowBackend::Auto => 0,
        FlowBackend::InProcess => 1,
        FlowBackend::Http => 2,
    });
    labeled_widget(&models_card, "Flow cleanup backend", &flow_backend_dropdown);

    let flow_models = discover_flow_models();
    let mut flow_labels: Vec<String> = flow_models.iter().map(|(l, _)| l.clone()).collect();
    if flow_labels.is_empty() {
        flow_labels.push("Custom path below".to_string());
    }
    let flow_label_refs: Vec<&str> = flow_labels.iter().map(String::as_str).collect();
    let flow_model_dropdown = DropDown::from_strings(&flow_label_refs);
    if let Some(idx) = flow_models
        .iter()
        .position(|(_, p)| *p == cfg.flow_model_path)
    {
        flow_model_dropdown.set_selected(idx as u32);
    }
    labeled_widget(&models_card, "Discovered Flow GGUF", &flow_model_dropdown);

    let flow_model_entry = labeled_entry(
        &models_card,
        "Flow GGUF path (in-process engine)",
        &cfg.flow_model_path,
    );
    {
        let fme = flow_model_entry.clone();
        let fms = flow_models.clone();
        flow_model_dropdown.connect_selected_notify(move |dd| {
            let idx = dd.selected() as usize;
            if let Some((_, p)) = fms.get(idx) {
                fme.set_text(p);
            }
        });
    }
    let flow_endpoint_entry = labeled_entry(
        &models_card,
        "Flow HTTP server endpoint",
        &cfg.flow.endpoint,
    );
    let flow_key_entry = secret_entry(
        &models_card,
        "Flow server API key (optional)",
        &cfg.flow.api_key,
    );
    let flow_model_name_entry =
        labeled_entry(&models_card, "Flow server model name", &cfg.flow.model);
    stack.add_titled(&models_card, Some("models"), "Models");

    // --- Tab: Voice API ---
    let api_card = make_tab_card("Speech-to-text provider");
    let provider_dropdown = DropDown::from_strings(&[
        "Local model (audio stays on this machine)",
        "Voice API (OpenAI-compatible, sends audio to the URL below)",
    ]);
    provider_dropdown.set_selected(match cfg.stt.provider {
        SttProvider::Local => 0,
        SttProvider::Api => 1,
    });
    labeled_widget(&api_card, "Provider", &provider_dropdown);
    let api_url_entry = labeled_entry(&api_card, "API base URL", &cfg.stt.url);
    let api_model_entry = labeled_entry(&api_card, "Model name", &cfg.stt.model);
    let api_key_entry = secret_entry(&api_card, "API key", &cfg.stt.api_key);
    let api_key_env_entry = labeled_entry(
        &api_card,
        "Or: environment variable holding the key",
        &cfg.stt.api_key_env,
    );
    stack.add_titled(&api_card, Some("api"), "Voice API");

    // --- Tab 5: Flow & Vocab ---
    let flow_card = make_tab_card("Flow Cleanup & Personal Vocabulary");
    let flow_mode_dropdown = DropDown::from_strings(&[
        "Off (Raw ASR)",
        "Clean (Punctuation & Disfluencies)",
        "Concise (Tight Prose)",
        "Code (Identifiers & Commands)",
    ]);
    flow_mode_dropdown.set_selected(match cfg.flow.mode {
        CleanupMode::Off => 0,
        CleanupMode::Clean => 1,
        CleanupMode::Concise => 2,
        CleanupMode::Code => 3,
    });
    labeled_widget(&flow_card, "Flow cleanup mode", &flow_mode_dropdown);

    let nbest_switch = labeled_switch(
        &flow_card,
        "N-best beam disambiguation (fixes proper nouns & names)",
        cfg.flow.nbest_enabled,
    );
    let fast_path_switch = labeled_switch(
        &flow_card,
        "Skip LLM on short clean bursts (no fillers/hints)",
        cfg.flow.fast_path_bypass,
    );
    let dyn_tokens_switch = labeled_switch(
        &flow_card,
        "Dynamic max tokens cap (scales with utterance length)",
        cfg.flow.dynamic_max_tokens,
    );
    let flow_tuning_row = GtkBox::builder()
        .orientation(Orientation::Horizontal)
        .spacing(10)
        .homogeneous(true)
        .build();
    let flow_max_tok_entry = Entry::new();
    flow_max_tok_entry.set_text(&cfg.flow.max_tokens.to_string());
    labeled_col(
        &flow_tuning_row,
        "Max output tokens (24–512)",
        &flow_max_tok_entry,
    );
    let fast_path_words_entry = Entry::new();
    fast_path_words_entry.set_text(&cfg.flow.fast_path_max_words.to_string());
    labeled_col(
        &flow_tuning_row,
        "Fast-path max words (1–12)",
        &fast_path_words_entry,
    );
    flow_card.append(&flow_tuning_row);

    let vocab_entry = labeled_entry(
        &flow_card,
        "Personal vocabulary (phonetic hints, comma-separated)",
        &cfg.flow.vocabulary.join(", "),
    );
    let replacements_entry = labeled_entry(
        &flow_card,
        "Exact & auto-learned replacements (wrong => right, comma-separated)",
        &cfg.flow.replacements.join(", "),
    );
    stack.add_titled(&flow_card, Some("flow"), "Flow & Vocab");

    // --- Pinned Footer ---
    let footer = GtkBox::builder()
        .orientation(Orientation::Vertical)
        .spacing(8)
        .build();
    footer.add_css_class("paratype-settings-footer");

    let doc_hk = diagnose_input_permissions();
    let doc_inj = diagnose_inject();
    let doctor_lbl = Label::new(Some(&format!(
        "Doctor: {:?} · RAM={:.0} MiB · mics={} · keyboards={} · wl-copy={} · wtype={} · ydotool={}",
        doc_inj.display_server,
        read_rss_mib().unwrap_or(0.0),
        devices.len(),
        doc_hk.readable_keyboards,
        doc_inj.has_wl_copy,
        doc_inj.has_wtype,
        doc_inj.has_ydotool
    )));
    doctor_lbl.add_css_class("paratype-mono");
    doctor_lbl.set_halign(gtk4::Align::Start);
    doctor_lbl.set_wrap(true);
    footer.append(&doctor_lbl);

    let btn_row = GtkBox::builder()
        .orientation(Orientation::Horizontal)
        .spacing(8)
        .halign(gtk4::Align::End)
        .build();
    let cancel_btn = Button::with_label("Cancel");
    cancel_btn.add_css_class("paratype-icon-btn");
    let win_cancel = win.clone();
    cancel_btn.connect_clicked(move |_| win_cancel.close());

    let save_btn = Button::with_label("Save & Apply");
    save_btn.add_css_class("paratype-primary");
    let provider_c = provider.clone();
    let win_c = win.clone();
    let tx_flow = work_tx.clone();
    let state_for_quit = Rc::clone(&state);
    save_btn.connect_clicked(move |_| {
        let mut next = state.borrow().cfg.clone();

        let mic_idx = mic_dropdown.selected() as usize;
        next.audio_device = mic_ids.get(mic_idx).cloned().unwrap_or_default();
        next.language = lang_entry.text().trim().to_string();
        next.preferred_languages = lang_checks
            .iter()
            .filter_map(|(code, cb)| {
                if cb.is_active() {
                    Some((*code).to_string())
                } else {
                    None
                }
            })
            .collect();
        if let Ok(v) = min_rms_entry.text().trim().parse::<f32>() {
            next.min_peak_rms = v.clamp(0.0001, 0.5);
        }
        if let Ok(v) = min_secs_entry.text().trim().parse::<f32>() {
            next.min_audio_secs = v.clamp(0.05, 5.0);
        }
        let prev_audio_device = state.borrow().cfg.audio_device.clone();
        let prev_hfp_profile = state.borrow().cfg.bluetooth_hfp_profile;
        next.bluetooth_keep_warm = bt_warm_switch.is_active();
        next.bluetooth_hfp_profile = match bt_codec_dropdown.selected() {
            1 => BluetoothHfpProfile::Msbc,
            2 => BluetoothHfpProfile::Cvsd,
            _ => BluetoothHfpProfile::Auto,
        };
        if let Ok(v) = bt_idle_entry.text().trim().parse::<u64>() {
            next.bluetooth_idle_secs = v.min(3600);
        }
        if !next.bluetooth_keep_warm
            || next.audio_device != prev_audio_device
            || next.bluetooth_hfp_profile != prev_hfp_profile
        {
            if let Some(bt) = state.borrow_mut().warm_bt.take() {
                bt.shutdown();
            }
        }

        next.hotkey.mode = match hk_mode_dropdown.selected() {
            1 => HotkeyMode::Toggle,
            _ => HotkeyMode::Hold,
        };
        next.hotkey.keys = keys_entry
            .text()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        next.preserve_clipboard = clip_switch.is_active();
        next.append_trailing_space = space_switch.is_active();

        next.theme = if theme_switch.is_active() {
            ThemeMode::Light
        } else {
            ThemeMode::Dark
        };
        next.pill_position = match pos_dropdown.selected() {
            1 => PillPosition::Top,
            2 => PillPosition::Floating,
            _ => PillPosition::Bottom,
        };
        next.live_preview = live_switch.is_active();
        next.preview_style = match flair_dropdown.selected() {
            1 => PreviewStyle::Editorial,
            2 => PreviewStyle::Terminal,
            3 => PreviewStyle::Typewriter,
            4 => PreviewStyle::Caption,
            5 => PreviewStyle::Off,
            _ => PreviewStyle::Theme,
        };
        if let Some(id) = theme_ids.get(hud_theme_dropdown.selected() as usize) {
            next.hud_theme = id.clone();
        }
        next.preview_size = match size_dropdown.selected() {
            0 => PreviewSize::Compact,
            2 => PreviewSize::Large,
            _ => PreviewSize::Standard,
        };
        next.preview_prefix = prefix_entry.text().to_string();
        if let Ok(v) = timeout_entry.text().trim().parse::<u64>() {
            next.status_timeout_secs = v;
        }

        next.model_path = model_entry.text().trim().to_string();
        if let Ok(v) = beam_entry.text().trim().parse::<u8>() {
            next.whisper_beam_size = v.clamp(1, 10);
        }
        if let Ok(v) = temp_inc_entry.text().trim().parse::<f32>() {
            if v.is_finite() {
                next.whisper_temp_inc = v.clamp(0.0, 1.0);
            }
        }
        paratype_core_sys::set_whisper_params(next.whisper_beam_size, next.whisper_temp_inc);
        next.ensure_discovered_profiles();
        next.flow.mode = match flow_mode_dropdown.selected() {
            1 => CleanupMode::Clean,
            2 => CleanupMode::Concise,
            3 => CleanupMode::Code,
            _ => CleanupMode::Off,
        };
        next.flow.backend = match flow_backend_dropdown.selected() {
            1 => FlowBackend::InProcess,
            2 => FlowBackend::Http,
            _ => FlowBackend::Auto,
        };
        next.flow_model_path = flow_model_entry.text().trim().to_string();
        next.flow.endpoint = flow_endpoint_entry.text().trim().to_string();
        next.flow.api_key = flow_key_entry.text().trim().to_string();
        next.flow.model = flow_model_name_entry.text().trim().to_string();
        next.stt.provider = match provider_dropdown.selected() {
            1 => SttProvider::Api,
            _ => SttProvider::Local,
        };
        next.stt.url = api_url_entry.text().trim().to_string();
        next.stt.model = api_model_entry.text().trim().to_string();
        next.stt.api_key = api_key_entry.text().trim().to_string();
        next.stt.api_key_env = api_key_env_entry.text().trim().to_string();
        warn_cleartext(&next);
        next.flow.vocabulary = vocab_entry
            .text()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        next.flow.replacements = replacements_entry
            .text()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        next.flow.nbest_enabled = nbest_switch.is_active();
        next.flow.fast_path_bypass = fast_path_switch.is_active();
        next.flow.dynamic_max_tokens = dyn_tokens_switch.is_active();
        if let Ok(v) = flow_max_tok_entry.text().trim().parse::<u16>() {
            next.flow.max_tokens = v.clamp(24, 512);
        }
        if let Ok(v) = fast_path_words_entry.text().trim().parse::<u8>() {
            next.flow.fast_path_max_words = v.clamp(1, 12);
        }

        let (hud_theme, theme_error) = active_theme(&next);
        provider_c.load_from_string(&hud_theme.css(next.theme));
        if let Some(pill) = pill_holder.borrow().as_ref() {
            pill.apply_theme(&hud_theme, next.theme);
            pill.set_flair(next.preview_style, next.preview_size);
            pill.set_profile_label(&next.active_profile_label(), next.asr_profiles.len() > 1);
            if theme_error.is_some() {
                pill.set_state(PillPhase::Error, "✕ Theme error (see log)", "theme");
            } else {
                pill.set_state(PillPhase::Ready, "✓ Settings saved", "applied");
            }
        }

        if let Err(err) = save(&config_path(), &next) {
            eprintln!("[paratype] failed to save config: {err}");
        } else {
            eprintln!(
                "[paratype] config saved: audio={:?} flair={:?} flow={:?}",
                next.audio_device, next.preview_style, next.flow.mode
            );
        }

        let prev_model = state.borrow().cfg.model_path.clone();
        let prev_flow_model = state.borrow().cfg.flow_model_path.clone();
        let need_stt_reload = state.borrow().engine.is_none() || next.model_path != prev_model;
        let need_flow_reload = next.flow.mode != CleanupMode::Off
            && (state.borrow().flow_engine.is_none() || next.flow_model_path != prev_flow_model);

        let prev_mode = state.borrow().cfg.flow.mode;
        let prev_langs = state.borrow().cfg.preferred_languages.clone();
        if next.stt.provider == SttProvider::Api {
            state.borrow_mut().engine = None;
        } else if need_stt_reload && std::path::Path::new(&next.model_path).exists() {
            // Load off the UI thread; failures arrive as a pill error.
            state.borrow_mut().engine = None;
            if let Some(pill) = pill_holder.borrow().as_ref() {
                pill.set_state(PillPhase::Transcribing, "● Loading model…", "loading");
            }
            let tx = tx_flow.clone();
            let profile_idx = next.active_profile;
            let profile_name = next.active_profile_label();
            let model_path = next.model_path.clone();
            let language = next.language.clone();
            thread::spawn(move || {
                let result = Engine::open(&model_path)
                    .map(Arc::new)
                    .map_err(|e| e.to_string());
                let _ = tx.send(WorkerMsg::ModelSwitched {
                    profile_idx,
                    profile_name,
                    model_path,
                    language,
                    result,
                });
            });
        }
        if next.flow.mode == CleanupMode::Off || next.flow.backend == FlowBackend::Http {
            state.borrow_mut().flow_engine = None;
        } else if need_flow_reload && std::path::Path::new(&next.flow_model_path).exists() {
            state.borrow_mut().flow_engine = None;
            if let Some(pill) = pill_holder.borrow().as_ref() {
                pill.set_state(PillPhase::Transcribing, "● Loading Flow LLM…", "loading");
            }
            let flow_path = next.flow_model_path.clone();
            let tx = tx_flow.clone();
            thread::spawn(move || {
                let res = FlowEngine::open(&flow_path)
                    .map(Arc::new)
                    .map_err(|e| e.to_string());
                let _ = tx.send(WorkerMsg::FlowSwitched {
                    model_path: flow_path,
                    result: res,
                });
            });
        } else if (next.flow.mode != prev_mode || next.preferred_languages != prev_langs)
            && state.borrow().flow_engine.is_some()
        {
            if let Some(arc) = state.borrow().flow_engine.clone() {
                spawn_flow_warmup(arc, next.flow.mode, next.preferred_languages.clone());
            }
        }
        if next.bluetooth_keep_warm {
            if let Some(bt_dev) = effective_bt_device_id(&next.audio_device) {
                let needs_warm = {
                    let st_ref = state.borrow();
                    !st_ref.bt_warming
                        && !st_ref.warm_bt.as_ref().is_some_and(|bt| {
                            bt.device_id() == bt_dev
                                && bt.hfp_profile() == next.bluetooth_hfp_profile
                        })
                };
                if needs_warm {
                    state.borrow_mut().bt_warming = true;
                    spawn_bt_warm(tx_flow.clone(), bt_dev, next.bluetooth_hfp_profile);
                }
            }
        }
        state.borrow_mut().cfg = next;
        win_c.close();
    });
    let quit_btn = Button::with_label("Quit Paratype");
    quit_btn.add_css_class("paratype-icon-btn");
    quit_btn.add_css_class("paratype-quit-btn");
    {
        let app = app.clone();
        quit_btn.connect_clicked(move |_| {
            if let Some(bt) = state_for_quit.borrow_mut().warm_bt.take() {
                bt.shutdown();
            }
            app.quit();
        });
    }
    btn_row.append(&quit_btn);
    btn_row.append(&cancel_btn);
    btn_row.append(&save_btn);
    footer.append(&btn_row);
    outer.append(&footer);

    win.set_child(Some(&outer));
    win.present();
}

/// The configured theme, or the default plus why the configured one failed.
fn active_theme(cfg: &AppConfig) -> (theme::Theme, Option<String>) {
    match theme::load(&cfg.hud_theme, &theme::user_theme_dir()) {
        Ok(t) => (t, None),
        Err(err) => {
            eprintln!("[paratype] theme {:?}: {err}", cfg.hud_theme);
            (theme::builtin_default(), Some(err))
        }
    }
}

fn warn_cleartext(cfg: &AppConfig) {
    if cfg.stt.provider == SttProvider::Api && is_cleartext_remote(&cfg.stt.url) {
        eprintln!("[paratype] warning: audio is sent unencrypted to a non-local http:// URL");
    }
    if cfg.flow.backend == FlowBackend::Http && is_cleartext_remote(&cfg.flow.endpoint) {
        eprintln!("[paratype] warning: text is sent unencrypted to a non-local http:// URL");
    }
}

/// `PARATYPE_DEBUG_WAV=1` only: the last recording, in the user's private runtime dir.
fn write_debug_wav(samples: &[f32], sample_rate: u32) {
    let Some(dir) = dirs::runtime_dir() else {
        eprintln!("[paratype] debug wav skipped: XDG_RUNTIME_DIR is not set");
        return;
    };
    let path = dir.join("paratype-last.wav");
    match std::fs::write(&path, encode_wav_pcm16(samples, sample_rate)) {
        Ok(()) => eprintln!("[paratype] wrote {}", path.display()),
        Err(err) => eprintln!("[paratype] debug wav write failed: {err}"),
    }
}

fn secret_entry(parent: &GtkBox, title: &str, value: &str) -> Entry {
    let entry = labeled_entry(parent, title, value);
    entry.set_visibility(false);
    entry
}

fn make_tab_card(title: &str) -> GtkBox {
    let card = GtkBox::builder()
        .orientation(Orientation::Vertical)
        .spacing(8)
        .build();
    card.add_css_class("paratype-card");
    let hdr = Label::new(Some(title));
    hdr.add_css_class("paratype-section");
    hdr.set_halign(gtk4::Align::Start);
    card.append(&hdr);
    card
}

fn labeled_col(row: &GtkBox, title: &str, widget: &impl IsA<gtk4::Widget>) {
    let col = GtkBox::builder()
        .orientation(Orientation::Vertical)
        .spacing(4)
        .build();
    labeled_widget(&col, title, widget);
    row.append(&col);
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

fn labeled_widget(parent: &GtkBox, title: &str, widget: &impl IsA<gtk4::Widget>) {
    let lbl = Label::new(Some(title));
    lbl.set_halign(gtk4::Align::Start);
    parent.append(&lbl);
    parent.append(widget);
}

fn labeled_switch(parent: &GtkBox, title: &str, active: bool) -> Switch {
    let row = GtkBox::new(Orientation::Horizontal, 8);
    let lbl = Label::new(Some(title));
    lbl.set_hexpand(true);
    lbl.set_halign(gtk4::Align::Start);
    let sw = Switch::builder().active(active).build();
    row.append(&lbl);
    row.append(&sw);
    parent.append(&row);
    sw
}

fn spawn_flow_warmup(flow: Arc<FlowEngine>, mode: CleanupMode, preferred_languages: Vec<String>) {
    if mode == CleanupMode::Off {
        return;
    }
    thread::spawn(move || {
        let t0 = Instant::now();
        let pack = build_flow_prompt_pack(mode, &preferred_languages);
        match flow.warmup(&pack.system, &pack.examples) {
            Ok(()) => {
                if matches!(mode, CleanupMode::Clean | CleanupMode::Concise)
                    && preferred_languages
                        .iter()
                        .any(|l| l.eq_ignore_ascii_case("da"))
                {
                    let da_pack = build_flow_prompt_pack_for_text(
                        mode,
                        &preferred_languages,
                        &["Øh skal vi"],
                    );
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

fn clip_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() > max_chars {
        let head: String = s.chars().take(max_chars).collect();
        format!("{head}…")
    } else {
        s.to_string()
    }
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
