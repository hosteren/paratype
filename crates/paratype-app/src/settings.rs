//! The Settings window.

use super::*;

pub(crate) fn show_settings_window(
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

    let stack = Stack::builder()
        .transition_type(StackTransitionType::Crossfade)
        .transition_duration(120)
        .vhomogeneous(false)
        .vexpand(true)
        .build();
    let switcher = StackSwitcher::builder().stack(&stack).build();
    switcher.add_css_class("paratype-tabs");
    outer.append(&switcher);
    let scroller = ScrolledWindow::builder()
        .hscrollbar_policy(PolicyType::Never)
        .vexpand(true)
        .child(&stack)
        .build();
    outer.append(&scroller);

    // --- General: the things people actually change ---
    let general = make_tab_card("Microphone and hotkey");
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
    labeled_widget(&general, "Microphone", &mic_dropdown);

    let bt_box = make_group(&general);
    let bt_warm_switch = labeled_switch(
        &bt_box,
        "Keep the Bluetooth mic open between dictations",
        cfg.bluetooth_keep_warm,
    );
    let bt_codec_dropdown = DropDown::from_strings(&[
        "Automatic",
        "mSBC (16 kHz wideband)",
        "CVSD (8 kHz, try this if you hear static)",
    ]);
    bt_codec_dropdown.set_selected(match cfg.bluetooth_hfp_profile {
        BluetoothHfpProfile::Auto => 0,
        BluetoothHfpProfile::Msbc => 1,
        BluetoothHfpProfile::Cvsd => 2,
    });
    labeled_widget(&bt_box, "Bluetooth codec", &bt_codec_dropdown);
    bt_box.set_visible(effective_bt_device_id(&cfg.audio_device).is_some());
    {
        let bt_box = bt_box.clone();
        let ids = mic_ids.clone();
        mic_dropdown.connect_selected_notify(move |dd| {
            let id = ids.get(dd.selected() as usize).cloned().unwrap_or_default();
            bt_box.set_visible(effective_bt_device_id(&id).is_some());
        });
    }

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
    labeled_widget(&general, "Languages you speak", &lang_grid);

    let hk_mode_dropdown = DropDown::from_strings(&["Hold to talk", "Press to start and stop"]);
    hk_mode_dropdown.set_selected(match cfg.hotkey.mode {
        HotkeyMode::Hold => 0,
        HotkeyMode::Toggle => 1,
    });
    labeled_widget(&general, "Hotkey (restart to apply)", &hk_mode_dropdown);
    let keys_entry = Entry::new();
    keys_entry.set_text(&cfg.hotkey.keys.join(", "));
    general.append(&keys_entry);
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
    general.append(&presets);
    stack.add_titled(&general, Some("general"), "General");

    // --- Speech: where recognition happens ---
    let speech = make_tab_card("Speech recognition");
    let provider_dropdown = DropDown::from_strings(&[
        "On this computer (audio never leaves it)",
        "Voice API (sends audio to a server)",
    ]);
    provider_dropdown.set_selected(match cfg.stt.provider {
        SttProvider::Local => 0,
        SttProvider::Api => 1,
    });
    labeled_widget(&speech, "Recognise speech", &provider_dropdown);

    let local_box = make_group(&speech);
    let mut prof_labels: Vec<String> = cfg.asr_profiles.iter().map(|p| p.name.clone()).collect();
    if prof_labels.is_empty() {
        prof_labels.push("No model found".to_string());
    }
    let prof_refs: Vec<&str> = prof_labels.iter().map(String::as_str).collect();
    let prof_dropdown = DropDown::from_strings(&prof_refs);
    if !cfg.asr_profiles.is_empty() {
        prof_dropdown.set_selected(cfg.active_profile.min(cfg.asr_profiles.len() - 1) as u32);
    }
    labeled_widget(&local_box, "Model", &prof_dropdown);

    let api_box = make_group(&speech);
    let api_url_entry = labeled_entry(&api_box, "Server URL (OpenAI-compatible)", &cfg.stt.url);
    let api_model_entry = labeled_entry(&api_box, "Model name", &cfg.stt.model);
    let api_key_entry = secret_entry(&api_box, "API key", &cfg.stt.api_key);
    let api_key_env_entry = labeled_entry(
        &api_box,
        "Or: environment variable holding the key",
        &cfg.stt.api_key_env,
    );
    show_when(&provider_dropdown, &local_box, |i| i == 0);
    show_when(&provider_dropdown, &api_box, |i| i == 1);
    stack.add_titled(&speech, Some("speech"), "Speech");

    // --- Cleanup ---
    let cleanup = make_tab_card("Tidy up what you said");
    let flow_mode_dropdown = DropDown::from_strings(&[
        "Off (exactly what was heard)",
        "Clean (punctuation, no filler words)",
        "Concise (shorter)",
        "Code (identifiers and commands)",
    ]);
    flow_mode_dropdown.set_selected(match cfg.flow.mode {
        CleanupMode::Off => 0,
        CleanupMode::Clean => 1,
        CleanupMode::Concise => 2,
        CleanupMode::Code => 3,
    });
    labeled_widget(&cleanup, "Cleanup", &flow_mode_dropdown);

    let cleanup_box = make_group(&cleanup);
    let flow_backend_dropdown =
        DropDown::from_strings(&["Automatic", "On this computer", "On a server"]);
    flow_backend_dropdown.set_selected(match cfg.flow.backend {
        FlowBackend::Auto => 0,
        FlowBackend::InProcess => 1,
        FlowBackend::Http => 2,
    });
    labeled_widget(
        &cleanup_box,
        "Run the language model",
        &flow_backend_dropdown,
    );

    let flow_local_box = make_group(&cleanup_box);
    let flow_models = discover_flow_models();
    let mut flow_labels: Vec<String> = flow_models.iter().map(|(l, _)| l.clone()).collect();
    if flow_labels.is_empty() {
        flow_labels.push("No model found".to_string());
    }
    let flow_label_refs: Vec<&str> = flow_labels.iter().map(String::as_str).collect();
    let flow_model_dropdown = DropDown::from_strings(&flow_label_refs);
    if let Some(idx) = flow_models
        .iter()
        .position(|(_, p)| *p == cfg.flow_model_path)
    {
        flow_model_dropdown.set_selected(idx as u32);
    }
    labeled_widget(&flow_local_box, "Model", &flow_model_dropdown);

    let server_box = make_group(&cleanup_box);
    let flow_endpoint_entry = labeled_entry(&server_box, "Server URL", &cfg.flow.endpoint);
    let flow_model_name_entry = labeled_entry(&server_box, "Model name", &cfg.flow.model);
    let flow_key_entry = secret_entry(&server_box, "API key (optional)", &cfg.flow.api_key);
    show_when(&flow_backend_dropdown, &flow_local_box, |i| i != 2);
    show_when(&flow_backend_dropdown, &server_box, |i| i == 2);

    let vocab_entry = labeled_entry(
        &cleanup_box,
        "Names and words to get right (comma-separated)",
        &cfg.flow.vocabulary.join(", "),
    );
    let replacements_entry = labeled_entry(
        &cleanup_box,
        "Always replace (wrong => right, comma-separated)",
        &cfg.flow.replacements.join(", "),
    );
    show_when(&flow_mode_dropdown, &cleanup_box, |i| i != 0);
    stack.add_titled(&cleanup, Some("cleanup"), "Cleanup");

    // --- Look ---
    let look = make_tab_card("The floating bar");
    let theme_ids = theme::list_ids(&theme::user_theme_dir());
    let theme_refs: Vec<&str> = theme_ids.iter().map(String::as_str).collect();
    let hud_theme_dropdown = DropDown::from_strings(&theme_refs);
    if let Some(idx) = theme_ids.iter().position(|t| *t == cfg.hud_theme) {
        hud_theme_dropdown.set_selected(idx as u32);
    }
    labeled_widget(&look, "Theme", &hud_theme_dropdown);
    let theme_switch = labeled_switch(&look, "Light colours", cfg.theme == ThemeMode::Light);
    let pos_dropdown = DropDown::from_strings(&["Bottom", "Top", "Floating (drag it)"]);
    pos_dropdown.set_selected(match cfg.pill_position {
        PillPosition::Bottom => 0,
        PillPosition::Top => 1,
        PillPosition::Floating => 2,
    });
    labeled_widget(&look, "Position (restart to apply)", &pos_dropdown);
    let live_switch = labeled_switch(&look, "Show words while you speak", cfg.live_preview);
    let size_dropdown = DropDown::from_strings(&["Small", "Medium", "Large"]);
    size_dropdown.set_selected(match cfg.preview_size {
        PreviewSize::Compact => 0,
        PreviewSize::Standard => 1,
        PreviewSize::Large => 2,
    });
    labeled_widget(&look, "Text size", &size_dropdown);
    stack.add_titled(&look, Some("look"), "Look");

    // --- Advanced: defaults are fine for almost everyone ---
    let advanced = make_tab_card("Advanced");
    let clip_switch = labeled_switch(
        &advanced,
        "Restore clipboard after pasting",
        cfg.preserve_clipboard,
    );
    let space_switch = labeled_switch(
        &advanced,
        "Add a space after each dictation",
        cfg.append_trailing_space,
    );
    let flair_dropdown = DropDown::from_strings(&[
        "Follow theme",
        "Editorial (serif)",
        "Terminal (green mono)",
        "Typewriter (amber mono)",
        "Caption (bold sans)",
        "Hidden",
    ]);
    flair_dropdown.set_selected(match cfg.preview_style {
        PreviewStyle::Theme => 0,
        PreviewStyle::Editorial => 1,
        PreviewStyle::Terminal => 2,
        PreviewStyle::Typewriter => 3,
        PreviewStyle::Caption => 4,
        PreviewStyle::Off => 5,
    });
    labeled_widget(&advanced, "Live text style", &flair_dropdown);
    let prefix_entry = labeled_entry(&advanced, "Live text prefix", &cfg.preview_prefix);
    let timeout_entry = labeled_entry(
        &advanced,
        "Hide status after (seconds, 0 = never)",
        &cfg.status_timeout_secs.to_string(),
    );
    let min_rms_entry = labeled_entry(
        &advanced,
        "Noise gate level",
        &format!("{:.4}", cfg.min_peak_rms),
    );
    let min_secs_entry = labeled_entry(
        &advanced,
        "Shortest recording (seconds)",
        &format!("{:.2}", cfg.min_audio_secs),
    );
    let max_record_entry = labeled_entry(
        &advanced,
        "Stop recording after (seconds, 0 = never)",
        &cfg.max_record_secs.to_string(),
    );
    let bt_idle_entry = labeled_entry(
        &advanced,
        "Release Bluetooth mic after (seconds, 0 = never)",
        &cfg.bluetooth_idle_secs.to_string(),
    );
    let lang_entry = labeled_entry(&advanced, "Force language (auto, da, en …)", &cfg.language);
    let model_entry = labeled_entry(&advanced, "Speech model file", &cfg.model_path);
    {
        let me = model_entry.clone();
        let profs = cfg.asr_profiles.clone();
        prof_dropdown.connect_selected_notify(move |dd| {
            if let Some(p) = profs.get(dd.selected() as usize) {
                me.set_text(&p.model_path);
            }
        });
    }
    let beam_entry = labeled_entry(
        &advanced,
        "Whisper beam size",
        &cfg.whisper_beam_size.to_string(),
    );
    let temp_inc_entry = labeled_entry(
        &advanced,
        "Whisper temperature fallback",
        &format!("{:.2}", cfg.whisper_temp_inc),
    );
    let flow_model_entry = labeled_entry(&advanced, "Cleanup model file", &cfg.flow_model_path);
    {
        let fme = flow_model_entry.clone();
        let fms = flow_models.clone();
        flow_model_dropdown.connect_selected_notify(move |dd| {
            if let Some((_, p)) = fms.get(dd.selected() as usize) {
                fme.set_text(p);
            }
        });
    }
    let nbest_switch = labeled_switch(
        &advanced,
        "Cleanup: compare several guesses (helps names)",
        cfg.flow.nbest_enabled,
    );
    let fast_path_switch = labeled_switch(
        &advanced,
        "Cleanup: skip very short phrases",
        cfg.flow.fast_path_bypass,
    );
    let fast_path_words_entry = labeled_entry(
        &advanced,
        "Cleanup: short means at most (words)",
        &cfg.flow.fast_path_max_words.to_string(),
    );
    let dyn_tokens_switch = labeled_switch(
        &advanced,
        "Cleanup: limit output to the length spoken",
        cfg.flow.dynamic_max_tokens,
    );
    let flow_max_tok_entry = labeled_entry(
        &advanced,
        "Cleanup: maximum output tokens",
        &cfg.flow.max_tokens.to_string(),
    );
    let record_switch = labeled_switch(
        &advanced,
        "Keep recordings on this computer (for debugging)",
        cfg.save_recordings,
    );
    let record_hint = Label::new(Some(&format!(
        "Your voice and words are saved in {}",
        recordings::dir().display()
    )));
    record_hint.add_css_class("paratype-mono");
    record_hint.set_halign(gtk4::Align::Start);
    record_hint.set_wrap(true);
    advanced.append(&record_hint);
    stack.add_titled(&advanced, Some("advanced"), "Advanced");

    // --- Pinned Footer ---
    let footer = GtkBox::builder()
        .orientation(Orientation::Vertical)
        .spacing(8)
        .build();
    footer.add_css_class("paratype-settings-footer");
    // Only speak up when something is wrong; `--doctor` has the details.
    if diagnose_input_permissions().readable_keyboards == 0 {
        let warning = Label::new(Some(
            "The hotkey cannot read your keyboard. Run `paratype --doctor`.",
        ));
        warning.add_css_class("paratype-mono");
        warning.set_halign(gtk4::Align::Start);
        warning.set_wrap(true);
        footer.append(&warning);
    }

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
        if let Ok(v) = max_record_entry.text().trim().parse::<u32>() {
            next.max_record_secs = v.min(3600);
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
        next.save_recordings = record_switch.is_active();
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

fn secret_entry(parent: &GtkBox, title: &str, value: &str) -> Entry {
    let entry = labeled_entry(parent, title, value);
    entry.set_visibility(false);
    entry
}

/// A sub-section that can be hidden as one.
fn make_group(parent: &GtkBox) -> GtkBox {
    let group = GtkBox::new(Orientation::Vertical, 8);
    parent.append(&group);
    group
}

fn show_when(dropdown: &DropDown, target: &GtkBox, visible: fn(u32) -> bool) {
    target.set_visible(visible(dropdown.selected()));
    let target = target.clone();
    dropdown.connect_selected_notify(move |dd| target.set_visible(visible(dd.selected())));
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
