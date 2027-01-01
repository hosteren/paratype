//! The Settings window.

use super::*;

pub(crate) fn show_settings_window(
    app: &Application,
    state: Rc<RefCell<RuntimeState>>,
    provider: &CssProvider,
    pill_holder: Rc<RefCell<Option<Rc<PillWidgets>>>>,
    work_tx: mpsc::Sender<WorkerMsg>,
) -> (Window, Stack) {
    let win = Window::builder()
        .application(app)
        .title("Paratype Settings")
        .default_width(860)
        .default_height(680)
        .resizable(true)
        .build();
    win.add_css_class("paratype-settings");

    let mut cfg = state.borrow().cfg.clone();
    cfg.ensure_discovered_profiles();

    let outer = GtkBox::new(Orientation::Vertical, 0);
    outer.add_css_class("paratype-settings-body");
    let columns = GtkBox::new(Orientation::Horizontal, 0);
    columns.set_vexpand(true);
    let stack = Stack::builder()
        .transition_type(StackTransitionType::Crossfade)
        .transition_duration(120)
        .hexpand(true)
        .build();
    let sidebar = StackSidebar::builder().stack(&stack).build();
    sidebar.add_css_class("paratype-sidebar");
    columns.append(&sidebar);
    columns.append(&stack);
    outer.append(&columns);
    let loaded_model = state.borrow().flow_engine.clone();

    // --- General: the things people actually change ---
    let general = page(&stack, "general", "General");
    let mic_card = card(&general, "Microphone");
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
    if selected_mic == 0 && !cfg.audio_device.is_empty() {
        // Still the choice: saving other settings must not forget it.
        mic_labels.push(format!(
            "{} (not connected)",
            clip_chars(&cfg.audio_device, 30)
        ));
        mic_ids.push(cfg.audio_device.clone());
        selected_mic = (mic_ids.len() - 1) as u32;
    }
    let mic_label_refs: Vec<&str> = mic_labels.iter().map(String::as_str).collect();
    let mic_dropdown = DropDown::from_strings(&mic_label_refs);
    mic_dropdown.set_selected(selected_mic);
    row(
        &mic_card,
        "Microphone",
        "Listening to music on Bluetooth headphones? Pick another microphone here. Headphones cannot play good sound and use their own microphone at the same time.",
        &mic_dropdown,
    );
    let bt_box = make_group(&mic_card);
    let bt_warm_switch = switch_row(
        &bt_box,
        "Keep the Bluetooth mic open between dictations",
        "Starts the next dictation faster, but the headphones stay in call quality in between.",
        cfg.bluetooth_keep_warm,
    );
    bt_box.set_visible(effective_bt_device_id(&cfg.audio_device).is_some());
    {
        let bt_box = bt_box.clone();
        let ids = mic_ids.clone();
        mic_dropdown.connect_selected_notify(move |dd| {
            let id = ids.get(dd.selected() as usize).cloned().unwrap_or_default();
            bt_box.set_visible(effective_bt_device_id(&id).is_some());
        });
    }

    let key_card = card(&general, "Hotkey");
    let hk_mode_dropdown = DropDown::from_strings(&[
        "Hold to talk",
        "Press to start and stop",
        "Hybrid (tap or hold)",
    ]);
    hk_mode_dropdown.set_selected(match cfg.hotkey.mode {
        HotkeyMode::Hold => 0,
        HotkeyMode::Toggle => 1,
        HotkeyMode::Hybrid => 2,
    });
    row(
        &key_card,
        "How it works",
        "Hold: talk while the keys are down. Press: once to start, once more to stop. Hybrid: quick tap toggles, long hold stops on release.",
        &hk_mode_dropdown,
    );
    let keys_entry = entry_row(
        &key_card,
        "Keys",
        "Linux key names with commas between, all held together. Or pick a common one below.",
        &cfg.hotkey.keys.join(", "),
    );
    let presets = GtkBox::new(Orientation::Horizontal, 6);
    presets.set_halign(gtk4::Align::End);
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
    key_card.append(&presets);
    let rewrite_keys_entry = entry_row(
        &key_card,
        "Rewrite keys",
        "Hold to speak an instruction that rewrites the currently selected text. Clear to disable.",
        &cfg.rewrite_hotkey.keys.join(", "),
    );
    let rw_presets = GtkBox::new(Orientation::Horizontal, 6);
    rw_presets.set_halign(gtk4::Align::End);
    for (label, combo) in [
        (
            "Alt+Shift+Super",
            "KEY_LEFTALT, KEY_LEFTSHIFT, KEY_LEFTMETA",
        ),
        ("Disable", ""),
    ] {
        let btn = Button::with_label(label);
        btn.add_css_class("paratype-icon-btn");
        let ke = rewrite_keys_entry.clone();
        btn.connect_clicked(move |_| ke.set_text(combo));
        rw_presets.append(&btn);
    }
    key_card.append(&rw_presets);
    let repaste_keys_entry = entry_row(
        &key_card,
        "Re-paste keys",
        "Immediately re-paste the most recent dictation into the focused window. Clear to disable.",
        &cfg.repaste_hotkey.keys.join(", "),
    );
    let rp_presets = GtkBox::new(Orientation::Horizontal, 6);
    rp_presets.set_halign(gtk4::Align::End);
    for (label, combo) in [
        ("Ctrl+Alt+V", "KEY_LEFTCTRL, KEY_LEFTALT, KEY_V"),
        ("Disable", ""),
    ] {
        let btn = Button::with_label(label);
        btn.add_css_class("paratype-icon-btn");
        let ke = repaste_keys_entry.clone();
        btn.connect_clicked(move |_| ke.set_text(combo));
        rp_presets.append(&btn);
    }
    key_card.append(&rp_presets);
    note(&key_card, "A new hotkey works after you restart Paratype.");

    let lang_card = card(&general, "Languages you speak");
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
        cb.set_active(
            cfg.preferred_languages
                .iter()
                .any(|l| l.eq_ignore_ascii_case(code)),
        );
        lang_grid.insert(&cb, -1);
        lang_checks.push((*code, cb));
    }
    lang_card.append(&lang_grid);

    let media_card = card(&general, "Music and video");
    let media_switch = switch_row(
        &media_card,
        "Pause while I dictate",
        "What was playing continues when you stop talking. What you had paused stays paused.",
        cfg.pause_media,
    );
    let cues_switch = switch_row(
        &media_card,
        "Play soft sound cues",
        "Subtle start, stop, rewrite, and error chimes. Off by default.",
        cfg.sound_cues,
    );

    let type_card = card(&general, "Typing");
    let space_switch = switch_row(
        &type_card,
        "Add a space after each dictation",
        "Handy when you dictate one sentence at a time.",
        cfg.append_trailing_space,
    );
    let clip_switch = switch_row(
        &type_card,
        "Put my clipboard back afterwards",
        "Some windows only accept pasted text. Paratype then borrows the clipboard for a moment.",
        cfg.preserve_clipboard,
    );

    // --- Speech: where recognition happens ---
    let speech = page(&stack, "speech", "Speech");
    let speech_card = card(&speech, "Turning speech into words");
    let profile_page = profiles_page::build(&speech, &speech_card, &cfg);

    // --- Cleanup ---
    let cleanup = page(&stack, "cleanup", "Cleanup");
    let clean_card = card(&cleanup, "Tidying up what you said");
    let flow_mode_dropdown =
        DropDown::from_strings(&["Off: exactly what was heard", "Clean", "Concise", "Code"]);
    flow_mode_dropdown.set_selected(match cfg.flow.mode {
        CleanupMode::Off => 0,
        CleanupMode::Clean => 1,
        CleanupMode::Concise => 2,
        CleanupMode::Code => 3,
    });
    row(
        &clean_card,
        "Style",
        "Clean: punctuation, no fillers, and only the last version when you correct yourself. Concise: also shorter. Code: commands, paths and names.",
        &flow_mode_dropdown,
    );
    let cleanup_box = make_group(&clean_card);
    let flow_backend_dropdown = DropDown::from_strings(&[
        "Automatic",
        "On this computer",
        "In the cloud or on a server",
    ]);
    flow_backend_dropdown.set_selected(match cfg.flow.backend {
        FlowBackend::Auto => 0,
        FlowBackend::InProcess => 1,
        FlowBackend::Http => 2,
    });
    row(
        &cleanup_box,
        "Where",
        "Automatic uses the model on this computer, or a server at the address you set if there is no model.",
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
    row(
        &flow_local_box,
        "Model",
        "Bigger models make fewer mistakes, but need more graphics memory and time.",
        &flow_model_dropdown,
    );
    let verdict = note(&flow_local_box, "");
    {
        let models = flow_models.clone();
        let show = move |dd: &DropDown| {
            let path = models.get(dd.selected() as usize).map(|(_, p)| p.as_str());
            verdict.set_text(tested(path.unwrap_or_default()));
        };
        show(&flow_model_dropdown);
        flow_model_dropdown.connect_selected_notify(show);
    }
    let server_box = make_group(&cleanup_box);
    let flow_server = server_rows::build(
        &server_box,
        Server {
            url: cfg.flow.endpoint.clone(),
            model: cfg.flow.model.clone(),
            key: cfg.flow.api_key.clone(),
            key_env: cfg.flow.api_key_env.clone(),
        },
        false,
    );
    let test = Button::with_label("Test it");
    test.add_css_class("paratype-icon-btn");
    test.set_halign(gtk4::Align::End);
    test.set_tooltip_text(Some("Sends one made-up sentence to the server above."));
    server_box.append(&test);
    let test_result = note(&server_box, "");
    {
        let test_result = test_result.clone();
        flow_server.on_change(move || test_result.set_text(""));
    }
    {
        let (server, cfg) = (Rc::clone(&flow_server), cfg.flow.clone());
        test.connect_clicked(move |test| {
            let mut trial = cfg.clone();
            server.read().put_in(&mut trial);
            trial.mode = CleanupMode::Clean;
            trial.fast_path_bypass = false;
            test.set_sensitive(false);
            test_result.set_text("Sending…");
            let (test, result) = (test.clone(), test_result.clone());
            gtk4::glib::spawn_future_local(async move {
                let said = "um so let's meet at three no wait four";
                let done = gio::spawn_blocking(move || {
                    clean_hypotheses_with_http_fail_open(&trial, &[said], &[])
                })
                .await;
                test.set_sensitive(true);
                result.set_text(&match done {
                    Ok(out) if out.cleaned => {
                        format!(
                            "\u{201c}{said}\u{201d} became \u{201c}{}\u{201d} in {:.0} ms.",
                            out.text, out.elapsed_ms
                        )
                    }
                    Ok(out) => format!(
                        "It did not work: {}.",
                        out.fallback_reason.unwrap_or_default()
                    ),
                    Err(_) => "Something went wrong.".to_string(),
                });
            });
        });
    }
    show_when(&flow_backend_dropdown, &flow_local_box, |i| i != 2);
    show_when(&flow_backend_dropdown, &server_box, |i| i == 2);
    show_when(&flow_mode_dropdown, &cleanup_box, |i| i != 0);

    // --- Words & Snippets ---
    let words = page(&stack, "words", "Words & Snippets");
    let words_page = words_page::build(&words, &cfg);

    // --- App Rules ---
    let rules = page(&stack, "rules", "App Rules");
    let rules_page = rules_page::build(&rules, &cfg);

    // --- History & Stats ---
    let hist = page(&stack, "history", "History & Stats");
    let history_page = history_page::build(&hist, &cfg, Rc::clone(&state));

    // --- Prompts ---
    let prompts = page(&stack, "prompts", "Prompts");
    let finish_prompts = prompts_page::build(&prompts, &cfg, loaded_model.clone());

    // --- Look ---
    let look = page(&stack, "look", "Look");
    let theme_switch = Switch::builder()
        .active(cfg.theme == ThemeMode::Light)
        .build();
    let mode: Rc<dyn Fn() -> ThemeMode> = {
        let theme_switch = theme_switch.clone();
        Rc::new(move || {
            if theme_switch.is_active() {
                ThemeMode::Light
            } else {
                ThemeMode::Dark
            }
        })
    };
    let try_on: Rc<dyn Fn(&theme::Theme)> = {
        let (provider, pill_holder) = (provider.clone(), Rc::clone(&pill_holder));
        let mode = Rc::clone(&mode);
        Rc::new(move |theme| {
            provider.load_from_string(&theme.css(mode()));
            if let Some(pill) = pill_holder.borrow().as_ref() {
                pill.apply_theme(theme, mode());
            }
        })
    };
    let looks = look_page::build(&look, &cfg, loaded_model, mode, try_on);
    let bar_card = card(&look, "The floating bar");
    row(
        &bar_card,
        "Light colours",
        "Every look has a dark and a light version.",
        &theme_switch,
    );
    {
        let looks = Rc::clone(&looks);
        theme_switch.connect_active_notify(move |_| looks.refresh());
    }
    let pos_dropdown = DropDown::from_strings(&["Bottom", "Top", "Floating"]);
    pos_dropdown.set_selected(match cfg.pill_position {
        PillPosition::Bottom => 0,
        PillPosition::Top => 1,
        PillPosition::Floating => 2,
    });
    row(
        &bar_card,
        "Position",
        "Floating can be dragged around. A new position works after a restart.",
        &pos_dropdown,
    );
    let live_switch = switch_row(
        &bar_card,
        "Show words while you speak",
        "A quick first guess. The text you get at the end is better.",
        cfg.live_preview,
    );
    let size_dropdown = DropDown::from_strings(&["Small", "Medium", "Large"]);
    size_dropdown.set_selected(match cfg.preview_size {
        PreviewSize::Compact => 0,
        PreviewSize::Standard => 1,
        PreviewSize::Large => 2,
    });
    row(&bar_card, "Text size", "", &size_dropdown);
    let flair_dropdown = DropDown::from_strings(&[
        "Follow the look",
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
    row(&bar_card, "Text style", "", &flair_dropdown);
    let prefix_entry = entry_row(
        &bar_card,
        "Text prefix",
        "Shown in front of your words in the bar, such as a small symbol. It is never typed.",
        &cfg.preview_prefix,
    );
    let timeout_entry = entry_row(
        &bar_card,
        "Hide the status after (seconds)",
        "0 keeps it visible.",
        &cfg.status_timeout_secs.to_string(),
    );

    // --- Advanced: defaults are fine for almost everyone ---
    let advanced = page(&stack, "advanced", "Advanced");
    note(&advanced, "The defaults here are fine for almost everyone.");
    let rec_card = card(&advanced, "Recording");
    let min_rms_entry = entry_row(
        &rec_card,
        "Noise gate",
        "Quieter recordings are thrown away. Raise it if silence turns into words, lower it if quiet speech is ignored.",
        &format!("{:.4}", cfg.min_peak_rms),
    );
    let min_secs_entry = entry_row(
        &rec_card,
        "Shortest recording (seconds)",
        "Anything shorter counts as an accidental press.",
        &format!("{:.2}", cfg.min_audio_secs),
    );
    let max_record_entry = entry_row(
        &rec_card,
        "Longest recording (seconds)",
        "Stops by itself, in case a key gets stuck. 0 means no limit.",
        &cfg.max_record_secs.to_string(),
    );
    let bt_codec_dropdown = DropDown::from_strings(&[
        "Automatic",
        "mSBC (better sound)",
        "CVSD (if you hear static)",
    ]);
    bt_codec_dropdown.set_selected(match cfg.bluetooth_hfp_profile {
        BluetoothHfpProfile::Auto => 0,
        BluetoothHfpProfile::Msbc => 1,
        BluetoothHfpProfile::Cvsd => 2,
    });
    row(
        &rec_card,
        "Bluetooth call codec",
        "How the headset sends your voice.",
        &bt_codec_dropdown,
    );
    let bt_idle_entry = entry_row(
        &rec_card,
        "Release the Bluetooth mic after (seconds)",
        "Only used when the Bluetooth mic is kept open. 0 means never.",
        &cfg.bluetooth_idle_secs.to_string(),
    );
    let record_switch = switch_row(
        &rec_card,
        "Keep my recordings",
        "For finding mistakes and testing models on your own voice. Nothing is sent anywhere.",
        cfg.save_recordings,
    );
    note(
        &rec_card,
        &format!("Saved in {}", recordings::dir().display()),
    );

    let memory_card = card(&advanced, "Memory");
    let unload_entry = entry_row(
        &memory_card,
        "Unload models after (minutes)",
        "Gives graphics memory back when you have not dictated for a while. The models load again while you speak. 0 keeps them loaded.",
        &cfg.unload_after_mins.to_string(),
    );

    let api_card = card(&advanced, "Local API (127.0.0.1 only)");
    let api_enabled_switch = switch_row(
        &api_card,
        "Enable loopback transcription API",
        "Serves GET /v1/health, POST /v1/audio/transcriptions, and GET /v1/history on 127.0.0.1 only. Off by default.",
        cfg.local_api.enabled,
    );
    let api_port_entry = entry_row(
        &api_card,
        "Port",
        "Loopback port on 127.0.0.1. Default: 47733.",
        &cfg.local_api.port.to_string(),
    );
    let api_token_entry = secret_row(
        &api_card,
        "Bearer token (optional)",
        "If set, clients must send Authorization: Bearer <token>. Stored with mode 0600 and hidden in `paratype config`.",
        &cfg.local_api.token,
    );
    let api_remote_switch = switch_row(
        &api_card,
        "Allow proxying to remote speech profiles",
        "When off, the local API refuses (403) if the active profile sends audio to another server.",
        cfg.local_api.allow_remote,
    );
    let wizard_btn = Button::with_label("Run setup wizard");
    wizard_btn.add_css_class("paratype-icon-btn");
    wizard_btn.set_halign(gtk4::Align::Start);
    {
        let app_c = app.clone();
        let st_c = Rc::clone(&state);
        wizard_btn.connect_clicked(move |_| {
            let _ = crate::onboarding::show_onboarding_wizard(&app_c, Rc::clone(&st_c));
        });
    }
    api_card.append(&wizard_btn);
    note(
        &api_card,
        "Changes to Local API settings apply after restarting Paratype.",
    );

    let rec_model_card = card(&advanced, "Speech recognition");
    let lang_entry = entry_row(
        &rec_model_card,
        "Force a language",
        "auto, or a code such as da or en. For speech profiles whose own language is auto.",
        &cfg.language,
    );
    let model_entry = wide_entry(
        &rec_model_card,
        "Model file",
        "Filled in by the choice under Speech.",
        &cfg.model_path,
    );
    profile_page.fill_in_file(&model_entry);
    let beam_entry = entry_row(
        &rec_model_card,
        "Whisper beam size",
        "Higher tries more alternatives: slower, sometimes better. 1-10.",
        &cfg.whisper_beam_size.to_string(),
    );
    let temp_inc_entry = entry_row(
        &rec_model_card,
        "Whisper temperature step",
        "Above 0, Whisper retries unsure passages more freely. 0-1.",
        &format!("{:.2}", cfg.whisper_temp_inc),
    );

    let flow_card = card(&advanced, "Cleanup");
    let flow_model_entry = wide_entry(
        &flow_card,
        "Model file",
        "Filled in by the choice under Cleanup.",
        &cfg.flow_model_path,
    );
    {
        let fme = flow_model_entry.clone();
        let fms = flow_models.clone();
        flow_model_dropdown.connect_selected_notify(move |dd| {
            if let Some((_, p)) = fms.get(dd.selected() as usize) {
                fme.set_text(p);
            }
        });
    }
    let nbest_switch = switch_row(
        &flow_card,
        "Compare several guesses",
        "Speech recognition offers a few versions and cleanup picks. Helps with names.",
        cfg.flow.nbest_enabled,
    );
    let fast_path_switch = switch_row(
        &flow_card,
        "Skip very short phrases",
        "Types them at once, without cleanup, unless they hold a filler word.",
        cfg.flow.fast_path_bypass,
    );
    let fast_path_words_entry = entry_row(
        &flow_card,
        "Short means at most (words)",
        "1-12.",
        &cfg.flow.fast_path_max_words.to_string(),
    );
    let dyn_tokens_switch = switch_row(
        &flow_card,
        "Limit the answer to what you said",
        "Stops a model that starts to ramble.",
        cfg.flow.dynamic_max_tokens,
    );
    let flow_max_tok_entry = entry_row(
        &flow_card,
        "Longest answer (tokens)",
        "A token is about three quarters of a word. 24-512.",
        &cfg.flow.max_tokens.to_string(),
    );

    // --- Pinned Footer ---
    let footer = GtkBox::builder()
        .orientation(Orientation::Vertical)
        .spacing(8)
        .build();
    footer.add_css_class("paratype-settings-footer");
    // Only speak up when something is wrong; `--doctor` has the details.
    if diagnose_input_permissions().readable_keyboards == 0 {
        let warning = Label::new(Some(
            "The hotkey cannot read your keyboard. Run `paratype doctor`.",
        ));
        warning.add_css_class("paratype-mono");
        warning.set_halign(gtk4::Align::Start);
        warning.set_wrap(true);
        footer.append(&warning);
    }

    let btn_row = GtkBox::builder()
        .orientation(Orientation::Horizontal)
        .spacing(8)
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
    let problem = Label::new(None);
    problem.add_css_class("paratype-problem");
    problem.set_wrap(true);
    problem.set_hexpand(true);
    problem.set_halign(gtk4::Align::Start);
    let problem_c = problem.clone();
    let state_for_close = Rc::clone(&state);
    let provider_for_close = provider.clone();
    let pill_for_close = Rc::clone(&pill_holder);
    save_btn.connect_clicked(move |_| {
        if state.borrow().recording {
            // Which model or server gets the words must not change halfway.
            return problem_c.set_text("Finish your dictation first, then save.");
        }
        let mut next = state.borrow().cfg.clone();
        // These two can fail, so they come before anything changes.
        let new_prompts = match finish_prompts() {
            Ok(prompts) => prompts,
            Err(err) => return problem_c.set_text(&format!("Prompts: {err}")),
        };
        if new_prompts != next.flow.prompts {
            if let Err(err) = save_prompts(&prompts_path(), &new_prompts) {
                return problem_c.set_text(&format!("Could not save the prompts: {err}"));
            }
        }
        let new_look = match looks.finish() {
            Ok(id) => id,
            Err(err) => return problem_c.set_text(&format!("Look: {err}")),
        };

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
        if let Ok(v) = unload_entry.text().trim().parse::<u64>() {
            next.unload_after_mins = v.min(1440);
        }
        next.local_api.enabled = api_enabled_switch.is_active();
        if let Ok(p) = api_port_entry.text().trim().parse::<u16>() {
            if p > 0 {
                next.local_api.port = p;
            }
        }
        next.local_api.token = api_token_entry.text().trim().to_string();
        next.local_api.allow_remote = api_remote_switch.is_active();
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
            2 => HotkeyMode::Hybrid,
            _ => HotkeyMode::Hold,
        };
        next.hotkey.keys = keys_entry
            .text()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        next.rewrite_hotkey.keys = rewrite_keys_entry
            .text()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        next.repaste_hotkey.keys = repaste_keys_entry
            .text()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        next.pause_media = media_switch.is_active();
        next.sound_cues = cues_switch.is_active();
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
        if let Some(id) = new_look {
            next.hud_theme = id;
        }
        next.flow.prompts = new_prompts;
        next.preview_size = match size_dropdown.selected() {
            0 => PreviewSize::Compact,
            2 => PreviewSize::Large,
            _ => PreviewSize::Standard,
        };
        next.preview_prefix = prefix_entry.text().to_string();
        if let Ok(v) = timeout_entry.text().trim().parse::<u64>() {
            next.status_timeout_secs = v;
        }

        if let Ok(v) = beam_entry.text().trim().parse::<u8>() {
            next.whisper_beam_size = v.clamp(1, 10);
        }
        if let Ok(v) = temp_inc_entry.text().trim().parse::<f32>() {
            if v.is_finite() {
                next.whisper_temp_inc = v.clamp(0.0, 1.0);
            }
        }
        paratype_core_sys::set_whisper_params(next.whisper_beam_size, next.whisper_temp_inc);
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
        flow_server.read().put_in(&mut next.flow);
        profile_page.save(&mut next, model_entry.text().trim());
        warn_cleartext(&next);
        words_page.save(&mut next);
        rules_page.save(&mut next);
        history_page.save(&mut next);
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

        let prev_flow_model = state.borrow().cfg.flow_model_path.clone();
        let need_flow_reload = next.flow.mode != CleanupMode::Off
            && (state.borrow().flow_engine.is_none() || next.flow_model_path != prev_flow_model);

        let prev_mode = state.borrow().cfg.flow.mode;
        let prev_langs = state.borrow().cfg.preferred_languages.clone();
        let prev_prompts = state.borrow().cfg.flow.prompts.clone();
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
                let res = Sleeper::open(&flow_path);
                let _ = tx.send(WorkerMsg::FlowSwitched {
                    model_path: flow_path,
                    result: res,
                });
            });
        } else if (next.flow.mode != prev_mode
            || next.preferred_languages != prev_langs
            || next.flow.prompts != prev_prompts)
            && state.borrow().flow_engine.is_some()
        {
            if let Some(arc) = state.borrow().flow_engine.clone() {
                spawn_flow_warmup(arc, next.flow.clone(), next.preferred_languages.clone());
            }
        }
        let loading = {
            let mut st = state.borrow_mut();
            st.cfg = next;
            crate::load_speech(&mut st, &tx_flow)
        };
        if let Some(pill) = pill_holder.borrow().as_ref() {
            pill.show_profile(&state.borrow().cfg, None);
            if loading {
                pill.set_state(PillPhase::Transcribing, "● Loading model…", "loading");
            }
        }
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
    btn_row.append(&problem);
    btn_row.append(&quit_btn);
    btn_row.append(&cancel_btn);
    btn_row.append(&save_btn);
    footer.append(&btn_row);
    outer.append(&footer);

    // Looks are tried on the real bar, so closing puts the saved one back.
    win.connect_close_request(move |_| {
        let cfg = &state_for_close.borrow().cfg;
        let (saved, _) = active_theme(cfg);
        provider_for_close.load_from_string(&saved.css(cfg.theme));
        if let Some(pill) = pill_for_close.borrow().as_ref() {
            pill.apply_theme(&saved, cfg.theme);
        }
        gtk4::glib::Propagation::Proceed
    });

    win.set_child(Some(&outer));
    win.present();
    (win, stack)
}

/// The state of an app that is not running, to show Settings without a microphone,
/// a hotkey or a model.
pub(crate) fn resting_state(cfg: AppConfig) -> RuntimeState {
    RuntimeState {
        cfg,
        recorder: None,
        warm_bt: None,
        bt_warming: false,
        bt_pending_capture: false,
        engine: None,
        flow_engine: None,
        recording: false,
        mic_instead: None,
        last_preview_poll: Instant::now(),
        last_raw_asr: String::new(),
        last_final_text: String::new(),
        last_recording: None,
        pending_window: None,
        active_rewrite_selection: None,
        last_history_id: None,
        last_app_id: String::new(),
        last_duration_secs: 0.0,
        meeting_session: None,
        next_profile: None,
    }
}

/// What the benchmark says about a cleanup model (`docs/BENCHMARKS.md`).
fn tested(path: &str) -> &'static str {
    let name = path.rsplit('/').next().unwrap_or_default();
    TESTED
        .iter()
        .find(|(model, _)| name.starts_with(model))
        .map_or("", |(_, verdict)| verdict)
}

const TESTED: &[(&str, &str)] = &[
    (
        "Qwen3.5-4B",
        "Recommended. Leaves 7% wrong words in our messy speech test, where no cleanup leaves 27%.",
    ),
    (
        "Qwen3.5-9B",
        "The most accurate we tested: 5% wrong words, where no cleanup leaves 27%. Needs 6 GB of graphics memory.",
    ),
    (
        "Ternary-Bonsai-2-9B",
        "10% wrong words in our messy speech test, where no cleanup leaves 27%.",
    ),
    (
        "munin-qwen3.5-9B",
        "14% wrong words in our messy speech test. Qwen3.5-9B is the same size and does better.",
    ),
    (
        "Ternary-Bonsai-2-4B",
        "15% wrong words in our messy speech test. Qwen3.5-4B does better.",
    ),
    (
        "Bonsai-8B",
        "Not recommended: 20% wrong words in our messy speech test, where no cleanup leaves 27%.",
    ),
    (
        "Ternary-Bonsai-2-2B",
        "Not recommended: 24% wrong words in our messy speech test, where no cleanup leaves 27%.",
    ),
];

/// One entry in the sidebar, with its own scrolling.
fn page(stack: &Stack, name: &str, title: &str) -> GtkBox {
    let content = GtkBox::builder()
        .orientation(Orientation::Vertical)
        .spacing(12)
        .margin_top(16)
        .margin_bottom(16)
        .margin_start(16)
        .margin_end(16)
        .build();
    let scroller = ScrolledWindow::builder()
        .hscrollbar_policy(PolicyType::Never)
        .child(&content)
        .build();
    stack.add_titled(&scroller, Some(name), title);
    content
}

pub(crate) fn card(page: &GtkBox, title: &str) -> GtkBox {
    let card = GtkBox::new(Orientation::Vertical, 10);
    card.add_css_class("paratype-card");
    let heading = Label::new(Some(title));
    heading.add_css_class("paratype-section");
    heading.set_halign(gtk4::Align::Start);
    card.append(&heading);
    page.append(&card);
    card
}

/// A sub-section that can be hidden as one.
pub(crate) fn make_group(parent: &GtkBox) -> GtkBox {
    let group = GtkBox::new(Orientation::Vertical, 10);
    parent.append(&group);
    group
}

pub(crate) fn note(parent: &GtkBox, text: &str) -> Label {
    let label = Label::new(Some(text));
    label.add_css_class("paratype-note");
    label.set_halign(gtk4::Align::Start);
    label.set_xalign(0.0);
    label.set_wrap(true);
    parent.append(&label);
    label
}

/// The name of a setting, with a "?" that explains it.
fn title(text: &str, tip: &str) -> GtkBox {
    let title = GtkBox::new(Orientation::Horizontal, 6);
    title.append(&Label::new(Some(text)));
    if !tip.is_empty() {
        let mark = Label::new(Some("?"));
        mark.add_css_class("paratype-tip");
        mark.set_valign(gtk4::Align::Center);
        title.append(&mark);
        title.set_tooltip_text(Some(tip));
    }
    title
}

pub(crate) fn row(parent: &GtkBox, text: &str, tip: &str, control: &impl IsA<gtk4::Widget>) {
    let row = GtkBox::new(Orientation::Horizontal, 12);
    let title = title(text, tip);
    title.set_hexpand(true);
    row.append(&title);
    let control = control.upcast_ref::<gtk4::Widget>();
    control.set_valign(gtk4::Align::Center);
    if !tip.is_empty() {
        // For the keyboard and screen readers, which never reach the "?".
        control.set_tooltip_text(Some(tip));
        control.update_property(&[gtk4::accessible::Property::Description(tip)]);
    }
    control.update_property(&[gtk4::accessible::Property::Label(text)]);
    row.append(control);
    parent.append(&row);
}

pub(crate) fn entry_row(parent: &GtkBox, text: &str, tip: &str, value: &str) -> Entry {
    let entry = Entry::builder().text(value).width_chars(26).build();
    row(parent, text, tip, &entry);
    entry
}

pub(crate) fn secret_row(parent: &GtkBox, text: &str, tip: &str, value: &str) -> Entry {
    let entry = entry_row(parent, text, tip, value);
    entry.set_visibility(false);
    entry
}

/// For long values: the field gets its own line.
fn wide_entry(parent: &GtkBox, text: &str, tip: &str, value: &str) -> Entry {
    let entry = Entry::builder().text(value).build();
    entry.set_tooltip_text(Some(tip));
    entry.update_property(&[gtk4::accessible::Property::Label(text)]);
    parent.append(&title(text, tip));
    parent.append(&entry);
    entry
}

pub(crate) fn switch_row(parent: &GtkBox, text: &str, tip: &str, active: bool) -> Switch {
    let switch = Switch::builder().active(active).build();
    row(parent, text, tip, &switch);
    switch
}

/// A field for longer text. Returns the frame, for a tooltip, and the text itself.
pub(crate) fn text_area(parent: &GtkBox, text: &str, height: i32) -> (GtkBox, TextView) {
    let view = TextView::builder()
        .wrap_mode(gtk4::WrapMode::WordChar)
        .accepts_tab(false)
        .left_margin(8)
        .right_margin(8)
        .top_margin(6)
        .bottom_margin(6)
        .build();
    view.add_css_class("paratype-text");
    view.update_property(&[gtk4::accessible::Property::Label(text)]);
    let scroller = ScrolledWindow::builder()
        .min_content_height(height)
        .child(&view)
        .build();
    let frame = GtkBox::new(Orientation::Vertical, 6);
    frame.append(&title(text, ""));
    frame.append(&scroller);
    parent.append(&frame);
    (frame, view)
}

fn show_when(dropdown: &DropDown, target: &GtkBox, visible: fn(u32) -> bool) {
    target.set_visible(visible(dropdown.selected()));
    let target = target.clone();
    dropdown.connect_selected_notify(move |dd| target.set_visible(visible(dd.selected())));
}
