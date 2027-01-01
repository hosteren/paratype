//! Compact 4-step GTK4 first-run setup assistant.
//!
//! Shown automatically only when `config.toml` does not exist yet, and
//! re-runnable anytime from Settings → Advanced.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::time::Duration;

use gtk4::prelude::*;
use gtk4::{
    Align, Application, Box as GtkBox, Button, DropDown, Label, Orientation, ProgressBar, Stack,
    StackTransitionType, Window,
};
use paratype_audio::AudioRecorder;
use paratype_hotkey::{diagnose_input_permissions, HotkeyMode};
use paratype_inject::diagnose_inject;

use crate::config::{config_path, save};
use crate::settings::{card, note, switch_row};
use crate::RuntimeState;

pub(crate) fn show_onboarding_wizard(
    app: &Application,
    state: Rc<RefCell<RuntimeState>>,
) -> Window {
    let win = Window::builder()
        .application(app)
        .title("Welcome to Paratype")
        .default_width(560)
        .default_height(420)
        .resizable(false)
        .build();
    win.add_css_class("paratype-settings");

    let root = GtkBox::new(Orientation::Vertical, 12);
    root.set_margin_top(18);
    root.set_margin_bottom(18);
    root.set_margin_start(18);
    root.set_margin_end(18);

    let stack = Stack::builder()
        .transition_type(StackTransitionType::SlideLeftRight)
        .transition_duration(180)
        .vexpand(true)
        .build();

    // Step 1: Speech model
    let s1 = step_box(&stack, "s1");
    let c1 = card(&s1, "1. Speech model");
    let cfg_now = state.borrow().cfg.clone();
    let model_ok = Path::new(&cfg_now.model_path).is_file();
    let model_lbl = Label::new(Some(&if model_ok {
        format!("Found local model:\n{}", cfg_now.model_path)
    } else {
        "No local speech model found yet.\nRun: scripts/setup-models.sh --starter".to_string()
    }));
    model_lbl.set_wrap(true);
    model_lbl.set_halign(Align::Start);
    c1.append(&model_lbl);
    note(
        &c1,
        "Speech recognition runs locally on your CPU by default. Cloud voice APIs are strictly opt-in in Settings → Speech.",
    );

    // Step 2: Live microphone test
    let s2 = step_box(&stack, "s2");
    let c2 = card(&s2, "2. Microphone check");
    let meter = ProgressBar::new();
    let mic_status = Label::new(Some("Click Test microphone to verify live audio levels."));
    mic_status.set_halign(Align::Start);
    let test_mic_btn = Button::with_label("Test microphone (3 s)");
    test_mic_btn.add_css_class("paratype-icon-btn");
    test_mic_btn.set_halign(Align::Start);
    c2.append(&meter);
    c2.append(&mic_status);
    c2.append(&test_mic_btn);
    {
        let m = meter.clone();
        let ms = mic_status.clone();
        let preferred = cfg_now.audio_device.clone();
        test_mic_btn.connect_clicked(move |btn| {
            let dev = (!preferred.is_empty()).then_some(preferred.as_str());
            match AudioRecorder::start(dev) {
                Ok(rec) => {
                    btn.set_sensitive(false);
                    ms.set_text("Speak naturally for 3 seconds…");
                    let rec_rc = Rc::new(RefCell::new(Some(rec)));
                    let ticks = Rc::new(std::cell::Cell::new(0u32));
                    let m_c = m.clone();
                    let ms_c = ms.clone();
                    let btn_c = btn.clone();
                    gtk4::glib::timeout_add_local(Duration::from_millis(80), move || {
                        let t = ticks.get() + 1;
                        ticks.set(t);
                        if t >= 38 {
                            if let Some(r) = rec_rc.borrow_mut().take() {
                                let _ = r.stop();
                            }
                            m_c.set_fraction(0.0);
                            ms_c.set_text("Microphone test finished.");
                            btn_c.set_sensitive(true);
                            return gtk4::glib::ControlFlow::Break;
                        }
                        if let Some(r) = rec_rc.borrow().as_ref() {
                            let snap = r.snapshot();
                            m_c.set_fraction(f64::from((snap.current_rms * 8.0).clamp(0.0, 1.0)));
                        }
                        gtk4::glib::ControlFlow::Continue
                    });
                }
                Err(err) => ms.set_text(&format!("Mic error: {err}")),
            }
        });
    }

    // Step 3: Hotkey & paste permissions
    let s3 = step_box(&stack, "s3");
    let c3 = card(&s3, "3. Hotkey & paste check");
    let keys = diagnose_input_permissions();
    let inj = diagnose_inject();
    let diag = Label::new(Some(&format!(
        "Readable keyboards: {}\nDisplay server: {:?}\nPaste tools: wtype={} wl-copy={} ydotool={} xdotool={} xsel={}",
        keys.readable_keyboards,
        inj.display_server,
        inj.has_wtype,
        inj.has_wl_copy,
        inj.has_ydotool,
        inj.has_xdotool,
        inj.has_xsel
    )));
    diag.set_halign(Align::Start);
    diag.set_wrap(true);
    c3.append(&diag);
    if let Some(hint) = keys.hint {
        note(
            &c3,
            &format!("{hint} Or bind a desktop shortcut to `paratype toggle`."),
        );
    }
    let hk_mode = DropDown::from_strings(&[
        "Hybrid (tap toggles, hold pushes-to-talk)",
        "Hold to talk (Alt+Super)",
        "Toggle (press once to start/stop)",
    ]);
    hk_mode.set_selected(match cfg_now.hotkey.mode {
        HotkeyMode::Hybrid => 0,
        HotkeyMode::Hold => 1,
        HotkeyMode::Toggle => 2,
    });
    c3.append(&hk_mode);
    note(
        &c3,
        "Voice Rewrite defaults to Alt+Shift+Super (or `paratype rewrite`).",
    );

    // Step 4: Opt-in privacy preferences
    let s4 = step_box(&stack, "s4");
    let c4 = card(&s4, "4. Optional features");
    let hist_sw = switch_row(
        &c4,
        "Keep local dictation history",
        "Private JSONL (mode 0600) enabling search, re-paste, and usage stats. Off by default.",
        cfg_now.save_history,
    );
    let cues_sw = switch_row(
        &c4,
        "Play soft sound cues",
        "Gentle start/stop chimes. Off by default.",
        cfg_now.sound_cues,
    );
    let flow_sw = switch_row(
        &c4,
        "Enable Flow cleanup (when a model is installed)",
        "Polishes punctuation and self-corrections after transcription.",
        cfg_now.flow.mode != paratype_inject::CleanupMode::Off,
    );

    // Footer navigation
    let nav = GtkBox::new(Orientation::Horizontal, 8);
    let back_btn = Button::with_label("Back");
    back_btn.set_sensitive(false);
    let spacer = GtkBox::new(Orientation::Horizontal, 0);
    spacer.set_hexpand(true);
    let next_btn = Button::with_label("Next");
    next_btn.add_css_class("suggested-action");
    nav.append(&back_btn);
    nav.append(&spacer);
    nav.append(&next_btn);

    let step = Rc::new(std::cell::Cell::new(0usize));
    let names = ["s1", "s2", "s3", "s4"];
    {
        let stack = stack.clone();
        let step = Rc::clone(&step);
        let next_b = next_btn.clone();
        back_btn.connect_clicked(move |b| {
            let cur = step.get();
            if cur > 0 {
                let target = cur - 1;
                step.set(target);
                stack.set_visible_child_name(names[target]);
                b.set_sensitive(target > 0);
                next_b.set_label("Next");
            }
        });
    }
    {
        let stack = stack.clone();
        let step = Rc::clone(&step);
        let back_b = back_btn.clone();
        let win_c = win.clone();
        let state = Rc::clone(&state);
        next_btn.connect_clicked(move |b| {
            let cur = step.get();
            if cur + 1 < names.len() {
                let target = cur + 1;
                step.set(target);
                stack.set_visible_child_name(names[target]);
                back_b.set_sensitive(true);
                if target + 1 == names.len() {
                    b.set_label("Finish");
                }
            } else {
                {
                    let mut st = state.borrow_mut();
                    st.cfg.hotkey.mode = match hk_mode.selected() {
                        0 => HotkeyMode::Hybrid,
                        2 => HotkeyMode::Toggle,
                        _ => HotkeyMode::Hold,
                    };
                    st.cfg.save_history = hist_sw.is_active();
                    st.cfg.sound_cues = cues_sw.is_active();
                    if flow_sw.is_active() && st.cfg.flow.mode == paratype_inject::CleanupMode::Off
                    {
                        st.cfg.flow.mode = paratype_inject::CleanupMode::Clean;
                    }
                    let _ = save(&config_path(), &st.cfg);
                }
                win_c.close();
            }
        });
    }

    root.append(&stack);
    root.append(&nav);
    win.set_child(Some(&root));
    win.present();
    win
}

fn step_box(stack: &Stack, name: &str) -> GtkBox {
    let b = GtkBox::new(Orientation::Vertical, 10);
    stack.add_named(&b, Some(name));
    b
}
