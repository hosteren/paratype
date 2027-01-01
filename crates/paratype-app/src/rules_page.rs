//! Settings → App Rules: automatically adjust cleanup mode, tone note, or
//! approved speech profile based on the focused application window.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use gtk4::prelude::*;
use gtk4::{Box as GtkBox, Button, DropDown, Entry, Label, Orientation, Switch};
use paratype_inject::{active_window, AppRule, CleanupMode};

use crate::config::AppConfig;
use crate::settings::{card, note, row, switch_row};

struct RuleWidgets {
    name: Entry,
    app_id: Entry,
    title: Entry,
    flow_mode: DropDown,
    profile: DropDown,
    profile_names: Vec<String>,
    prompt_note: Entry,
    removed: Rc<Cell<bool>>,
}

pub(crate) struct RulesPage {
    enabled_switch: Switch,
    rules: Rc<RefCell<Vec<RuleWidgets>>>,
}

impl RulesPage {
    pub(crate) fn save(&self, cfg: &mut AppConfig) {
        cfg.app_context_enabled = self.enabled_switch.is_active();
        cfg.app_rules = self
            .rules
            .borrow()
            .iter()
            .filter(|r| !r.removed.get())
            .filter_map(|r| {
                let app_id = r.app_id.text().trim().to_string();
                let title = r.title.text().trim().to_string();
                if app_id.is_empty() && title.is_empty() {
                    return None;
                }
                let flow_mode = match r.flow_mode.selected() {
                    1 => Some(CleanupMode::Off),
                    2 => Some(CleanupMode::Clean),
                    3 => Some(CleanupMode::Concise),
                    4 => Some(CleanupMode::Code),
                    _ => None,
                };
                let prof_idx = r.profile.selected() as usize;
                let profile = if prof_idx == 0 {
                    None
                } else {
                    r.profile_names.get(prof_idx - 1).cloned()
                };
                let name = r.name.text().trim().to_string();
                Some(AppRule {
                    name: if name.is_empty() {
                        app_id.clone()
                    } else {
                        name
                    },
                    app_id,
                    title,
                    flow_mode,
                    profile,
                    prompt_note: r.prompt_note.text().trim().to_string(),
                })
            })
            .collect();
    }
}

pub(crate) fn build(parent: &GtkBox, cfg: &AppConfig) -> RulesPage {
    let top_card = card(parent, "Per-app context rules");
    let enabled_switch = switch_row(
        &top_card,
        "Switch cleanup style by focused app",
        "Reads the active window's app ID/title at recording start via compositor tools (Hyprland, Sway, Niri, KDE kdotool, or X11 xdotool). Off by default.",
        cfg.app_context_enabled,
    );
    note(
        &top_card,
        "First matching rule wins. Globs support *, ?, and | alternatives (e.g. *kitty*|*konsole*|*code*). Remote speech profiles only switch if already ticked in Quick Switch.",
    );

    let profile_names: Vec<String> = cfg.asr_profiles.iter().map(|p| p.name.clone()).collect();
    let rules_card = card(parent, "Rules");
    let rules_box = GtkBox::new(Orientation::Vertical, 8);
    let rules: Rc<RefCell<Vec<RuleWidgets>>> = Rc::new(RefCell::new(Vec::new()));

    for rule in &cfg.app_rules {
        add_rule_row(&rules_box, &rules, &profile_names, rule);
    }
    rules_card.append(&rules_box);

    let add_btn = Button::with_label("+ Add app rule");
    add_btn.add_css_class("paratype-icon-btn");
    add_btn.set_halign(gtk4::Align::Start);
    {
        let rb = rules_box.clone();
        let store = Rc::clone(&rules);
        let pnames = profile_names.clone();
        add_btn.connect_clicked(move |_| {
            add_rule_row(
                &rb,
                &store,
                &pnames,
                &AppRule {
                    name: String::new(),
                    app_id: String::new(),
                    title: String::new(),
                    flow_mode: Some(CleanupMode::Code),
                    profile: None,
                    prompt_note: String::new(),
                },
            );
        });
    }
    rules_card.append(&add_btn);

    RulesPage {
        enabled_switch,
        rules,
    }
}

fn add_rule_row(
    box_list: &GtkBox,
    store: &Rc<RefCell<Vec<RuleWidgets>>>,
    profile_names: &[String],
    rule: &AppRule,
) {
    let frame = GtkBox::new(Orientation::Vertical, 6);
    frame.add_css_class("paratype-card");

    let head = GtkBox::new(Orientation::Horizontal, 6);
    let name = Entry::builder()
        .text(&rule.name)
        .placeholder_text("Rule name (e.g. Terminals)")
        .hexpand(true)
        .build();
    let detect_btn = Button::with_label("Detect app (3 s)");
    detect_btn.add_css_class("paratype-icon-btn");
    let remove_btn = Button::with_label("Remove");
    remove_btn.add_css_class("paratype-icon-btn");
    head.append(&name);
    head.append(&detect_btn);
    head.append(&remove_btn);
    frame.append(&head);

    let status_lbl = Label::new(None);
    status_lbl.set_halign(gtk4::Align::Start);
    status_lbl.add_css_class("paratype-note");
    status_lbl.set_visible(false);
    frame.append(&status_lbl);

    let app_id = Entry::builder()
        .text(&rule.app_id)
        .placeholder_text("app_id glob (e.g. *code*|*kitty*)")
        .build();
    row(&frame, "App ID", "Matches window class / app_id.", &app_id);

    let title = Entry::builder()
        .text(&rule.title)
        .placeholder_text("optional title glob")
        .build();
    row(&frame, "Title", "Optional window title filter.", &title);

    let flow_mode = DropDown::from_strings(&["Keep default", "Off", "Clean", "Concise", "Code"]);
    flow_mode.set_selected(match rule.flow_mode {
        None => 0,
        Some(CleanupMode::Off) => 1,
        Some(CleanupMode::Clean) => 2,
        Some(CleanupMode::Concise) => 3,
        Some(CleanupMode::Code) => 4,
    });
    row(
        &frame,
        "Cleanup mode",
        "Override style for this app.",
        &flow_mode,
    );

    let mut prof_labels = vec!["Keep active profile".to_string()];
    prof_labels.extend(profile_names.iter().cloned());
    let prof_refs: Vec<&str> = prof_labels.iter().map(String::as_str).collect();
    let profile = DropDown::from_strings(&prof_refs);
    if let Some(target) = rule.profile.as_deref() {
        if let Some(idx) = profile_names.iter().position(|p| p == target) {
            profile.set_selected((idx + 1) as u32);
        }
    }
    row(
        &frame,
        "Speech profile",
        "Optional per-app profile.",
        &profile,
    );

    let prompt_note = Entry::builder()
        .text(&rule.prompt_note)
        .placeholder_text("optional tone hint (max 240 chars)")
        .build();
    row(
        &frame,
        "Prompt note",
        "Short instruction appended to Cleanup for this app only.",
        &prompt_note,
    );

    {
        let app_id_c = app_id.clone();
        let st_c = status_lbl.clone();
        detect_btn.connect_clicked(move |_| {
            st_c.set_visible(true);
            st_c.set_text("Focus your target window now — capturing in 3 seconds…");
            let app_id_inner = app_id_c.clone();
            let st_inner = st_c.clone();
            gtk4::glib::timeout_add_local_once(Duration::from_secs(3), move || {
                match active_window() {
                    Some(win) if !win.app_id.is_empty() => {
                        app_id_inner.set_text(&win.app_id);
                        st_inner.set_text(&format!("Detected: {}", win.app_id));
                    }
                    _ => {
                        st_inner.set_text(
                            "Could not detect focused app (install kdotool/xdotool or use Hyprland/Sway/Niri).",
                        );
                    }
                }
            });
        });
    }

    let removed = Rc::new(Cell::new(false));
    {
        let bl = box_list.clone();
        let f = frame.clone();
        let flag = Rc::clone(&removed);
        remove_btn.connect_clicked(move |_| {
            flag.set(true);
            bl.remove(&f);
        });
    }

    box_list.append(&frame);
    store.borrow_mut().push(RuleWidgets {
        name,
        app_id,
        title,
        flow_mode,
        profile,
        profile_names: profile_names.to_vec(),
        prompt_note,
        removed,
    });
}
