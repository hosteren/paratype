//! Settings → History & Stats: opt-in local history browser, stats, re-paste,
//! inline correction flywheel, and one-click rewrite recovery.

use std::cell::RefCell;
use std::rc::Rc;

use gtk4::prelude::*;
use gtk4::{
    Align, Box as GtkBox, Button, Entry, Label, Orientation, ScrolledWindow, SearchEntry, Switch,
};
use paratype_inject::{copy_to_clipboard, inject_text_with_options, learn_correction};

use crate::config::{config_path, save, AppConfig};
use crate::history::{self, EntryKind, HistoryEntry};
use crate::settings::{card, entry_row, note, switch_row};
use crate::{clip_chars, RuntimeState};

pub(crate) struct HistoryPage {
    enabled_switch: Switch,
    max_entries_entry: Entry,
    baseline_wpm_entry: Entry,
}

impl HistoryPage {
    pub(crate) fn save(&self, cfg: &mut AppConfig) {
        cfg.save_history = self.enabled_switch.is_active();
        if let Ok(v) = self.max_entries_entry.text().trim().parse::<usize>() {
            cfg.history_max_entries = v.clamp(10, 10_000);
        }
        if let Ok(v) = self.baseline_wpm_entry.text().trim().parse::<u16>() {
            cfg.baseline_typing_wpm = v.clamp(10, 200);
        }
    }
}

pub(crate) fn build(
    parent: &GtkBox,
    cfg: &AppConfig,
    state: Rc<RefCell<RuntimeState>>,
) -> HistoryPage {
    let privacy_card = card(parent, "Local history");
    let enabled_switch = switch_row(
        &privacy_card,
        "Keep dictation history on this computer",
        "Stored privately (mode 0600) in ~/.local/share/paratype/history.jsonl. Off by default and never sent anywhere.",
        cfg.save_history,
    );
    let max_entries_entry = entry_row(
        &privacy_card,
        "Maximum entries kept",
        "Oldest entries are removed automatically beyond this limit.",
        &cfg.history_max_entries.to_string(),
    );
    let baseline_wpm_entry = entry_row(
        &privacy_card,
        "Your typing speed (WPM)",
        "Used only to estimate typing time saved in the stats cards below.",
        &cfg.baseline_typing_wpm.to_string(),
    );

    let stats_card = card(parent, "Usage stats");
    let stats_row = GtkBox::new(Orientation::Horizontal, 10);
    stats_row.set_homogeneous(true);
    let words_lbl = stat_tile(&stats_row, "Words");
    let wpm_lbl = stat_tile(&stats_row, "Avg WPM");
    let saved_lbl = stat_tile(&stats_row, "Time saved");
    let streak_lbl = stat_tile(&stats_row, "Streak");
    stats_card.append(&stats_row);

    let list_card = card(parent, "Recent items");
    let top_bar = GtkBox::new(Orientation::Horizontal, 8);
    let search_entry = SearchEntry::builder()
        .placeholder_text("Search transcripts, apps, or profiles…")
        .hexpand(true)
        .build();
    let refresh_btn = Button::with_label("Refresh");
    refresh_btn.add_css_class("paratype-icon-btn");
    let export_btn = Button::with_label("Export JSON");
    export_btn.add_css_class("paratype-icon-btn");
    let clear_btn = Button::with_label("Clear all");
    clear_btn.add_css_class("paratype-icon-btn");
    let meet_btn = Button::with_label("Meeting");
    meet_btn.add_css_class("paratype-icon-btn");
    meet_btn.set_tooltip_text(Some(
        "Start or stop a dual-track local meeting transcript (mic + system audio)",
    ));
    top_bar.append(&search_entry);
    top_bar.append(&refresh_btn);
    top_bar.append(&meet_btn);
    top_bar.append(&export_btn);
    top_bar.append(&clear_btn);
    list_card.append(&top_bar);

    let status_lbl = Label::new(None);
    status_lbl.set_halign(Align::Start);
    status_lbl.add_css_class("paratype-note");
    list_card.append(&status_lbl);
    {
        let status_lbl = status_lbl.clone();
        let btn_ref = meet_btn.clone();
        meet_btn.connect_clicked(move |_| {
            if let Some(app) = btn_ref
                .root()
                .and_then(|r| r.downcast::<gtk4::Window>().ok())
                .and_then(|w| w.application())
            {
                app.activate_action("meet", Some(&"toggle".to_variant()));
                status_lbl.set_text("Meeting mode toggled.");
            }
        });
    }

    let rows_box = GtkBox::new(Orientation::Vertical, 8);
    let scroller = ScrolledWindow::builder()
        .min_content_height(260)
        .max_content_height(380)
        .propagate_natural_height(true)
        .child(&rows_box)
        .build();
    list_card.append(&scroller);

    note(
        &list_card,
        "Corrections learned here update your vocabulary, replacements, and any linked recording note.",
    );

    let populate: Rc<dyn Fn()> = {
        let rows_box = rows_box.clone();
        let search_entry = search_entry.clone();
        let words_lbl = words_lbl.clone();
        let wpm_lbl = wpm_lbl.clone();
        let saved_lbl = saved_lbl.clone();
        let streak_lbl = streak_lbl.clone();
        let status_lbl = status_lbl.clone();
        let state = Rc::clone(&state);
        let baseline_wpm_entry = baseline_wpm_entry.clone();
        Rc::new(move || {
            let entries = history::load_all(&history::path());
            let baseline = baseline_wpm_entry
                .text()
                .trim()
                .parse::<f32>()
                .unwrap_or(45.0);
            let stats = history::compute_stats(&entries, baseline);
            words_lbl.set_text(&stats.total_words.to_string());
            wpm_lbl.set_text(&format!("{:.0}", stats.avg_wpm));
            saved_lbl.set_text(&format!("{:.1} min", stats.estimated_mins_saved));
            streak_lbl.set_text(&format!("{} d", stats.current_streak_days));

            while let Some(child) = rows_box.first_child() {
                rows_box.remove(&child);
            }
            let query = search_entry.text().to_string();
            let hits = history::search(&entries, &query, 100);
            if hits.is_empty() {
                let empty = Label::new(Some(if entries.is_empty() {
                    "No saved history yet."
                } else {
                    "No entries match your search."
                }));
                empty.set_halign(Align::Start);
                empty.add_css_class("paratype-note");
                rows_box.append(&empty);
                return;
            }
            for entry in hits {
                let item = entry_row_widget(
                    entry,
                    Rc::clone(&state),
                    status_lbl.clone(),
                    rows_box.clone(),
                );
                rows_box.append(&item);
            }
        })
    };

    populate();

    {
        let p = Rc::clone(&populate);
        search_entry.connect_search_changed(move |_| p());
    }
    {
        let p = Rc::clone(&populate);
        refresh_btn.connect_clicked(move |_| p());
    }
    {
        let status_lbl = status_lbl.clone();
        export_btn.connect_clicked(move |_| {
            let out = history::dir().join("history-export.json");
            match history::export_json(&history::path(), &out) {
                Ok(n) => status_lbl.set_text(&format!("Exported {n} entries to {}", out.display())),
                Err(err) => status_lbl.set_text(&format!("Export failed: {err}")),
            }
        });
    }
    {
        let p = Rc::clone(&populate);
        let status_lbl = status_lbl.clone();
        clear_btn.connect_clicked(move |_| match history::clear(&history::path()) {
            Ok(()) => {
                status_lbl.set_text("History cleared.");
                p();
            }
            Err(err) => status_lbl.set_text(&format!("Clear failed: {err}")),
        });
    }

    HistoryPage {
        enabled_switch,
        max_entries_entry,
        baseline_wpm_entry,
    }
}

fn stat_tile(parent: &GtkBox, heading: &str) -> Label {
    let tile = GtkBox::new(Orientation::Vertical, 2);
    tile.add_css_class("paratype-card");
    let value = Label::new(Some("0"));
    value.set_halign(Align::Start);
    value.add_css_class("paratype-card-title");
    let label = Label::new(Some(heading));
    label.set_halign(Align::Start);
    label.add_css_class("paratype-note");
    tile.append(&value);
    tile.append(&label);
    parent.append(&tile);
    value
}

fn entry_row_widget(
    entry: &HistoryEntry,
    state: Rc<RefCell<RuntimeState>>,
    status_lbl: Label,
    rows_box: GtkBox,
) -> GtkBox {
    let box_row = GtkBox::new(Orientation::Vertical, 4);
    box_row.add_css_class("paratype-card");

    let meta = format!(
        "{} · {} · {} · {}",
        history::format_timestamp_short(entry.id),
        entry.kind.as_str(),
        if entry.profile.is_empty() {
            "local"
        } else {
            &entry.profile
        },
        if entry.app_id.is_empty() {
            "unknown app"
        } else {
            &entry.app_id
        }
    );
    let meta_lbl = Label::new(Some(&meta));
    meta_lbl.set_halign(Align::Start);
    meta_lbl.add_css_class("paratype-note");
    box_row.append(&meta_lbl);

    let text_lbl = Label::new(Some(&clip_chars(&entry.final_text, 220)));
    text_lbl.set_halign(Align::Start);
    text_lbl.set_wrap(true);
    text_lbl.set_selectable(true);
    box_row.append(&text_lbl);

    let actions = GtkBox::new(Orientation::Horizontal, 6);
    let copy_btn = Button::with_label("Copy");
    copy_btn.add_css_class("paratype-icon-btn");
    {
        let text = entry.final_text.clone();
        let st = status_lbl.clone();
        copy_btn.connect_clicked(move |_| match copy_to_clipboard(&text) {
            Ok(_) => st.set_text("Copied to clipboard."),
            Err(err) => st.set_text(&format!("Copy failed: {err}")),
        });
    }
    actions.append(&copy_btn);

    let repaste_btn = Button::with_label("Re-paste");
    repaste_btn.add_css_class("paratype-icon-btn");
    {
        let text = entry.final_text.clone();
        let state = Rc::clone(&state);
        let st = status_lbl.clone();
        repaste_btn.connect_clicked(move |_| {
            let preserve = state.borrow().cfg.preserve_clipboard;
            let st_c = st.clone();
            let text_c = text.clone();
            gtk4::glib::timeout_add_local_once(std::time::Duration::from_millis(250), move || {
                match inject_text_with_options(&text_c, preserve, true) {
                    Ok(backend) => st_c.set_text(&format!("Re-pasted via {backend}.")),
                    Err(err) => st_c.set_text(&format!("Re-paste failed: {err}")),
                }
            });
        });
    }
    actions.append(&repaste_btn);

    if entry.kind == EntryKind::Rewrite {
        if let Some(orig) = entry.original_selection.clone() {
            let restore_btn = Button::with_label("Restore original");
            restore_btn.add_css_class("paratype-icon-btn");
            let st = status_lbl.clone();
            restore_btn.connect_clicked(move |_| match copy_to_clipboard(&orig) {
                Ok(_) => st.set_text("Original selection copied to clipboard."),
                Err(err) => st.set_text(&format!("Copy failed: {err}")),
            });
            actions.append(&restore_btn);
        }
    }

    let corr_entry = Entry::builder()
        .text(if entry.said.is_empty() {
            &entry.final_text
        } else {
            &entry.said
        })
        .hexpand(true)
        .visible(false)
        .build();
    let learn_btn = Button::with_label("Correct & Learn");
    learn_btn.add_css_class("paratype-icon-btn");
    let save_corr_btn = Button::with_label("Save");
    save_corr_btn.add_css_class("paratype-icon-btn");
    save_corr_btn.set_visible(false);
    {
        let ce = corr_entry.clone();
        let sb = save_corr_btn.clone();
        learn_btn.connect_clicked(move |_| {
            let show = !gtk4::prelude::WidgetExt::is_visible(&ce);
            ce.set_visible(show);
            sb.set_visible(show);
            if show {
                ce.grab_focus();
            }
        });
    }
    {
        let entry_id = entry.id;
        let raw_asr = entry.raw_asr.clone();
        let final_text = entry.final_text.clone();
        let wav_path = entry.recording_wav.clone();
        let ce = corr_entry.clone();
        let sb = save_corr_btn.clone();
        let state = Rc::clone(&state);
        let st = status_lbl.clone();
        save_corr_btn.connect_clicked(move |_| {
            let corrected = ce.text().trim().to_string();
            if corrected.is_empty() {
                return;
            }
            let learned = learn_correction(&raw_asr, &final_text, &corrected);
            {
                let mut rt = state.borrow_mut();
                for term in &learned.vocab_terms {
                    if !rt
                        .cfg
                        .flow
                        .vocabulary
                        .iter()
                        .any(|v| v.eq_ignore_ascii_case(term))
                    {
                        rt.cfg.flow.vocabulary.push(term.clone());
                    }
                }
                if let Some(rule) = &learned.replacement_rule {
                    if !rt
                        .cfg
                        .flow
                        .replacements
                        .iter()
                        .any(|r| r.eq_ignore_ascii_case(rule))
                    {
                        rt.cfg.flow.replacements.push(rule.clone());
                    }
                }
                let _ = save(&config_path(), &rt.cfg);
            }
            let _ = history::update_said(&history::path(), entry_id, &corrected);
            if let Some(wav) = &wav_path {
                crate::recordings::update(std::path::Path::new(wav), |n| {
                    n.said = corrected.clone();
                });
            }
            ce.set_visible(false);
            sb.set_visible(false);
            st.set_text(&if learned.summary.is_empty() {
                "Saved correction.".to_string()
            } else {
                format!("Learned: {}", clip_chars(&learned.summary, 42))
            });
        });
    }
    actions.append(&learn_btn);

    let del_btn = Button::with_label("Delete");
    del_btn.add_css_class("paratype-icon-btn");
    {
        let entry_id = entry.id;
        let container = box_row.clone();
        let rb = rows_box.clone();
        let st = status_lbl;
        del_btn.connect_clicked(move |_| {
            if let Ok(true) = history::delete(&history::path(), entry_id) {
                rb.remove(&container);
                st.set_text("Deleted entry.");
            }
        });
    }
    actions.append(&del_btn);

    box_row.append(&actions);
    let corr_bar = GtkBox::new(Orientation::Horizontal, 6);
    corr_bar.append(&corr_entry);
    corr_bar.append(&save_corr_btn);
    box_row.append(&corr_bar);
    box_row
}
