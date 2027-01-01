//! Settings → Words & Snippets: structured editor for custom vocabulary,
//! exact replacements, and voice snippets with safe date/time tokens.

use std::cell::RefCell;
use std::rc::Rc;

use gtk4::prelude::*;
use gtk4::{Box as GtkBox, Button, CheckButton, Entry, Label, Orientation};
use paratype_inject::SnippetRule;

use crate::config::AppConfig;
use crate::settings::{card, note};

type Flag = Rc<std::cell::Cell<bool>>;
type VocabRows = Rc<RefCell<Vec<(Entry, Flag)>>>;
type ReplacementRows = Rc<RefCell<Vec<(Entry, Entry, Flag)>>>;

struct SnippetRow {
    trigger: Entry,
    expansion: Entry,
    enabled: CheckButton,
    multiline: CheckButton,
    removed: Flag,
}

pub(crate) struct WordsPage {
    vocab_rows: VocabRows,
    replacement_rows: ReplacementRows,
    snippet_rows: Rc<RefCell<Vec<SnippetRow>>>,
}

impl WordsPage {
    pub(crate) fn save(&self, cfg: &mut AppConfig) {
        cfg.flow.vocabulary = self
            .vocab_rows
            .borrow()
            .iter()
            .filter(|(_, rem)| !rem.get())
            .map(|(e, _)| e.text().trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        cfg.flow.replacements = self
            .replacement_rows
            .borrow()
            .iter()
            .filter(|(_, _, rem)| !rem.get())
            .filter_map(|(w, r, _)| {
                let wrong = w.text().trim().to_string();
                let right = r.text().trim().to_string();
                (!wrong.is_empty() && !right.is_empty()).then(|| format!("{wrong} => {right}"))
            })
            .collect();

        cfg.flow.snippets = self
            .snippet_rows
            .borrow()
            .iter()
            .filter(|s| !s.removed.get())
            .filter_map(|s| {
                let trigger = s.trigger.text().trim().to_string();
                let expansion = s.expansion.text().to_string();
                (!trigger.is_empty() && !expansion.trim().is_empty()).then_some(SnippetRule {
                    trigger,
                    expansion,
                    enabled: s.enabled.is_active(),
                    multiline: s.multiline.is_active(),
                })
            })
            .collect();
    }
}

pub(crate) fn build(parent: &GtkBox, cfg: &AppConfig) -> WordsPage {
    // 1. Custom vocabulary
    let vocab_card = card(parent, "Custom vocabulary");
    note(
        &vocab_card,
        "Proper nouns, product names, and jargon. Fed to local Whisper prompts and sound-alike matching. Correcting a dictation in the bar adds terms automatically.",
    );
    let vocab_box = GtkBox::new(Orientation::Vertical, 6);
    let vocab_rows: VocabRows = Rc::new(RefCell::new(Vec::new()));
    for term in &cfg.flow.vocabulary {
        add_vocab_row(&vocab_box, &vocab_rows, term);
    }
    vocab_card.append(&vocab_box);
    let add_vocab_btn = Button::with_label("+ Add word");
    add_vocab_btn.add_css_class("paratype-icon-btn");
    add_vocab_btn.set_halign(gtk4::Align::Start);
    {
        let vb = vocab_box.clone();
        let vr = Rc::clone(&vocab_rows);
        add_vocab_btn.connect_clicked(move |_| add_vocab_row(&vb, &vr, ""));
    }
    vocab_card.append(&add_vocab_btn);

    // 2. Exact replacements
    let rep_card = card(parent, "Exact replacements");
    note(
        &rep_card,
        "Always replace a heard word or phrase with the right spelling. Works even when Cleanup is off.",
    );
    let rep_box = GtkBox::new(Orientation::Vertical, 6);
    let replacement_rows: ReplacementRows = Rc::new(RefCell::new(Vec::new()));
    for rule in &cfg.flow.replacements {
        let (wrong, right) = rule
            .split_once("=>")
            .or_else(|| rule.split_once("->"))
            .unwrap_or((rule.as_str(), ""));
        add_replacement_row(&rep_box, &replacement_rows, wrong.trim(), right.trim());
    }
    rep_card.append(&rep_box);
    let add_rep_btn = Button::with_label("+ Add replacement");
    add_rep_btn.add_css_class("paratype-icon-btn");
    add_rep_btn.set_halign(gtk4::Align::Start);
    {
        let rb = rep_box.clone();
        let rr = Rc::clone(&replacement_rows);
        add_rep_btn.connect_clicked(move |_| add_replacement_row(&rb, &rr, "", ""));
    }
    rep_card.append(&add_rep_btn);

    // 3. Voice snippets
    let snip_card = card(parent, "Voice snippets");
    note(
        &snip_card,
        "Spoken shortcuts expanded after Cleanup. Dynamic tokens: {{date}}, {{time}}, {{datetime}}. Line breaks collapse to spaces unless Multiline is ticked.",
    );
    let snip_box = GtkBox::new(Orientation::Vertical, 8);
    let snippet_rows: Rc<RefCell<Vec<SnippetRow>>> = Rc::new(RefCell::new(Vec::new()));
    for rule in &cfg.flow.snippets {
        add_snippet_row(&snip_box, &snippet_rows, rule);
    }
    snip_card.append(&snip_box);
    let add_snip_btn = Button::with_label("+ Add snippet");
    add_snip_btn.add_css_class("paratype-icon-btn");
    add_snip_btn.set_halign(gtk4::Align::Start);
    {
        let sb = snip_box.clone();
        let sr = Rc::clone(&snippet_rows);
        add_snip_btn.connect_clicked(move |_| {
            add_snippet_row(
                &sb,
                &sr,
                &SnippetRule {
                    trigger: String::new(),
                    expansion: String::new(),
                    enabled: true,
                    multiline: false,
                },
            );
        });
    }
    snip_card.append(&add_snip_btn);

    WordsPage {
        vocab_rows,
        replacement_rows,
        snippet_rows,
    }
}

fn add_vocab_row(box_list: &GtkBox, store: &VocabRows, term: &str) {
    let row = GtkBox::new(Orientation::Horizontal, 6);
    let entry = Entry::builder()
        .text(term)
        .placeholder_text("e.g. Paratype")
        .hexpand(true)
        .build();
    let del = Button::with_label("Remove");
    del.add_css_class("paratype-icon-btn");
    let removed = Rc::new(std::cell::Cell::new(false));
    {
        let bl = box_list.clone();
        let r = row.clone();
        let flag = Rc::clone(&removed);
        del.connect_clicked(move |_| {
            flag.set(true);
            bl.remove(&r);
        });
    }
    row.append(&entry);
    row.append(&del);
    box_list.append(&row);
    store.borrow_mut().push((entry, removed));
}

fn add_replacement_row(box_list: &GtkBox, store: &ReplacementRows, wrong: &str, right: &str) {
    let row = GtkBox::new(Orientation::Horizontal, 6);
    let wrong_e = Entry::builder()
        .text(wrong)
        .placeholder_text("heard")
        .hexpand(true)
        .build();
    let arrow = Label::new(Some("→"));
    let right_e = Entry::builder()
        .text(right)
        .placeholder_text("canonical")
        .hexpand(true)
        .build();
    let del = Button::with_label("Remove");
    del.add_css_class("paratype-icon-btn");
    let removed = Rc::new(std::cell::Cell::new(false));
    {
        let bl = box_list.clone();
        let r = row.clone();
        let flag = Rc::clone(&removed);
        del.connect_clicked(move |_| {
            flag.set(true);
            bl.remove(&r);
        });
    }
    row.append(&wrong_e);
    row.append(&arrow);
    row.append(&right_e);
    row.append(&del);
    box_list.append(&row);
    store.borrow_mut().push((wrong_e, right_e, removed));
}

fn add_snippet_row(box_list: &GtkBox, store: &Rc<RefCell<Vec<SnippetRow>>>, rule: &SnippetRule) {
    let frame = GtkBox::new(Orientation::Vertical, 4);
    frame.add_css_class("paratype-card");

    let top = GtkBox::new(Orientation::Horizontal, 6);
    let trigger = Entry::builder()
        .text(&rule.trigger)
        .placeholder_text("spoken trigger (e.g. my calendar)")
        .hexpand(true)
        .build();
    let enabled = CheckButton::with_label("On");
    enabled.set_active(rule.enabled);
    let multiline = CheckButton::with_label("Multiline");
    multiline.set_active(rule.multiline);
    let del = Button::with_label("Remove");
    del.add_css_class("paratype-icon-btn");
    let removed = Rc::new(std::cell::Cell::new(false));
    {
        let bl = box_list.clone();
        let f = frame.clone();
        let flag = Rc::clone(&removed);
        del.connect_clicked(move |_| {
            flag.set(true);
            bl.remove(&f);
        });
    }
    top.append(&trigger);
    top.append(&enabled);
    top.append(&multiline);
    top.append(&del);

    let expansion = Entry::builder()
        .text(&rule.expansion)
        .placeholder_text("expansion text (supports {{date}}, {{time}}, {{datetime}})")
        .hexpand(true)
        .build();
    frame.append(&top);
    frame.append(&expansion);
    box_list.append(&frame);

    store.borrow_mut().push(SnippetRow {
        trigger,
        expansion,
        enabled,
        multiline,
        removed,
    });
}
