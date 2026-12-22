//! Settings → Prompts: read, change and try what the language model is told.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use gtk4::prelude::*;
use gtk4::{gio, glib, Box as GtkBox, Button, DropDown, Entry, Label, TextView};
use paratype_core_sys::FlowEngine;
use paratype_inject::prompts::{Example, Prompt, SECTIONS};
use paratype_inject::{clean_hypotheses_with_http_fail_open, CleanupMode, FlowBackend, PromptSet};

use crate::config::AppConfig;
use crate::pipeline::{clean_locally, local_model};
use crate::settings::{card, note, row, text_area};
use crate::sleeper::Sleeper;

const NAMES: [&str; 5] = [
    "Clean",
    "Clean, Danish",
    "Concise",
    "Concise, Danish",
    "Code",
];

/// Examples as a person edits them: `heard:` and `typed:` lines, a blank line between.
fn examples_text(examples: &[Example]) -> String {
    let one = |e: &Example| {
        let mut lines: Vec<String> = e.heard.lines().map(|l| format!("heard: {l}")).collect();
        lines.push(format!("typed: {}", e.typed));
        for (key, value) in [("hints", &e.hints), ("language", &e.language)] {
            if !value.is_empty() {
                lines.push(format!("{key}: {value}"));
            }
        }
        lines.join("\n")
    };
    examples.iter().map(one).collect::<Vec<_>>().join("\n\n")
}

fn parse_examples(text: &str) -> Result<Vec<Example>, String> {
    let mut out = Vec::new();
    for (n, block) in text
        .split("\n\n")
        .map(str::trim)
        .filter(|b| !b.is_empty())
        .enumerate()
    {
        let mut example = Example::default();
        for line in block.lines().filter(|l| !l.trim().is_empty()) {
            let (key, value) = line.split_once(':').unwrap_or((line, ""));
            let value = value.trim();
            match key.trim() {
                "heard" if example.heard.is_empty() => example.heard = value.to_string(),
                "heard" => example.heard = format!("{}\n{value}", example.heard),
                "typed" => example.typed = value.to_string(),
                "hints" => example.hints = value.to_string(),
                "language" => example.language = value.to_string(),
                _ => {
                    return Err(format!(
                        "Example {}: start each line with heard: or typed:",
                        n + 1
                    ))
                }
            }
        }
        if example.heard.is_empty() || example.typed.is_empty() {
            return Err(format!(
                "Example {} needs a heard: and a typed: line",
                n + 1
            ));
        }
        out.push(example);
    }
    Ok(out)
}

fn text_of(view: &TextView) -> String {
    let buffer = view.buffer();
    let (start, end) = buffer.bounds();
    buffer.text(&start, &end, false).to_string()
}

struct Editor {
    set: RefCell<PromptSet>,
    shown: Cell<usize>,
    instructions: TextView,
    examples: TextView,
}

impl Editor {
    fn show(&self, index: usize) {
        self.shown.set(index);
        let set = self.set.borrow();
        let prompt = set.get(SECTIONS[index]);
        self.instructions
            .buffer()
            .set_text(prompt.instructions.trim());
        self.examples
            .buffer()
            .set_text(&examples_text(&prompt.examples));
    }

    /// Takes over what is on screen.
    fn commit(&self) -> Result<(), String> {
        let section = SECTIONS[self.shown.get()];
        let mut set = self.set.borrow_mut();
        let old = set.get(section);
        let typed = text_of(&self.instructions);
        // The file's own line breaks at either end are not a change.
        let instructions = if typed.trim() == old.instructions.trim() {
            old.instructions.clone()
        } else {
            typed
        };
        let examples = parse_examples(&text_of(&self.examples))?;
        set.set(
            section,
            Prompt {
                instructions,
                examples,
            },
        )
    }
}

/// The page's answer when Settings are saved: the prompts, or what is wrong with them.
pub type Finish = Box<dyn Fn() -> Result<PromptSet, String>>;

pub fn build(page: &GtkBox, cfg: &AppConfig, loaded: Option<Arc<Sleeper<FlowEngine>>>) -> Finish {
    let edit = card(page, "What the model is told");
    let picker = DropDown::from_strings(&NAMES);
    picker.set_selected(match cfg.flow.mode {
        CleanupMode::Concise => 2,
        CleanupMode::Code => 4,
        _ => 0,
    });
    row(
        &edit,
        "Prompt for",
        "Each cleanup style has its own prompt. The Danish ones are used when the words you said are Danish.",
        &picker,
    );
    let (box_, instructions) = text_area(&edit, "Instructions", 190);
    box_.set_tooltip_text(Some(
        "Rules for the model. Your words reach it between <asr> and </asr>.",
    ));
    let (box_, examples) = text_area(&edit, "Examples", 170);
    box_.set_tooltip_text(Some(
        "Good examples teach more than rules. Write heard: and typed: lines, with an empty line between examples.",
    ));
    let status = note(&edit, "");
    let reset = Button::with_label("Back to the original");
    reset.add_css_class("paratype-icon-btn");
    reset.set_halign(gtk4::Align::Start);
    reset.set_tooltip_text(Some(
        "Puts Paratype's own text back for this prompt. Nothing is final until you save.",
    ));
    edit.append(&reset);

    let editor = Rc::new(Editor {
        set: RefCell::new(cfg.flow.prompts.clone()),
        shown: Cell::new(0),
        instructions,
        examples,
    });
    editor.show(picker.selected() as usize);
    {
        let (editor, status) = (Rc::clone(&editor), status.clone());
        picker.connect_selected_notify(move |picker| {
            let next = picker.selected() as usize;
            if next == editor.shown.get() {
                return;
            }
            match editor.commit() {
                Ok(()) => {
                    status.set_text("");
                    editor.show(next);
                }
                Err(err) => {
                    status.set_text(&err);
                    picker.set_selected(editor.shown.get() as u32);
                }
            }
        });
    }
    {
        let (editor, status) = (Rc::clone(&editor), status.clone());
        reset.connect_clicked(move |_| {
            let index = editor.shown.get();
            let original = PromptSet::default().get(SECTIONS[index]).clone();
            if editor
                .set
                .borrow_mut()
                .set(SECTIONS[index], original)
                .is_ok()
            {
                editor.show(index);
                status.set_text("The original is back. Save to keep it.");
            }
        });
    }

    let trial = card(page, "Try it");
    let said = Entry::new();
    said.set_placeholder_text(Some("um so let's meet at three no wait four"));
    said.set_hexpand(true);
    trial.append(&said);
    let go = Button::with_label("Clean this up");
    go.add_css_class("paratype-icon-btn");
    go.set_halign(gtk4::Align::Start);
    go.set_tooltip_text(Some(
        "Runs your cleanup model with the text above, even before you save.",
    ));
    trial.append(&go);
    let answer = Label::new(None);
    answer.set_wrap(true);
    answer.set_selectable(true);
    answer.set_halign(gtk4::Align::Start);
    answer.add_css_class("paratype-preview-text");
    trial.append(&answer);
    let detail = note(&trial, "");
    {
        let editor = Rc::clone(&editor);
        let cfg = cfg.clone();
        let run = move |go: &Button, said: &Entry| {
            let words = said.text().trim().to_string();
            let words = if words.is_empty() {
                said.placeholder_text().unwrap_or_default().to_string()
            } else {
                words
            };
            if let Err(err) = editor.commit() {
                detail.set_text(&err);
                return;
            }
            let mut cfg = cfg.clone();
            cfg.flow.prompts = editor.set.borrow().clone();
            cfg.flow.mode = match editor.shown.get() {
                0 | 1 => CleanupMode::Clean,
                2 | 3 => CleanupMode::Concise,
                _ => CleanupMode::Code,
            };
            let loaded = loaded.clone();
            go.set_sensitive(false);
            detail.set_text("Working…");
            let (go, answer, detail) = (go.clone(), answer.clone(), detail.clone());
            glib::spawn_future_local(async move {
                let result = gio::spawn_blocking(move || try_out(&cfg, loaded, &words)).await;
                go.set_sensitive(true);
                match result.unwrap_or_else(|_| Err("The model stopped unexpectedly.".into())) {
                    Ok((text, how)) => {
                        answer.set_text(&text);
                        detail.set_text(&how);
                    }
                    Err(err) => detail.set_text(&err),
                }
            });
        };
        let run = Rc::new(run);
        let (run_enter, go_enter, said_click) = (Rc::clone(&run), go.clone(), said.clone());
        said.connect_activate(move |said| run_enter(&go_enter, said));
        go.connect_clicked(move |go| run(go, &said_click));
    }

    Box::new(move || {
        editor.commit()?;
        Ok(editor.set.borrow().clone())
    })
}

/// The cleaned text, and a line on how it went.
fn try_out(
    cfg: &AppConfig,
    loaded: Option<Arc<Sleeper<FlowEngine>>>,
    words: &str,
) -> Result<(String, String), String> {
    let languages = &cfg.preferred_languages;
    if cfg.flow.backend == FlowBackend::Http {
        let out = clean_hypotheses_with_http_fail_open(&cfg.flow, &[words], languages);
        let how = match out.fallback_reason {
            Some(why) => format!("Kept your words: {why}"),
            None => format!("{:.0} ms", out.elapsed_ms),
        };
        return Ok((out.text, how));
    }
    let engine = local_model(cfg, loaded)?;
    let (out, decision) =
        clean_locally(&engine, &cfg.flow, languages, &[words], &[]).map_err(|e| e.to_string())?;
    let how = if decision.accepted_llm {
        format!("{:.0} ms", out.transcribe_ms)
    } else {
        format!(
            "The safety check kept your words ({}). The model wrote: {}",
            decision.reason,
            out.text.trim()
        )
    };
    Ok((decision.text, how))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn examples_survive_a_trip_through_the_editor() {
        let set = PromptSet::default();
        for section in SECTIONS {
            let examples = &set.get(section).examples;
            assert_eq!(&parse_examples(&examples_text(examples)).unwrap(), examples);
        }
    }

    #[test]
    fn half_an_example_is_explained() {
        assert!(parse_examples("heard: hi").unwrap_err().contains("typed:"));
        assert!(parse_examples("hello there")
            .unwrap_err()
            .contains("start each line"));
        assert!(parse_examples("  \n\n ").unwrap().is_empty());
    }
}
