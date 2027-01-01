//! The settings for one server, in the cloud or at home. Speech and cleanup each have
//! their own.

use std::rc::Rc;

use gtk4::prelude::*;
use gtk4::{gio, glib, Box as GtkBox, Button, DropDown, Entry, StringList};
use paratype_inject::cloud::{list_models, provider_of, Provider, PROVIDERS};
use paratype_inject::{resolve_api_key, FlowConfig};

use crate::settings::{entry_row, make_group, note, row, secret_row};

/// What is on screen, or saved.
#[derive(Clone, PartialEq, Default)]
pub struct Server {
    pub url: String,
    pub model: String,
    pub key: String,
    pub key_env: String,
}

pub struct ServerRows {
    url: Entry,
    model: Entry,
    key: Entry,
    key_env: Entry,
}

impl Server {
    pub fn put_in(self, flow: &mut FlowConfig) {
        flow.endpoint = self.url;
        flow.model = self.model;
        flow.api_key = self.key;
        flow.api_key_env = self.key_env;
    }
}

impl ServerRows {
    pub fn read(&self) -> Server {
        let text = |entry: &Entry| entry.text().trim().to_string();
        Server {
            url: text(&self.url),
            model: text(&self.model),
            key: text(&self.key),
            key_env: text(&self.key_env),
        }
    }

    /// Runs `react` when another server or model is on screen.
    pub fn on_change(&self, react: impl Fn() + 'static) {
        let react = Rc::new(react);
        for entry in [&self.url, &self.model] {
            let react = Rc::clone(&react);
            entry.connect_changed(move |_| react());
        }
    }

    /// Fill URL and model from a preset (clears keys so nothing leaks across providers).
    pub fn apply_preset(&self, url: &str, model: &str) {
        self.url.set_text(url);
        self.model.set_text(model);
        self.key.set_text("");
        self.key_env.set_text("");
    }

    fn show(&self, server: &Server) {
        self.url.set_text(&server.url);
        self.model.set_text(&server.model);
        self.key.set_text(&server.key);
        self.key_env.set_text(&server.key_env);
    }
}

fn about(provider: Option<&Provider>, speech: bool) -> String {
    let what = if speech {
        "Every recording"
    } else {
        "The text of every dictation"
    };
    match provider {
        Some(p) => format!(
            "{what} is sent to {} and may cost money. A chat subscription does not include this: make an API key at {}",
            p.name, p.keys
        ),
        None => format!("{what} is sent to the address above."),
    }
}

pub fn build(parent: &GtkBox, saved: Server, speech: bool) -> Rc<ServerRows> {
    build_with_presets(parent, saved, speech, None)
}

pub type PresetCallback = Rc<dyn Fn(&str, &str)>;

pub fn build_with_presets(
    parent: &GtkBox,
    saved: Server,
    speech: bool,
    on_preset: Option<PresetCallback>,
) -> Rc<ServerRows> {
    let providers: Vec<&'static Provider> =
        PROVIDERS.iter().filter(|p| p.speech || !speech).collect();
    let mut names: Vec<&str> = providers.iter().map(|p| p.name).collect();
    names.push("Another server");
    let other = providers.len() as u32;
    let index_of = |url: &str| {
        let known = provider_of(url);
        let place = providers
            .iter()
            .position(|p| known.is_some_and(|k| k.name == p.name));
        place.map_or(other, |i| i as u32)
    };
    let start = index_of(&saved.url);

    let picker = DropDown::from_strings(&names);
    picker.set_selected(start);
    row(
        parent,
        "Provider",
        "Another server: any address that speaks the OpenAI format, such as llama-server or Ollama on your own network.",
        &picker,
    );
    let address = make_group(parent);
    let url = entry_row(
        &address,
        "Server address",
        "With or without /v1 at the end.",
        &saved.url,
    );
    address.set_visible(start == other);
    let key = secret_row(
        parent,
        "API key",
        "Saved in your settings file, which only you can read. Leave empty if the server needs none.",
        &saved.key,
    );
    let key_env = entry_row(
        parent,
        "Or: key from a variable",
        "The name of an environment variable that holds the key. It wins over the field above.",
        &saved.key_env,
    );
    let model = entry_row(
        parent,
        "Model",
        "As the server calls it. Show models asks the server what your key can use.",
        &saved.model,
    );
    let list = StringList::new(&[]);
    let choices = DropDown::new(
        Some(list.clone()),
        Some(gtk4::PropertyExpression::new(
            gtk4::StringObject::static_type(),
            gtk4::Expression::NONE,
            "string",
        )),
    );
    choices.set_enable_search(true);
    choices.set_search_match_mode(gtk4::StringFilterMatchMode::Substring);
    let choice_box = make_group(parent);
    row(
        &choice_box,
        "Your models",
        "Click to search and choose.",
        &choices,
    );
    choice_box.set_visible(false);
    {
        let model = model.clone();
        choices.connect_selected_item_notify(move |choices| {
            let item = choices.selected_item();
            if let Some(name) = item.and_downcast::<gtk4::StringObject>() {
                model.set_text(&name.string());
            }
        });
    }
    let ask = Button::with_label("Show models");
    ask.add_css_class("paratype-icon-btn");
    ask.set_halign(gtk4::Align::End);
    parent.append(&ask);
    let status = note(
        parent,
        &about(providers.get(start as usize).copied(), speech),
    );
    status.set_selectable(true);

    let rows = Rc::new(ServerRows {
        url,
        model,
        key,
        key_env,
    });
    if speech {
        let preset_row = GtkBox::new(gtk4::Orientation::Horizontal, 6);
        preset_row.set_halign(gtk4::Align::End);
        for (label, pname, plang, purl, pmodel) in [
            (
                "Preset: Cohere Nano (BYO)",
                "Cohere Nano",
                "en",
                "http://127.0.0.1:8880",
                "cohere-nano",
            ),
            (
                "Preset: Qwen3-ASR (BYO)",
                "Qwen3-ASR",
                "auto",
                "http://127.0.0.1:8890",
                "Qwen/Qwen3-ASR-1.7B",
            ),
        ] {
            let btn = Button::with_label(label);
            btn.add_css_class("paratype-icon-btn");
            let rows_c = Rc::clone(&rows);
            let cb = on_preset.clone();
            btn.connect_clicked(move |_| {
                rows_c.apply_preset(purl, pmodel);
                if let Some(ref f) = cb {
                    f(pname, plang);
                }
            });
            preset_row.append(&btn);
        }
        address.append(&preset_row);
        note(
            &address,
            "Bring your own: presets point at loopback servers you run yourself (never auto-downloaded).",
        );
    }
    {
        let (rows, status, choice_box) = (Rc::clone(&rows), status.clone(), choice_box.clone());
        let providers = providers.clone();
        picker.connect_selected_notify(move |picker| {
            let chosen = picker.selected();
            let provider = providers.get(chosen as usize).copied();
            // A key never moves along to another company.
            rows.show(&if chosen == start {
                saved.clone()
            } else {
                Server {
                    url: provider.map(|p| p.url.to_string()).unwrap_or_default(),
                    ..Server::default()
                }
            });
            address.set_visible(provider.is_none());
            choice_box.set_visible(false);
            status.set_text(&about(provider, speech));
        });
    }
    let asked = Rc::clone(&rows);
    ask.connect_clicked(move |ask| {
        let server = asked.read();
        ask.set_sensitive(false);
        status.set_text("Asking the server…");
        let (ask, status, list) = (ask.clone(), status.clone(), list.clone());
        let (choices, choice_box, rows) = (choices.clone(), choice_box.clone(), Rc::clone(&asked));
        glib::spawn_future_local(async move {
            let of = server.clone();
            let found = gio::spawn_blocking(move || {
                let key = resolve_api_key(&of.key, &of.key_env).unwrap_or_default();
                list_models(&of.url, &key, speech).map_err(|e| e.to_string())
            })
            .await;
            ask.set_sensitive(true);
            if rows.read().url != server.url {
                return;
            }
            match found.unwrap_or_else(|_| Err("something went wrong".into())) {
                Ok(names) => {
                    let wanted = names.iter().position(|n| *n == server.model);
                    let names: Vec<&str> = names.iter().map(String::as_str).collect();
                    list.splice(0, list.n_items(), &names);
                    choices.set_selected(wanted.map_or(gtk4::INVALID_LIST_POSITION, |i| i as u32));
                    // Only a click may replace what was typed.
                    rows.model.set_text(&server.model);
                    choice_box.set_visible(true);
                    status.set_text(&format!(
                        "The key works. {} models to choose from.",
                        names.len()
                    ));
                }
                Err(err) => status.set_text(&format!("No list: {err}.")),
            }
        });
    });
    rows
}
