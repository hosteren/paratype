//! The Speech page: which profile is in use, what each one is, and which ones the bar
//! switches between.

use std::rc::Rc;

use gtk4::prelude::*;
use gtk4::{Box as GtkBox, CheckButton, DropDown, Entry};
use paratype_inject::{SttConfig, SttProvider};

use crate::config::{AppConfig, AsrProfile, ProfileEdit};
use crate::server_rows::{self, Server, ServerRows};
use crate::settings::{card, entry_row, make_group, note, row};

struct Rows {
    /// The profile as it was; an empty name for the new one.
    was: AsrProfile,
    name: Entry,
    language: Entry,
    server: Option<Rc<ServerRows>>,
    remove: Option<CheckButton>,
    quick: Option<CheckButton>,
}

pub struct ProfilesPage {
    picker: DropDown,
    /// What the picker showed when the window opened.
    start: usize,
    rows: Vec<Rows>,
}

fn server_of(stt: &SttConfig) -> Server {
    Server {
        url: stt.url.clone(),
        model: stt.model.clone(),
        key: stt.api_key.clone(),
        key_env: stt.api_key_env.clone(),
    }
}

pub fn build(page: &GtkBox, parent: &GtkBox, cfg: &AppConfig) -> ProfilesPage {
    let new = AsrProfile {
        name: String::new(),
        model_path: String::new(),
        language: "auto".to_string(),
        stt: Some(SttConfig {
            provider: SttProvider::Api,
            ..SttConfig::default()
        }),
    };
    let shown: Vec<AsrProfile> = cfg.asr_profiles.iter().cloned().chain([new]).collect();
    let labels: Vec<String> = shown
        .iter()
        .map(|p| match (p.name.as_str(), p.server()) {
            ("", _) => "Add a server…".to_string(),
            (name, Some(_)) => format!("{name} (server)"),
            (name, None) => name.to_string(),
        })
        .collect();
    let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
    let picker = DropDown::from_strings(&labels);
    let active = cfg.asr_profiles.get(cfg.active_profile).is_some();
    let start = if active {
        cfg.active_profile
    } else {
        gtk4::INVALID_LIST_POSITION as usize
    };
    picker.set_selected(start as u32);
    row(
        parent,
        "Use",
        "Models without (server) run on this computer: your voice never leaves it. With a server, every recording is sent to the address you choose. EN+DA is the best tested choice for Danish mixed with English.",
        &picker,
    );
    if cfg.asr_profiles.is_empty() {
        note(
            parent,
            "No model found. Run scripts/setup-models.sh --starter, or add a server.",
        );
    }

    let quick_card = card(page, "Switch quickly");
    note(
        &quick_card,
        "Tick two or more. Their name appears on the bar: click it for the next one, or give your desktop a shortcut that runs: paratype profile next",
    );

    let mut rows = Vec::new();
    for (i, was) in shown.into_iter().enumerate() {
        let group = make_group(parent);
        group.set_visible(i == start);
        {
            let group = group.clone();
            picker.connect_selected_notify(move |p| {
                group.set_visible(p.selected() as usize == i);
            });
        }
        let name = entry_row(
            &group,
            "Name",
            "Yours to choose. It is shown on the bar.",
            &was.name,
        );
        let language = entry_row(
            &group,
            "Language",
            "auto, or a code such as da or en. Some servers need a code.",
            &was.language,
        );
        let server = was
            .server()
            .map(|stt| server_rows::build(&group, server_of(stt), true));
        let known = !was.name.is_empty();
        if !known {
            if let Some(sr) = &server {
                let preset_row = GtkBox::new(gtk4::Orientation::Horizontal, 6);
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
                    let btn = gtk4::Button::with_label(label);
                    btn.add_css_class("paratype-icon-btn");
                    let n = name.clone();
                    let l = language.clone();
                    let sr = Rc::clone(sr);
                    btn.connect_clicked(move |_| {
                        n.set_text(pname);
                        l.set_text(plang);
                        sr.apply_preset(purl, pmodel);
                    });
                    preset_row.append(&btn);
                }
                group.append(&preset_row);
                note(
                    &group,
                    "Bring your own: presets point at loopback servers you run yourself (never auto-downloaded).",
                );
            }
        }
        let remove = (server.is_some() && known).then(|| {
            let check = CheckButton::with_label("Remove this server when I save");
            group.append(&check);
            check
        });
        let quick = known.then(|| {
            let check = CheckButton::with_label(labels[i]);
            check.set_active(cfg.quick_profiles.contains(&was.name));
            quick_card.append(&check);
            check
        });
        rows.push(Rows {
            was,
            name,
            language,
            server,
            remove,
            quick,
        });
    }
    ProfilesPage {
        picker,
        start,
        rows,
    }
}

impl Rows {
    fn read(&self) -> AsrProfile {
        let language = self.language.text().trim().to_string();
        let stt = self.server.as_ref().map(|rows| {
            let server = rows.read();
            SttConfig {
                provider: SttProvider::Api,
                url: server.url,
                model: server.model,
                api_key: server.key,
                api_key_env: server.key_env,
                ..self.was.stt.clone().unwrap_or_default()
            }
        });
        AsrProfile {
            name: self.name.text().trim().to_string(),
            model_path: self.was.model_path.clone(),
            language: if language.is_empty() {
                "auto".to_string()
            } else {
                language
            },
            stt,
        }
    }
}

impl ProfilesPage {
    /// Shows the chosen profile's file in `file`, where another can be typed.
    pub fn fill_in_file(&self, file: &Entry) {
        let paths: Vec<String> = self.rows.iter().map(|r| r.was.model_path.clone()).collect();
        let file = file.clone();
        self.picker.connect_selected_notify(move |picker| {
            let path = paths.get(picker.selected() as usize);
            if let Some(path) = path.filter(|p| !p.is_empty()) {
                file.set_text(path);
            }
        });
    }

    /// Puts what is on screen in `next`. `file` is the model file typed under Advanced.
    pub fn save(&self, next: &mut AppConfig, file: &str) {
        let picked = self.picker.selected() as usize;
        let ticked = |check: &Option<CheckButton>| check.as_ref().is_some_and(|c| c.is_active());
        let adding = self.rows.get(picked).is_some_and(|r| r.was.name.is_empty());
        let mut place = None;
        let mut edits = Vec::new();
        for (i, rows) in self.rows.iter().enumerate() {
            let removed = ticked(&rows.remove);
            if rows.was.name.is_empty() && !adding {
                continue;
            }
            if i == picked && !removed {
                place = Some(
                    edits
                        .iter()
                        .filter(|e: &&ProfileEdit| e.now.is_some())
                        .count(),
                );
            }
            edits.push(ProfileEdit {
                was: rows.was.name.clone(),
                now: (!removed).then(|| rows.read()),
                quick: ticked(&rows.quick),
            });
        }
        let old_file = next.model_path.clone();
        next.edit_profiles(edits);
        // Untouched, the choice stays with whatever the shortcut chose meanwhile.
        if picked != self.start {
            let name = place.map(|i| next.asr_profiles[i].name.clone());
            if let Some(name) = name {
                let _ = next.select_profile(&name);
            }
        }
        let typed = !file.is_empty() && self.rows.iter().all(|r| r.was.model_path != file);
        if typed && file != old_file && next.stt.provider == SttProvider::Local {
            next.use_file(file);
        }
        next.ensure_discovered_profiles();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server(name: &str) -> AsrProfile {
        AsrProfile {
            name: name.to_string(),
            model_path: String::new(),
            language: "en".to_string(),
            stt: Some(SttConfig {
                provider: SttProvider::Api,
                url: format!("http://{name}"),
                timeout_ms: 7000,
                ..SttConfig::default()
            }),
        }
    }

    /// One test, because GTK stays on the thread that started it. Needs a display.
    #[test]
    fn saving_keeps_adds_and_removes_what_the_page_shows() {
        if gtk4::init().is_err() {
            eprintln!("skipped: no display");
            return;
        }
        let mut cfg = AppConfig {
            asr_profiles: vec![server("a"), server("b")],
            quick_profiles: vec!["a".to_string(), "b".to_string()],
            ..AppConfig::default()
        };
        cfg.select_profile("a").unwrap();
        let open = |cfg: &AppConfig| {
            let page = GtkBox::new(gtk4::Orientation::Vertical, 0);
            build(&page, &page, cfg)
        };

        // Nothing touched, while the shortcut switched to b behind the window.
        let page = open(&cfg);
        let mut next = cfg.clone();
        next.select_profile("b").unwrap();
        page.save(&mut next, &cfg.model_path);
        assert_eq!(next.profile, "b");
        assert_eq!(next.quick_profiles, ["a", "b"]);
        assert_eq!(next.asr_profiles[0].server(), cfg.asr_profiles[0].server());

        // Chosen and renamed.
        let page = open(&cfg);
        page.picker.set_selected(1);
        page.rows[1].name.set_text("Work");
        let mut next = cfg.clone();
        page.save(&mut next, &cfg.model_path);
        assert_eq!(
            (next.profile.as_str(), next.stt.url.as_str()),
            ("Work", "http://b")
        );
        assert_eq!(next.quick_profiles, ["a", "Work"]);

        // A new one, last in the list.
        let page = open(&cfg);
        let new = page.rows.len() - 1;
        page.picker.set_selected(new as u32);
        let mut next = cfg.clone();
        page.save(&mut next, &cfg.model_path);
        assert_eq!(next.profile, "My server");
        assert!(next.asr_profiles.iter().any(|p| p.name == "a"));

        // The one in use, removed: nothing leaves the computer any more.
        let page = open(&cfg);
        page.rows[0].remove.as_ref().unwrap().set_active(true);
        let mut next = cfg.clone();
        page.save(&mut next, &cfg.model_path);
        assert_eq!(next.stt.provider, SttProvider::Local);
        assert!(next.asr_profiles.iter().all(|p| p.name != "a"));
    }
}
