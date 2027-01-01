//! Unified Settings → Models page: curated Speech & Cleanup cards with identical
//! Local vs Cloud/Server toggles, inline verified downloads, and Pin (★) quick-switch.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use gtk4::prelude::*;
use gtk4::{
    gio, glib, Align, Box as GtkBox, Button, DropDown, Entry, Expander, Label, Orientation,
    ProgressBar, ToggleButton,
};
use paratype_inject::download::download_verified;
use paratype_inject::{
    clean_hypotheses_with_http_fail_open, CleanupMode, FlowBackend, FlowConfig, SttConfig,
    SttProvider,
};

use crate::config::{
    discover_flow_models, find_model_in_dirs, models_dir, AppConfig, AsrProfile, ProfileEdit,
};
use crate::model_catalog::{
    cleanup_verdict, CleanupCatalogItem, DownloadSpec, SpeechCatalogItem, CLEANUP_CATALOG,
    SPEECH_CATALOG,
};
use crate::server_rows::{self, Server, ServerRows};
use crate::settings::{card, entry_row, make_group, note, row};

const LANG_CHOICES: &[(&str, &str)] = &[
    ("auto", "Automatic (model default)"),
    ("en", "English (en)"),
    ("da", "Danish (da)"),
    ("de", "German (de)"),
    ("sv", "Swedish (sv)"),
    ("no", "Norwegian (no)"),
    ("fr", "French (fr)"),
    ("es", "Spanish (es)"),
    ("nl", "Dutch (nl)"),
    ("it", "Italian (it)"),
    ("pt", "Portuguese (pt)"),
    ("pl", "Polish (pl)"),
    ("fi", "Finnish (fi)"),
];

fn custom_lang_index() -> u32 {
    LANG_CHOICES.len() as u32
}

fn language_dropdown_index(code: &str) -> u32 {
    let trimmed = code.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return 0;
    }
    LANG_CHOICES
        .iter()
        .position(|(c, _)| c.eq_ignore_ascii_case(trimmed))
        .map_or_else(custom_lang_index, |i| i as u32)
}

fn language_code_for_index(idx: u32, custom: &str) -> String {
    if let Some((code, _)) = LANG_CHOICES.get(idx as usize) {
        (*code).to_string()
    } else {
        let t = custom.trim();
        if t.is_empty() {
            "auto".to_string()
        } else {
            t.to_string()
        }
    }
}

fn style_description(mode: CleanupMode) -> &'static str {
    match mode {
        CleanupMode::Off => "Types exactly what speech recognition heard, with no cleanup.",
        CleanupMode::Clean => {
            "Punctuation, no fillers, and only the final version when you correct yourself."
        }
        CleanupMode::Concise => "Same as Clean, and trims wordy phrasing.",
        CleanupMode::Code => "Preserves commands, file paths, symbols, and identifiers.",
    }
}

fn format_bytes_mb(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / (1024.0 * 1024.0))
}

/// Decides whether the Cleanup toggle opens on Cloud / Server (`true`) or On this computer.
pub(crate) fn initial_cleanup_is_cloud(cfg: &AppConfig) -> bool {
    match cfg.flow.backend {
        FlowBackend::Http => true,
        FlowBackend::InProcess => false,
        FlowBackend::Auto => {
            let local_exists = Path::new(&cfg.flow_model_path).is_file();
            let default_url = FlowConfig::default().endpoint;
            let custom_server = (!cfg.flow.endpoint.trim().is_empty()
                && cfg.flow.endpoint.trim() != default_url)
                || !cfg.flow.api_key.trim().is_empty()
                || !cfg.flow.api_key_env.trim().is_empty();
            !local_exists && custom_server
        }
    }
}

enum DlMsg {
    Progress { done: u64, total: Option<u64> },
    Done(Result<PathBuf, String>),
}

struct DownloadWidgets {
    dl_btn: Button,
    cancel_btn: Button,
    progress: ProgressBar,
    status: Label,
}

fn wire_download(
    spec: DownloadSpec,
    dest: PathBuf,
    widgets: DownloadWidgets,
    on_installed: impl Fn(PathBuf) + 'static,
) {
    let cancel_slot: Rc<RefCell<Option<Arc<AtomicBool>>>> = Rc::new(RefCell::new(None));
    let on_installed = Rc::new(on_installed);

    {
        let cancel_slot = Rc::clone(&cancel_slot);
        let cancel_btn = widgets.cancel_btn.clone();
        widgets.cancel_btn.connect_clicked(move |_| {
            if let Some(flag) = cancel_slot.borrow().as_ref() {
                flag.store(true, Ordering::Relaxed);
            }
            cancel_btn.set_sensitive(false);
        });
    }

    let dl_btn = widgets.dl_btn.clone();
    let cancel_btn = widgets.cancel_btn.clone();
    let progress = widgets.progress.clone();
    let status = widgets.status.clone();
    widgets.dl_btn.connect_clicked(move |_| {
        let cancel = Arc::new(AtomicBool::new(false));
        *cancel_slot.borrow_mut() = Some(Arc::clone(&cancel));

        dl_btn.set_visible(false);
        cancel_btn.set_visible(true);
        cancel_btn.set_sensitive(true);
        progress.set_visible(true);
        progress.set_fraction(0.0);
        status.set_visible(true);
        status.set_text("Starting download…");

        let (tx, rx) = mpsc::channel::<DlMsg>();
        let url = spec.url();
        let dest_c = dest.clone();
        let sha = spec.sha256;
        gio::spawn_blocking(move || {
            let res = download_verified(&url, &dest_c, sha, &cancel, |done, total| {
                let _ = tx.send(DlMsg::Progress { done, total });
            });
            let _ = tx.send(DlMsg::Done(res));
        });

        let dl_btn = dl_btn.clone();
        let cancel_btn = cancel_btn.clone();
        let progress = progress.clone();
        let status = status.clone();
        let cancel_slot = Rc::clone(&cancel_slot);
        let on_installed = Rc::clone(&on_installed);

        glib::timeout_add_local(Duration::from_millis(100), move || {
            let mut finished = None;
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    DlMsg::Progress { done, total } => {
                        if let Some(total) = total.filter(|t| *t > 0) {
                            let frac = (done as f64 / total as f64).clamp(0.0, 1.0);
                            progress.set_fraction(frac);
                            if done >= total {
                                status.set_text("Verifying SHA-256…");
                            } else {
                                status.set_text(&format!(
                                    "{} / {} · {:.0}%",
                                    format_bytes_mb(done),
                                    format_bytes_mb(total),
                                    frac * 100.0
                                ));
                            }
                        } else {
                            progress.pulse();
                            status.set_text(&format!("{} downloaded…", format_bytes_mb(done)));
                        }
                    }
                    DlMsg::Done(res) => finished = Some(res),
                }
            }
            if let Some(res) = finished {
                *cancel_slot.borrow_mut() = None;
                cancel_btn.set_visible(false);
                progress.set_visible(false);
                match res {
                    Ok(path) => {
                        status.set_visible(false);
                        on_installed(path);
                    }
                    Err(err) => {
                        dl_btn.set_visible(true);
                        status.set_text(&err);
                    }
                }
                return glib::ControlFlow::Break;
            }
            glib::ControlFlow::Continue
        });
    });
}

struct ModelCardRow {
    frame: GtkBox,
    action_btn: Button,
    pin_btn: Option<ToggleButton>,
}

struct CardSpec<'a> {
    title: &'a str,
    badge: Option<&'a str>,
    meta: &'a str,
    installed: bool,
    with_pin: bool,
    pinned: bool,
    download: Option<DownloadSpec>,
    dest: PathBuf,
}

fn make_model_card(
    parent: &GtkBox,
    spec: CardSpec<'_>,
    on_select: impl Fn() + 'static,
    on_downloaded: impl Fn(PathBuf) + 'static,
) -> ModelCardRow {
    let CardSpec {
        title,
        badge,
        meta,
        installed,
        with_pin,
        pinned,
        download,
        dest,
    } = spec;
    let frame = GtkBox::new(Orientation::Vertical, 6);
    frame.add_css_class("paratype-model-card");

    let top = GtkBox::new(Orientation::Horizontal, 10);
    let info = GtkBox::new(Orientation::Vertical, 2);
    info.set_hexpand(true);

    let title_row = GtkBox::new(Orientation::Horizontal, 8);
    let title_lbl = Label::new(Some(title));
    title_lbl.add_css_class("paratype-model-title");
    title_lbl.set_halign(Align::Start);
    title_row.append(&title_lbl);
    if let Some(b) = badge {
        let chip = Label::new(Some(b));
        chip.add_css_class("paratype-badge");
        chip.set_valign(Align::Center);
        title_row.append(&chip);
    }
    info.append(&title_row);

    let meta_lbl = Label::new(Some(meta));
    meta_lbl.add_css_class("paratype-model-meta");
    meta_lbl.set_halign(Align::Start);
    meta_lbl.set_wrap(true);
    meta_lbl.set_xalign(0.0);
    info.append(&meta_lbl);
    top.append(&info);

    let controls = GtkBox::new(Orientation::Horizontal, 6);
    controls.set_valign(Align::Center);

    let pin_btn = with_pin.then(|| {
        let btn = ToggleButton::with_label(if pinned { "★" } else { "☆" });
        btn.add_css_class("paratype-pin-btn");
        btn.set_active(pinned);
        btn.set_tooltip_text(Some(
            "Pin for quick switching on the floating bar (or `paratype profile next`).",
        ));
        btn.connect_toggled(|b| b.set_label(if b.is_active() { "★" } else { "☆" }));
        btn.set_visible(installed);
        controls.append(&btn);
        btn
    });

    let action_btn = Button::with_label("Use");
    action_btn.add_css_class("paratype-icon-btn");
    action_btn.set_visible(installed);
    {
        let on_select = Rc::new(on_select);
        action_btn.connect_clicked(move |_| on_select());
    }
    controls.append(&action_btn);

    let dl_btn = Button::with_label("Download");
    dl_btn.add_css_class("paratype-icon-btn");
    dl_btn.set_visible(!installed && download.is_some());
    controls.append(&dl_btn);

    let cancel_btn = Button::with_label("Cancel");
    cancel_btn.add_css_class("paratype-icon-btn");
    cancel_btn.set_visible(false);
    controls.append(&cancel_btn);

    top.append(&controls);
    frame.append(&top);

    let progress = ProgressBar::new();
    progress.set_visible(false);
    frame.append(&progress);

    let status = Label::new(None);
    status.add_css_class("paratype-note");
    status.set_halign(Align::Start);
    status.set_wrap(true);
    status.set_visible(false);
    frame.append(&status);

    if let Some(spec) = download {
        let action_c = action_btn.clone();
        let pin_c = pin_btn.clone();
        wire_download(
            spec,
            dest,
            DownloadWidgets {
                dl_btn,
                cancel_btn,
                progress,
                status,
            },
            move |path| {
                if let Some(ref p) = pin_c {
                    p.set_visible(true);
                }
                action_c.set_visible(true);
                on_downloaded(path);
            },
        );
    }

    parent.append(&frame);
    ModelCardRow {
        frame,
        action_btn,
        pin_btn,
    }
}

fn segmented_pair(parent: &GtkBox, left: &str, right: &str, right_active: bool) -> ToggleButton {
    let seg = GtkBox::new(Orientation::Horizontal, 0);
    seg.add_css_class("paratype-segmented");
    seg.set_halign(Align::Start);

    let local_btn = ToggleButton::with_label(left);
    local_btn.add_css_class("paratype-seg-btn");
    local_btn.set_active(!right_active);

    let cloud_btn = ToggleButton::with_label(right);
    cloud_btn.add_css_class("paratype-seg-btn");
    cloud_btn.set_group(Some(&local_btn));
    cloud_btn.set_active(right_active);

    seg.append(&local_btn);
    seg.append(&cloud_btn);
    parent.append(&seg);
    cloud_btn
}

fn local_speech_row_state(card: &ModelCardRow, selected: bool) {
    if selected {
        card.frame.add_css_class("chosen");
        card.action_btn.set_label("Active");
        card.action_btn.add_css_class("paratype-primary");
    } else {
        card.frame.remove_css_class("chosen");
        card.action_btn.set_label("Use");
        card.action_btn.remove_css_class("paratype-primary");
    }
}

struct LocalSpeechEntry {
    /// Profile name from config (empty if newly downloaded/not yet in config).
    was_name: String,
    profile_name: String,
    path: Rc<RefCell<Option<PathBuf>>>,
    language: Rc<RefCell<String>>,
    card: ModelCardRow,
}

struct ServerSpeechEntry {
    /// Empty for the "+ New server" draft entry.
    was: AsrProfile,
    name: Entry,
    language: Entry,
    server: Rc<ServerRows>,
    pin_btn: ToggleButton,
    removed: Rc<Cell<bool>>,
    group: GtkBox,
}

struct LocalCleanupEntry {
    path: Rc<RefCell<Option<PathBuf>>>,
}

pub struct ModelsPage {
    speech_cloud_btn: ToggleButton,
    speech_start_cloud: bool,
    speech_start_key: Option<String>,
    speech_selected_local: Rc<RefCell<Option<usize>>>,
    speech_selected_server: Rc<RefCell<Option<usize>>>,
    speech_local_rows: Vec<LocalSpeechEntry>,
    speech_server_rows: Vec<ServerSpeechEntry>,
    speech_custom_file: Entry,
    speech_lang_dd: DropDown,
    speech_lang_custom: Entry,

    cleanup_mode: Rc<Cell<CleanupMode>>,
    cleanup_cloud_btn: ToggleButton,
    cleanup_selected_local: Rc<RefCell<Option<usize>>>,
    cleanup_local_rows: Vec<LocalCleanupEntry>,
    cleanup_custom_file: Entry,
    cleanup_server: Rc<ServerRows>,
}

fn speech_meta(item: &SpeechCatalogItem) -> String {
    format!("{} · {}", item.summary, item.size_label)
}

fn cleanup_meta(item: &CleanupCatalogItem) -> String {
    format!("{} · {}", item.summary, item.size_label)
}

fn resolve_speech_path(cfg: &AppConfig, item: &SpeechCatalogItem, base: &Path) -> Option<PathBuf> {
    for fname in item.all_filenames() {
        if let Some(p) = cfg
            .asr_profiles
            .iter()
            .filter(|p| p.server().is_none())
            .find(|p| {
                Path::new(&p.model_path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    == Some(fname)
                    && Path::new(&p.model_path).is_file()
            })
        {
            return Some(PathBuf::from(&p.model_path));
        }
        if let Some(p) = find_model_in_dirs(base, fname) {
            return Some(p);
        }
    }
    None
}

fn resolve_cleanup_path(
    item: &CleanupCatalogItem,
    discovered: &[(String, String)],
    base: &Path,
) -> Option<PathBuf> {
    if let Some(p) = find_model_in_dirs(base, item.filename) {
        return Some(p);
    }
    discovered
        .iter()
        .find(|(_, p)| {
            Path::new(p)
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with(item.match_prefix))
        })
        .map(|(_, p)| PathBuf::from(p))
}

pub fn build(page: &GtkBox, cfg: &AppConfig) -> ModelsPage {
    let base_models = models_dir();

    // =========================================================================
    // CARD 1: SPEECH (Voice -> Text)
    // =========================================================================
    let speech_card = card(page, "Speech (Voice → Text)");
    let active_prof = cfg.asr_profiles.get(cfg.active_profile);
    let speech_start_cloud =
        active_prof.is_some_and(|p| p.server().is_some()) || cfg.stt.provider == SttProvider::Api;
    let speech_start_key = active_prof.map(|p| p.name.clone());

    let speech_cloud_btn = segmented_pair(
        &speech_card,
        "On this computer",
        "Cloud / Server",
        speech_start_cloud,
    );

    let speech_local_group = make_group(&speech_card);
    let speech_cloud_group = make_group(&speech_card);
    speech_local_group.set_visible(!speech_start_cloud);
    speech_cloud_group.set_visible(speech_start_cloud);
    {
        let lg = speech_local_group.clone();
        let cg = speech_cloud_group.clone();
        speech_cloud_btn.connect_toggled(move |b| {
            let cloud = b.is_active();
            lg.set_visible(!cloud);
            cg.set_visible(cloud);
        });
    }

    // --- Speech: Local cards ---
    let speech_featured_box = GtkBox::new(Orientation::Vertical, 8);
    speech_local_group.append(&speech_featured_box);

    // Language selector synced with the active local speech model
    let lang_strings: Vec<&str> = LANG_CHOICES
        .iter()
        .map(|(_, label)| *label)
        .chain(std::iter::once("Custom…"))
        .collect();
    let speech_lang_dd = DropDown::from_strings(&lang_strings);
    row(
        &speech_local_group,
        "Language",
        "Automatic lets the model detect the language. Pin a code if you mostly speak one language.",
        &speech_lang_dd,
    );
    let speech_lang_custom = entry_row(
        &speech_local_group,
        "Custom language code",
        "ISO code such as da, en, or sv.",
        "",
    );
    speech_lang_custom.set_visible(false);

    let speech_extra_expander = Expander::new(Some("More speech models & custom file"));
    speech_extra_expander.add_css_class("paratype-expander");
    let speech_extra_box = GtkBox::new(Orientation::Vertical, 8);
    speech_extra_box.set_margin_top(8);
    speech_extra_expander.set_child(Some(&speech_extra_box));
    speech_local_group.append(&speech_extra_expander);

    let speech_selected_local: Rc<RefCell<Option<usize>>> = Rc::new(RefCell::new(None));
    let speech_local_cards: Rc<RefCell<Vec<ModelCardRow>>> = Rc::new(RefCell::new(Vec::new()));
    let speech_local_langs: Rc<RefCell<Vec<Rc<RefCell<String>>>>> =
        Rc::new(RefCell::new(Vec::new()));
    let speech_custom_slot: Rc<RefCell<Option<Entry>>> = Rc::new(RefCell::new(None));
    let syncing_lang = Rc::new(Cell::new(false));

    let refresh_speech_selection = {
        let cards = Rc::clone(&speech_local_cards);
        let langs = Rc::clone(&speech_local_langs);
        let selected = Rc::clone(&speech_selected_local);
        let dd = speech_lang_dd.clone();
        let custom = speech_lang_custom.clone();
        let custom_file = Rc::clone(&speech_custom_slot);
        let syncing = Rc::clone(&syncing_lang);
        Rc::new(move |idx: Option<usize>| {
            *selected.borrow_mut() = idx;
            if idx.is_some() {
                if let Some(entry) = custom_file.borrow().as_ref() {
                    if !entry.text().is_empty() {
                        entry.set_text("");
                    }
                }
            }
            for (i, c) in cards.borrow().iter().enumerate() {
                local_speech_row_state(c, idx == Some(i));
            }
            if let Some(i) = idx {
                if let Some(l) = langs.borrow().get(i) {
                    let code = l.borrow().clone();
                    syncing.set(true);
                    let pos = language_dropdown_index(&code);
                    dd.set_selected(pos);
                    let is_custom = pos == custom_lang_index();
                    custom.set_visible(is_custom);
                    if is_custom {
                        custom.set_text(&code);
                    }
                    syncing.set(false);
                }
            }
        })
    };

    // Sync language edits back to the currently selected local speech row
    {
        let selected = Rc::clone(&speech_selected_local);
        let langs = Rc::clone(&speech_local_langs);
        let custom = speech_lang_custom.clone();
        let syncing = Rc::clone(&syncing_lang);
        speech_lang_dd.connect_selected_notify(move |dd| {
            let pos = dd.selected();
            custom.set_visible(pos == custom_lang_index());
            if syncing.get() {
                return;
            }
            if let Some(i) = *selected.borrow() {
                if let Some(l) = langs.borrow().get(i) {
                    let code = language_code_for_index(pos, &custom.text());
                    *l.borrow_mut() = code;
                }
            }
        });
    }
    {
        let selected = Rc::clone(&speech_selected_local);
        let langs = Rc::clone(&speech_local_langs);
        let dd = speech_lang_dd.clone();
        let syncing = Rc::clone(&syncing_lang);
        speech_lang_custom.connect_changed(move |entry| {
            if syncing.get() {
                return;
            }
            if dd.selected() == custom_lang_index() {
                if let Some(i) = *selected.borrow() {
                    if let Some(l) = langs.borrow().get(i) {
                        *l.borrow_mut() = language_code_for_index(dd.selected(), &entry.text());
                    }
                }
            }
        });
    }

    let mut speech_local_rows = Vec::new();
    let mut matched_profile_names = std::collections::HashSet::new();
    let mut initial_local_idx: Option<usize> = None;
    let mut expand_speech_extra = false;

    for item in SPEECH_CATALOG {
        let resolved = resolve_speech_path(cfg, item, &base_models);
        let installed = resolved.is_some();
        if !item.featured && !installed && item.download.is_none() {
            continue;
        }
        let matching_prof = resolved.as_ref().and_then(|rp| {
            let rp_name = rp.file_name().and_then(|s| s.to_str());
            cfg.asr_profiles.iter().find(|p| {
                p.server().is_none()
                    && (Path::new(&p.model_path) == rp.as_path()
                        || (rp_name.is_some()
                            && Path::new(&p.model_path)
                                .file_name()
                                .and_then(|s| s.to_str())
                                == rp_name))
            })
        });
        let was_name = matching_prof.map(|p| p.name.clone()).unwrap_or_default();
        let profile_name = if was_name.is_empty() {
            item.profile_name.to_string()
        } else {
            was_name.clone()
        };
        if !was_name.is_empty() {
            matched_profile_names.insert(was_name.clone());
        }
        let pinned = !was_name.is_empty() && cfg.quick_profiles.contains(&was_name);
        let lang_val = matching_prof
            .map(|p| {
                if (p.language.is_empty() || p.language == "auto")
                    && !cfg.language.is_empty()
                    && cfg.language != "auto"
                {
                    cfg.language.clone()
                } else {
                    p.language.clone()
                }
            })
            .unwrap_or_else(|| item.language.to_string());
        let lang_rc = Rc::new(RefCell::new(lang_val));
        let path_rc = Rc::new(RefCell::new(resolved));

        let idx = speech_local_rows.len();
        let is_active = !speech_start_cloud
            && matching_prof.is_some_and(|p| speech_start_key.as_deref() == Some(p.name.as_str()));
        if is_active {
            initial_local_idx = Some(idx);
            if !item.featured {
                expand_speech_extra = true;
            }
        }

        let target_box = if item.featured {
            &speech_featured_box
        } else {
            &speech_extra_box
        };
        let refresh_sel = Rc::clone(&refresh_speech_selection);
        let refresh_dl = Rc::clone(&refresh_speech_selection);
        let path_dl = Rc::clone(&path_rc);
        let meta = speech_meta(item);
        let card_row = make_model_card(
            target_box,
            CardSpec {
                title: item.title,
                badge: item.badge,
                meta: &meta,
                installed,
                with_pin: true,
                pinned,
                download: item.download,
                dest: base_models.join(item.filename),
            },
            move || refresh_sel(Some(idx)),
            move |new_path| {
                *path_dl.borrow_mut() = Some(new_path);
                refresh_dl(Some(idx));
            },
        );
        speech_local_cards.borrow_mut().push(ModelCardRow {
            frame: card_row.frame.clone(),
            action_btn: card_row.action_btn.clone(),
            pin_btn: card_row.pin_btn.clone(),
        });
        speech_local_langs.borrow_mut().push(Rc::clone(&lang_rc));
        speech_local_rows.push(LocalSpeechEntry {
            was_name,
            profile_name,
            path: path_rc,
            language: lang_rc,
            card: card_row,
        });
    }

    // Any custom/unlisted local speech profiles already in config.toml
    for prof in cfg
        .asr_profiles
        .iter()
        .filter(|p| p.server().is_none() && !matched_profile_names.contains(&p.name))
    {
        let idx = speech_local_rows.len();
        let is_active =
            !speech_start_cloud && speech_start_key.as_deref() == Some(prof.name.as_str());
        if is_active {
            initial_local_idx = Some(idx);
            expand_speech_extra = true;
        }
        let path_rc = Rc::new(RefCell::new(Some(PathBuf::from(&prof.model_path))));
        let lang_rc = Rc::new(RefCell::new(prof.language.clone()));
        let pinned = cfg.quick_profiles.contains(&prof.name);
        let refresh_sel = Rc::clone(&refresh_speech_selection);
        let card_row = make_model_card(
            &speech_extra_box,
            CardSpec {
                title: &prof.name,
                badge: Some("Custom"),
                meta: &prof.model_path,
                installed: true,
                with_pin: true,
                pinned,
                download: None,
                dest: PathBuf::from(&prof.model_path),
            },
            move || refresh_sel(Some(idx)),
            |_| {},
        );
        speech_local_cards.borrow_mut().push(ModelCardRow {
            frame: card_row.frame.clone(),
            action_btn: card_row.action_btn.clone(),
            pin_btn: card_row.pin_btn.clone(),
        });
        speech_local_langs.borrow_mut().push(Rc::clone(&lang_rc));
        speech_local_rows.push(LocalSpeechEntry {
            was_name: prof.name.clone(),
            profile_name: prof.name.clone(),
            path: path_rc,
            language: lang_rc,
            card: card_row,
        });
    }

    let speech_custom_file = entry_row(
        &speech_extra_box,
        "Custom speech model file",
        "Optional path to a local GGML/GGUF speech model file outside the catalog.",
        if initial_local_idx.is_none() && !speech_start_cloud {
            &cfg.model_path
        } else {
            ""
        },
    );
    speech_extra_expander.set_expanded(expand_speech_extra);
    refresh_speech_selection(initial_local_idx);
    *speech_custom_slot.borrow_mut() = Some(speech_custom_file.clone());

    // --- Speech: Cloud / Server view ---
    let mut server_profiles: Vec<AsrProfile> = cfg
        .asr_profiles
        .iter()
        .filter(|p| p.server().is_some())
        .cloned()
        .collect();
    let draft_server = AsrProfile {
        name: String::new(),
        model_path: String::new(),
        language: "auto".to_string(),
        stt: Some(SttConfig {
            provider: SttProvider::Api,
            ..SttConfig::default()
        }),
    };
    server_profiles.push(draft_server);

    let mut srv_labels: Vec<String> = server_profiles
        .iter()
        .map(|p| {
            if p.name.is_empty() {
                "+ New server".to_string()
            } else {
                p.name.clone()
            }
        })
        .collect();
    if srv_labels.is_empty() {
        srv_labels.push("+ New server".to_string());
    }
    let srv_label_refs: Vec<&str> = srv_labels.iter().map(String::as_str).collect();
    let srv_picker = DropDown::from_strings(&srv_label_refs);
    let srv_start_idx = server_profiles
        .iter()
        .position(|p| !p.name.is_empty() && speech_start_key.as_deref() == Some(p.name.as_str()))
        .unwrap_or(0);
    srv_picker.set_selected(srv_start_idx as u32);
    row(
        &speech_cloud_group,
        "Server profile",
        "Choose a saved speech server, or select '+ New server' to add one.",
        &srv_picker,
    );

    let speech_selected_server = Rc::new(RefCell::new(Some(srv_start_idx)));
    let mut speech_server_rows = Vec::new();
    for (i, was) in server_profiles.into_iter().enumerate() {
        let group = make_group(&speech_cloud_group);
        group.set_visible(i == srv_start_idx);

        let top_bar = GtkBox::new(Orientation::Horizontal, 8);
        top_bar.set_halign(Align::End);
        let pinned = !was.name.is_empty() && cfg.quick_profiles.contains(&was.name);
        let pin_btn = ToggleButton::with_label(if pinned { "★ Pinned" } else { "☆ Pin" });
        pin_btn.add_css_class("paratype-pin-btn");
        pin_btn.set_active(pinned);
        pin_btn.set_tooltip_text(Some("Include this server in the quick-switch bar."));
        pin_btn.connect_toggled(|b| {
            b.set_label(if b.is_active() {
                "★ Pinned"
            } else {
                "☆ Pin"
            });
        });
        top_bar.append(&pin_btn);

        let removed = Rc::new(Cell::new(false));
        if !was.name.is_empty() {
            let rm_btn = Button::with_label("Remove server");
            rm_btn.add_css_class("paratype-icon-btn");
            let rm_flag = Rc::clone(&removed);
            let grp = group.clone();
            rm_btn.connect_clicked(move |b| {
                let now_removed = !rm_flag.get();
                rm_flag.set(now_removed);
                b.set_label(if now_removed {
                    "Undo remove"
                } else {
                    "Remove server"
                });
                grp.set_opacity(if now_removed { 0.55 } else { 1.0 });
            });
            top_bar.append(&rm_btn);
        }
        group.append(&top_bar);

        let name = entry_row(
            &group,
            "Name",
            "Shown on the floating bar when pinned or active.",
            &was.name,
        );
        let language = entry_row(
            &group,
            "Language",
            "auto, or a code such as da or en. Some servers need a code.",
            &was.language,
        );
        let saved_srv = was
            .server()
            .map(|stt| Server {
                url: stt.url.clone(),
                model: stt.model.clone(),
                key: stt.api_key.clone(),
                key_env: stt.api_key_env.clone(),
            })
            .unwrap_or_default();
        let on_preset = {
            let n = name.clone();
            let l = language.clone();
            Rc::new(move |pname: &str, plang: &str| {
                n.set_text(pname);
                l.set_text(plang);
            })
        };
        let server = server_rows::build_with_presets(&group, saved_srv, true, Some(on_preset));
        speech_server_rows.push(ServerSpeechEntry {
            was,
            name,
            language,
            server,
            pin_btn,
            removed,
            group,
        });
    }
    {
        let groups: Vec<GtkBox> = speech_server_rows.iter().map(|r| r.group.clone()).collect();
        let sel = Rc::clone(&speech_selected_server);
        srv_picker.connect_selected_notify(move |dd| {
            let idx = dd.selected() as usize;
            *sel.borrow_mut() = Some(idx);
            for (i, g) in groups.iter().enumerate() {
                g.set_visible(i == idx);
            }
        });
    }
    note(
        &speech_cloud_group,
        "When Cloud / Server is active, every recording is sent to the server above.",
    );

    // =========================================================================
    // CARD 2: CLEANUP (Optional Polish)
    // =========================================================================
    let cleanup_card = card(page, "Cleanup (Optional Polish)");
    let cleanup_mode = Rc::new(Cell::new(cfg.flow.mode));

    let style_seg = GtkBox::new(Orientation::Horizontal, 0);
    style_seg.add_css_class("paratype-segmented");
    style_seg.set_halign(Align::Start);
    cleanup_card.append(&style_seg);
    let style_desc = note(&cleanup_card, style_description(cfg.flow.mode));

    let cleanup_body = make_group(&cleanup_card);
    cleanup_body.set_visible(cfg.flow.mode != CleanupMode::Off);

    let style_items = [
        (CleanupMode::Off, "Off"),
        (CleanupMode::Clean, "Clean"),
        (CleanupMode::Concise, "Concise"),
        (CleanupMode::Code, "Code"),
    ];
    let mut first_style_btn: Option<ToggleButton> = None;
    for (mode_val, label) in style_items {
        let btn = ToggleButton::with_label(label);
        btn.add_css_class("paratype-seg-btn");
        if let Some(ref g) = first_style_btn {
            btn.set_group(Some(g));
        } else {
            first_style_btn = Some(btn.clone());
        }
        btn.set_active(cfg.flow.mode == mode_val);
        let cm = Rc::clone(&cleanup_mode);
        let desc = style_desc.clone();
        let body = cleanup_body.clone();
        btn.connect_toggled(move |b| {
            if b.is_active() {
                cm.set(mode_val);
                desc.set_text(style_description(mode_val));
                body.set_visible(mode_val != CleanupMode::Off);
            }
        });
        style_seg.append(&btn);
    }

    let cleanup_start_cloud = initial_cleanup_is_cloud(cfg);
    let cleanup_cloud_btn = segmented_pair(
        &cleanup_body,
        "On this computer",
        "Cloud / Server",
        cleanup_start_cloud,
    );
    let cleanup_local_group = make_group(&cleanup_body);
    let cleanup_cloud_group = make_group(&cleanup_body);
    cleanup_local_group.set_visible(!cleanup_start_cloud);
    cleanup_cloud_group.set_visible(cleanup_start_cloud);
    {
        let lg = cleanup_local_group.clone();
        let cg = cleanup_cloud_group.clone();
        cleanup_cloud_btn.connect_toggled(move |b| {
            let cloud = b.is_active();
            lg.set_visible(!cloud);
            cg.set_visible(cloud);
        });
    }

    // --- Cleanup: Local cards (quality-ordered) ---
    let cleanup_featured_box = GtkBox::new(Orientation::Vertical, 8);
    cleanup_local_group.append(&cleanup_featured_box);

    let cleanup_extra_expander = Expander::new(Some("More cleanup models & custom file"));
    cleanup_extra_expander.add_css_class("paratype-expander");
    let cleanup_extra_box = GtkBox::new(Orientation::Vertical, 8);
    cleanup_extra_box.set_margin_top(8);
    cleanup_extra_expander.set_child(Some(&cleanup_extra_box));
    cleanup_local_group.append(&cleanup_extra_expander);

    let discovered_cleanup = discover_flow_models();
    let cleanup_selected_local: Rc<RefCell<Option<usize>>> = Rc::new(RefCell::new(None));
    let cleanup_local_cards: Rc<RefCell<Vec<ModelCardRow>>> = Rc::new(RefCell::new(Vec::new()));

    let cleanup_custom_slot: Rc<RefCell<Option<Entry>>> = Rc::new(RefCell::new(None));
    let refresh_cleanup_selection = {
        let cards = Rc::clone(&cleanup_local_cards);
        let selected = Rc::clone(&cleanup_selected_local);
        let custom_file = Rc::clone(&cleanup_custom_slot);
        Rc::new(move |idx: Option<usize>| {
            *selected.borrow_mut() = idx;
            if idx.is_some() {
                if let Some(entry) = custom_file.borrow().as_ref() {
                    if !entry.text().is_empty() {
                        entry.set_text("");
                    }
                }
            }
            for (i, c) in cards.borrow().iter().enumerate() {
                local_speech_row_state(c, idx == Some(i));
            }
        })
    };

    let mut cleanup_local_rows = Vec::new();
    let mut matched_cleanup_paths = std::collections::HashSet::new();
    let mut initial_cleanup_idx: Option<usize> = None;
    let mut expand_cleanup_extra = false;

    for item in CLEANUP_CATALOG {
        let resolved = resolve_cleanup_path(item, &discovered_cleanup, &base_models);
        let installed = resolved.is_some();
        if !item.featured && !installed && item.download.is_none() {
            continue;
        }
        if let Some(ref p) = resolved {
            matched_cleanup_paths.insert(p.to_string_lossy().into_owned());
        }
        let path_rc = Rc::new(RefCell::new(resolved.clone()));
        let idx = cleanup_local_rows.len();
        let is_active = resolved
            .as_ref()
            .is_some_and(|p| p.to_string_lossy() == cfg.flow_model_path);
        if is_active {
            initial_cleanup_idx = Some(idx);
            if !item.featured {
                expand_cleanup_extra = true;
            }
        }
        let target_box = if item.featured {
            &cleanup_featured_box
        } else {
            &cleanup_extra_box
        };
        let refresh_sel = Rc::clone(&refresh_cleanup_selection);
        let refresh_dl = Rc::clone(&refresh_cleanup_selection);
        let path_dl = Rc::clone(&path_rc);
        let meta = cleanup_meta(item);
        let card_row = make_model_card(
            target_box,
            CardSpec {
                title: item.title,
                badge: item.badge,
                meta: &meta,
                installed,
                with_pin: false,
                pinned: false,
                download: item.download,
                dest: base_models.join(item.filename),
            },
            move || refresh_sel(Some(idx)),
            move |new_path| {
                *path_dl.borrow_mut() = Some(new_path);
                refresh_dl(Some(idx));
            },
        );
        cleanup_local_cards.borrow_mut().push(card_row);
        cleanup_local_rows.push(LocalCleanupEntry { path: path_rc });
    }

    // Any other discovered cleanup GGUF files on disk
    for (label, path) in discovered_cleanup {
        if matched_cleanup_paths.contains(&path) {
            continue;
        }
        let idx = cleanup_local_rows.len();
        let is_active = path == cfg.flow_model_path;
        if is_active {
            initial_cleanup_idx = Some(idx);
            expand_cleanup_extra = true;
        }
        let verdict = cleanup_verdict(&path);
        let meta = if verdict.is_empty() {
            path.clone()
        } else {
            verdict.to_string()
        };
        let path_rc = Rc::new(RefCell::new(Some(PathBuf::from(&path))));
        let refresh_sel = Rc::clone(&refresh_cleanup_selection);
        let card_row = make_model_card(
            &cleanup_extra_box,
            CardSpec {
                title: &label,
                badge: Some("Local"),
                meta: &meta,
                installed: true,
                with_pin: false,
                pinned: false,
                download: None,
                dest: PathBuf::from(&path),
            },
            move || refresh_sel(Some(idx)),
            |_| {},
        );
        cleanup_local_cards.borrow_mut().push(card_row);
        cleanup_local_rows.push(LocalCleanupEntry { path: path_rc });
    }

    let cleanup_custom_file = entry_row(
        &cleanup_extra_box,
        "Custom cleanup model file",
        "Optional path to a local GGUF cleanup model outside the catalog.",
        if initial_cleanup_idx.is_none() {
            &cfg.flow_model_path
        } else {
            ""
        },
    );
    cleanup_extra_expander.set_expanded(expand_cleanup_extra);
    refresh_cleanup_selection(initial_cleanup_idx);
    *cleanup_custom_slot.borrow_mut() = Some(cleanup_custom_file.clone());

    // --- Cleanup: Cloud / Server view ---
    let cleanup_server = server_rows::build(
        &cleanup_cloud_group,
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
    test.set_halign(Align::End);
    test.set_tooltip_text(Some("Sends one made-up sentence to the server above."));
    cleanup_cloud_group.append(&test);
    let test_result = note(&cleanup_cloud_group, "");
    {
        let test_result = test_result.clone();
        cleanup_server.on_change(move || test_result.set_text(""));
    }
    {
        let (server, flow_cfg) = (Rc::clone(&cleanup_server), cfg.flow.clone());
        test.connect_clicked(move |test| {
            let mut trial = flow_cfg.clone();
            server.read().put_in(&mut trial);
            trial.mode = CleanupMode::Clean;
            trial.fast_path_bypass = false;
            test.set_sensitive(false);
            test_result.set_text("Sending…");
            let (test, result) = (test.clone(), test_result.clone());
            glib::spawn_future_local(async move {
                let said = "um so let's meet at three no wait four";
                let done = gio::spawn_blocking(move || {
                    clean_hypotheses_with_http_fail_open(&trial, &[said], &[])
                })
                .await;
                test.set_sensitive(true);
                result.set_text(&match done {
                    Ok(out) if out.cleaned => format!(
                        "\u{201c}{said}\u{201d} became \u{201c}{}\u{201d} in {:.0} ms.",
                        out.text, out.elapsed_ms
                    ),
                    Ok(out) => format!(
                        "It did not work: {}.",
                        out.fallback_reason.unwrap_or_default()
                    ),
                    Err(_) => "Something went wrong.".to_string(),
                });
            });
        });
    }

    ModelsPage {
        speech_cloud_btn,
        speech_start_cloud,
        speech_start_key,
        speech_selected_local,
        speech_selected_server,
        speech_local_rows,
        speech_server_rows,
        speech_custom_file,
        speech_lang_dd,
        speech_lang_custom,
        cleanup_mode,
        cleanup_cloud_btn,
        cleanup_selected_local,
        cleanup_local_rows,
        cleanup_custom_file,
        cleanup_server,
    }
}

impl ModelsPage {
    pub fn save(&self, next: &mut AppConfig) {
        let mut edits = Vec::new();
        let mut kept_count = 0usize;
        let mut chosen_edit_idx: Option<usize> = None;
        let mut chosen_name: Option<String> = None;
        let mut chosen_local_lang: Option<String> = None;
        let speech_now_cloud = self.speech_cloud_btn.is_active();
        let sel_local = *self.speech_selected_local.borrow();
        let sel_server = *self.speech_selected_server.borrow();

        // 1. Local speech profiles (only installed or already-existing ones)
        for (i, entry) in self.speech_local_rows.iter().enumerate() {
            let Some(path) = entry.path.borrow().clone() else {
                continue;
            };
            let is_selected = !speech_now_cloud && sel_local == Some(i);
            let pinned = entry
                .card
                .pin_btn
                .as_ref()
                .is_some_and(ToggleButton::is_active);
            let lang = if is_selected {
                language_code_for_index(
                    self.speech_lang_dd.selected(),
                    &self.speech_lang_custom.text(),
                )
            } else {
                entry.language.borrow().clone()
            };
            let prof = AsrProfile {
                name: entry.profile_name.clone(),
                model_path: path.to_string_lossy().into_owned(),
                language: lang.clone(),
                stt: None,
            };
            if is_selected {
                chosen_edit_idx = Some(kept_count);
                chosen_name = Some(prof.name.clone());
                chosen_local_lang = Some(lang);
            }
            kept_count += 1;
            edits.push(ProfileEdit {
                was: entry.was_name.clone(),
                now: Some(prof),
                quick: pinned,
            });
        }

        // 2. Server speech profiles
        for (i, entry) in self.speech_server_rows.iter().enumerate() {
            let known = !entry.was.name.is_empty();
            let is_selected = speech_now_cloud && sel_server == Some(i);
            let removed = entry.removed.get();
            if !known && !is_selected {
                continue;
            }
            if removed {
                edits.push(ProfileEdit {
                    was: entry.was.name.clone(),
                    now: None,
                    quick: false,
                });
                continue;
            }
            let srv = entry.server.read();
            if !known && srv.url.trim().is_empty() && srv.model.trim().is_empty() {
                continue;
            }
            let language = entry.language.text().trim().to_string();
            let name = entry.name.text().trim().to_string();
            let prof = AsrProfile {
                name: if name.is_empty() && !known {
                    "My server".to_string()
                } else {
                    name
                },
                model_path: String::new(),
                language: if language.is_empty() {
                    "auto".to_string()
                } else {
                    language
                },
                stt: Some(SttConfig {
                    provider: SttProvider::Api,
                    url: srv.url,
                    model: srv.model,
                    api_key: srv.key,
                    api_key_env: srv.key_env,
                    ..entry.was.stt.clone().unwrap_or_default()
                }),
            };
            if is_selected {
                chosen_edit_idx = Some(kept_count);
                chosen_name = Some(prof.name.clone());
            }
            kept_count += 1;
            edits.push(ProfileEdit {
                was: entry.was.name.clone(),
                now: Some(prof),
                quick: entry.pin_btn.is_active(),
            });
        }

        // Determine if user changed which speech profile is active
        let touched_mode = speech_now_cloud != self.speech_start_cloud;
        let touched_choice = chosen_name.as_deref() != self.speech_start_key.as_deref();
        let old_file = next.model_path.clone();
        let assigned_names = next.edit_profiles(edits);
        if (touched_mode || touched_choice) && chosen_edit_idx.is_some() {
            if let Some(name) = chosen_edit_idx.and_then(|idx| assigned_names.get(idx)) {
                let _ = next.select_profile(name);
            }
        }

        let custom_speech = self.speech_custom_file.text().trim().to_string();
        if !speech_now_cloud
            && !custom_speech.is_empty()
            && custom_speech != old_file
            && Path::new(&custom_speech).is_file()
        {
            next.use_file(&custom_speech);
        }

        // Keep top-level language aligned with the selected local profile rather than clobbering it
        if !speech_now_cloud {
            if let Some(lang) = chosen_local_lang {
                next.language = lang;
            }
        }
        next.ensure_discovered_profiles();

        // 3. Cleanup settings
        next.flow.mode = self.cleanup_mode.get();
        next.flow.backend = if self.cleanup_cloud_btn.is_active() {
            FlowBackend::Http
        } else {
            FlowBackend::InProcess
        };
        let custom_cleanup = self.cleanup_custom_file.text().trim().to_string();
        if !custom_cleanup.is_empty() && Path::new(&custom_cleanup).is_file() {
            next.flow_model_path = custom_cleanup;
        } else if let Some(idx) = *self.cleanup_selected_local.borrow() {
            if let Some(row) = self.cleanup_local_rows.get(idx) {
                if let Some(p) = row.path.borrow().as_ref() {
                    next.flow_model_path = p.to_string_lossy().into_owned();
                }
            }
        } else if !custom_cleanup.is_empty() {
            next.flow_model_path = custom_cleanup;
        }
        self.cleanup_server.read().put_in(&mut next.flow);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_mapping_roundtrips() {
        assert_eq!(language_dropdown_index("auto"), 0);
        assert_eq!(language_dropdown_index(""), 0);
        assert_eq!(language_dropdown_index("da"), 2);
        assert_eq!(language_dropdown_index("EN"), 1);
        assert_eq!(language_dropdown_index("ja"), custom_lang_index());

        assert_eq!(language_code_for_index(0, ""), "auto");
        assert_eq!(language_code_for_index(2, ""), "da");
        assert_eq!(language_code_for_index(custom_lang_index(), "ja"), "ja");
        assert_eq!(language_code_for_index(custom_lang_index(), " "), "auto");
    }

    #[test]
    fn initial_cleanup_backend_heuristic() {
        let mut cfg = AppConfig {
            flow_model_path: "/nonexistent/model.gguf".to_string(),
            ..AppConfig::default()
        };
        assert!(!initial_cleanup_is_cloud(&cfg));

        cfg.flow.backend = FlowBackend::Http;
        assert!(initial_cleanup_is_cloud(&cfg));

        cfg.flow.backend = FlowBackend::InProcess;
        cfg.flow.endpoint = "https://api.openai.com/v1".to_string();
        assert!(!initial_cleanup_is_cloud(&cfg));

        cfg.flow.backend = FlowBackend::Auto;
        assert!(initial_cleanup_is_cloud(&cfg));
    }

    #[test]
    fn format_bytes_mb_formats_cleanly() {
        assert_eq!(format_bytes_mb(0), "0 MB");
        assert_eq!(format_bytes_mb(10 * 1024 * 1024), "10 MB");
    }
}
