use std::fs;
use std::io::{ErrorKind, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use paratype_audio::BluetoothHfpProfile;
use paratype_hotkey::HotkeyBinding;
use paratype_inject::{AppRule, FlowConfig, FlowVerifyMode, PromptSet, SttConfig, SttProvider};
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PillPosition {
    #[default]
    Bottom,
    Top,
    Floating,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreviewStyle {
    /// The HUD theme's own preview font.
    #[default]
    Theme,
    Editorial,
    Terminal,
    Typewriter,
    Caption,
    Off,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreviewSize {
    Compact,
    #[default]
    Standard,
    Large,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrProfile {
    pub name: String,
    /// The local model. Not used when `stt` names a server, but always written: versions
    /// before server profiles refuse a settings file without it.
    #[serde(default)]
    pub model_path: String,
    #[serde(default = "default_auto_lang")]
    pub language: String,
    /// A server instead of a local model. Counts only with `provider = "api"`, so a
    /// half-written profile never sends audio anywhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stt: Option<SttConfig>,
}

/// What Settings did to one profile.
pub struct ProfileEdit {
    /// Its name before; empty for a new one.
    pub was: String,
    /// `None` removes it.
    pub now: Option<AsrProfile>,
    /// Among the ones the bar and the shortcut switch between.
    pub quick: bool,
}

impl AsrProfile {
    /// The server this profile sends audio to; none for a local model.
    pub fn server(&self) -> Option<&SttConfig> {
        self.stt
            .as_ref()
            .filter(|stt| stt.provider == SttProvider::Api)
    }
}

fn default_auto_lang() -> String {
    "auto".to_string()
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct LegacyLarynx {
    pub enabled: bool,
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub model_path: String,
    pub asr_profiles: Vec<AsrProfile>,
    /// Name of the chosen profile. Choosing one fills in `model_path` and `stt`, which
    /// the rest of the app reads. Empty: those two decide, as before profiles had names.
    pub profile: String,
    /// Names the bar and `paratype profile next` switch between. Fewer than two: no
    /// quick switching.
    pub quick_profiles: Vec<String>,
    /// Where the chosen profile is in the list. Worked out, not a setting.
    pub active_profile: usize,
    pub flow_model_path: String,
    pub language: String,
    pub preferred_languages: Vec<String>,
    pub audio_device: String,
    pub bluetooth_keep_warm: bool,
    pub bluetooth_hfp_profile: BluetoothHfpProfile,
    pub bluetooth_idle_secs: u64,
    /// Models leave memory after this long without a dictation, and load again when
    /// the next one starts. 0 = never.
    pub unload_after_mins: u64,
    pub whisper_beam_size: u8,
    pub whisper_temp_inc: f32,
    /// Pause music and video while recording, and continue them afterwards.
    pub pause_media: bool,
    pub sound_cues: bool,
    pub preserve_clipboard: bool,
    pub min_audio_secs: f32,
    /// A recording stops by itself after this long (stuck key, forgotten toggle).
    /// 0 = no limit.
    pub max_record_secs: u32,
    pub min_peak_rms: f32,
    pub theme: ThemeMode,
    /// HUD theme id: a file stem under `themes/`.
    pub hud_theme: String,
    pub pill_position: PillPosition,
    pub live_preview: bool,
    pub preview_style: PreviewStyle,
    pub preview_size: PreviewSize,
    pub preview_prefix: String,
    pub status_timeout_secs: u64,
    pub append_trailing_space: bool,
    /// Keep audio and transcripts locally for debugging. Off unless asked for.
    pub save_recordings: bool,
    /// Opt-in lightweight local JSONL history (separate from WAV recordings).
    pub save_history: bool,
    pub history_max_entries: usize,
    pub baseline_typing_wpm: u16,
    pub hotkey: HotkeyBinding,
    pub rewrite_hotkey: HotkeyBinding,
    pub repaste_hotkey: HotkeyBinding,
    pub flow: FlowConfig,
    /// Optional post-cleanup round-trip verifier (`off` | `diff` | `restt`).
    pub flow_verify: FlowVerifyMode,
    /// Opt-in per-app context rules that adjust cleanup style or profile by active window.
    pub app_context_enabled: bool,
    pub app_rules: Vec<AppRule>,
    pub local_api: crate::local_api::LocalApiConfig,
    pub stt: SttConfig,
    /// Pre-release name of the `[stt]` table; read once, never written.
    #[serde(skip_serializing)]
    pub larynx: Option<LegacyLarynx>,
}

fn default_bt_idle_secs() -> u64 {
    60
}

fn default_whisper_beam_size() -> u8 {
    1
}

fn default_whisper_temp_inc() -> f32 {
    0.0
}

fn default_status_timeout_secs() -> u64 {
    10
}

fn default_flow_model_path() -> String {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("paratype/models/Qwen3.5-4B-Q4_K_M.gguf")
        .to_string_lossy()
        .into_owned()
}

fn default_rewrite_hotkey() -> HotkeyBinding {
    HotkeyBinding {
        keys: vec![
            "KEY_LEFTALT".to_string(),
            "KEY_LEFTSHIFT".to_string(),
            "KEY_LEFTMETA".to_string(),
        ],
        mode: paratype_hotkey::HotkeyMode::Hold,
        tap_threshold_ms: 350,
    }
}

fn default_repaste_hotkey() -> HotkeyBinding {
    HotkeyBinding {
        keys: vec![
            "KEY_LEFTCTRL".to_string(),
            "KEY_LEFTALT".to_string(),
            "KEY_V".to_string(),
        ],
        mode: paratype_hotkey::HotkeyMode::Toggle,
        tap_threshold_ms: 350,
    }
}

impl Default for AppConfig {
    fn default() -> Self {
        let model_default = dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from(".cache"))
            .join("paratype/models/parakeet-tdt-0.6b-v3-Q8_0.gguf");
        Self {
            model_path: model_default.to_string_lossy().into_owned(),
            asr_profiles: Vec::new(),
            profile: String::new(),
            quick_profiles: Vec::new(),
            active_profile: 0,
            flow_model_path: default_flow_model_path(),
            language: "auto".to_string(),
            preferred_languages: Vec::new(),
            audio_device: String::new(),
            bluetooth_keep_warm: true,
            bluetooth_hfp_profile: BluetoothHfpProfile::default(),
            bluetooth_idle_secs: default_bt_idle_secs(),
            unload_after_mins: 10,
            whisper_beam_size: default_whisper_beam_size(),
            whisper_temp_inc: default_whisper_temp_inc(),
            pause_media: true,
            sound_cues: false,
            preserve_clipboard: true,
            min_audio_secs: 0.25,
            max_record_secs: 300,
            min_peak_rms: 0.004,
            theme: ThemeMode::Dark,
            hud_theme: crate::theme::DEFAULT_THEME.to_string(),
            pill_position: PillPosition::Bottom,
            live_preview: true,
            preview_style: PreviewStyle::Theme,
            preview_size: PreviewSize::Standard,
            preview_prefix: String::new(),
            status_timeout_secs: default_status_timeout_secs(),
            append_trailing_space: false,
            save_recordings: false,
            save_history: false,
            history_max_entries: 500,
            baseline_typing_wpm: 45,
            hotkey: HotkeyBinding::default(),
            rewrite_hotkey: default_rewrite_hotkey(),
            repaste_hotkey: default_repaste_hotkey(),
            flow: FlowConfig::default(),
            flow_verify: FlowVerifyMode::Off,
            app_context_enabled: false,
            app_rules: Vec::new(),
            local_api: crate::local_api::LocalApiConfig::default(),
            stt: SttConfig::default(),
            larynx: None,
        }
    }
}

impl AppConfig {
    /// Applies a matching per-app rule to a cloned config for a single dictation job.
    /// Remote speech profiles are switched ONLY when already explicitly ticked in `quick_profiles`.
    pub fn with_app_rule(&self, rule: &AppRule) -> AppConfig {
        let mut next = self.clone();
        if let Some(mode) = rule.flow_mode {
            next.flow.mode = mode;
        }
        if !rule.prompt_note.trim().is_empty() {
            next.flow.prompt_note = rule.prompt_note.clone();
        }
        if let Some(profile_name) = rule
            .profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(target) = self.asr_profiles.iter().find(|p| p.name == profile_name) {
                let remote_approved = target.server().is_none()
                    || self.quick_profiles.iter().any(|q| q == profile_name);
                if remote_approved {
                    let _ = next.select_profile(profile_name);
                } else {
                    eprintln!(
                        "[paratype] app_context refused unapproved remote profile {profile_name:?}"
                    );
                }
            }
        }
        next
    }

    /// Makes the named profile the active one.
    pub fn select_profile(&mut self, name: &str) -> Result<(), String> {
        let Some(idx) = self.asr_profiles.iter().position(|p| p.name == name) else {
            let names: Vec<&str> = self.asr_profiles.iter().map(|p| p.name.as_str()).collect();
            return Err(format!(
                "no speech profile named {name:?}; there is: {}",
                names.join(", ")
            ));
        };
        let chosen = &self.asr_profiles[idx];
        match chosen.server() {
            Some(server) => self.stt = server.clone(),
            None => {
                self.stt.provider = SttProvider::Local;
                self.model_path = chosen.model_path.clone();
            }
        }
        self.profile = name.to_string();
        self.active_profile = idx;
        Ok(())
    }

    /// Uses a model file on this computer, whatever the settings say.
    pub fn use_file(&mut self, path: &str) {
        self.model_path = path.to_string();
        self.stt.provider = SttProvider::Local;
        let known = self
            .asr_profiles
            .iter()
            .position(|p| p.server().is_none() && p.model_path == path);
        self.profile = known.map_or_else(String::new, |i| self.asr_profiles[i].name.clone());
        self.active_profile = known.unwrap_or(self.asr_profiles.len());
    }

    /// After `model_path`, `stt` or `language` was edited directly: keeps the active
    /// profile in step, or lets go of it when the edit points somewhere else.
    pub fn follow_edits(&mut self, before: &AppConfig) {
        let api = self.stt.provider == SttProvider::Api;
        let active = self.asr_profiles.get_mut(before.active_profile);
        if let Some(active) = active.filter(|p| p.name == before.profile) {
            if self.language != before.language {
                active.language = self.language.clone();
            }
            if api && active.server().is_some() {
                active.stt = Some(self.stt.clone());
            }
        }
        let moved = self.stt.provider != before.stt.provider
            || (!api && self.model_path != before.model_path);
        if moved && self.profile == before.profile {
            self.profile.clear();
        }
    }

    /// The quick-switch profile after `from`; none when there is nothing to switch to.
    pub fn next_profile(&self, from: &str) -> Option<&str> {
        let quick: Vec<&str> = self
            .asr_profiles
            .iter()
            .map(|p| p.name.as_str())
            .filter(|name| self.quick_profiles.iter().any(|q| q == name))
            .collect();
        if quick.len() < 2 {
            return None;
        }
        let next = quick.iter().position(|n| *n == from).map_or(0, |i| i + 1);
        Some(quick[next % quick.len()])
    }

    /// Replaces the profile list with an edited one. The active profile stays active
    /// under a new name; if it was removed, a local model takes over.
    /// Returns the deduplicated name assigned to each edit that had `now: Some(_)`.
    pub fn edit_profiles(&mut self, edits: Vec<ProfileEdit>) -> Vec<String> {
        let active = std::mem::take(&mut self.profile);
        self.asr_profiles.clear();
        self.quick_profiles.clear();
        let mut assigned = Vec::new();
        for edit in edits {
            let Some(mut now) = edit.now else { continue };
            let wanted = match now.name.trim() {
                "" if edit.was.is_empty() => "My server",
                "" => &edit.was,
                name => name,
            };
            now.name = self.free_name(wanted);
            if edit.quick {
                self.quick_profiles.push(now.name.clone());
            }
            if !active.is_empty() && edit.was == active {
                self.profile = now.name.clone();
            }
            assigned.push(now.name.clone());
            self.asr_profiles.push(now);
        }
        let name = self.profile.clone();
        if name.is_empty() || self.select_profile(&name).is_err() {
            self.stt.provider = SttProvider::Local;
        }
        assigned
    }

    /// The active profile's place in the list, if the list has it.
    fn find_active(&self) -> Option<usize> {
        let api = self.stt.provider == SttProvider::Api;
        let same = |p: &AsrProfile| match p.server() {
            Some(server) => api && server.url == self.stt.url && server.model == self.stt.model,
            None => !api && p.model_path == self.model_path,
        };
        self.asr_profiles
            .iter()
            .position(|p| p.name == self.profile && same(p))
            .or_else(|| self.asr_profiles.iter().position(same))
    }

    /// `wanted`, or `wanted 2` and so on when that name is taken.
    fn free_name(&self, wanted: &str) -> String {
        let taken = |name: &str| self.asr_profiles.iter().any(|p| p.name == name);
        if !taken(wanted) {
            return wanted.to_string();
        }
        (2..)
            .map(|n| format!("{wanted} {n}"))
            .find(|name| !taken(name))
            .unwrap_or_default()
    }
}

pub fn models_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("paratype/models")
}

/// Returns `base`, common subfolders (`speech`, `cleanup`, `flow`), and any other direct child
/// directories of `base`, deduplicated in deterministic order.
pub fn models_search_dirs(base: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![base.to_path_buf()];
    for name in ["speech", "cleanup", "flow"] {
        let sub = base.join(name);
        if sub.is_dir() {
            dirs.push(sub);
        }
    }
    if let Ok(entries) = fs::read_dir(base) {
        let mut extra: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir() && !dirs.contains(p))
            .collect();
        extra.sort();
        dirs.extend(extra);
    }
    dirs
}

/// Finds `filename` in `base` or any direct subfolder of `base`.
pub fn find_model_in_dirs(base: &Path, filename: &str) -> Option<PathBuf> {
    models_search_dirs(base)
        .into_iter()
        .map(|d| d.join(filename))
        .find(|p| p.is_file())
}

impl AppConfig {
    pub fn ensure_discovered_profiles(&mut self) {
        self.ensure_discovered_profiles_in(&models_dir());
    }

    pub(crate) fn ensure_discovered_profiles_in(&mut self, models_dir: &Path) {
        let known = [
            ("EU·Parakeet", "parakeet-tdt-0.6b-v3-Q8_0.gguf", "auto"),
            (
                "EN·Parakeet-EOU",
                "parakeet_realtime_eou_120m-v1-Q8_0.gguf",
                "en",
            ),
            ("EN·Parakeet-EOU", "parakeet-realtime-eou-120m.gguf", "en"),
            ("EU·Redux", "parakeet-redux-Q8_0.gguf", "auto"),
            ("EN+DA·EddaTurbo", "ggml-edda-turbo-en-da-q5_0.bin", "auto"),
            (
                "EN+DA·EddaTurbo K5",
                "ggml-edda-turbo-en-da-q5_k.bin",
                "auto",
            ),
            (
                "EN+DA·EddaTurbo K4",
                "ggml-edda-turbo-en-da-q4_k.bin",
                "auto",
            ),
            (
                "EN+DA·EddaTurbo Q8",
                "ggml-edda-turbo-en-da-q8_0.bin",
                "auto",
            ),
            ("DA·Pianissimo", "pianissimo-da-Q8_0.gguf", "da"),
            ("DA·Edda", "ggml-edda-v0.2-q5_0.bin", "da"),
            ("DA·Edda Q8", "ggml-edda-v0.2-q8_0.bin", "da"),
            ("DA·Ekko (experimental)", "ekko-v1-tiny-q5_0.gguf", "da"),
            ("Multi·Whisper", "ggml-large-v3-turbo-q5_0.bin", "auto"),
            ("Multi·Whisper Q8", "ggml-large-v3-turbo-q8_0.bin", "auto"),
        ];

        // Drop stale auto-added entries whose files were removed, keeping custom paths if still active
        self.asr_profiles
            .retain(|p| p.server().is_some() || Path::new(&p.model_path).exists());

        let active_fname = Path::new(&self.model_path)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|_| Path::new(&self.model_path).is_file())
            .map(str::to_string);

        for (name, filename, lang) in known {
            // Prefer the user's explicit model_path if it already points to this filename
            // (for example inside models/speech/<filename>).
            let found = if active_fname.as_deref() == Some(filename) {
                Some(PathBuf::from(&self.model_path))
            } else {
                find_model_in_dirs(models_dir, filename)
            };
            if let Some(p) = found {
                let p_str = p.to_string_lossy().into_owned();
                let same_file = |x: &AsrProfile| {
                    x.model_path == p_str
                        || (x.server().is_none()
                            && Path::new(&x.model_path)
                                .file_name()
                                .and_then(|s| s.to_str())
                                == Some(filename))
                };
                if let Some(existing) = self.asr_profiles.iter_mut().find(|x| same_file(x)) {
                    // Follows a release that renames a model. Our names have a "·";
                    // a name someone chose is theirs.
                    if existing.name.contains('·') && existing.name != name {
                        for used in self.quick_profiles.iter_mut().chain([&mut self.profile]) {
                            if *used == existing.name {
                                *used = name.to_string();
                            }
                        }
                        existing.name = name.to_string();
                    }
                    if existing.model_path != p_str && active_fname.as_deref() == Some(filename) {
                        existing.model_path = p_str;
                    }
                } else {
                    let unique = self.free_name(name);
                    self.asr_profiles.push(AsrProfile {
                        name: unique,
                        model_path: p_str,
                        language: lang.to_string(),
                        stt: None,
                    });
                }
            }
        }

        if !self.model_path.trim().is_empty()
            && Path::new(&self.model_path).exists()
            && !self
                .asr_profiles
                .iter()
                .any(|x| x.model_path == self.model_path)
        {
            let fname = Path::new(&self.model_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Custom")
                .to_string();
            let name = self.free_name(&fname);
            self.asr_profiles.push(AsrProfile {
                name,
                model_path: self.model_path.clone(),
                language: self.language.clone(),
                stt: None,
            });
        }

        // A server set up in `[stt]`, before profiles could hold one.
        if self.stt.provider == SttProvider::Api && self.find_active().is_none() {
            let name = self.free_name("My server");
            self.asr_profiles.push(AsrProfile {
                name,
                model_path: String::new(),
                language: self.language.clone(),
                stt: Some(self.stt.clone()),
            });
        }

        // The chosen file is gone: another local model, never a server.
        let active = self
            .find_active()
            .or_else(|| self.asr_profiles.iter().position(|p| p.server().is_none()));
        // Past the end means none, so a server profile is not taken for the active one.
        self.active_profile = active.unwrap_or(self.asr_profiles.len());
        self.profile = String::new();
        if let Some(idx) = active {
            let chosen = &self.asr_profiles[idx];
            self.profile = chosen.name.clone();
            if chosen.server().is_none() {
                self.model_path = chosen.model_path.clone();
            }
        }
    }

    pub fn active_profile_label(&self) -> String {
        if let Some(p) = self.asr_profiles.get(self.active_profile) {
            return p.name.clone();
        }
        Path::new(&self.model_path)
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| {
                if s.contains("edda-turbo") {
                    "EN+DA·EddaTurbo".to_string()
                } else if s.contains("edda") {
                    "DA·Edda".to_string()
                } else if s.contains("pianissimo-da") {
                    "DA·Pianissimo".to_string()
                } else if s.contains("ekko") {
                    "DA·Ekko".to_string()
                } else if s.contains("parakeet") {
                    "EU·Parakeet".to_string()
                } else {
                    "ASR".to_string()
                }
            })
            .unwrap_or_else(|| "ASR".to_string())
    }

    pub fn effective_asr_language(&self) -> Option<&str> {
        // The profile first: "English" must not run as Danish.
        if let Some(prof) = self.asr_profiles.get(self.active_profile) {
            let p_lang = prof.language.trim();
            if !p_lang.is_empty() && !p_lang.eq_ignore_ascii_case("auto") {
                return Some(p_lang);
            }
        }
        let explicit = self.language.trim();
        if !explicit.is_empty() && !explicit.eq_ignore_ascii_case("auto") {
            return Some(explicit);
        }
        if self.preferred_languages.len() == 1 {
            let single = self.preferred_languages[0].trim();
            if !single.is_empty() && !single.eq_ignore_ascii_case("auto") {
                return Some(single);
            }
        }
        None
    }
}

/// Whether a file in the models folder is for cleanup. Speech models live there too.
fn is_cleanup_model(file: &str) -> bool {
    let speech = [
        "parakeet",
        "pianissimo",
        "ekko",
        "whisper",
        "edda",
        "mmproj",
        "dflash",
        "ggml-",
    ];
    let file = file.to_ascii_lowercase();
    file.ends_with(".gguf") && !speech.iter().any(|name| file.contains(name))
}

pub fn discover_flow_models() -> Vec<(String, String)> {
    discover_flow_models_in(&models_dir())
}

pub(crate) fn discover_flow_models_in(base: &Path) -> Vec<(String, String)> {
    let mut found: Vec<(String, String, String)> = Vec::new();
    let mut seen_names = std::collections::HashSet::new();
    for dir in models_search_dirs(base) {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !is_cleanup_model(fname) {
                continue;
            }
            if !seen_names.insert(fname.to_string()) {
                continue;
            }
            let mib = entry
                .metadata()
                .map(|m| m.len() / (1024 * 1024))
                .unwrap_or(0);
            let stem = fname.strip_suffix(".gguf").unwrap_or(fname);
            found.push((
                fname.to_string(),
                format!("{stem} ({mib} MiB)"),
                path.to_string_lossy().into_owned(),
            ));
        }
    }
    found.sort_by(|a, b| {
        crate::model_catalog::cleanup_rank(&a.0)
            .cmp(&crate::model_catalog::cleanup_rank(&b.0))
            .then_with(|| a.0.cmp(&b.0))
    });
    found
        .into_iter()
        .map(|(_, label, path)| (label, path))
        .collect()
}

pub fn config_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from(".config"))
        .join("paratype/config.toml")
}

pub fn prompts_path() -> PathBuf {
    config_path().with_file_name("prompts.toml")
}

pub fn flair_css_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from(".config"))
        .join("paratype/flair.css")
}

impl AppConfig {
    fn migrate_legacy(mut self) -> Self {
        if let Some(old) = self.larynx.take().filter(|o| o.enabled) {
            let base = SttConfig::default();
            self.stt = SttConfig {
                provider: SttProvider::Api,
                url: old.endpoint,
                api_key: old.api_key,
                model: old.model,
                timeout_ms: old.timeout_ms.max(1000),
                ..base
            };
        }
        self
    }
}

/// Loads the config. A file that does not parse is moved aside (never
/// overwritten) and described in the returned warning.
pub fn load(path: &Path) -> (AppConfig, Option<String>) {
    let (mut cfg, warning) = load_settings(path);
    let (prompts, problem) = PromptSet::load(&path.with_file_name("prompts.toml"));
    cfg.flow.prompts = prompts;
    (cfg, warning.or(problem))
}

fn load_settings(path: &Path) -> (AppConfig, Option<String>) {
    let raw = match fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == ErrorKind::NotFound => return (AppConfig::default(), None),
        Err(err) => {
            return (
                AppConfig::default(),
                Some(format!("config unreadable: {err}")),
            )
        }
    };
    match toml::from_str::<AppConfig>(&raw) {
        Ok(cfg) => {
            let mut cfg = cfg.migrate_legacy();
            let name = cfg.profile.clone();
            let warning = match name.is_empty() {
                true => None,
                false => cfg.select_profile(&name).err(),
            };
            if warning.is_some() {
                // Unclear which engine was meant, so nothing may leave the computer.
                cfg.stt.provider = SttProvider::Local;
                cfg.profile.clear();
            }
            (cfg, warning)
        }
        Err(err) => {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let aside = path.with_extension(format!("toml.bad-{stamp}"));
            let kept = match fs::rename(path, &aside) {
                Ok(()) => format!("kept as {}", aside.display()),
                Err(e) => format!("could not move it aside: {e}"),
            };
            let reason = err.message().to_string();
            (
                AppConfig::default(),
                Some(format!("config error: {reason} ({kept})")),
            )
        }
    }
}

/// Writes the config readable by the owner only; it can hold API keys.
pub fn save(path: &Path, cfg: &AppConfig) -> Result<(), String> {
    write_private(
        path,
        &toml::to_string_pretty(cfg).map_err(|e| e.to_string())?,
    )
}

/// Saves the prompts that differ from the defaults, and keeps the previous file as
/// `prompts.toml.bak`: someone may have written it by hand.
pub fn save_prompts(path: &Path, prompts: &PromptSet) -> Result<(), String> {
    if path.exists() {
        let old = fs::read_to_string(path).map_err(|e| e.to_string())?;
        write_private(&path.with_extension("toml.bak"), &old)?;
    }
    match prompts.overrides_toml() {
        Some(text) => write_private(path, &text),
        None if path.exists() => fs::remove_file(path).map_err(|e| e.to_string()),
        None => Ok(()),
    }
}

fn write_private(path: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    // Write beside the target and rename, so a crash cannot leave half a file.
    // A symlinked file (dotfiles) keeps its link.
    let target = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let temp = target.with_extension(format!("toml.tmp-{}", std::process::id()));
    let written = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)
        .and_then(|mut file| {
            file.write_all(text.as_bytes())?;
            file.sync_all()
        })
        .and_then(|()| fs::rename(&temp, &target));
    written.map_err(|e| {
        let _ = fs::remove_file(&temp);
        e.to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    #[test]
    fn default_config_uses_alt_super_and_loopback_flow() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.hotkey.keys, vec!["KEY_LEFTALT", "KEY_LEFTMETA"]);
        assert_eq!(cfg.flow.endpoint, "http://127.0.0.1:8080");
        assert!(cfg.preferred_languages.is_empty());
        assert_eq!(cfg.stt.provider, SttProvider::Local);
        assert!(cfg.effective_asr_language().is_none());
        assert!(cfg.preserve_clipboard);
        assert!(cfg.live_preview);
        assert_eq!(cfg.status_timeout_secs, 10);

        let single = AppConfig {
            preferred_languages: vec!["da".to_string()],
            ..cfg
        };
        assert_eq!(single.effective_asr_language(), Some("da"));
    }

    #[test]
    fn roundtrips_toml_cleanly() {
        let cfg = AppConfig {
            theme: ThemeMode::Light,
            pill_position: PillPosition::Floating,
            preview_style: PreviewStyle::Terminal,
            preview_size: PreviewSize::Large,
            preview_prefix: "» ".to_string(),
            status_timeout_secs: 6,
            append_trailing_space: true,
            language: "sv".to_string(),
            ..AppConfig::default()
        };
        let serialized = toml::to_string_pretty(&cfg).expect("serialize");
        let parsed: AppConfig = toml::from_str(&serialized).expect("deserialize");
        assert_eq!(parsed.theme, ThemeMode::Light);
        assert_eq!(parsed.pill_position, PillPosition::Floating);
        assert_eq!(parsed.preview_style, PreviewStyle::Terminal);
        assert_eq!(parsed.preview_size, PreviewSize::Large);
        assert_eq!(parsed.preview_prefix, "» ");
        assert_eq!(parsed.status_timeout_secs, 6);
        assert!(parsed.append_trailing_space);
        assert_eq!(parsed.language, "sv");
    }

    #[test]
    fn roundtrips_bluetooth_and_hyperparams_with_backwards_compat() {
        let mut cfg = AppConfig::default();
        assert_eq!(cfg.bluetooth_hfp_profile, BluetoothHfpProfile::Auto);
        assert_eq!(cfg.whisper_beam_size, 1);
        assert!((cfg.whisper_temp_inc - 0.0).abs() < 1e-6);
        assert_eq!(cfg.flow.max_tokens, 256);
        assert!(cfg.flow.dynamic_max_tokens);
        assert_eq!(cfg.flow.fast_path_max_words, 4);

        cfg.bluetooth_hfp_profile = BluetoothHfpProfile::Msbc;
        cfg.whisper_beam_size = 5;
        cfg.whisper_temp_inc = 0.2;
        cfg.flow.max_tokens = 192;
        cfg.flow.dynamic_max_tokens = false;
        cfg.flow.fast_path_max_words = 6;
        let toml_text = toml::to_string_pretty(&cfg).expect("serialize");
        let back: AppConfig = toml::from_str(&toml_text).expect("deserialize");
        assert_eq!(back.bluetooth_hfp_profile, BluetoothHfpProfile::Msbc);
        assert_eq!(back.whisper_beam_size, 5);
        assert!((back.whisper_temp_inc - 0.2).abs() < 1e-6);
        assert_eq!(back.flow.max_tokens, 192);
        assert!(!back.flow.dynamic_max_tokens);
        assert_eq!(back.flow.fast_path_max_words, 6);
        assert_eq!(back.flow_verify, FlowVerifyMode::Off);
    }

    #[test]
    fn flow_verify_roundtrips_and_rejects_invalid_values() {
        let cfg = AppConfig {
            flow_verify: FlowVerifyMode::Diff,
            ..AppConfig::default()
        };
        let toml_text = toml::to_string_pretty(&cfg).expect("serialize");
        let parsed: AppConfig = toml::from_str(&toml_text).expect("deserialize");
        assert_eq!(parsed.flow_verify, FlowVerifyMode::Diff);

        let path = scratch("verify-restt", "flow_verify = \"restt\"\n");
        let (loaded, warning) = load(&path);
        assert!(warning.is_none(), "{warning:?}");
        assert_eq!(loaded.flow_verify, FlowVerifyMode::Restt);
        assert!(toml::from_str::<AppConfig>("flow_verify = \"always\"\n").is_err());
    }

    fn scratch(name: &str, body: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("paratype-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("config.toml");
        fs::write(&path, body).expect("write");
        path
    }

    #[test]
    fn partial_file_keeps_its_values() {
        let path = scratch("partial", "language = \"sv\"\n[flow]\nmode = \"clean\"\n");
        let (cfg, warning) = load(&path);
        assert!(warning.is_none(), "{warning:?}");
        assert_eq!(cfg.language, "sv");
        assert_eq!(cfg.flow.endpoint, "http://127.0.0.1:8080");
        assert!(cfg.preserve_clipboard);
    }

    #[test]
    fn broken_file_is_moved_aside_not_overwritten() {
        let path = scratch("broken", "language = sv\n");
        let (_, warning) = load(&path);
        assert!(warning.expect("warning").contains("kept as"));
        assert!(!path.exists());
        let kept = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .flatten()
            .find(|e| e.file_name().to_string_lossy().contains("toml.bad-"))
            .expect("aside file");
        assert_eq!(fs::read_to_string(kept.path()).unwrap(), "language = sv\n");
    }

    #[test]
    fn save_replaces_the_file_in_one_step_and_keeps_a_symlink() {
        let real = scratch("symlink", "language = \"sv\"\n");
        let dir = real.parent().unwrap();
        let link = dir.join("link.toml");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let before = fs::metadata(&real).unwrap().ino();
        save(&link, &AppConfig::default()).expect("save");
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_ne!(
            fs::metadata(&real).unwrap().ino(),
            before,
            "rewritten in place"
        );
        assert_eq!(
            fs::read_dir(dir).unwrap().count(),
            2,
            "temp file left behind"
        );
    }

    const TWO: &str = r#"
language = "da"
profile = "English"
[[asr_profiles]]
name = "Dansk"
model_path = "/no/such/dansk.gguf"
language = "da"
[[asr_profiles]]
name = "English"
language = "en"
[asr_profiles.stt]
provider = "api"
url = "http://127.0.0.1:9"
model = "nano"
api_key = "sk-planted"
"#;

    #[test]
    fn a_server_profile_survives_a_restart_and_brings_its_language() {
        let path = scratch("two-profiles", TWO);
        for _ in 0..2 {
            let (mut cfg, warning) = load(&path);
            assert!(warning.is_none(), "{warning:?}");
            cfg.ensure_discovered_profiles();
            assert_eq!(cfg.profile, "English");
            assert_eq!(cfg.active_profile_label(), "English");
            assert_eq!(cfg.stt.provider, SttProvider::Api);
            assert_eq!(cfg.stt.model, "nano");
            assert_eq!(cfg.effective_asr_language(), Some("en"));
            save(&path, &cfg).expect("save");
        }
    }

    #[test]
    fn a_local_profile_never_leaves_the_computer() {
        let mut cfg: AppConfig = toml::from_str(TWO).unwrap();
        cfg.select_profile("English").unwrap();
        cfg.select_profile("Dansk").unwrap();
        assert_eq!(cfg.stt.provider, SttProvider::Local);
        assert_eq!(cfg.model_path, "/no/such/dansk.gguf");
        assert_eq!(cfg.effective_asr_language(), Some("da"));
        // Its file is missing, so it is dropped: still no server.
        cfg.ensure_discovered_profiles();
        assert_eq!(cfg.stt.provider, SttProvider::Local);
        assert_ne!(cfg.active_profile_label(), "English");

        cfg.select_profile("English").unwrap();
        cfg.use_file("/some/file.gguf");
        assert_eq!(cfg.stt.provider, SttProvider::Local);
        assert_eq!(cfg.effective_asr_language(), Some("da"));
    }

    #[test]
    fn an_unknown_or_half_written_profile_sends_nothing() {
        let unknown = "profile = \"Typo\"\n[stt]\nprovider = \"api\"\n";
        let (cfg, warning) = load(&scratch("typo", unknown));
        assert!(warning.expect("warning").contains("Typo"));
        assert_eq!(cfg.stt.provider, SttProvider::Local);

        let half = TWO.replace("provider = \"api\"\n", "");
        let (cfg, _) = load(&scratch("half", &half));
        assert_eq!(cfg.stt.provider, SttProvider::Local);
    }

    #[test]
    fn an_old_stt_table_becomes_a_profile_and_stays_active() {
        let old =
            "language = \"en\"\n[stt]\nprovider = \"api\"\nurl = \"http://h\"\nmodel = \"m\"\n";
        let path = scratch("old-stt", old);
        let (mut cfg, _) = load(&path);
        cfg.ensure_discovered_profiles();
        cfg.ensure_discovered_profiles();
        assert_eq!(cfg.profile, "My server");
        let servers = cfg.asr_profiles.iter().filter(|p| p.server().is_some());
        assert_eq!(servers.count(), 1);
        save(&path, &cfg).expect("save");
        // An older version reads only `[stt]`.
        let raw: toml::Value = toml::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(raw["stt"]["provider"].as_str(), Some("api"));
        assert_eq!(raw["stt"]["url"].as_str(), Some("http://h"));
        let profiles = raw["asr_profiles"].as_array().unwrap();
        assert!(profiles.iter().all(|p| p.get("model_path").is_some()));
    }

    #[test]
    fn speech_models_are_not_offered_for_cleanup() {
        assert!(is_cleanup_model("Qwen3.5-4B-Q4_K_M.gguf"));
        assert!(!is_cleanup_model("pianissimo-da-Q8_0.gguf"));
        assert!(!is_cleanup_model("parakeet-tdt-0.6b-v3-Q8_0.gguf"));
        assert!(!is_cleanup_model("ggml-edda-v0.2-q5_0.bin"));
    }

    #[test]
    fn next_goes_round_the_ticked_profiles_only() {
        let mut cfg: AppConfig = toml::from_str(TWO).unwrap();
        cfg.asr_profiles.push(AsrProfile {
            name: "Extra".to_string(),
            model_path: "/x".to_string(),
            language: "auto".to_string(),
            stt: None,
        });
        assert_eq!(cfg.next_profile("Dansk"), None);
        cfg.quick_profiles = vec!["English".into(), "Dansk".into(), "Gone".into()];
        assert_eq!(cfg.next_profile("Dansk"), Some("English"));
        assert_eq!(cfg.next_profile("English"), Some("Dansk"));
        assert_eq!(cfg.next_profile("Extra"), Some("Dansk"));
        cfg.quick_profiles = vec!["English".into(), "Gone".into()];
        assert_eq!(cfg.next_profile("Dansk"), None);
    }

    fn edits_of(cfg: &AppConfig) -> Vec<ProfileEdit> {
        let edit = |p: &AsrProfile| ProfileEdit {
            was: p.name.clone(),
            now: Some(p.clone()),
            quick: true,
        };
        cfg.asr_profiles.iter().map(edit).collect()
    }

    #[test]
    fn edited_profiles_keep_the_active_one() {
        let mut base: AppConfig = toml::from_str(TWO).unwrap();
        base.select_profile("English").unwrap();

        // Renamed onto a taken name, with a new address.
        let mut cfg = base.clone();
        let mut edits = edits_of(&cfg);
        let english = edits[1].now.as_mut().unwrap();
        english.name = "Dansk".to_string();
        english.stt.as_mut().unwrap().url = "http://new".to_string();
        cfg.edit_profiles(edits);
        assert_eq!(cfg.profile, "Dansk 2");
        assert_eq!(cfg.stt.url, "http://new");
        assert_eq!(cfg.quick_profiles, ["Dansk", "Dansk 2"]);

        let mut cfg = base.clone();
        let mut edits = edits_of(&cfg);
        edits[1].now = None;
        cfg.edit_profiles(edits);
        assert_eq!(cfg.stt.provider, SttProvider::Local);
        assert_eq!(cfg.asr_profiles.len(), 1);
    }

    #[test]
    fn direct_edits_keep_the_profile_in_step() {
        let mut before: AppConfig = toml::from_str(TWO).unwrap();
        before.select_profile("English").unwrap();

        let mut next = before.clone();
        next.stt.url = "http://other".to_string();
        next.language = "de".to_string();
        next.follow_edits(&before);
        next.ensure_discovered_profiles();
        assert_eq!(next.profile, "English");
        assert_eq!(next.stt.url, "http://other");
        assert_eq!(next.effective_asr_language(), Some("de"));

        let mut next = before.clone();
        next.stt.provider = SttProvider::Local;
        next.follow_edits(&before);
        next.ensure_discovered_profiles();
        assert_eq!(next.stt.provider, SttProvider::Local);
        assert_ne!(next.profile, "English");
        assert!(next.asr_profiles.iter().any(|p| p.name == "English"));
    }

    #[test]
    fn saved_file_is_private_and_legacy_larynx_migrates() {
        let path = scratch(
            "legacy",
            "[larynx]\nenabled = true\nendpoint = \"http://h\"\napi_key = \"k\"\nmodel = \"m\"\n",
        );
        let (cfg, _) = load(&path);
        assert_eq!(cfg.stt.provider, SttProvider::Api);
        assert_eq!(cfg.stt.url, "http://h");
        save(&path, &cfg).expect("save");
        let mode = fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        assert!(!fs::read_to_string(&path).unwrap().contains("larynx"));
    }

    #[test]
    fn app_rule_refuses_unapproved_remote_profile() {
        let mut cfg: AppConfig = toml::from_str(TWO).unwrap();
        cfg.select_profile("Dansk").unwrap();
        let rule = AppRule {
            name: "Try remote".to_string(),
            app_id: "*".to_string(),
            title: String::new(),
            flow_mode: Some(paratype_inject::CleanupMode::Code),
            profile: Some("English".to_string()),
            prompt_note: "Keep identifiers verbatim.".to_string(),
        };
        // Not in quick_profiles -> must NOT switch to remote server profile
        let blocked = cfg.with_app_rule(&rule);
        assert_eq!(blocked.stt.provider, SttProvider::Local);
        assert_eq!(blocked.flow.mode, paratype_inject::CleanupMode::Code);
        assert_eq!(blocked.flow.prompt_note, "Keep identifiers verbatim.");

        // Approved via quick_profiles -> allowed to switch
        cfg.quick_profiles = vec!["Dansk".into(), "English".into()];
        let allowed = cfg.with_app_rule(&rule);
        assert_eq!(allowed.stt.provider, SttProvider::Api);
        assert_eq!(allowed.profile, "English");
    }

    #[test]
    fn discovers_models_in_subfolders_and_orders_cleanup_by_quality() {
        let dir = std::env::temp_dir().join(format!("paratype-subfolders-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("speech")).unwrap();
        fs::create_dir_all(dir.join("cleanup")).unwrap();

        let da_path = dir.join("speech/pianissimo-da-Q8_0.gguf");
        fs::write(&da_path, b"stub").unwrap();
        fs::write(dir.join("Bonsai-8B-Q1_0.gguf"), b"stub").unwrap();
        fs::write(dir.join("cleanup/Qwen3.5-4B-Q4_K_M.gguf"), b"stub").unwrap();
        fs::write(dir.join("cleanup/Qwen3.5-9B-Q4_K_M.gguf"), b"stub").unwrap();
        // Duplicate in base should not double-list
        fs::write(dir.join("pianissimo-da-Q8_0.gguf"), b"stub").unwrap();

        let mut cfg = AppConfig {
            model_path: da_path.to_string_lossy().into_owned(),
            ..AppConfig::default()
        };
        cfg.ensure_discovered_profiles_in(&dir);
        let da_profiles: Vec<&AsrProfile> = cfg
            .asr_profiles
            .iter()
            .filter(|p| p.name == "DA·Pianissimo")
            .collect();
        assert_eq!(da_profiles.len(), 1);
        assert_eq!(da_profiles[0].model_path, da_path.to_string_lossy());

        let cleanup = discover_flow_models_in(&dir);
        let names: Vec<&str> = cleanup.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(names.len(), 3);
        assert!(names[0].starts_with("Qwen3.5-4B"), "{names:?}");
        assert!(names[1].starts_with("Qwen3.5-9B"), "{names:?}");
        assert!(names[2].starts_with("Bonsai-8B"), "{names:?}");

        let _ = fs::remove_dir_all(&dir);
    }
}
