use std::fs;
use std::io::{ErrorKind, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use paratype_audio::BluetoothHfpProfile;
use paratype_hotkey::HotkeyBinding;
use paratype_inject::{FlowConfig, FlowVerifyMode, PromptSet, SttConfig, SttProvider};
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
    pub model_path: String,
    #[serde(default = "default_auto_lang")]
    pub language: String,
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
    pub hotkey: HotkeyBinding,
    pub flow: FlowConfig,
    /// Optional post-cleanup round-trip verifier (`off` | `diff` | `restt`).
    pub flow_verify: FlowVerifyMode,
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

impl Default for AppConfig {
    fn default() -> Self {
        let model_default = dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from(".cache"))
            .join("paratype/models/parakeet-tdt-0.6b-v3-Q8_0.gguf");
        Self {
            model_path: model_default.to_string_lossy().into_owned(),
            asr_profiles: Vec::new(),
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
            hotkey: HotkeyBinding::default(),
            flow: FlowConfig::default(),
            flow_verify: FlowVerifyMode::Off,
            stt: SttConfig::default(),
            larynx: None,
        }
    }
}

impl AppConfig {
    pub fn ensure_discovered_profiles(&mut self) {
        let models_dir = dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from(".cache"))
            .join("paratype/models");
        let known = [
            ("EU·Parakeet", "parakeet-tdt-0.6b-v3-Q8_0.gguf", "auto"),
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
            ("DA·Edda", "ggml-edda-v0.2-q5_0.bin", "da"),
            ("DA·Edda Q8", "ggml-edda-v0.2-q8_0.bin", "da"),
            ("DA·Ekko (experimental)", "ekko-v1-tiny-q5_0.gguf", "da"),
            ("Multi·Whisper", "ggml-large-v3-turbo-q5_0.bin", "auto"),
            ("Multi·Whisper Q8", "ggml-large-v3-turbo-q8_0.bin", "auto"),
        ];

        // Drop stale auto-added entries whose files were removed, keeping custom paths if still active
        self.asr_profiles
            .retain(|p| Path::new(&p.model_path).exists());

        for (name, filename, lang) in known {
            let p = models_dir.join(filename);
            if p.exists() {
                let p_str = p.to_string_lossy().into_owned();
                if let Some(existing) = self.asr_profiles.iter_mut().find(|x| x.model_path == p_str)
                {
                    // Keeps names unique when a release renames a model.
                    existing.name = name.to_string();
                } else {
                    self.asr_profiles.push(AsrProfile {
                        name: name.to_string(),
                        model_path: p_str,
                        language: lang.to_string(),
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
            self.asr_profiles.push(AsrProfile {
                name: fname,
                model_path: self.model_path.clone(),
                language: self.language.clone(),
            });
        }

        if let Some(idx) = self
            .asr_profiles
            .iter()
            .position(|x| x.model_path == self.model_path)
        {
            self.active_profile = idx;
        } else if !self.asr_profiles.is_empty() {
            self.active_profile = self.active_profile.min(self.asr_profiles.len() - 1);
            self.model_path = self.asr_profiles[self.active_profile].model_path.clone();
        } else {
            self.active_profile = 0;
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
        let explicit = self.language.trim();
        if !explicit.is_empty() && !explicit.eq_ignore_ascii_case("auto") {
            return Some(explicit);
        }
        if let Some(prof) = self.asr_profiles.get(self.active_profile) {
            let p_lang = prof.language.trim();
            if !p_lang.is_empty() && !p_lang.eq_ignore_ascii_case("auto") {
                return Some(p_lang);
            }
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

pub fn discover_flow_models() -> Vec<(String, String)> {
    let models_dir = dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("paratype/models");
    let Ok(entries) = fs::read_dir(&models_dir) else {
        return Vec::new();
    };
    let excluded = [
        "parakeet", "ekko", "whisper", "edda", "mmproj", "dflash", "ggml-",
    ];
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = fname.to_ascii_lowercase();
        if !lower.ends_with(".gguf") || excluded.iter().any(|p| lower.contains(p)) {
            continue;
        }
        let mib = entry
            .metadata()
            .map(|m| m.len() / (1024 * 1024))
            .unwrap_or(0);
        let stem = fname.strip_suffix(".gguf").unwrap_or(fname);
        found.push((
            format!("{stem} ({mib} MiB)"),
            path.to_string_lossy().into_owned(),
        ));
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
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
        Ok(cfg) => (cfg.migrate_legacy(), None),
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
}
