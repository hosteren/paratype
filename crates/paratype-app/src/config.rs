use std::fs;
use std::path::{Path, PathBuf};

use paratype_audio::BluetoothHfpProfile;
use paratype_hotkey::HotkeyBinding;
use paratype_inject::{FlowConfig, LarynxConfig};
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
    #[default]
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub model_path: String,
    #[serde(default)]
    pub asr_profiles: Vec<AsrProfile>,
    #[serde(default)]
    pub active_profile: usize,
    #[serde(default = "default_flow_model_path")]
    pub flow_model_path: String,
    pub language: String,
    #[serde(default = "default_preferred_languages")]
    pub preferred_languages: Vec<String>,
    pub audio_device: String,
    #[serde(default = "default_true")]
    pub bluetooth_keep_warm: bool,
    #[serde(default)]
    pub bluetooth_hfp_profile: BluetoothHfpProfile,
    #[serde(default = "default_bt_idle_secs")]
    pub bluetooth_idle_secs: u64,
    #[serde(default = "default_whisper_beam_size")]
    pub whisper_beam_size: u8,
    #[serde(default = "default_whisper_temp_inc")]
    pub whisper_temp_inc: f32,
    pub preserve_clipboard: bool,
    pub min_audio_secs: f32,
    pub min_peak_rms: f32,
    pub theme: ThemeMode,
    #[serde(default)]
    pub pill_position: PillPosition,
    #[serde(default = "default_true")]
    pub live_preview: bool,
    #[serde(default)]
    pub preview_style: PreviewStyle,
    #[serde(default)]
    pub preview_size: PreviewSize,
    #[serde(default)]
    pub preview_prefix: String,
    #[serde(default = "default_status_timeout_secs")]
    pub status_timeout_secs: u64,
    #[serde(default)]
    pub append_trailing_space: bool,
    pub hotkey: HotkeyBinding,
    pub flow: FlowConfig,
    pub larynx: LarynxConfig,
}

fn default_true() -> bool {
    true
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

fn default_preferred_languages() -> Vec<String> {
    vec!["en".to_string(), "da".to_string()]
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
            .join("paratype/models/ggml-edda-turbo-en-da-q5_0.bin");
        Self {
            model_path: model_default.to_string_lossy().into_owned(),
            asr_profiles: Vec::new(),
            active_profile: 0,
            flow_model_path: default_flow_model_path(),
            language: "auto".to_string(),
            preferred_languages: default_preferred_languages(),
            audio_device: String::new(),
            bluetooth_keep_warm: true,
            bluetooth_hfp_profile: BluetoothHfpProfile::default(),
            bluetooth_idle_secs: default_bt_idle_secs(),
            whisper_beam_size: default_whisper_beam_size(),
            whisper_temp_inc: default_whisper_temp_inc(),
            preserve_clipboard: true,
            min_audio_secs: 0.25,
            min_peak_rms: 0.004,
            theme: ThemeMode::Dark,
            pill_position: PillPosition::Bottom,
            live_preview: true,
            preview_style: PreviewStyle::Editorial,
            preview_size: PreviewSize::Standard,
            preview_prefix: String::new(),
            status_timeout_secs: default_status_timeout_secs(),
            append_trailing_space: false,
            hotkey: HotkeyBinding::default(),
            flow: FlowConfig::default(),
            larynx: LarynxConfig::default(),
        }
    }
}

impl AppConfig {
    pub fn ensure_discovered_profiles(&mut self) {
        let models_dir = dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from(".cache"))
            .join("paratype/models");
        let known = [
            ("EU·Parakeet", "parakeet-redux-Q8_0.gguf", "auto"),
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
            ("DA·Ekko", "ekko-v1-tiny-q5_0.gguf", "da"),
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
                if !self.asr_profiles.iter().any(|x| x.model_path == p_str) {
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

pub fn flair_css_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from(".config"))
        .join("paratype/flair.css")
}

pub fn load_or_default(path: &Path) -> AppConfig {
    match fs::read_to_string(path) {
        Ok(raw) => toml::from_str(&raw).unwrap_or_default(),
        Err(_) => AppConfig::default(),
    }
}

pub fn save(path: &Path, cfg: &AppConfig) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let toml_text = toml::to_string_pretty(cfg).map_err(|e| e.to_string())?;
    fs::write(path, toml_text).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_alt_super_and_loopback_flow() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.hotkey.keys, vec!["KEY_LEFTALT", "KEY_LEFTMETA"]);
        assert_eq!(cfg.flow.endpoint, "http://127.0.0.1:8080");
        assert_eq!(cfg.preferred_languages, vec!["en", "da"]);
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
    }
}
