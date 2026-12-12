use std::fs;
use std::path::{Path, PathBuf};

use paratype_hotkey::HotkeyBinding;
use paratype_inject::{FlowConfig, LarynxConfig};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    Dark,
    Light,
}

impl Default for ThemeMode {
    fn default() -> Self {
        Self::Dark
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub model_path: String,
    pub language: String,
    pub audio_device: String,
    pub preserve_clipboard: bool,
    pub min_audio_secs: f32,
    pub min_peak_rms: f32,
    pub theme: ThemeMode,
    pub hotkey: HotkeyBinding,
    pub flow: FlowConfig,
    pub larynx: LarynxConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        let model_default = dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from(".cache"))
            .join("paratype/models/parakeet-redux-Q8_0.gguf");
        Self {
            model_path: model_default.to_string_lossy().into_owned(),
            language: "auto".to_string(),
            audio_device: String::new(),
            preserve_clipboard: true,
            min_audio_secs: 0.25,
            min_peak_rms: 0.004,
            theme: ThemeMode::Dark,
            hotkey: HotkeyBinding::default(),
            flow: FlowConfig::default(),
            larynx: LarynxConfig::default(),
        }
    }
}

pub fn config_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from(".config"))
        .join("paratype/config.toml")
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
        assert!(cfg.preserve_clipboard);
    }

    #[test]
    fn roundtrips_toml_cleanly() {
        let mut cfg = AppConfig::default();
        cfg.theme = ThemeMode::Light;
        cfg.language = "sv".to_string();
        let serialized = toml::to_string_pretty(&cfg).expect("serialize");
        let parsed: AppConfig = toml::from_str(&serialized).expect("deserialize");
        assert_eq!(parsed.theme, ThemeMode::Light);
        assert_eq!(parsed.language, "sv");
    }
}
