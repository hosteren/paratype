use std::fs;
use std::path::{Path, PathBuf};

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub model_path: String,
    #[serde(default = "default_flow_model_path")]
    pub flow_model_path: String,
    pub language: String,
    pub audio_device: String,
    pub preserve_clipboard: bool,
    pub min_audio_secs: f32,
    pub min_peak_rms: f32,
    pub theme: ThemeMode,
    #[serde(default)]
    pub pill_position: PillPosition,
    pub hotkey: HotkeyBinding,
    pub flow: FlowConfig,
    pub larynx: LarynxConfig,
}

fn default_flow_model_path() -> String {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("paratype/models/Ternary-Bonsai-2-2B-Q2_0.gguf")
        .to_string_lossy()
        .into_owned()
}

impl Default for AppConfig {
    fn default() -> Self {
        let model_default = dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from(".cache"))
            .join("paratype/models/parakeet-redux-Q8_0.gguf");
        Self {
            model_path: model_default.to_string_lossy().into_owned(),
            flow_model_path: default_flow_model_path(),
            language: "auto".to_string(),
            audio_device: String::new(),
            preserve_clipboard: true,
            min_audio_secs: 0.25,
            min_peak_rms: 0.004,
            theme: ThemeMode::Dark,
            pill_position: PillPosition::Bottom,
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
        let cfg = AppConfig {
            theme: ThemeMode::Light,
            pill_position: PillPosition::Floating,
            language: "sv".to_string(),
            ..AppConfig::default()
        };
        let serialized = toml::to_string_pretty(&cfg).expect("serialize");
        let parsed: AppConfig = toml::from_str(&serialized).expect("deserialize");
        assert_eq!(parsed.theme, ThemeMode::Light);
        assert_eq!(parsed.pill_position, PillPosition::Floating);
        assert_eq!(parsed.language, "sv");
    }
}
