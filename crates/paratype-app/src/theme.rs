//! HUD themes: one TOML file of tokens per theme (see `docs/THEMES.md`).
//!
//! A theme is data, not CSS: colours must be `#rrggbb` and font lists are
//! restricted, so a shared theme file cannot inject styling or load anything.

use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::canvas::{Kind, Layer, Token};
use crate::config::ThemeMode;

pub const DEFAULT_THEME: &str = "moofo";

pub(crate) const BUILTIN: &[(&str, &str)] = &[
    ("paper-ink", include_str!("../../../themes/paper-ink.toml")),
    ("phosphor", include_str!("../../../themes/phosphor.toml")),
    ("dot", include_str!("../../../themes/dot.toml")),
    ("subtitle", include_str!("../../../themes/subtitle.toml")),
    (
        "high-contrast",
        include_str!("../../../themes/high-contrast.toml"),
    ),
    (
        "index-card",
        include_str!("../../../themes/index-card.toml"),
    ),
    ("moofo", include_str!("../../../themes/moofo.toml")),
    (
        "solar-vellum",
        include_str!("../../../themes/solar-vellum.toml"),
    ),
    (
        "admiralty-sonar",
        include_str!("../../../themes/admiralty-sonar.toml"),
    ),
    (
        "atelier-quill",
        include_str!("../../../themes/atelier-quill.toml"),
    ),
];

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Theme {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub shape: Shape,
    #[serde(default)]
    pub fonts: Fonts,
    #[serde(default)]
    pub waveform: Waveform,
    #[serde(default)]
    pub show: Show,
    #[serde(default)]
    pub words: Words,
    /// Drawn in order in the waveform's place. Empty: the plain waveform.
    #[serde(default)]
    pub layer: Vec<Layer>,
    pub dark: Palette,
    pub light: Palette,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Shape {
    pub radius: u8,
    pub border: u8,
    pub padding_x: u8,
    pub padding_y: u8,
    /// Gap between preview, bar and status. 0 joins them into one card.
    pub gap: u8,
    pub preview_below: bool,
}

impl Default for Shape {
    fn default() -> Self {
        Self {
            radius: 6,
            border: 1,
            padding_x: 12,
            padding_y: 7,
            gap: 0,
            preview_below: false,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Fonts {
    pub ui: String,
    pub mono: String,
    pub preview: String,
}

impl Default for Fonts {
    fn default() -> Self {
        Self {
            ui: "Inter, Segoe UI, sans-serif".to_string(),
            mono: "JetBrains Mono, Fira Code, monospace".to_string(),
            preview: "Georgia, Times New Roman, serif".to_string(),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaveStyle {
    #[default]
    Bars,
    Line,
    Dots,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Waveform {
    pub style: WaveStyle,
    pub width: u16,
    pub height: u16,
}

impl Default for Waveform {
    fn default() -> Self {
        Self {
            style: WaveStyle::Bars,
            width: 92,
            height: 20,
        }
    }
}

/// The theme's own words for the three everyday states. The mark in front, the
/// hotkey, errors and "Sending to server" always stay as they are.
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Words {
    pub ready: String,
    pub listening: String,
    pub thinking: String,
}

impl Words {
    pub fn apply(&self, status: &str) -> String {
        for (standard, own) in [
            ("✓ Ready", &self.ready),
            ("● Listening…", &self.listening),
            ("● Transcribing…", &self.thinking),
        ] {
            if let Some(rest) = status.strip_prefix(standard).filter(|_| !own.is_empty()) {
                let mark = standard.split(' ').next().unwrap_or_default();
                return format!("{mark} {own}{rest}");
            }
        }
        status.to_string()
    }
}

/// Parts of the HUD. Right-clicking the bar always opens Settings, so a theme
/// may hide every button.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Show {
    pub waveform: bool,
    /// The seconds/milliseconds label next to the bar. Off unless a theme
    /// explicitly sets `timer = true`.
    pub timer: bool,
    pub settings: bool,
    pub quit: bool,
    pub status: bool,
}

impl Default for Show {
    fn default() -> Self {
        Self {
            waveform: true,
            timer: false,
            settings: true,
            quit: true,
            status: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Palette {
    /// Speech preview and Settings window background.
    pub well: String,
    /// HUD bar, status tab and cards.
    pub surface: String,
    /// Small buttons.
    pub chip: String,
    pub text: String,
    pub muted: String,
    pub border: String,
    pub accent: String,
    pub accent_ink: String,
    pub ok: String,
    pub warn: String,
    pub error: String,
}

impl Palette {
    fn tokens(&self) -> [(&'static str, &str); 11] {
        [
            ("well", &self.well),
            ("surface", &self.surface),
            ("chip", &self.chip),
            ("text", &self.text),
            ("muted", &self.muted),
            ("border", &self.border),
            ("accent", &self.accent),
            ("accent_ink", &self.accent_ink),
            ("ok", &self.ok),
            ("warn", &self.warn),
            ("error", &self.error),
        ]
    }

    /// Foreground, background and minimum WCAG contrast ratio.
    fn contrast_rules(&self) -> [(&'static str, &str, &str, f64); 10] {
        [
            ("text on surface", &self.text, &self.surface, 4.5),
            ("text on well", &self.text, &self.well, 4.5),
            ("muted on surface", &self.muted, &self.surface, 4.5),
            ("accent_ink on accent", &self.accent_ink, &self.accent, 4.5),
            ("accent on chip", &self.accent, &self.chip, 3.0),
            ("accent on surface", &self.accent, &self.surface, 3.0),
            ("ok on surface", &self.ok, &self.surface, 4.5),
            ("warn on surface", &self.warn, &self.surface, 4.5),
            ("error on surface", &self.error, &self.surface, 4.5),
            ("ok on well", &self.ok, &self.well, 4.5),
        ]
    }
}

pub fn rgb(hex: &str) -> Option<(f64, f64, f64)> {
    let digits = hex.strip_prefix('#')?;
    if digits.len() != 6 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let channel = |i: usize| {
        u8::from_str_radix(&digits[i..i + 2], 16)
            .ok()
            .map(|v| f64::from(v) / 255.0)
    };
    Some((channel(0)?, channel(2)?, channel(4)?))
}

fn luminance((r, g, b): (f64, f64, f64)) -> f64 {
    let lin = |c: f64| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
}

pub fn contrast(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    let (la, lb) = (luminance(a), luminance(b));
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

fn css_font_list(list: &str) -> String {
    list.split(',')
        .map(str::trim)
        .filter(|f| !f.is_empty())
        .map(|f| match f {
            "serif" | "sans-serif" | "monospace" | "cursive" => f.to_string(),
            _ => format!("\"{f}\""),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

const MAX_LAYERS: usize = 16;

impl Theme {
    /// What to draw: the theme's layers, or its plain waveform as one layer.
    pub fn layers(&self) -> Vec<Layer> {
        if !self.layer.is_empty() {
            return self.layer.clone();
        }
        let kind = match self.waveform.style {
            WaveStyle::Bars => Kind::Bars,
            WaveStyle::Line => Kind::Line,
            WaveStyle::Dots => Kind::Dots,
        };
        vec![Layer {
            kind,
            color: Token::Accent,
            ..Layer::default()
        }]
    }

    pub fn palette(&self, mode: ThemeMode) -> &Palette {
        match mode {
            ThemeMode::Dark => &self.dark,
            ThemeMode::Light => &self.light,
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        let theme: Self = toml::from_str(raw).map_err(|e| e.to_string())?;
        let problems = theme.problems();
        if problems.is_empty() {
            Ok(theme)
        } else {
            Err(problems.join("\n"))
        }
    }

    /// Everything that makes a theme unsafe or unreadable.
    fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        // Both strings are printed by `theme list` and `theme check`; a control
        // character in them would be an escape sequence for the user's terminal.
        for (label, text) in [("name", &self.name), ("description", &self.description)] {
            if text.chars().any(char::is_control) {
                out.push(format!("{label} must not contain control characters"));
            }
        }
        for (mode, palette) in [("dark", &self.dark), ("light", &self.light)] {
            for (token, value) in palette.tokens() {
                if rgb(value).is_none() {
                    out.push(format!("[{mode}] {token} = {value:?} is not #rrggbb"));
                }
            }
            for (label, fg, bg, min) in palette.contrast_rules() {
                if let (Some(fg), Some(bg)) = (rgb(fg), rgb(bg)) {
                    let ratio = contrast(fg, bg);
                    if ratio < min {
                        out.push(format!(
                            "[{mode}] {label}: contrast {ratio:.2} is below {min}"
                        ));
                    }
                }
            }
        }
        for (key, list) in [
            ("ui", &self.fonts.ui),
            ("mono", &self.fonts.mono),
            ("preview", &self.fonts.preview),
        ] {
            let safe = |c: char| c.is_ascii_alphanumeric() || " ,-_".contains(c);
            if list.trim().is_empty() || !list.chars().all(safe) {
                out.push(format!(
                    "[fonts] {key}: use comma-separated font family names only"
                ));
            }
        }
        let s = &self.shape;
        if s.radius > 40 || s.border > 4 || s.padding_x > 32 || s.padding_y > 24 || s.gap > 24 {
            out.push(
                "[shape] limits: radius 40, border 4, padding_x 32, padding_y 24, gap 24"
                    .to_string(),
            );
        }
        if !(24..=320).contains(&self.waveform.width) || !(8..=96).contains(&self.waveform.height) {
            out.push("[waveform] width must be 24-320 and height 8-96".to_string());
        }
        for (key, text) in [
            ("ready", &self.words.ready),
            ("listening", &self.words.listening),
            ("thinking", &self.words.thinking),
        ] {
            if text.chars().count() > 32 || text.chars().any(char::is_control) {
                out.push(format!("[words] {key}: at most 32 plain characters"));
            }
        }
        if self.layer.len() > MAX_LAYERS {
            out.push(format!("at most {MAX_LAYERS} layers"));
        }
        let canvas = (self.waveform.width, self.waveform.height);
        for (i, layer) in self.layer.iter().enumerate() {
            for problem in layer.problems(canvas) {
                out.push(format!("[[layer]] {}: {problem}", i + 1));
            }
        }
        out
    }

    pub fn css(&self, mode: ThemeMode) -> String {
        let s = &self.shape;
        // With no gap the preview, bar and status share edges as one card.
        let (top_radius, bottom_radius, seam) = if s.gap == 0 {
            (
                format!("{0}px {0}px 0 0", s.radius),
                format!("0 0 {0}px {0}px", s.radius),
                0,
            )
        } else {
            (
                format!("{}px", s.radius),
                format!("{}px", s.radius),
                s.border,
            )
        };
        let (preview_top, preview_bottom, preview_radius, status_top, status_radius) =
            if s.preview_below {
                (seam, s.border, &bottom_radius, s.border, &top_radius)
            } else {
                (s.border, seam, &top_radius, seam, &bottom_radius)
            };
        let mut css = TEMPLATE.to_string();
        for (key, value) in self.palette(mode).tokens() {
            css = css.replace(&format!("@{key};"), &format!("{value};"));
            css = css.replace(&format!("@{key} "), &format!("{value} "));
        }
        for (key, value) in [
            ("$radius", format!("{}px", s.radius)),
            ("$bar_radius", format!("{}px", s.radius)),
            ("$border", format!("{}px", s.border)),
            ("$pad", format!("{}px {}px", s.padding_y, s.padding_x)),
            ("$preview_radius", preview_radius.clone()),
            ("$preview_top", format!("{preview_top}px")),
            ("$preview_bottom", format!("{preview_bottom}px")),
            ("$status_radius", status_radius.clone()),
            ("$status_top", format!("{status_top}px")),
            ("$ui_font", css_font_list(&self.fonts.ui)),
            ("$mono_font", css_font_list(&self.fonts.mono)),
            ("$preview_font", css_font_list(&self.fonts.preview)),
        ] {
            css = css.replace(key, &value);
        }
        css
    }
}

pub fn user_theme_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from(".config"))
        .join("paratype/themes")
}

/// Checks a theme and saves it for Settings to list. Never replaces a file.
pub fn install(id: &str, raw: &str, user_dir: &Path) -> Result<PathBuf, String> {
    let plain = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-';
    if id.is_empty() || !id.chars().all(plain) {
        return Err(format!("{id:?}: use lowercase letters, digits and dashes"));
    }
    Theme::parse(raw)?;
    fs::create_dir_all(user_dir).map_err(|e| e.to_string())?;
    let file = user_dir.join(format!("{id}.toml"));
    let mut out = fs::File::create_new(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    std::io::Write::write_all(&mut out, raw.as_bytes()).map_err(|e| e.to_string())?;
    Ok(file)
}

/// Theme ids (file stems): built-ins first, then the user's own.
pub fn list_ids(user_dir: &Path) -> Vec<String> {
    let mut ids: Vec<String> = BUILTIN.iter().map(|(id, _)| (*id).to_string()).collect();
    let mut extra: Vec<String> = fs::read_dir(user_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .filter_map(|p| p.file_stem()?.to_str().map(str::to_string))
        .filter(|id| !ids.contains(id))
        .collect();
    extra.sort();
    ids.extend(extra);
    ids
}

/// A user file wins over the built-in of the same name.
pub fn load(id: &str, user_dir: &Path) -> Result<Theme, String> {
    if !id.is_empty() && !id.contains(['/', '\\', '.']) {
        let file = user_dir.join(format!("{id}.toml"));
        if file.is_file() {
            let raw = fs::read_to_string(&file).map_err(|e| e.to_string())?;
            return Theme::parse(&raw).map_err(|e| format!("{}: {e}", file.display()));
        }
    }
    let (_, raw) = BUILTIN
        .iter()
        .find(|(name, _)| *name == id)
        .ok_or_else(|| format!("no theme named {id:?}"))?;
    Theme::parse(raw)
}

pub fn builtin_default() -> Theme {
    let (_, raw) = BUILTIN
        .iter()
        .find(|(id, _)| *id == DEFAULT_THEME)
        .expect("the default theme is built in");
    Theme::parse(raw).expect("built-in default theme is valid (covered by a test)")
}

const TEMPLATE: &str = r#"
window.paratype-pill-window, .paratype-hud-stack { background-color: transparent; }

.paratype-pill {
    background-color: @surface;
    color: @text;
    border: $border solid @border ;
    border-radius: $bar_radius;
    padding: $pad;
}
.paratype-pill.recording { border-color: @accent; }
.paratype-pill.error { border-color: @error; }

.paratype-preview {
    background-color: @well;
    color: @text;
    border-style: solid;
    border-color: @border;
    border-width: $preview_top $border $preview_bottom $border;
    border-radius: $preview_radius;
    padding: 6px 12px;
}
.paratype-preview.live { border-color: @accent; }

.paratype-preview-text { font-family: $preview_font; color: @text; }
.paratype-preview-text.flair-editorial { font-family: "Georgia", "Times New Roman", serif; }
.paratype-preview-text.flair-terminal { font-family: "JetBrains Mono", "Fira Code", monospace; color: @ok; }
.paratype-preview-text.flair-typewriter { font-family: "JetBrains Mono", "Fira Code", monospace; color: @warn; letter-spacing: 0.4px; }
.paratype-preview-text.flair-caption { font-family: "Inter", "Segoe UI", sans-serif; font-weight: 600; }
.paratype-preview-text.size-compact { font-size: 13px; }
.paratype-preview-text.size-standard { font-size: 15px; }
.paratype-preview-text.size-large { font-size: 19px; }

.paratype-status-tab {
    background-color: @surface;
    border-style: solid;
    border-color: @border;
    border-width: $status_top $border $border $border;
    border-radius: $status_radius;
    padding: 3px 12px;
    min-height: 22px;
    transition: opacity 180ms ease;
}
.paratype-status-tab.hidden { opacity: 0; }
.paratype-status { font-family: $ui_font; font-size: 12px; font-weight: 600; color: @text; }
.paratype-status.ready { color: @ok; }
.paratype-status.listening { color: @warn; }
.paratype-status.error { color: @error; }
.paratype-mono { font-family: $mono_font; font-size: 12px; font-feature-settings: "tnum"; color: @muted; }

.paratype-edit-entry {
    background-color: @surface;
    color: @text;
    border: 1px solid @accent ;
    border-radius: $radius;
    padding: 2px 8px;
    min-width: 240px;
    font-size: 13px;
}

button.paratype-mini-btn, button.paratype-icon-btn {
    background-image: none;
    box-shadow: none;
    background-color: @chip;
    color: @text;
    border: 1px solid @border ;
    border-radius: $radius;
}
button.paratype-mini-btn { min-width: 22px; min-height: 20px; padding: 1px 6px; font-size: 11px; }
button.paratype-icon-btn { min-width: 28px; min-height: 26px; padding: 2px 8px; font-size: 13px; }
button.paratype-mini-btn:hover, button.paratype-icon-btn:hover { border-color: @accent; }
button.paratype-icon-btn.recording { background-color: @accent; color: @accent_ink; border-color: @accent; }
button.paratype-quit-btn:hover { border-color: @error; color: @error; }

window.paratype-settings, .paratype-settings-body { background-color: @well; color: @text; }
.paratype-card { background-color: @surface; border: 1px solid @border ; border-radius: $radius; padding: 12px 14px; }
.paratype-heading { font-family: $preview_font; font-size: 18px; font-weight: 700; color: @text; }
.paratype-section { font-family: $preview_font; font-size: 14px; font-weight: 700; color: @accent; }
button.paratype-primary { background-image: none; background-color: @accent; color: @accent_ink; border-radius: $radius; font-weight: 600; }

stacksidebar.paratype-sidebar { border-right: 1px solid @border ; }
stacksidebar.paratype-sidebar list { background-color: @surface; color: @text; padding: 8px; }
stacksidebar.paratype-sidebar row { color: @muted; border-radius: $radius; padding: 8px 12px; margin-bottom: 2px; font-family: $ui_font; font-weight: 600; }
stacksidebar.paratype-sidebar row:hover { color: @text; background-color: @chip; }
stacksidebar.paratype-sidebar row:selected { background-color: @accent; color: @accent_ink; }
stacksidebar.paratype-sidebar row:focus-visible { outline: 2px solid @text ; outline-offset: -3px; }

.paratype-settings-body entry, .paratype-settings-body dropdown > button {
    background-image: none; background-color: @chip; color: @text; border: 1px solid @border ; border-radius: $radius; box-shadow: none; outline: none;
}
.paratype-settings-body entry { caret-color: @text; }
.paratype-settings-body entry:focus-within, .paratype-settings-body dropdown > button:focus-visible { border-color: @accent; }
.paratype-settings-body dropdown > button:hover { border-color: @accent; }
.paratype-settings-body entry placeholder { color: @muted; }
.paratype-settings-body dropdown popover contents { background-color: @surface; color: @text; border: 1px solid @border ; }
.paratype-settings-body dropdown popover listview { background-color: transparent; color: @text; }
.paratype-settings-body dropdown popover row:hover { background-color: @chip; }
.paratype-settings-body dropdown popover row:selected { background-color: @accent; color: @accent_ink; }
.paratype-settings-body switch { background-image: none; background-color: @chip; border: 1px solid @muted ; }
.paratype-settings-body switch:checked { background-color: @accent; border-color: @accent; }
.paratype-settings-body switch > slider { background-image: none; min-width: 22px; min-height: 22px; margin: 0; background-color: @text; border-color: transparent; }
.paratype-settings-body switch:checked > slider { background-color: @accent_ink; }
.paratype-settings-body checkbutton check { background-image: none; background-color: @chip; border: 1px solid @muted ; color: @accent_ink; }
.paratype-settings-body checkbutton check:checked { background-color: @accent; border-color: @accent; }
.paratype-settings-body button:disabled { opacity: 0.5; }
.paratype-tip { color: @muted; border: 1px solid @muted ; border-radius: 9px; min-width: 16px; min-height: 16px; font-size: 10px; font-weight: 700; }
.paratype-note { color: @muted; font-size: 12px; }
.paratype-problem { color: @error; font-size: 13px; }
textview.paratype-text, textview.paratype-text text { background-color: @well; color: @text; font-family: $mono_font; font-size: 12px; }
button.paratype-look { background-image: none; background-color: transparent; color: @text; border: 2px solid transparent; border-radius: 10px; padding: 6px; }
button.paratype-look:hover { border-color: @border; }
button.paratype-look.chosen { border-color: @accent; }

.paratype-segmented { border: 1px solid @border ; border-radius: $radius; background-color: @well; padding: 2px; }
togglebutton.paratype-seg-btn { background-image: none; box-shadow: none; background-color: transparent; color: @muted; border: none; border-radius: $radius; padding: 4px 12px; font-weight: 600; font-size: 12px; }
togglebutton.paratype-seg-btn:hover { color: @text; }
togglebutton.paratype-seg-btn:checked { background-color: @accent; color: @accent_ink; }

.paratype-model-card { background-color: @well; border: 1px solid @border ; border-radius: $radius; padding: 10px 12px; }
.paratype-model-card.chosen { border-color: @accent; }
.paratype-model-title { font-family: $ui_font; font-size: 13px; font-weight: 700; color: @text; }
.paratype-model-meta { color: @muted; font-size: 11px; }
.paratype-badge { background-color: @chip; color: @accent; border: 1px solid @border ; border-radius: 999px; padding: 1px 7px; font-size: 10px; font-weight: 700; }
togglebutton.paratype-pin-btn { background-image: none; box-shadow: none; background-color: @chip; color: @muted; border: 1px solid @border ; border-radius: $radius; min-width: 28px; min-height: 26px; padding: 2px 8px; font-size: 13px; }
togglebutton.paratype-pin-btn:checked { color: @accent; border-color: @accent; }
expander.paratype-expander > title { color: @muted; font-size: 12px; font-weight: 600; }
expander.paratype-expander > title:hover { color: @text; }

.paratype-settings-footer { border-top: 1px solid @border ; padding: 10px 16px; }
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_builtin_theme_is_valid_and_readable() {
        for (id, raw) in BUILTIN {
            let theme = Theme::parse(raw).unwrap_or_else(|e| panic!("{id}: {e}"));
            for mode in [ThemeMode::Dark, ThemeMode::Light] {
                let css = theme.css(mode);
                assert!(!css.contains('$'), "{id}: unfilled shape token");
                let leftover = css.split_whitespace().any(|w| w.starts_with('@'));
                assert!(!leftover, "{id}: unfilled colour token");
            }
        }
    }

    #[test]
    fn rejects_css_injection_unknown_keys_and_low_contrast() {
        let base = BUILTIN[0].1;
        let inject = base.replacen("#e07856", "red; } * { color: red", 1);
        assert!(Theme::parse(&inject).unwrap_err().contains("not #rrggbb"));
        let typo = format!("{base}\n[shapes]\nradius = 2\n");
        assert!(Theme::parse(&typo).unwrap_err().contains("unknown field"));
        let faint = base.replacen("text = \"#f1ece3\"", "text = \"#2a2521\"", 1);
        assert!(Theme::parse(&faint).unwrap_err().contains("contrast"));
    }

    #[test]
    fn rejects_terminal_escapes_in_the_name_and_description() {
        let base = BUILTIN[0].1;
        let name = base.lines().find(|l| l.starts_with("name")).unwrap();
        let hostile = base.replacen(name, "name = \"Nice\\u001b]52;c;AAAA\\u0007\"", 1);
        assert!(Theme::parse(&hostile)
            .unwrap_err()
            .contains("control characters"));
    }

    #[test]
    fn own_words_never_hide_the_hotkey_or_where_audio_goes() {
        let words = Words {
            ready: "Grazing".into(),
            listening: "Beaming up".into(),
            thinking: String::new(),
        };
        assert_eq!(words.apply("✓ Ready · Hold F9"), "✓ Grazing · Hold F9");
        assert_eq!(words.apply("● Listening…"), "● Beaming up");
        for same in ["● Transcribing…", "● Sending to server…", "✕ Mic error"] {
            assert_eq!(words.apply(same), same);
        }
    }

    #[test]
    fn install_checks_the_theme_and_never_overwrites() {
        let dir = std::env::temp_dir().join(format!("paratype-theme-{}", std::process::id()));
        let raw = BUILTIN[0].1;
        assert!(install("../evil", raw, &dir).is_err());
        assert!(install("broken", "name = 1", &dir).is_err());
        assert!(install("mine", raw, &dir).is_ok());
        assert!(install("mine", raw, &dir).is_err());
        assert!(load("mine", &dir).is_ok());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn contrast_matches_wcag_extremes() {
        let ratio = contrast((0.0, 0.0, 0.0), (1.0, 1.0, 1.0));
        assert!((ratio - 21.0).abs() < 0.01);
    }
}
