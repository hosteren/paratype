use crate::config::ThemeMode;

/// Nordic Paper & Ink CSS stylesheet for GTK4 3-tier HUD, live preview flairs, and Settings window.
pub fn build_css(mode: ThemeMode) -> &'static str {
    match mode {
        ThemeMode::Dark => DARK_CSS,
        ThemeMode::Light => LIGHT_CSS,
    }
}

const DARK_CSS: &str = r#"
window.paratype-pill-window {
    background-color: transparent;
}

.paratype-hud-stack {
    background-color: transparent;
}

.paratype-pill {
    background-color: #211D19;
    color: #F1ECE3;
    border: 1px solid #423A33;
    border-radius: 6px;
    padding: 7px 12px;
}

.paratype-pill.recording {
    border-color: #E07856;
}

.paratype-pill.error {
    border-color: #FB7185;
}

.paratype-preview {
    background-color: #181512;
    color: #F1ECE3;
    border: 1px solid #423A33;
    border-bottom-width: 0px;
    border-radius: 6px 6px 0px 0px;
    padding: 6px 12px;
}

.paratype-preview.live {
    border-color: #E07856;
}

.paratype-edit-entry {
    background-color: #211D19;
    color: #F1ECE3;
    border: 1px solid #E07856;
    border-radius: 4px;
    padding: 2px 8px;
    min-width: 240px;
    font-size: 13px;
}

button.paratype-mini-btn {
    background-color: #2B2520;
    color: #C4B8A8;
    border: 1px solid #423A33;
    border-radius: 4px;
    min-width: 22px;
    min-height: 20px;
    padding: 1px 6px;
    font-size: 11px;
}

button.paratype-mini-btn:hover {
    border-color: #E07856;
    color: #F1ECE3;
}

.paratype-preview-text.flair-editorial {
    font-family: Georgia, "Times New Roman", serif;
    color: #F1ECE3;
}

.paratype-preview-text.flair-terminal {
    font-family: "JetBrains Mono", "Fira Code", monospace;
    color: #4ADE80;
}

.paratype-preview-text.flair-typewriter {
    font-family: "JetBrains Mono", "Fira Code", monospace;
    color: #FBBF24;
    letter-spacing: 0.4px;
}

.paratype-preview-text.flair-caption {
    font-family: "Inter", "Segoe UI", sans-serif;
    font-weight: 600;
    color: #F1ECE3;
}

.paratype-preview-text.size-compact {
    font-size: 13px;
}

.paratype-preview-text.size-standard {
    font-size: 15px;
}

.paratype-preview-text.size-large {
    font-size: 19px;
}

.paratype-status-tab {
    background-color: #211D19;
    border: 1px solid #423A33;
    border-top-width: 0px;
    border-radius: 0px 0px 6px 6px;
    padding: 3px 12px;
    min-height: 22px;
    transition: opacity 180ms ease;
}

.paratype-status-tab.hidden {
    opacity: 0;
}

.paratype-status {
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 12px;
    font-weight: 600;
    color: #F1ECE3;
}

.paratype-status.ready {
    color: #4ADE80;
}

.paratype-status.listening {
    color: #FBBF24;
}

.paratype-status.error {
    color: #FB7185;
}

.paratype-mono {
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 12px;
    font-feature-settings: "tnum";
    color: #C4B8A8;
}

window.paratype-settings {
    background-color: #181512;
    color: #F1ECE3;
}

.paratype-card {
    background-color: #211D19;
    border: 1px solid #423A33;
    border-radius: 6px;
    padding: 12px 14px;
}

.paratype-heading {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 18px;
    font-weight: 700;
    color: #F1ECE3;
}

.paratype-section {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 14px;
    font-weight: 700;
    color: #E07856;
}

button.paratype-primary {
    background-color: #E07856;
    color: #181310;
    border-radius: 4px;
    font-weight: 600;
}

button.paratype-icon-btn {
    background-color: #2B2520;
    color: #F1ECE3;
    border: 1px solid #423A33;
    border-radius: 4px;
    min-width: 28px;
    min-height: 26px;
    padding: 2px 8px;
    font-size: 13px;
}

button.paratype-icon-btn:hover {
    border-color: #E07856;
}

button.paratype-icon-btn.recording {
    background-color: #E07856;
    color: #181310;
    border-color: #E07856;
}

button.paratype-quit-btn:hover {
    border-color: #FB7185;
    color: #FB7185;
}

button.paratype-profile-btn {
    background-color: #2B2520;
    color: #E07856;
    border: 1px solid #423A33;
    border-radius: 4px;
    padding: 2px 7px;
    min-height: 24px;
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 11px;
    font-weight: 600;
}

button.paratype-profile-btn:hover {
    border-color: #E07856;
    color: #F1ECE3;
}

stackswitcher.paratype-tabs {
    border-bottom: 1px solid #423A33;
    padding-bottom: 0px;
}

stackswitcher.paratype-tabs button {
    background: transparent;
    background-image: none;
    box-shadow: none;
    color: #C4B8A8;
    border: 1px solid transparent;
    border-bottom: 2px solid transparent;
    border-radius: 4px 4px 0px 0px;
    padding: 6px 12px;
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 13px;
    font-weight: 600;
}

stackswitcher.paratype-tabs button:hover {
    color: #F1ECE3;
    background-color: #211D19;
}

stackswitcher.paratype-tabs button:focus-visible {
    outline: 2px solid #E07856;
    outline-offset: -2px;
}

stackswitcher.paratype-tabs button:checked {
    background-color: #211D19;
    color: #F1ECE3;
    border-color: #423A33;
    border-bottom: 2px solid #E07856;
}

.paratype-settings-footer {
    border-top: 1px solid #423A33;
    padding-top: 10px;
}
"#;

const LIGHT_CSS: &str = r#"
window.paratype-pill-window {
    background-color: transparent;
}

.paratype-hud-stack {
    background-color: transparent;
}

.paratype-pill {
    background-color: #FDFBF7;
    color: #1D1916;
    border: 1px solid #D1C7B8;
    border-radius: 6px;
    padding: 7px 12px;
}

.paratype-pill.recording {
    border-color: #B84326;
}

.paratype-pill.error {
    border-color: #B91C1C;
}

.paratype-preview {
    background-color: #F6F2EA;
    color: #1D1916;
    border: 1px solid #D1C7B8;
    border-bottom-width: 0px;
    border-radius: 6px 6px 0px 0px;
    padding: 6px 12px;
}

.paratype-preview.live {
    border-color: #B84326;
}

.paratype-edit-entry {
    background-color: #FDFBF7;
    color: #1D1916;
    border: 1px solid #B84326;
    border-radius: 4px;
    padding: 2px 8px;
    min-width: 240px;
    font-size: 13px;
}

button.paratype-mini-btn {
    background-color: #EDE6D9;
    color: #574F47;
    border: 1px solid #D1C7B8;
    border-radius: 4px;
    min-width: 22px;
    min-height: 20px;
    padding: 1px 6px;
    font-size: 11px;
}

button.paratype-mini-btn:hover {
    border-color: #B84326;
    color: #1D1916;
}

.paratype-preview-text.flair-editorial {
    font-family: Georgia, "Times New Roman", serif;
    color: #1D1916;
}

.paratype-preview-text.flair-terminal {
    font-family: "JetBrains Mono", "Fira Code", monospace;
    color: #1C7C47;
}

.paratype-preview-text.flair-typewriter {
    font-family: "JetBrains Mono", "Fira Code", monospace;
    color: #92400E;
    letter-spacing: 0.4px;
}

.paratype-preview-text.flair-caption {
    font-family: "Inter", "Segoe UI", sans-serif;
    font-weight: 600;
    color: #1D1916;
}

.paratype-preview-text.size-compact {
    font-size: 13px;
}

.paratype-preview-text.size-standard {
    font-size: 15px;
}

.paratype-preview-text.size-large {
    font-size: 19px;
}

.paratype-status-tab {
    background-color: #FDFBF7;
    border: 1px solid #D1C7B8;
    border-top-width: 0px;
    border-radius: 0px 0px 6px 6px;
    padding: 3px 12px;
    min-height: 22px;
    transition: opacity 180ms ease;
}

.paratype-status-tab.hidden {
    opacity: 0;
}

.paratype-status {
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 12px;
    font-weight: 600;
    color: #1D1916;
}

.paratype-status.ready {
    color: #1C7C47;
}

.paratype-status.listening {
    color: #B45309;
}

.paratype-status.error {
    color: #B91C1C;
}

.paratype-mono {
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 12px;
    font-feature-settings: "tnum";
    color: #574F47;
}

window.paratype-settings {
    background-color: #F6F2EA;
    color: #1D1916;
}

.paratype-card {
    background-color: #FDFBF7;
    border: 1px solid #D1C7B8;
    border-radius: 6px;
    padding: 12px 14px;
}

.paratype-heading {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 18px;
    font-weight: 700;
    color: #1D1916;
}

.paratype-section {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 14px;
    font-weight: 700;
    color: #B84326;
}

button.paratype-primary {
    background-color: #B84326;
    color: #FDFBF7;
    border-radius: 4px;
    font-weight: 600;
}

button.paratype-icon-btn {
    background-color: #EDE6D9;
    color: #1D1916;
    border: 1px solid #D1C7B8;
    border-radius: 4px;
    min-width: 28px;
    min-height: 26px;
    padding: 2px 8px;
    font-size: 13px;
}

button.paratype-icon-btn:hover {
    border-color: #B84326;
}

button.paratype-icon-btn.recording {
    background-color: #B84326;
    color: #FDFBF7;
    border-color: #B84326;
}

button.paratype-quit-btn:hover {
    border-color: #B91C1C;
    color: #B91C1C;
}

button.paratype-profile-btn {
    background-color: #EDE6D9;
    color: #B84326;
    border: 1px solid #D1C7B8;
    border-radius: 4px;
    padding: 2px 7px;
    min-height: 24px;
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 11px;
    font-weight: 600;
}

button.paratype-profile-btn:hover {
    border-color: #B84326;
    color: #1D1916;
}

stackswitcher.paratype-tabs {
    border-bottom: 1px solid #D1C7B8;
    padding-bottom: 0px;
}

stackswitcher.paratype-tabs button {
    background: transparent;
    background-image: none;
    box-shadow: none;
    color: #574F47;
    border: 1px solid transparent;
    border-bottom: 2px solid transparent;
    border-radius: 4px 4px 0px 0px;
    padding: 6px 12px;
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 13px;
    font-weight: 600;
}

stackswitcher.paratype-tabs button:hover {
    color: #1D1916;
    background-color: #FDFBF7;
}

stackswitcher.paratype-tabs button:focus-visible {
    outline: 2px solid #B84326;
    outline-offset: -2px;
}

stackswitcher.paratype-tabs button:checked {
    background-color: #FDFBF7;
    color: #1D1916;
    border-color: #D1C7B8;
    border-bottom: 2px solid #B84326;
}

.paratype-settings-footer {
    border-top: 1px solid #D1C7B8;
    padding-top: 10px;
}
"#;
