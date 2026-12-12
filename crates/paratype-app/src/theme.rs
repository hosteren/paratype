use crate::config::ThemeMode;

/// Nordic Paper & Ink CSS stylesheet for GTK4 overlay pill and settings window.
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

.paratype-pill {
    background-color: #211D19;
    color: #F1ECE3;
    border: 1px solid #423A33;
    border-radius: 6px;
    padding: 8px 14px;
}

.paratype-pill.recording {
    border-color: #E07856;
}

.paratype-pill.error {
    border-color: #FB7185;
}

.paratype-status {
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 13px;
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

.paratype-bar {
    background-color: #423A33;
    border-radius: 2px;
    min-width: 3px;
}

.paratype-bar.active {
    background-color: #E07856;
}

window.paratype-settings {
    background-color: #181512;
    color: #F1ECE3;
}

.paratype-card {
    background-color: #211D19;
    border: 1px solid #423A33;
    border-radius: 6px;
    padding: 14px;
}

.paratype-heading {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 18px;
    font-weight: 700;
    color: #F1ECE3;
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
"#;

const LIGHT_CSS: &str = r#"
window.paratype-pill-window {
    background-color: transparent;
}

.paratype-pill {
    background-color: #FDFBF7;
    color: #1D1916;
    border: 1px solid #D1C7B8;
    border-radius: 6px;
    padding: 8px 14px;
}

.paratype-pill.recording {
    border-color: #B84326;
}

.paratype-pill.error {
    border-color: #B91C1C;
}

.paratype-status {
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 13px;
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

.paratype-bar {
    background-color: #D1C7B8;
    border-radius: 2px;
    min-width: 3px;
}

.paratype-bar.active {
    background-color: #B84326;
}

window.paratype-settings {
    background-color: #F6F2EA;
    color: #1D1916;
}

.paratype-card {
    background-color: #FDFBF7;
    border: 1px solid #D1C7B8;
    border-radius: 6px;
    padding: 14px;
}

.paratype-heading {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 18px;
    font-weight: 700;
    color: #1D1916;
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
"#;
