use std::env;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use thiserror::Error;

pub mod guardrails;
pub mod phonetic;
pub mod remote;

pub use guardrails::{
    apply_exact_aliases, collapse_loop, learn_correction, should_skip_llm_fast_path,
    should_skip_llm_fast_path_with_limit, verify_llm_output, GuardrailDecision, LearnedCorrection,
};
pub use phonetic::{double_metaphone, retrieve_phonetic_hints, PhoneticHint};
pub use remote::{
    api_url, is_cleartext_remote, resolve_api_key, transcribe_via_api, SttConfig, SttProvider,
};

#[derive(Debug, Error)]
pub enum InjectError {
    #[error(
        "no typing or clipboard tool found in PATH (install wtype/wl-clipboard or xdotool/xsel)"
    )]
    NoBackendAvailable,
    #[error("command execution failed: {0}")]
    CommandFailed(String),
    #[error("http error: {0}")]
    Http(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayServer {
    Wayland,
    X11,
    Unknown,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlowBackend {
    #[default]
    Auto,
    InProcess,
    Http,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CleanupMode {
    #[default]
    Off,
    Clean,
    Concise,
    Code,
}

fn default_true() -> bool {
    true
}

fn default_beam_size() -> u8 {
    6
}

fn default_nbest_count() -> u8 {
    3
}

fn default_flow_max_tokens() -> u16 {
    256
}

fn default_fast_path_max_words() -> u8 {
    4
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FlowConfig {
    pub mode: CleanupMode,
    #[serde(default)]
    pub backend: FlowBackend,
    pub endpoint: String,
    pub model: String,
    /// Bearer key for the HTTP backend; `api_key_env` wins when set.
    pub api_key: String,
    pub api_key_env: String,
    pub timeout_ms: u64,
    pub vocabulary: Vec<String>,
    #[serde(default)]
    pub replacements: Vec<String>,
    #[serde(default = "default_true")]
    pub nbest_enabled: bool,
    #[serde(default = "default_beam_size")]
    pub nbest_beam_size: u8,
    #[serde(default = "default_nbest_count")]
    pub nbest_count: u8,
    #[serde(default = "default_true")]
    pub fast_path_bypass: bool,
    #[serde(default = "default_fast_path_max_words")]
    pub fast_path_max_words: u8,
    #[serde(default = "default_flow_max_tokens")]
    pub max_tokens: u16,
    #[serde(default = "default_true")]
    pub dynamic_max_tokens: bool,
}

impl Default for FlowConfig {
    fn default() -> Self {
        Self {
            mode: CleanupMode::Off,
            backend: FlowBackend::Auto,
            endpoint: "http://127.0.0.1:8080".to_string(),
            model: "Qwen3.5-4B-Q4_K_M".to_string(),
            api_key: String::new(),
            api_key_env: String::new(),
            timeout_ms: 2500,
            vocabulary: vec!["Paratype".to_string()],
            replacements: Vec::new(),
            nbest_enabled: true,
            nbest_beam_size: 6,
            nbest_count: 3,
            fast_path_bypass: true,
            fast_path_max_words: default_fast_path_max_words(),
            max_tokens: default_flow_max_tokens(),
            dynamic_max_tokens: true,
        }
    }
}

pub fn compute_flow_max_tokens(cfg: &FlowConfig, raw_text: &str) -> usize {
    let cap = (cfg.max_tokens as usize).clamp(24, 512);
    if cfg.dynamic_max_tokens {
        let raw_words = raw_text.split_whitespace().count();
        (raw_words * 3 + 24).clamp(24, cap)
    } else {
        cap
    }
}

#[derive(Debug, Clone)]
pub struct FlowPromptPack {
    pub system: String,
    pub examples: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct InjectDoctorReport {
    pub display_server: DisplayServer,
    pub has_wl_copy: bool,
    pub has_wl_paste: bool,
    pub has_wtype: bool,
    pub has_ydotool: bool,
    pub has_xsel: bool,
    pub has_xdotool: bool,
}

#[derive(Debug, Clone)]
pub struct FlowOutcome {
    pub text: String,
    pub cleaned: bool,
    pub elapsed_ms: f64,
    pub fallback_reason: Option<String>,
}

pub fn detect_display_server() -> DisplayServer {
    let wayland = env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
    if wayland {
        return DisplayServer::Wayland;
    }
    let x11 = env::var_os("DISPLAY").is_some_and(|v| !v.is_empty());
    if x11 {
        return DisplayServer::X11;
    }
    DisplayServer::Unknown
}

fn command_exists(bin: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| {
        let candidate = dir.join(bin);
        is_executable(&candidate)
    })
}

fn is_executable(path: &Path) -> bool {
    path.is_file()
}

pub fn diagnose_inject() -> InjectDoctorReport {
    InjectDoctorReport {
        display_server: detect_display_server(),
        has_wl_copy: command_exists("wl-copy"),
        has_wl_paste: command_exists("wl-paste"),
        has_wtype: command_exists("wtype"),
        has_ydotool: command_exists("ydotool"),
        has_xsel: command_exists("xsel"),
        has_xdotool: command_exists("xdotool"),
    }
}

pub fn copy_to_clipboard(text: &str) -> Result<&'static str, InjectError> {
    let Some(clean) = injectable(text.trim()) else {
        return Ok("empty");
    };
    let trimmed = clean.as_str();
    let doc = diagnose_inject();
    if doc.has_wl_copy {
        run_with_stdin("wl-copy", &[], trimmed.as_bytes())?;
        return Ok("wl-copy");
    }
    if doc.has_xsel {
        run_with_stdin("xsel", &["-ib"], trimmed.as_bytes())?;
        return Ok("xsel");
    }
    Err(InjectError::NoBackendAvailable)
}

/// What may reach another window. The text can come from a server or a language
/// model, and a newline, escape or tab typed into a terminal can run commands (zsh
/// expands the word under the cursor on Tab): line breaks and tabs become spaces and
/// other control characters are dropped.
/// Leading whitespace is noise from the models; a trailing space is something the
/// user can ask for (`append_trailing_space`) and must survive.
fn injectable(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut broken = false;
    for c in text
        .trim_start()
        .chars()
        .map(|c| if c == '\t' { ' ' } else { c })
    {
        match c {
            '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{85}' | '\u{2028}' | '\u{2029}' => broken = true,
            c if c.is_control() => {}
            c => {
                if broken && !out.is_empty() && !out.ends_with(' ') && c != ' ' {
                    out.push(' ');
                }
                broken = false;
                out.push(c);
            }
        }
    }
    let out = out.trim_start();
    (!out.is_empty()).then(|| out.to_string())
}

/// Text from a server, a model or a file that is about to be printed: control
/// characters (terminal escape sequences, carriage returns) are dropped and line
/// breaks and tabs become spaces, so it cannot rewrite what the terminal shows or
/// set its clipboard.
pub fn displayable(text: &str) -> String {
    text.chars()
        .filter_map(|c| match c {
            '\n' | '\r' | '\t' => Some(' '),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect()
}

pub fn inject_text(text: &str, preserve_clipboard: bool) -> Result<&'static str, InjectError> {
    let Some(clean) = injectable(text) else {
        return Ok("empty");
    };
    let trimmed = clean.as_str();

    let doc = diagnose_inject();
    match doc.display_server {
        DisplayServer::Wayland => inject_wayland(trimmed, preserve_clipboard, &doc),
        DisplayServer::X11 => inject_x11(trimmed, preserve_clipboard, &doc),
        DisplayServer::Unknown => {
            if doc.has_wtype {
                run_with_stdin("wtype", &["-"], trimmed.as_bytes())?;
                return Ok("wtype");
            }
            if doc.has_xdotool {
                xdotool_type(trimmed)?;
                return Ok("xdotool");
            }
            Err(InjectError::NoBackendAvailable)
        }
    }
}

pub fn select_wayland_strategy(doc: &InjectDoctorReport) -> &'static str {
    if doc.has_wtype {
        "wtype"
    } else if doc.has_wl_copy && doc.has_ydotool {
        "wl-copy+ydotool"
    } else if doc.has_wl_copy {
        "wl-copy"
    } else if doc.has_ydotool {
        "ydotool"
    } else {
        "none"
    }
}

/// How long the other window gets to read the text before the old clipboard returns.
const PASTE_SETTLE: Duration = Duration::from_millis(80);

fn inject_wayland(
    text: &str,
    preserve_clipboard: bool,
    doc: &InjectDoctorReport,
) -> Result<&'static str, InjectError> {
    // The text goes in on stdin, never in argv: argv is readable by other local users
    // through /proc, and ydotool would read backslash sequences in an argument as keys.
    if doc.has_wtype
        && text.len() <= 200
        && run_with_stdin("wtype", &["-"], text.as_bytes()).is_ok()
    {
        return Ok("wtype");
    }

    if doc.has_wl_copy {
        let can_press = doc.has_wtype || doc.has_ydotool;
        let keep = preserve_clipboard && doc.has_wl_paste && can_press;
        let prev = keep.then(|| save_wayland_clipboard(&[])).flatten();
        let prev_primary = keep
            .then(|| save_wayland_clipboard(&["--primary"]))
            .flatten();
        run_with_stdin("wl-copy", &[], text.as_bytes())?;
        // Shift+Insert pastes in terminals too, where Ctrl+V does not. Some read the
        // clipboard for it and some the primary selection, so the text is in both.
        // Not every compositor has a primary selection; the clipboard still works.
        if can_press {
            let _ = run_with_stdin("wl-copy", &["--primary"], text.as_bytes());
        }
        let pressed = if doc.has_wtype
            && run_args("wtype", &["-M", "shift", "-k", "Insert", "-m", "shift"]).is_ok()
        {
            Some("wl-copy+wtype")
        } else if doc.has_ydotool
            && run_args("ydotool", &["key", "42:1", "110:1", "110:0", "42:0"]).is_ok()
        {
            Some("wl-copy+ydotool")
        } else {
            None
        };
        if keep {
            if pressed.is_some() {
                std::thread::sleep(PASTE_SETTLE);
                restore_wayland_clipboard(&[], prev);
            }
            // The dictated text must not stay behind on middle click.
            if prev_primary.is_some() {
                restore_wayland_clipboard(&["--primary"], prev_primary);
            } else {
                let _ = run_args("wl-copy", &["--primary", "--clear"]);
            }
        }
        return Ok(pressed.unwrap_or("wl-copy"));
    }

    if doc.has_ydotool {
        run_with_stdin(
            "ydotool",
            &["type", "--escape", "0", "--file", "-"],
            text.as_bytes(),
        )?;
        return Ok("ydotool");
    }

    Err(InjectError::NoBackendAvailable)
}

fn inject_x11(
    text: &str,
    preserve_clipboard: bool,
    doc: &InjectDoctorReport,
) -> Result<&'static str, InjectError> {
    if doc.has_xdotool && text.len() <= 200 && xdotool_type(text).is_ok() {
        return Ok("xdotool");
    }

    if doc.has_xsel {
        let keep = preserve_clipboard && doc.has_xdotool;
        let prev = keep.then(|| read_stdout("xsel", &["-ob"]).ok()).flatten();
        let prev_primary = keep.then(|| read_stdout("xsel", &["-op"]).ok()).flatten();
        run_with_stdin("xsel", &["-ib"], text.as_bytes())?;
        if doc.has_xdotool {
            // Both selections and Shift+Insert: see `inject_wayland`.
            let _ = run_with_stdin("xsel", &["-ip"], text.as_bytes());
            let _ = run_args("xdotool", &["key", "--clearmodifiers", "shift+Insert"]);
            if keep {
                std::thread::sleep(PASTE_SETTLE);
            }
            if let Some(old) = prev {
                let _ = run_with_stdin("xsel", &["-ib"], &old);
            }
            if let Some(old) = prev_primary {
                let _ = run_with_stdin("xsel", &["-ip"], &old);
            }
            return Ok("xsel+xdotool");
        }
        return Ok("xsel");
    }

    Err(InjectError::NoBackendAvailable)
}

fn xdotool_type(text: &str) -> Result<(), InjectError> {
    // On stdin, so text such as "--workspace" is never read as an option.
    run_with_stdin(
        "xdotool",
        &["type", "--clearmodifiers", "--delay", "0", "--file", "-"],
        text.as_bytes(),
    )
}

fn run_args(bin: &str, args: &[&str]) -> Result<(), InjectError> {
    let status = Command::new(bin)
        .args(args)
        .status()
        .map_err(|e| InjectError::CommandFailed(format!("{bin}: {e}")))?;
    if !status.success() {
        return Err(InjectError::CommandFailed(format!(
            "{bin} exited with {status}"
        )));
    }
    Ok(())
}

fn run_with_stdin(bin: &str, args: &[&str], input: &[u8]) -> Result<(), InjectError> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| InjectError::CommandFailed(format!("{bin}: {e}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(input)
            .map_err(|e| InjectError::CommandFailed(format!("{bin} stdin: {e}")))?;
    }
    let status = child
        .wait()
        .map_err(|e| InjectError::CommandFailed(format!("{bin}: {e}")))?;
    if !status.success() {
        return Err(InjectError::CommandFailed(format!(
            "{bin} exited with {status}"
        )));
    }
    Ok(())
}

/// Text if the clipboard offers it, otherwise its first type (an image, files).
fn pick_clipboard_type(listing: &str) -> Option<&str> {
    let types = || listing.lines().map(str::trim).filter(|t| !t.is_empty());
    types()
        .find(|t| *t == "text/plain;charset=utf-8")
        .or_else(|| types().find(|t| t.starts_with("text/plain")))
        .or_else(|| types().next())
}

/// `which` is empty for the clipboard, or `--primary`.
fn save_wayland_clipboard(which: &[&str]) -> Option<(String, Vec<u8>)> {
    let paste = |args: &[&str]| read_stdout("wl-paste", &[which, args].concat()).ok();
    let listing = String::from_utf8(paste(&["-l"])?).ok()?;
    let mime = pick_clipboard_type(&listing)?.to_string();
    let data = paste(&["-n", "-t", &mime])?;
    Some((mime, data))
}

fn restore_wayland_clipboard(which: &[&str], saved: Option<(String, Vec<u8>)>) {
    if let Some((mime, data)) = saved {
        let _ = run_with_stdin("wl-copy", &[which, &["-t", &mime]].concat(), &data);
    }
}

fn read_stdout(bin: &str, args: &[&str]) -> Result<Vec<u8>, InjectError> {
    let out = Command::new(bin)
        .args(args)
        .output()
        .map_err(|e| InjectError::CommandFailed(format!("{bin}: {e}")))?;
    if !out.status.success() {
        return Err(InjectError::CommandFailed(format!(
            "{bin} exited with {}",
            out.status
        )));
    }
    Ok(out.stdout)
}

/// Dictated text stays out of logs unless `PARATYPE_LOG_TRANSCRIPTS=1`.
pub fn log_text(text: &str) -> String {
    redact(
        text,
        env::var("PARATYPE_LOG_TRANSCRIPTS").as_deref() == Ok("1"),
    )
}

fn redact(text: &str, show: bool) -> String {
    if show {
        format!("{text:?}")
    } else {
        format!("<{} chars>", text.chars().count())
    }
}

pub fn strip_thinking_blocks(input: &str) -> String {
    guardrails::sanitize_llm_output(input, "")
}

pub fn language_display_name(code: &str) -> &'static str {
    match code.trim().to_ascii_lowercase().as_str() {
        "en" => "English (en)",
        "da" => "Danish (da)",
        "de" => "German (de)",
        "sv" => "Swedish (sv)",
        "no" | "nb" | "nn" => "Norwegian (no)",
        "fr" => "French (fr)",
        "es" => "Spanish (es)",
        "nl" => "Dutch (nl)",
        "it" => "Italian (it)",
        "pt" => "Portuguese (pt)",
        "pl" => "Polish (pl)",
        "fi" => "Finnish (fi)",
        _ => "auto",
    }
}

pub fn detect_utterance_language(
    hypotheses: &[&str],
    preferred_languages: &[String],
) -> Option<&'static str> {
    let wants_da = preferred_languages
        .iter()
        .any(|l| l.eq_ignore_ascii_case("da"));
    if !wants_da {
        return None;
    }
    let da_words = [
        "jeg", "ikke", "det", "på", "også", "gider", "skal", "hvad", "hvor", "eller", "øh",
        "altså", "nej", "vent", "tak", "kan", "vil", "har", "til", "med", "vi", "du", "er", "en",
        "et", "morgen", "aften", "tirsdag", "mandag",
    ];
    for hyp in hypotheses {
        if hyp
            .chars()
            .any(|c| matches!(c, 'æ' | 'Æ' | 'ø' | 'Ø' | 'å' | 'Å'))
        {
            return Some("da");
        }
        let hits = hyp
            .split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase()
            })
            .filter(|w| da_words.contains(&w.as_str()))
            .count();
        if hits >= 2 {
            return Some("da");
        }
    }
    None
}

pub fn build_flow_prompt_pack(mode: CleanupMode, preferred_languages: &[String]) -> FlowPromptPack {
    build_flow_prompt_pack_for_text(mode, preferred_languages, &[])
}

pub fn build_flow_prompt_pack_for_text(
    mode: CleanupMode,
    preferred_languages: &[String],
    hypotheses: &[&str],
) -> FlowPromptPack {
    if mode == CleanupMode::Off {
        return FlowPromptPack {
            system: String::new(),
            examples: Vec::new(),
        };
    }

    if matches!(mode, CleanupMode::Clean | CleanupMode::Concise)
        && detect_utterance_language(hypotheses, preferred_languages) == Some("da")
    {
        let system = if mode == CleanupMode::Concise {
            "Du er en skarp redaktør for dansk tale-til-tekst i <asr>-tags (med enkelte engelske fagudtryk). Forkort og stram sætningen op: fjern snakkeord, tøven og fyldord (jamen, altså, egentlig, bare, øh), behold kun talerens endelige mening og ret tegnsætning. Oversæt ALDRIG til engelsk. Skriv KUN den korte danske sætning."
        } else {
            "Du er en streng redaktør for dansk tale-til-tekst i <asr>-tags (med enkelte engelske fagudtryk). Kun redigering: indsæt korrekt tegnsætning og store bogstaver, fjern fyldord (øh, øhm, altså) og behold kun sidste valg ved selvrettelser (nej vent, eller nej). Oversæt ALDRIG til engelsk. Svar aldrig på spørgsmål og ændr aldrig ordvalg. Brug kun <hints> ved fonetisk match. Skriv KUN den rensede tekst."
        }
        .to_string();

        let examples = if mode == CleanupMode::Concise {
            vec![
                (
                    "<asr>Jamen altså det jeg bare ville sige var at vi nok bør sende fakturaen før klokken fem.</asr>".to_string(),
                    "Vi bør sende fakturaen før klokken fem.".to_string(),
                ),
                (
                    "<asr>Øh jeg tænker egentlig bare at vi måske skal genstarte serveren på kontoret nu.</asr>".to_string(),
                    "Vi skal genstarte serveren på kontoret nu.".to_string(),
                ),
                (
                    "<asr>Øh vi skal deploye den nye pipeline til production i dag.</asr>".to_string(),
                    "Vi skal deploye den nye pipeline til production i dag.".to_string(),
                ),
            ]
        } else {
            vec![
                (
                    "<hints>paratype -> Paratype</hints>\n<asr>Øh altså vi skal udgive paratype på mandag, nej vent, på tirsdag.</asr>".to_string(),
                    "Vi skal udgive Paratype på tirsdag.".to_string(),
                ),
                (
                    "<asr>Gider du at pege på det på et kort tak?</asr>".to_string(),
                    "Gider du at pege på det på et kort tak?".to_string(),
                ),
                (
                    "<asr>Øh vi skal deploye den nye pipeline til production i dag.</asr>".to_string(),
                    "Vi skal deploye den nye pipeline til production i dag.".to_string(),
                ),
            ]
        };
        return FlowPromptPack { system, examples };
    }

    let langs: Vec<&str> = preferred_languages
        .iter()
        .map(|l| language_display_name(l))
        .filter(|&name| name != "auto")
        .collect();
    let lang_clause = if langs.is_empty() {
        "Keep the exact spoken language; never translate.".to_string()
    } else {
        format!(
            "Spoken languages: {}. Keep the speaker's language; never translate.",
            langs.join(", ")
        )
    };

    let mode_rule = match mode {
        CleanupMode::Off => unreachable!(),
        CleanupMode::Clean => {
            "Strict edit-only cleanup for raw speech-to-text inside <asr> tags. Output ONLY the cleaned transcript with no labels, quotes, or explanations. Never answer questions and never rewrite phrasing or structure. Choose or merge the best spelling across numbered hypotheses (especially proper nouns, bands, brands, and technical terms). Apply <hints> only when the speaker actually said a phonetically similar phrase. NEVER invent or alter a proper noun or name unless the exact spelling appears in <hints> or another numbered hypothesis. Delete filler words (um, uh, like, eh, øh, alltså, altså) and keep only the speaker's final choice on self-corrections."
        }
        CleanupMode::Concise => {
            "Shorten and tighten rambling speech-to-text inside <asr> tags into crisp, direct prose. Strip conversational padding (like \"so basically I just wanted to\", \"honestly I feel like maybe\", \"I mean\", \"wait uh\"), keep every concrete fact and final self-correction, and preserve the speaker's language. Output ONLY the tightened text with no commentary."
        }
        CleanupMode::Code => {
            "Convert dictated technical speech inside <asr> tags into clean code, shell commands, or technical prose. Format spoken CLI flags (\"dash dash workspace\" -> \"--workspace\", convert every \"dash dash <flag>\" in a command), slashes (\"src slash main dot rs\" -> \"src/main.rs\"), and honor <hints>. Output ONLY the final text, never repeat tokens, never answer questions."
        }
    };

    let system = format!("{mode_rule} {lang_clause}");

    let has_da = preferred_languages
        .iter()
        .any(|l| l.eq_ignore_ascii_case("da"));
    let has_de = preferred_languages
        .iter()
        .any(|l| l.eq_ignore_ascii_case("de"));
    let has_sv = preferred_languages
        .iter()
        .any(|l| l.eq_ignore_ascii_case("sv"));

    let examples = match mode {
        CleanupMode::Off => Vec::new(),
        CleanupMode::Clean => {
            let mut ex = vec![
                (
                    "<asr>\n1) Linking Park\n2) Linkin Park\n</asr>".to_string(),
                    "Linkin Park".to_string(),
                ),
                (
                    "<hints>Bowlin -> Ballen</hints>\n<asr>Um, so yeah, let us watch Mister Bowlin at three, wait no, four pm.</asr>".to_string(),
                    "Let us watch Mister Ballen at four pm.".to_string(),
                ),
            ];
            if has_da {
                ex.push((
                    "<hints>paratype -> Paratype</hints>\n<asr>Øh altså vi skal udgive paratype på mandag, nej vent, på tirsdag.</asr>".to_string(),
                    "Vi skal udgive Paratype på tirsdag.".to_string(),
                ));
            } else if has_de {
                ex.push((
                    "<hints>paratype -> Paratype</hints>\n<asr>Ähm also wir sollten paratype am Montag, nein warte, am Dienstag veröffentlichen.</asr>".to_string(),
                    "Wir sollten Paratype am Dienstag veröffentlichen.".to_string(),
                ));
            } else if has_sv {
                ex.push((
                    "<hints>paratype -> Paratype</hints>\n<asr>Eh alltså vi släpper paratype på måndag, nej vänta, på tisdag.</asr>".to_string(),
                    "Vi släpper Paratype på tisdag.".to_string(),
                ));
            }
            ex.push((
                "<asr>Should we ship this on Monday or wait until Tuesday?</asr>".to_string(),
                "Should we ship this on Monday or wait until Tuesday?".to_string(),
            ));
            ex
        }
        CleanupMode::Concise => vec![
            (
                "<asr>So basically I just wanted to say I think we should maybe ship the fix tomorrow morning.</asr>".to_string(),
                "We should ship the fix tomorrow morning.".to_string(),
            ),
            (
                "<asr>Like honestly I feel like we could probably delete the old cache files first.</asr>".to_string(),
                "Let us delete the old cache files first.".to_string(),
            ),
            (
                "<asr>Wait uh I mean please avoid merging anything until CI finishes.</asr>".to_string(),
                "Please avoid merging anything until CI finishes.".to_string(),
            ),
        ],
        CleanupMode::Code => vec![
            (
                "<asr>run cargo test dash dash workspace dash dash all targets</asr>".to_string(),
                "cargo test --workspace --all-targets".to_string(),
            ),
            (
                "<hints>paratype -> Paratype</hints>\n<asr>um check core slash main dot rs for paratype</asr>".to_string(),
                "check core/main.rs for Paratype".to_string(),
            ),
            (
                "<asr>\n1) Linking Park\n2) Linkin Park\n</asr>".to_string(),
                "Linkin Park".to_string(),
            ),
        ],
    };

    FlowPromptPack { system, examples }
}

pub fn build_whisper_initial_prompt(vocabulary: &[String], replacements: &[String]) -> String {
    let mut terms: Vec<String> = Vec::new();
    let mut push_unique = |cand: &str| {
        let t = cand.trim();
        if t.len() < 2 {
            return;
        }
        if !terms
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(t))
        {
            terms.push(t.to_string());
        }
    };
    for v in vocabulary {
        push_unique(v);
    }
    for r in replacements {
        if let Some((_, right)) = guardrails::parse_replacement_rule(r) {
            push_unique(&right);
        }
    }
    let mut out = String::new();
    for term in terms.into_iter().take(40) {
        let add_len = if out.is_empty() { 0 } else { 2 } + term.len();
        if out.len() + add_len > 300 {
            break;
        }
        if !out.is_empty() {
            out.push_str(", ");
        }
        out.push_str(&term);
    }
    out
}

pub fn format_flow_user_prompt(hypotheses: &[&str], hints: &[PhoneticHint]) -> String {
    let clean_hyps: Vec<&str> = hypotheses
        .iter()
        .map(|h| h.trim())
        .filter(|h| !h.is_empty())
        .collect();
    let asr_block = if clean_hyps.len() <= 1 {
        let single = clean_hyps.first().copied().unwrap_or("");
        format!("<asr>{single}</asr>")
    } else {
        let numbered: Vec<String> = clean_hyps
            .iter()
            .enumerate()
            .map(|(i, h)| format!("{}) {h}", i + 1))
            .collect();
        format!("<asr>\n{}\n</asr>", numbered.join("\n"))
    };

    if hints.is_empty() {
        asr_block
    } else {
        let hint_list: Vec<String> = hints
            .iter()
            .map(|h| {
                if h.heard.eq_ignore_ascii_case(&h.canonical) {
                    h.canonical.clone()
                } else {
                    format!("{} -> {}", h.heard, h.canonical)
                }
            })
            .collect();
        format!("<hints>{}</hints>\n{asr_block}", hint_list.join(", "))
    }
}

pub fn build_flow_system_prompt(mode: CleanupMode, vocabulary: &[String]) -> String {
    let pack = build_flow_prompt_pack(mode, &["en".to_string(), "da".to_string()]);
    if pack.system.is_empty() || vocabulary.is_empty() {
        pack.system
    } else {
        format!("{} Vocabulary: {}.", pack.system, vocabulary.join(", "))
    }
}

pub fn clean_with_flow_fail_open(cfg: &FlowConfig, raw_text: &str) -> FlowOutcome {
    let hyps = [raw_text];
    clean_hypotheses_with_http_fail_open(cfg, &hyps, &[])
}

pub fn clean_hypotheses_with_http_fail_open(
    cfg: &FlowConfig,
    hypotheses: &[&str],
    preferred_languages: &[String],
) -> FlowOutcome {
    let aliased_storage: Vec<String> = hypotheses
        .iter()
        .map(|h| apply_exact_aliases(h.trim(), &cfg.replacements))
        .filter(|h| !h.is_empty())
        .collect();
    let hyp_refs: Vec<&str> = aliased_storage.iter().map(String::as_str).collect();
    let fallback = hyp_refs.first().copied().unwrap_or("").to_string();

    if fallback.is_empty() || cfg.mode == CleanupMode::Off {
        return FlowOutcome {
            text: fallback,
            cleaned: false,
            elapsed_ms: 0.0,
            fallback_reason: None,
        };
    }

    let hints = retrieve_phonetic_hints(&hyp_refs, &cfg.vocabulary, 5);
    if cfg.fast_path_bypass
        && should_skip_llm_fast_path_with_limit(
            cfg.mode,
            &hyp_refs,
            &hints,
            cfg.fast_path_max_words as usize,
        )
    {
        return FlowOutcome {
            text: fallback,
            cleaned: false,
            elapsed_ms: 0.0,
            fallback_reason: Some("fast_path_bypass".to_string()),
        };
    }

    let pack = build_flow_prompt_pack_for_text(cfg.mode, preferred_languages, &hyp_refs);
    let user_prompt = format_flow_user_prompt(&hyp_refs, &hints);
    let max_tokens = compute_flow_max_tokens(cfg, &fallback);

    let t0 = Instant::now();
    match call_flow_endpoint(cfg, &pack, &user_prompt, max_tokens) {
        Ok(raw_llm) => {
            let decision = verify_llm_output(&hyp_refs, &raw_llm, cfg.mode);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            FlowOutcome {
                text: decision.text,
                cleaned: decision.accepted_llm,
                elapsed_ms,
                fallback_reason: if decision.accepted_llm {
                    None
                } else {
                    Some(decision.reason.to_string())
                },
            }
        }
        Err(err) => FlowOutcome {
            text: fallback,
            cleaned: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            fallback_reason: Some(err.to_string()),
        },
    }
}

fn call_flow_endpoint(
    cfg: &FlowConfig,
    pack: &FlowPromptPack,
    user_prompt: &str,
    max_tokens: usize,
) -> Result<String, InjectError> {
    let url = api_url(&cfg.endpoint, "chat/completions");
    let client = Client::builder()
        .timeout(Duration::from_millis(cfg.timeout_ms.max(300)))
        .build()
        .map_err(|e| InjectError::Http(e.to_string()))?;

    let mut messages = vec![json!({ "role": "system", "content": pack.system })];
    for (u, a) in &pack.examples {
        messages.push(json!({ "role": "user", "content": u }));
        messages.push(json!({ "role": "assistant", "content": a }));
    }
    messages.push(json!({ "role": "user", "content": user_prompt }));

    let payload = json!({
        "model": cfg.model,
        "temperature": 0.0,
        "min_p": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": { "enable_thinking": false },
        "messages": messages,
    });

    let key = resolve_api_key(&cfg.api_key, &cfg.api_key_env);
    let send = |body: &serde_json::Value| {
        let mut req = client.post(&url).json(body);
        if let Some(k) = &key {
            req = req.bearer_auth(k);
        }
        req.send().map_err(|e| InjectError::Http(e.to_string()))
    };

    let mut resp = send(&payload)?;
    if matches!(resp.status().as_u16(), 400 | 422) {
        // llama.cpp extensions are rejected by stricter OpenAI-compatible APIs.
        resp = send(&json!({
            "model": cfg.model,
            "max_completion_tokens": max_tokens,
            "messages": payload["messages"],
        }))?;
    }
    if !resp.status().is_success() {
        return Err(InjectError::Http(format!("status {}", resp.status())));
    }
    let body: serde_json::Value = resp.json().map_err(|e| InjectError::Http(e.to_string()))?;
    let content = body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    Ok(content.to_string())
}

pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let num_samples = samples.len() as u32;
    let data_bytes = num_samples * 2;
    let riff_size = 36 + data_bytes;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        buf.extend_from_slice(&clamped.to_le_bytes());
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_think_blocks_cleanly() {
        let raw = "<think>reasoning step</think>\nHello, world!";
        assert_eq!(strip_thinking_blocks(raw), "Hello, world!");

        let stray = "</think>Hi there";
        assert_eq!(strip_thinking_blocks(stray), "Hi there");
    }

    #[test]
    fn flow_mode_off_passes_through_without_network() {
        let cfg = FlowConfig::default();
        let res = clean_with_flow_fail_open(&cfg, "  hello paratype  ");
        assert_eq!(res.text, "hello paratype");
        assert!(!res.cleaned);
        assert!(res.fallback_reason.is_none());
    }

    #[test]
    fn flow_fails_open_when_loopback_port_closed() {
        let cfg = FlowConfig {
            mode: CleanupMode::Clean,
            endpoint: "http://127.0.0.1:59999".to_string(),
            timeout_ms: 350,
            fast_path_bypass: false,
            ..FlowConfig::default()
        };
        let res = clean_with_flow_fail_open(&cfg, "raw fallback sentence");
        assert_eq!(res.text, "raw fallback sentence");
        assert!(!res.cleaned);
        assert!(res.fallback_reason.is_some());
    }

    #[test]
    fn requested_trailing_space_survives_injection() {
        assert_eq!(injectable("  hello ").as_deref(), Some("hello "));
        assert_eq!(injectable("   "), None);
    }

    #[test]
    fn printed_text_cannot_carry_terminal_escapes() {
        assert_eq!(
            displayable("ok\u{1b}]52;c;AAAA\u{7}\r\nnext\tline"),
            "ok]52;c;AAAA  next line"
        );
    }

    #[test]
    fn tabs_become_spaces_and_backslashes_stay_text() {
        assert_eq!(injectable("a\tb").as_deref(), Some("a b"));
        assert_eq!(injectable("\t$(id)\t.").as_deref(), Some("$(id) ."));
        assert_eq!(injectable("x\\n").as_deref(), Some("x\\n"));
    }

    #[test]
    fn clipboard_restore_keeps_images_and_prefers_text() {
        assert_eq!(
            pick_clipboard_type("image/png\nimage/bmp\n"),
            Some("image/png")
        );
        assert_eq!(
            pick_clipboard_type("text/html\ntext/plain\n"),
            Some("text/plain")
        );
        assert_eq!(pick_clipboard_type(""), None);
    }

    #[test]
    fn transcripts_are_redacted_by_default() {
        assert_eq!(redact("secret words", false), "<12 chars>");
        assert_eq!(redact("hi", true), "\"hi\"");
    }

    #[test]
    fn api_urls_and_cleartext_detection() {
        for base in ["http://h:1", "http://h:1/", "http://h:1/v1/"] {
            assert_eq!(api_url(base, "x"), "http://h:1/v1/x");
        }
        assert!(is_cleartext_remote("http://example.com/v1"));
        assert!(!is_cleartext_remote("https://example.com"));
        assert!(!is_cleartext_remote("http://127.0.0.1:8080"));
        assert!(!is_cleartext_remote("http://[::1]:8080"));
        assert!(!is_cleartext_remote("http://localhost/v1"));
        assert!(is_cleartext_remote("HTTP://example.com"));
        assert!(is_cleartext_remote("http://127.0.0.1:80@example.com/v1"));
    }

    #[test]
    fn encodes_valid_riff_wav_header() {
        let wav = encode_wav_pcm16(&[0.0, 0.5, -0.5], 16_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + 6);
    }

    #[test]
    fn wayland_strategy_prefers_wtype_then_wl_copy_plus_ydotool() {
        let base = InjectDoctorReport {
            display_server: DisplayServer::Wayland,
            has_wl_copy: false,
            has_wl_paste: false,
            has_wtype: false,
            has_ydotool: false,
            has_xsel: false,
            has_xdotool: false,
        };
        assert_eq!(select_wayland_strategy(&base), "none");

        let with_wtype = InjectDoctorReport {
            has_wtype: true,
            has_wl_copy: true,
            ..base.clone()
        };
        assert_eq!(select_wayland_strategy(&with_wtype), "wtype");

        let kde_plasma = InjectDoctorReport {
            has_wl_copy: true,
            has_ydotool: true,
            ..base.clone()
        };
        assert_eq!(select_wayland_strategy(&kde_plasma), "wl-copy+ydotool");

        let clipboard_only = InjectDoctorReport {
            has_wl_copy: true,
            ..base.clone()
        };
        assert_eq!(select_wayland_strategy(&clipboard_only), "wl-copy");

        let ydotool_only = InjectDoctorReport {
            has_ydotool: true,
            ..base
        };
        assert_eq!(select_wayland_strategy(&ydotool_only), "ydotool");
    }

    #[test]
    fn flow_prompt_pack_formats_multilang_and_nbest_cleanly() {
        let pack = build_flow_prompt_pack(CleanupMode::Clean, &["en".into(), "da".into()]);
        assert!(pack.system.contains("English (en)"));
        assert!(pack.system.contains("Danish (da)"));
        assert!(pack.examples.len() >= 4);

        let prompt = format_flow_user_prompt(
            &["Linking Park", "Linkin Park"],
            &[PhoneticHint {
                heard: "Bowlin".into(),
                canonical: "Ballen".into(),
                score: 0.9,
            }],
        );
        assert!(prompt.starts_with("<hints>Bowlin -> Ballen</hints>"));
        assert!(prompt.contains("1) Linking Park"));
        assert!(prompt.contains("2) Linkin Park"));

        let w_prompt = build_whisper_initial_prompt(
            &["Paratype".into(), "Olsen-banden".into(), "paratype".into()],
            &["Ove Sproy => Ove Sprogøe".into()],
        );
        assert_eq!(w_prompt, "Paratype, Olsen-banden, Ove Sprogøe");

        let mut fcfg = FlowConfig::default();
        assert_eq!(compute_flow_max_tokens(&fcfg, "hello world"), 30);
        fcfg.dynamic_max_tokens = false;
        fcfg.max_tokens = 192;
        assert_eq!(compute_flow_max_tokens(&fcfg, "hello world"), 192);
        assert!(should_skip_llm_fast_path_with_limit(
            CleanupMode::Clean,
            &["five words right here now"],
            &[],
            5
        ));
        assert!(!should_skip_llm_fast_path_with_limit(
            CleanupMode::Clean,
            &["five words right here now"],
            &[],
            4
        ));
    }
}
