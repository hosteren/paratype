//! What the language model is told, per cleanup mode. The defaults are
//! `prompts/default.toml`; a user file with the same sections replaces any of them.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{detect_utterance_language, language_display_name, CleanupMode, FlowPromptPack};

/// Sections a file may have. `-da` is used when the words heard are Danish.
pub const SECTIONS: [&str; 5] = ["clean", "clean-da", "concise", "concise-da", "code"];

/// The engine holds 1,536 tokens for the prompt, the dictation and the answer.
const MAX_CHARS: usize = 4000;

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Example {
    /// Use this example only if the user speaks this language.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub language: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub hints: String,
    /// One line per guess from speech recognition.
    pub heard: String,
    pub typed: String,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prompt {
    pub instructions: String,
    #[serde(default)]
    pub examples: Vec<Example>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptSet(BTreeMap<String, Prompt>);

impl Default for PromptSet {
    fn default() -> Self {
        Self(
            parse(include_str!("../../../prompts/default.toml"))
                .expect("prompts/default.toml is checked by the tests"),
        )
    }
}

fn parse(raw: &str) -> Result<BTreeMap<String, Prompt>, String> {
    let sections: BTreeMap<String, Prompt> =
        toml::from_str(raw).map_err(|e| e.message().to_string())?;
    for (name, prompt) in &sections {
        check(name, prompt)?;
    }
    Ok(sections)
}

fn check(name: &str, prompt: &Prompt) -> Result<(), String> {
    if !SECTIONS.contains(&name) {
        return Err(format!("no prompt named {name:?}"));
    }
    if prompt.instructions.trim().is_empty() {
        return Err(format!("{name}: the instructions are empty"));
    }
    let examples = prompt.examples.iter();
    let size = prompt.instructions.chars().count()
        + examples
            .map(|e| e.heard.chars().count() + e.typed.chars().count())
            .sum::<usize>();
    if size > MAX_CHARS {
        return Err(format!(
            "{name}: {size} characters leave no room for what you say (limit {MAX_CHARS})"
        ));
    }
    if prompt.instructions.contains('\0') {
        return Err(format!("{name}: contains a null character"));
    }
    Ok(())
}

impl PromptSet {
    /// The defaults with the sections of `raw` on top.
    pub fn with_overrides(raw: &str) -> Result<Self, String> {
        let mut set = Self::default();
        set.0.extend(parse(raw)?);
        Ok(set)
    }

    /// The user's prompts, or the defaults plus what is wrong with the user's file.
    pub fn load(path: &Path) -> (Self, Option<String>) {
        if !path.exists() {
            return (Self::default(), None);
        }
        let read = fs::read_to_string(path).map_err(|e| e.to_string());
        match read.and_then(|raw| Self::with_overrides(&raw)) {
            Ok(set) => (set, None),
            Err(err) => (
                Self::default(),
                Some(format!("prompts.toml: {err}; using the defaults")),
            ),
        }
    }

    /// Only the sections that differ from the defaults, or `None` if none do.
    pub fn overrides_toml(&self) -> Option<String> {
        let defaults = Self::default();
        let changed: BTreeMap<_, _> = self
            .0
            .iter()
            .filter(|(name, prompt)| defaults.0.get(*name) != Some(*prompt))
            .collect();
        if changed.is_empty() {
            return None;
        }
        toml::to_string_pretty(&changed).ok()
    }

    pub fn get(&self, section: &str) -> &Prompt {
        &self.0[section]
    }

    pub fn set(&mut self, section: &str, prompt: Prompt) -> Result<(), String> {
        check(section, &prompt)?;
        self.0.insert(section.to_string(), prompt);
        Ok(())
    }

    /// The messages to send for this mode, these languages and these words.
    pub fn pack(
        &self,
        mode: CleanupMode,
        languages: &[String],
        hypotheses: &[&str],
    ) -> FlowPromptPack {
        self.pack_with_note(mode, languages, hypotheses, "")
    }

    /// Same as `pack`, appending a sanitized per-app context tone hint when non-empty.
    pub fn pack_with_note(
        &self,
        mode: CleanupMode,
        languages: &[String],
        hypotheses: &[&str],
        prompt_note: &str,
    ) -> FlowPromptPack {
        let base = match mode {
            CleanupMode::Off => {
                return FlowPromptPack {
                    system: String::new(),
                    examples: Vec::new(),
                }
            }
            CleanupMode::Clean => "clean",
            CleanupMode::Concise => "concise",
            CleanupMode::Code => "code",
        };
        let routed = detect_utterance_language(hypotheses, languages)
            .map(|lang| format!("{base}-{lang}"))
            .and_then(|name| self.0.get(&name));
        let prompt = routed.unwrap_or(&self.0[base]);
        let mut system = prompt.instructions.trim().to_string();
        if routed.is_none() {
            system.push(' ');
            system.push_str(&language_clause(languages));
        }
        let clean_note = crate::app_context::sanitize_prompt_note(prompt_note);
        if !clean_note.is_empty() {
            system.push(' ');
            system.push_str(&clean_note);
        }
        let spoken = |e: &&Example| {
            e.language.is_empty()
                || languages
                    .iter()
                    .any(|l| l.eq_ignore_ascii_case(&e.language))
        };
        let turn = |e: &Example| (user_turn(&e.heard, &e.hints), e.typed.clone());
        FlowPromptPack {
            system,
            examples: prompt.examples.iter().filter(spoken).map(turn).collect(),
        }
    }
}

fn language_clause(languages: &[String]) -> String {
    let names: Vec<&str> = languages
        .iter()
        .map(|l| language_display_name(l))
        .filter(|&name| name != "auto")
        .collect();
    if names.is_empty() {
        "Keep the exact spoken language; never translate.".to_string()
    } else {
        format!(
            "Spoken languages: {}. Keep the speaker's language; never translate.",
            names.join(", ")
        )
    }
}

fn user_turn(heard: &str, hints: &str) -> String {
    let guesses: Vec<&str> = heard.lines().collect();
    crate::user_message(&guesses, hints)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_complete_and_an_override_changes_one_section() {
        let set = PromptSet::default();
        for section in SECTIONS {
            assert!(!set.get(section).examples.is_empty(), "{section}");
        }
        assert_eq!(set.overrides_toml(), None);

        let mine = PromptSet::with_overrides("[code]\ninstructions = 'Shout.'\n").unwrap();
        assert_eq!(mine.get("code").instructions, "Shout.");
        assert_eq!(mine.get("clean"), set.get("clean"));
        let saved = mine.overrides_toml().unwrap();
        assert!(!saved.contains("[clean"));
        assert_eq!(PromptSet::with_overrides(&saved).unwrap(), mine);
    }

    #[test]
    fn a_broken_file_is_explained_not_used() {
        for (raw, why) in [
            ("[cleen]\ninstructions = 'x'\n", "no prompt named"),
            ("[clean]\ninstructions = ' '\n", "empty"),
            ("[clean]\ninstruction = 'x'\n", "unknown field"),
        ] {
            let err = PromptSet::with_overrides(raw).unwrap_err();
            assert!(err.contains(why), "{err}");
        }
        let long = format!("[clean]\ninstructions = '{}'\n", "x".repeat(5000));
        assert!(PromptSet::with_overrides(&long)
            .unwrap_err()
            .contains("no room"));
    }

    #[test]
    fn examples_for_other_languages_are_left_out() {
        let set = PromptSet::default();
        let count = |langs: &[&str]| {
            let langs: Vec<String> = langs.iter().map(ToString::to_string).collect();
            set.pack(CleanupMode::Clean, &langs, &[]).examples.len()
        };
        assert_eq!(count(&["en", "de"]), count(&["en"]) + 1);
    }
}
