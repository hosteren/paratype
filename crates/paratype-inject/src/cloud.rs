//! Cloud models over the OpenAI chat format: where they live, what they are called,
//! and which request each of them accepts.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use reqwest::blocking::{Client, Response};
use serde_json::{json, Value};

use crate::remote::{api_url, resolve_api_key};
use crate::{FlowConfig, FlowPromptPack, InjectError};

pub struct Provider {
    pub name: &'static str,
    pub url: &'static str,
    /// Where a person gets a key.
    pub keys: &'static str,
    /// Also turns speech into text.
    pub speech: bool,
}

const fn provider(
    name: &'static str,
    url: &'static str,
    keys: &'static str,
    speech: bool,
) -> Provider {
    Provider {
        name,
        url,
        keys,
        speech,
    }
}

/// Alphabetical. Model names are asked for, never listed here: they change too often.
pub const PROVIDERS: &[Provider] = &[
    provider(
        "Anthropic",
        "https://api.anthropic.com/v1",
        "platform.claude.com/settings/keys",
        false,
    ),
    provider(
        "Google Gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "aistudio.google.com/apikey",
        false,
    ),
    provider(
        "Groq",
        "https://api.groq.com/openai/v1",
        "console.groq.com/keys",
        true,
    ),
    provider(
        "Mistral",
        "https://api.mistral.ai/v1",
        "console.mistral.ai/api-keys",
        true,
    ),
    provider(
        "OpenAI",
        "https://api.openai.com/v1",
        "platform.openai.com/api-keys",
        true,
    ),
    provider(
        "OpenRouter",
        "https://openrouter.ai/api/v1",
        "openrouter.ai/settings/keys",
        false,
    ),
];

fn host(url: &str) -> Option<String> {
    let url = reqwest::Url::parse(url.trim()).ok()?;
    url.host_str().map(str::to_lowercase)
}

/// The provider an address belongs to, if it is one we know.
pub fn provider_of(url: &str) -> Option<&'static Provider> {
    let host = host(url)?;
    PROVIDERS
        .iter()
        .find(|p| p.url.split('/').nth(2) == Some(&host))
}

pub(crate) fn unreachable(err: &reqwest::Error) -> InjectError {
    InjectError::Server(if err.is_timeout() {
        "the server took too long".to_string()
    } else if err.is_connect() {
        "could not reach the server".to_string()
    } else {
        format!("the connection failed ({err})")
    })
}

/// What went wrong, in words. The server's own text stays out: it can hold part of a key.
pub(crate) fn refused(status: u16) -> InjectError {
    InjectError::Server(match status {
        401 | 403 => "the server refused the API key".to_string(),
        402 => "the account has no credit left".to_string(),
        404 => "the server does not know this model or address".to_string(),
        429 => "too many requests, or no credit left".to_string(),
        500.. => format!("the server has a problem ({status})"),
        _ => format!("the server refused the request ({status})"),
    })
}

/// The optional parts of a request. Servers disagree on all of them.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Shape {
    /// llama.cpp's own fields.
    llama: bool,
    /// `max_completion_tokens` instead of `max_tokens`.
    new_limit: bool,
    temperature: bool,
    effort: Option<&'static str>,
}

const LLAMA: Shape = Shape {
    llama: true,
    new_limit: false,
    temperature: true,
    effort: None,
};
const CLOUD: Shape = Shape {
    llama: false,
    new_limit: true,
    temperature: true,
    effort: Some("none"),
};

impl Shape {
    fn body(self, model: &str, messages: &Value, max_tokens: usize) -> Value {
        let mut body = json!({ "model": model, "messages": messages });
        if self.llama {
            body["min_p"] = json!(0.0);
            body["chat_template_kwargs"] = json!({ "enable_thinking": false });
        }
        if self.temperature {
            body["temperature"] = json!(0.0);
        }
        if let Some(effort) = self.effort {
            body["reasoning_effort"] = json!(effort);
        }
        // Thinking counts as output, so a model that may think needs room for it.
        let thinks = !self.llama && self.effort != Some("none");
        let limit = max_tokens + if thinks { 1000 } else { 0 };
        body[if self.new_limit {
            "max_completion_tokens"
        } else {
            "max_tokens"
        }] = json!(limit);
        body
    }

    /// What to try after a refusal, going by what the server complained about.
    fn after(self, complaint: &str) -> Option<Self> {
        let complaint = complaint.to_lowercase();
        let about = |words: &[&str]| words.iter().any(|w| complaint.contains(w));
        let mut next = self;
        if self.llama {
            return Some(CLOUD);
        } else if self.effort.is_some() && about(&["reasoning", "effort", "thinking"]) {
            let unknown = about(&["unrecognized", "unknown", "unsupported parameter", "extra"]);
            next.effort = match self.effort {
                Some("none") if !unknown => Some("minimal"),
                Some("minimal") if !unknown => Some("low"),
                _ => None,
            };
        } else if self.temperature && about(&["temperature"]) {
            next.temperature = false;
        } else if self.new_limit && about(&["max_completion_tokens"]) {
            next.new_limit = false;
        } else if self.effort.is_some() {
            next.effort = None;
        } else if self.temperature {
            next.temperature = false;
        } else if self.new_limit {
            next.new_limit = false;
        } else {
            return None;
        }
        Some(next)
    }
}

/// The shape each model accepted, so only the first request has to search.
static ACCEPTED: Mutex<Option<HashMap<String, Shape>>> = Mutex::new(None);

pub(crate) fn chat(
    cfg: &FlowConfig,
    pack: &FlowPromptPack,
    user_prompt: &str,
    max_tokens: usize,
) -> Result<String, InjectError> {
    let known = provider_of(&cfg.endpoint).is_some();
    // The default wait suits a server at home.
    let wait = if known {
        cfg.timeout_ms.max(8_000)
    } else {
        cfg.timeout_ms.max(300)
    };
    let client = Client::builder()
        .timeout(Duration::from_millis(wait))
        .build()
        .map_err(|e| InjectError::Http(e.to_string()))?;
    let mut messages = vec![json!({ "role": "system", "content": pack.system })];
    for (user, assistant) in &pack.examples {
        messages.push(json!({ "role": "user", "content": user }));
        messages.push(json!({ "role": "assistant", "content": assistant }));
    }
    messages.push(json!({ "role": "user", "content": user_prompt }));
    let messages = Value::Array(messages);
    let url = api_url(&cfg.endpoint, "chat/completions");
    let key = resolve_api_key(&cfg.api_key, &cfg.api_key_env);

    let name = format!("{url} {}", cfg.model);
    let accepted = || ACCEPTED.lock().unwrap_or_else(PoisonError::into_inner);
    let first = accepted().as_ref().and_then(|m| m.get(&name).copied());
    let mut shape = first.unwrap_or(if known { CLOUD } else { LLAMA });
    loop {
        let mut request = client
            .post(&url)
            .json(&shape.body(&cfg.model, &messages, max_tokens));
        if let Some(key) = &key {
            request = request.bearer_auth(key);
        }
        let reply = request.send().map_err(|e| unreachable(&e))?;
        let status = reply.status().as_u16();
        let complaint = match status {
            200..=299 => {
                let body = read_json(reply)?;
                let choice = &body["choices"][0];
                let text = choice["message"]["content"].as_str().unwrap_or_default();
                if !text.trim().is_empty() || choice["finish_reason"] != "length" {
                    accepted().get_or_insert_default().insert(name, shape);
                    return Ok(text.to_string());
                }
                // It spent the whole answer on thinking.
                "thinking".to_string()
            }
            400 | 422 => reply.text().unwrap_or_default(),
            _ => return Err(refused(status)),
        };
        shape = shape.after(&complaint).ok_or_else(|| refused(status))?;
    }
}

fn read_json(reply: Response) -> Result<Value, InjectError> {
    reply
        .json()
        .map_err(|_| InjectError::Server("the server's answer made no sense".to_string()))
}

/// Names that do something else than write text.
const NOT_CHAT: &[&str] = &[
    "embed",
    "tts",
    "whisper",
    "transcri",
    "image",
    "audio",
    "realtime",
    "moderation",
    "dall-e",
    "sora",
    "veo",
    "imagen",
    "ocr",
    "guard",
    "voxtral",
    "speech",
    "orpheus",
    "live",
];
const SPEECH: &[&str] = &["whisper", "transcri", "voxtral"];

/// The models this key can use, for speech or for text.
pub fn list_models(url: &str, key: &str, speech: bool) -> Result<Vec<String>, InjectError> {
    let client = Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| InjectError::Http(e.to_string()))?;
    let mut request = client.get(api_url(url, "models"));
    if !key.is_empty() {
        request = if provider_of(url).is_some_and(|p| p.name == "Anthropic") {
            // Only its chat address takes the key the usual way.
            request
                .header("x-api-key", key)
                .header("anthropic-version", "2023-06-01")
                .query(&[("limit", "1000")])
        } else {
            request.bearer_auth(key)
        };
    }
    let reply = request.send().map_err(|e| unreachable(&e))?;
    if !reply.status().is_success() {
        return Err(refused(reply.status().as_u16()));
    }
    let body = read_json(reply)?;
    let mut names: Vec<String> = body["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["id"].as_str())
        .map(|id| id.strip_prefix("models/").unwrap_or(id).to_string())
        .filter(|id| {
            let id = id.to_lowercase();
            let any = |words: &[&str]| words.iter().any(|w| id.contains(w));
            if speech {
                any(SPEECH)
            } else {
                !any(NOT_CHAT)
            }
        })
        .collect();
    names.sort();
    names.dedup();
    if names.is_empty() {
        return Err(InjectError::Server(
            "the server lists no fitting models: type the name yourself".to_string(),
        ));
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn providers_are_found_by_host_only() {
        assert_eq!(
            provider_of("https://API.openai.com/v1/").map(|p| p.name),
            Some("OpenAI")
        );
        assert!(provider_of("https://api.openai.com.evil.example/v1").is_none());
        assert!(provider_of("https://api.openai.com@evil.example/v1").is_none());
        assert!(provider_of("http://127.0.0.1:8080").is_none());
        for p in PROVIDERS {
            assert_eq!(provider_of(p.url).map(|q| q.name), Some(p.name));
            assert!(p.url.starts_with("https://"));
        }
    }

    #[test]
    fn every_search_ends() {
        for complaint in [
            "",
            "reasoning_effort",
            "temperature",
            "max_completion_tokens",
        ] {
            let mut shape = Some(LLAMA);
            let mut tries = 0;
            while let Some(s) = shape {
                tries += 1;
                assert!(tries < 9, "{complaint}");
                shape = s.after(complaint);
            }
        }
    }
}
