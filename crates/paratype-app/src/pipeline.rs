//! From a finished recording to typed text.

use super::*;

pub(crate) enum JobKind {
    Dictate,
    Rewrite { selection: String },
}

/// One recording on its way to text.
pub(crate) struct Job {
    pub(crate) cfg: AppConfig,
    pub(crate) engine: Option<Arc<Sleeper<Engine>>>,
    pub(crate) flow_engine: Option<Arc<Sleeper<FlowEngine>>>,
    pub(crate) samples: Vec<f32>,
    pub(crate) sample_rate: u32,
    pub(crate) recording: Option<PathBuf>,
    pub(crate) active_window: Option<ActiveWindow>,
    pub(crate) kind: JobKind,
}

/// Runs jobs one at a time in the order given. Parallel pipelines could paste out
/// of order, or "restore" the previous dictation as the user's clipboard.
pub(crate) fn spawn_worker<J: Send + 'static>(run: impl Fn(J) + Send + 'static) -> mpsc::Sender<J> {
    let (tx, rx) = mpsc::channel::<J>();
    thread::spawn(move || {
        for job in rx {
            // A panic costs that one dictation, not every later one.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(job)));
        }
    });
    tx
}

pub(crate) struct RecogniseResult {
    pub(crate) hypotheses: Vec<String>,
    pub(crate) uncertain_words: Vec<String>,
    pub(crate) avg_conf: Option<f32>,
    pub(crate) min_conf: Option<f32>,
    pub(crate) stt_ms: f64,
    pub(crate) secondary_used: bool,
}

static SECONDARY_ASR_CACHE: std::sync::Mutex<Option<(String, Engine)>> =
    std::sync::Mutex::new(None);

fn run_secondary_asr(
    model_path: &str,
    samples: &[f32],
    sample_rate: u32,
    lang: Option<&str>,
    prompt: Option<&str>,
) -> Result<(String, f64), String> {
    let mut guard = SECONDARY_ASR_CACHE
        .lock()
        .map_err(|_| "secondary ASR lock poisoned".to_string())?;
    let need_load = guard
        .as_ref()
        .is_none_or(|(cached_path, _)| cached_path != model_path);
    if need_load {
        let eng = Engine::open(model_path).map_err(|e| e.to_string())?;
        *guard = Some((model_path.to_string(), eng));
    }
    let (_, eng) = guard.as_ref().expect("just loaded");
    let out = eng
        .transcribe_pcm_with_prompt(samples, sample_rate, lang, prompt)
        .map_err(|e| e.to_string())?;
    Ok((out.text.trim().to_string(), out.transcribe_ms))
}

fn collect_uncertain_words(
    words: &[paratype_core_sys::WordConfidence],
    threshold: f32,
) -> Vec<String> {
    let mut out = Vec::new();
    for item in words {
        if item.conf >= threshold {
            continue;
        }
        let cleaned = item
            .w
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
        if cleaned.is_empty() {
            continue;
        }
        if !out.iter().any(|w: &String| w.eq_ignore_ascii_case(cleaned)) {
            out.push(cleaned.to_string());
        }
        if out.len() >= 8 {
            break;
        }
    }
    out
}

/// Speech to text hypotheses, best first, exactly as a live dictation gets them.
pub(crate) fn recognise(
    cfg: &AppConfig,
    engine: Option<&Engine>,
    samples: &[f32],
    sample_rate: u32,
) -> Result<(Vec<String>, f64), String> {
    let res = recognise_detailed(cfg, engine, samples, sample_rate)?;
    Ok((res.hypotheses, res.stt_ms))
}

pub(crate) fn recognise_detailed(
    cfg: &AppConfig,
    engine: Option<&Engine>,
    samples: &[f32],
    sample_rate: u32,
) -> Result<RecogniseResult, String> {
    let chunk_cfg = paratype_audio::chunker::ChunkConfig::default();
    let max_single = (chunk_cfg.max_secs * sample_rate.max(1) as f32).round() as usize;
    if samples.len() > max_single {
        let chunks = paratype_audio::chunker::split_at_pauses(samples, sample_rate, &chunk_cfg);
        let total_s = samples.len() as f32 / sample_rate.max(1) as f32;
        eprintln!(
            "[paratype] chunked chunks={} total_s={total_s:.1}",
            chunks.len()
        );
        let mut primary_parts = Vec::with_capacity(chunks.len());
        let mut secondary_parts = Vec::with_capacity(chunks.len());
        let mut total_ms = 0.0;
        let mut avg_sum = 0.0f32;
        let mut avg_cnt = 0u32;
        let mut min_conf: Option<f32> = None;
        let mut uncertain = Vec::new();
        let mut secondary_used = false;
        let mut any_multi = false;
        for chunk in chunks {
            let res = recognise_single(cfg, engine, chunk.samples, sample_rate)?;
            total_ms += res.stt_ms;
            secondary_used |= res.secondary_used;
            if let Some(a) = res.avg_conf {
                avg_sum += a;
                avg_cnt += 1;
            }
            if let Some(m) = res.min_conf {
                min_conf = Some(min_conf.map_or(m, |prev| prev.min(m)));
            }
            for w in res.uncertain_words {
                if !uncertain
                    .iter()
                    .any(|u: &String| u.eq_ignore_ascii_case(&w))
                    && uncertain.len() < 8
                {
                    uncertain.push(w);
                }
            }
            if let Some(best) = res.hypotheses.first() {
                primary_parts.push(best.clone());
                if let Some(second) = res.hypotheses.get(1) {
                    secondary_parts.push(second.clone());
                    any_multi = true;
                } else {
                    secondary_parts.push(best.clone());
                }
            }
        }
        let primary_stitched = paratype_audio::chunker::stitch_transcripts(&primary_parts);
        let mut hyps = vec![primary_stitched.clone()];
        if any_multi {
            let secondary_stitched = paratype_audio::chunker::stitch_transcripts(&secondary_parts);
            if !secondary_stitched.is_empty()
                && !secondary_stitched.eq_ignore_ascii_case(&primary_stitched)
            {
                hyps.push(secondary_stitched);
            }
        }
        return Ok(RecogniseResult {
            hypotheses: hyps,
            uncertain_words: uncertain,
            avg_conf: (avg_cnt > 0).then_some(avg_sum / avg_cnt as f32),
            min_conf,
            stt_ms: total_ms,
            secondary_used,
        });
    }
    recognise_single(cfg, engine, samples, sample_rate)
}

fn recognise_single(
    cfg: &AppConfig,
    engine: Option<&Engine>,
    samples: &[f32],
    sample_rate: u32,
) -> Result<RecogniseResult, String> {
    let lang = cfg.effective_asr_language();
    // API mode is an explicit choice. Local mode never falls back to the network.
    if cfg.stt.provider == SttProvider::Api {
        let t0 = Instant::now();
        let text =
            transcribe_via_api(&cfg.stt, samples, sample_rate, lang).map_err(|e| e.to_string())?;
        return Ok(RecogniseResult {
            hypotheses: vec![text],
            uncertain_words: Vec::new(),
            avg_conf: None,
            min_conf: None,
            stt_ms: t0.elapsed().as_secs_f64() * 1000.0,
            secondary_used: false,
        });
    }
    let engine = engine.ok_or("no ASR model loaded")?;
    let prompt = build_whisper_initial_prompt(&cfg.flow.vocabulary, &cfg.flow.replacements);
    let prompt = Some(prompt.as_str()).filter(|p| !p.is_empty());

    let secondary_path = cfg.flow.secondary_asr_model.trim();
    let has_secondary =
        !secondary_path.is_empty() && std::path::Path::new(secondary_path).is_file();
    let want_words = cfg.flow.mode != CleanupMode::Off
        && (cfg.flow.confidence_hints || cfg.flow.adaptive_gating || has_secondary);

    let (mut hypotheses, mut ms, mut uncertain_words, mut avg_conf, mut min_conf) = if want_words {
        let wout = engine
            .transcribe_pcm_words_with_prompt(samples, sample_rate, lang, prompt)
            .map_err(|e| e.to_string())?;
        let has_w = !wout.words.is_empty();
        let u = collect_uncertain_words(&wout.words, cfg.flow.low_conf_threshold);
        (
            vec![wout.text],
            wout.transcribe_ms,
            u,
            has_w.then_some(wout.avg_conf),
            has_w.then_some(wout.min_conf),
        )
    } else if cfg.flow.mode != CleanupMode::Off && cfg.flow.nbest_enabled {
        let out = engine
            .transcribe_pcm_nbest_with_prompt(
                samples,
                sample_rate,
                cfg.flow.nbest_beam_size,
                cfg.flow.nbest_count,
                lang,
                prompt,
            )
            .map_err(|e| e.to_string())?;
        (
            out.hypotheses.into_iter().map(|h| h.text).collect(),
            out.transcribe_ms,
            Vec::new(),
            None,
            None,
        )
    } else {
        let out = engine
            .transcribe_pcm_with_prompt(samples, sample_rate, lang, prompt)
            .map_err(|e| e.to_string())?;
        (vec![out.text], out.transcribe_ms, Vec::new(), None, None)
    };

    // A vocabulary hint can send Whisper into a loop; try once without it.
    let looped = |h: &Vec<String>| h.first().is_some_and(|t| collapse_loop(t).is_some());
    if prompt.is_some() && looped(&hypotheses) {
        eprintln!("[paratype] repetition loop: retrying without the vocabulary hint");
        let out = engine
            .transcribe_pcm_with_prompt(samples, sample_rate, lang, None)
            .map_err(|e| e.to_string())?;
        hypotheses = vec![out.text];
        ms += out.transcribe_ms;
        uncertain_words.clear();
        avg_conf = None;
        min_conf = None;
    }
    for text in &mut hypotheses {
        if let Some(collapsed) = collapse_loop(text) {
            *text = collapsed;
        }
    }

    // Cross-architecture dual-ASR consensus when primary confidence falls below threshold
    // and the detected utterance language matches `secondary_asr_languages`.
    let mut secondary_used = false;
    if has_secondary && cfg.flow.mode != CleanupMode::Off {
        let thresh = cfg.flow.consensus_conf_threshold;
        let hyp_refs: Vec<&str> = hypotheses.iter().map(String::as_str).collect();
        let lang_ok =
            paratype_inject::secondary_asr_allowed(&hyp_refs, &cfg.flow.secondary_asr_languages);
        let should_run = lang_ok && (thresh <= 0.0 || min_conf.unwrap_or(0.0) < thresh);
        if should_run {
            let sec_lang = if cfg.flow.secondary_asr_languages.len() == 1 {
                Some(cfg.flow.secondary_asr_languages[0].as_str())
            } else {
                lang
            };
            match run_secondary_asr(secondary_path, samples, sample_rate, sec_lang, prompt) {
                Ok((sec_text, sec_ms)) => {
                    ms += sec_ms;
                    let sec_clean = collapse_loop(&sec_text).unwrap_or(sec_text);
                    if !sec_clean.is_empty()
                        && hypotheses
                            .first()
                            .is_none_or(|p| !p.trim().eq_ignore_ascii_case(sec_clean.trim()))
                    {
                        hypotheses.push(sec_clean);
                        secondary_used = true;
                    }
                }
                Err(err) => {
                    eprintln!("[paratype] secondary ASR failed open: {err}");
                }
            }
        }
    }

    Ok(RecogniseResult {
        hypotheses,
        uncertain_words,
        avg_conf,
        min_conf,
        stt_ms: ms,
        secondary_used,
    })
}

/// One cleanup by the model in this process, with the check on what it wrote. The
/// app, "Try it" in Settings and `paratype clean` all go through here.
pub(crate) fn clean_locally(
    flow: &FlowEngine,
    cfg: &FlowConfig,
    languages: &[String],
    hypotheses: &[&str],
    hints: &[PhoneticHint],
) -> Result<(TranscribeOutput, GuardrailDecision), CoreError> {
    clean_locally_with_uncertainty(flow, cfg, languages, hypotheses, hints, &[])
}

pub(crate) fn clean_locally_with_uncertainty(
    flow: &FlowEngine,
    cfg: &FlowConfig,
    languages: &[String],
    hypotheses: &[&str],
    hints: &[PhoneticHint],
    uncertain_words: &[String],
) -> Result<(TranscribeOutput, GuardrailDecision), CoreError> {
    let pack = cfg
        .prompts
        .pack_with_note(cfg.mode, languages, hypotheses, &cfg.prompt_note);
    let user_prompt = format_flow_user_prompt_for_config(cfg, hypotheses, hints, uncertain_words);
    let first = hypotheses.first().copied().unwrap_or_default();
    let max_tokens = compute_flow_max_tokens(cfg, first) as i32;
    let out = flow.clean_chat_fewshot(&pack.system, &pack.examples, &user_prompt, max_tokens)?;
    let candidate = if cfg.rover_alignment && hypotheses.len() > 1 {
        strip_unresolved_brackets(&out.text)
    } else {
        out.text.clone()
    };
    let decision = verify_llm_output(hypotheses, &candidate, cfg.mode);
    Ok((out, decision))
}

/// The cleanup model that is loaded, or a fresh one when cleanup is off.
pub(crate) fn local_model(
    cfg: &AppConfig,
    loaded: Option<Arc<Sleeper<FlowEngine>>>,
) -> Result<Arc<FlowEngine>, String> {
    match loaded {
        Some(engine) => engine.get(),
        None if !std::path::Path::new(&cfg.flow_model_path).exists() => {
            Err("This needs a cleanup model: choose one under Cleanup and save first.".to_string())
        }
        None => FlowEngine::open(&cfg.flow_model_path)
            .map(Arc::new)
            .map_err(|e| e.to_string()),
    }
}

/// Three new HUD themes (TOML) from a sentence. Takes a few seconds: call off the UI thread.
pub(crate) fn describe_look(
    cfg: &AppConfig,
    loaded: Option<Arc<Sleeper<FlowEngine>>>,
    wish: &str,
) -> Result<Vec<String>, String> {
    let wish: String = wish.trim().chars().take(300).collect();
    if wish.is_empty() {
        return Err("Describe the look first, in a few words.".to_string());
    }
    let pack = FlowPromptPack {
        system: maker::INSTRUCTIONS.to_string(),
        examples: maker::examples(),
    };
    let answer = if cfg.flow.backend == FlowBackend::Http {
        let mut patient = cfg.flow.clone();
        patient.timeout_ms = patient.timeout_ms.max(60_000);
        ask_server(&patient, &pack, &wish, maker::MAX_TOKENS as usize).map_err(|e| e.to_string())?
    } else {
        local_model(cfg, loaded)?
            .clean_chat_fewshot(&pack.system, &pack.examples, &wish, maker::MAX_TOKENS)
            .map_err(|e| e.to_string())?
            .text
    };
    let made = maker::themes(&strip_thinking_blocks(&answer), &wish);
    if made.is_empty() {
        return Err("The model's answer had no colours in it. Try other words.".to_string());
    }
    Ok(made)
}

/// Outcome of the optional post-cleanup round-trip verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VerifyVerdict {
    pub(crate) passed: bool,
    pub(crate) reason: &'static str,
}

const VERIFY_FILLERS: &[&str] = &[
    "um",
    "uh",
    "uhm",
    "er",
    "ah",
    "eh",
    "hm",
    "hmm",
    "øh",
    "øhm",
    "ehh",
    "ahh",
    "altså",
    "alltså",
    "liksom",
    "like",
    "basically",
    "honestly",
    "actually",
    "yeah",
    "jamen",
    "egentlig",
    "bare",
    "sådan",
];

const VERIFY_STRICT_INSERT_FILLERS: &[&str] = &[
    "um",
    "uh",
    "uhm",
    "er",
    "ah",
    "eh",
    "hm",
    "hmm",
    "øh",
    "øhm",
    "altså",
    "alltså",
    "liksom",
    "basically",
    "jamen",
];

const VERIFY_STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could", "did", "do",
    "does", "for", "from", "get", "got", "had", "has", "have", "he", "her", "here", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "my", "no", "not", "now",
    "of", "on", "or", "our", "out", "she", "should", "so", "some", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "too", "up", "us", "very", "was", "we",
    "well", "were", "what", "when", "where", "which", "who", "why", "will", "with", "would", "you",
    "your", "af", "de", "den", "der", "det", "dig", "din", "du", "en", "et", "fra", "har", "hun",
    "hvad", "hvor", "jeg", "kan", "med", "men", "mig", "min", "må", "nu", "og", "om", "os", "på",
    "sig", "sin", "skal", "som", "til", "ud", "vi", "vil", "være",
];

const VERIFY_CORRECTION_CUES: &[&str] = &[
    "no wait",
    "wait no",
    "sorry i mean",
    "i mean",
    "scratch that",
    "forget the",
    "forget",
    "correction",
    "undo that",
    "actually",
    "nej vent",
    "eller nej",
    "eller vent",
    "undskyld",
    "jeg mener",
    "jeg mente",
    "glem",
    "menar jag",
    "nej vänta",
];

const VERIFY_CORRECTION_CUE_WORDS: &[&str] = &[
    "wait",
    "sorry",
    "mean",
    "scratch",
    "correction",
    "undo",
    "forget",
    "actually",
    "nej",
    "vent",
    "eller",
    "undskyld",
    "mener",
    "mente",
    "glem",
    "menar",
    "jag",
    "vänta",
    "instead",
    "stedet",
    "also",
];

const VERIFY_NUMBER_WORDS: &[&str] = &[
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "million",
    "nul",
    "en",
    "et",
    "to",
    "tre",
    "fire",
    "fem",
    "seks",
    "syv",
    "otte",
    "ni",
    "ti",
    "elleve",
    "tolv",
    "tyve",
    "tredive",
    "fyrre",
    "halvtreds",
    "hundrede",
    "tusind",
];

const VERIFY_CODE_SPOKEN_WORDS: &[&str] = &[
    "dash",
    "hyphen",
    "dot",
    "period",
    "slash",
    "backslash",
    "underscore",
    "colon",
    "semicolon",
    "comma",
    "paren",
    "parens",
    "bracket",
    "brace",
    "quote",
    "quotes",
    "equals",
    "plus",
    "minus",
    "star",
    "space",
    "enter",
    "return",
    "tab",
    "run",
    "flag",
];

fn verify_tokens(text: &str) -> Vec<&str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|tok| tok.trim_matches('\''))
        .filter(|tok| !tok.is_empty())
        .collect()
}

fn verify_digits(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty()
            && matches!(ch, ',' | '.' | ' ')
            && i + 3 < chars.len()
            && chars[i + 1..=i + 3].iter().all(char::is_ascii_digit)
            && (i + 4 == chars.len() || !chars[i + 4].is_ascii_digit())
        {
            // Merge thousands separators (`10,000` / `10 000`) into one token.
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        i += 1;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn verify_token_count(tokens: &[String], needle: &str) -> usize {
    tokens.iter().filter(|t| t.as_str() == needle).count()
}

fn verify_has_correction_cue(raw_lower: &str) -> bool {
    VERIFY_CORRECTION_CUES
        .iter()
        .any(|cue| raw_lower.contains(cue))
}

fn verify_is_ignored_for_drop(word: &str, mode: CleanupMode) -> bool {
    VERIFY_FILLERS.contains(&word)
        || VERIFY_STOPWORDS.contains(&word)
        || (mode == CleanupMode::Code && VERIFY_CODE_SPOKEN_WORDS.contains(&word))
        || word.chars().count() < 3
}

fn verify_words_similar(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if a.bytes().any(|c| c.is_ascii_digit()) || b.bytes().any(|c| c.is_ascii_digit()) {
        let da: String = a.chars().filter(char::is_ascii_digit).collect();
        let db: String = b.chars().filter(char::is_ascii_digit).collect();
        return !da.is_empty() && da == db;
    }
    let max_len = a.chars().count().max(b.chars().count());
    let len_gap = a.chars().count().abs_diff(b.chars().count());
    if max_len > 0
        && (len_gap as f32 / max_len as f32) <= 0.28
        && phonetic::norm_levenshtein_sim(a, b) >= 0.72
    {
        return true;
    }
    if a.chars().count() >= 4 && b.chars().count() >= 4 {
        let (pa, _) = phonetic::double_metaphone(a);
        let (pb, _) = phonetic::double_metaphone(b);
        if !pa.is_empty() && pa == pb {
            return true;
        }
    }
    if a.chars().count() >= 5 && b.chars().count() >= 5 {
        let a_pref: String = a.chars().take(4).collect();
        let b_pref: String = b.chars().take(4).collect();
        return a.starts_with(&b_pref) || b.starts_with(&a_pref);
    }
    false
}

fn verify_matches_pool(word: &str, pool: &[String], hints: &[String]) -> bool {
    if hints.iter().any(|h| h == word) || pool.iter().any(|cand| cand == word) {
        return true;
    }
    for pair in pool.windows(2) {
        if word.len() == pair[0].len() + pair[1].len()
            && word.starts_with(pair[0].as_str())
            && word.ends_with(pair[1].as_str())
        {
            return true;
        }
    }
    pool.iter().any(|cand| verify_words_similar(word, cand))
}

fn collect_hint_tokens(hints: &[PhoneticHint]) -> (Vec<String>, Vec<String>) {
    let mut canonical = Vec::new();
    let mut heard = Vec::new();
    for hint in hints {
        for tok in verify_tokens(&hint.canonical) {
            canonical.push(tok.to_lowercase());
        }
        for tok in verify_tokens(&hint.heard) {
            heard.push(tok.to_lowercase());
        }
    }
    (canonical, heard)
}

/// Allocation-light, data-only post-cleanup verifier (`off` | `diff` | `restt`).
///
/// - `FlowVerifyMode::Off`: immediate pass-through (byte-identical to unguarded output).
/// - `FlowVerifyMode::Diff`: mirrors `bench/verify_bench.py::verify_token_diff`.
/// - `FlowVerifyMode::Restt`: phonetic-key + digit alignment proxy using
///   `paratype_inject::phonetic::double_metaphone` (no TTS engine is bundled in
///   `core/` for true audio-loop re-recognition).
pub(crate) fn verify_cleanup(
    mode: FlowVerifyMode,
    cleanup_mode: CleanupMode,
    raw: &str,
    cleaned: &str,
    hints: &[PhoneticHint],
) -> VerifyVerdict {
    if mode == FlowVerifyMode::Off {
        return VerifyVerdict {
            passed: true,
            reason: "ok",
        };
    }
    let raw_trimmed = raw.trim();
    let clean_trimmed = cleaned.trim();
    if raw_trimmed.is_empty() {
        return VerifyVerdict {
            passed: true,
            reason: "ok",
        };
    }
    if clean_trimmed.is_empty() {
        return VerifyVerdict {
            passed: false,
            reason: "drop",
        };
    }

    let raw_toks = verify_tokens(raw_trimmed);
    let clean_toks = verify_tokens(clean_trimmed);
    let raw_norm: Vec<String> = raw_toks.iter().map(|t| t.to_lowercase()).collect();
    let clean_norm: Vec<String> = clean_toks.iter().map(|t| t.to_lowercase()).collect();
    let (hint_words, hint_heard) = collect_hint_tokens(hints);
    let hint_applied = hint_words.iter().any(|h| clean_norm.contains(h));

    // 1. Filler insertion check (both `diff` and `restt`).
    for filler in VERIFY_STRICT_INSERT_FILLERS {
        if verify_token_count(&clean_norm, filler) > verify_token_count(&raw_norm, filler) {
            return VerifyVerdict {
                passed: false,
                reason: "insert",
            };
        }
    }

    // 2. Numeric swap check (allows spoken number words -> digits).
    let raw_nums = verify_digits(raw_trimmed);
    let clean_nums = verify_digits(clean_trimmed);
    let raw_has_num_words = raw_norm
        .iter()
        .any(|w| VERIFY_NUMBER_WORDS.contains(&w.as_str()));
    for num in &clean_nums {
        if !raw_nums.contains(num)
            && !hint_words.iter().any(|h| h.contains(num.as_str()))
            && !raw_has_num_words
        {
            return VerifyVerdict {
                passed: false,
                reason: "swap",
            };
        }
    }

    let cue_present = verify_has_correction_cue(&raw_trimmed.to_lowercase());

    if mode == FlowVerifyMode::Restt {
        let mut raw_keys = Vec::new();
        for w in &raw_norm {
            if VERIFY_STRICT_INSERT_FILLERS.contains(&w.as_str())
                || verify_is_ignored_for_drop(w, cleanup_mode)
            {
                continue;
            }
            let (pk, _) = phonetic::double_metaphone(w);
            if !pk.is_empty() && !raw_keys.contains(&pk) {
                raw_keys.push(pk);
            }
        }
        let mut clean_keys = Vec::new();
        for w in &clean_norm {
            if verify_is_ignored_for_drop(w, cleanup_mode) {
                continue;
            }
            let (pk, _) = phonetic::double_metaphone(w);
            if !pk.is_empty() && !clean_keys.contains(&pk) {
                clean_keys.push(pk);
            }
        }
        let hint_keys: Vec<String> = hint_words
            .iter()
            .map(|h| phonetic::double_metaphone(h).0)
            .filter(|k| !k.is_empty())
            .collect();

        let heard_keys: Vec<String> = hint_heard
            .iter()
            .map(|h| phonetic::double_metaphone(h).0)
            .filter(|k| !k.is_empty())
            .collect();

        if cleanup_mode != CleanupMode::Concise {
            let missing = raw_keys
                .iter()
                .filter(|k| !clean_keys.contains(*k) && !(hint_applied && heard_keys.contains(*k)))
                .count();
            let allowed = if cue_present { 2 } else { 0 };
            if missing > allowed {
                return VerifyVerdict {
                    passed: false,
                    reason: "drop",
                };
            }
        }
        if clean_keys
            .iter()
            .any(|k| !raw_keys.contains(k) && !hint_keys.contains(k))
        {
            return VerifyVerdict {
                passed: false,
                reason: "swap",
            };
        }
        return VerifyVerdict {
            passed: true,
            reason: "ok",
        };
    }

    // 3. Mid-sentence capitalized proper-noun swap check (`diff`).
    for (idx, tok) in clean_toks.iter().enumerate() {
        let low = &clean_norm[idx];
        let starts_upper = tok.chars().next().is_some_and(char::is_uppercase);
        if idx > 0
            && starts_upper
            && low.chars().count() >= 3
            && !VERIFY_STOPWORDS.contains(&low.as_str())
            && !verify_matches_pool(low, &raw_norm, &hint_words)
        {
            return VerifyVerdict {
                passed: false,
                reason: "swap",
            };
        }
    }

    // 4. Content-word drop check (skipped in `Concise` mode).
    if cleanup_mode != CleanupMode::Concise {
        let mut dropped = 0usize;
        let mut raw_content = 0usize;
        let mut seen: Vec<&str> = Vec::new();
        for (idx, word) in raw_norm.iter().enumerate() {
            if verify_is_ignored_for_drop(word, cleanup_mode) || seen.contains(&word.as_str()) {
                continue;
            }
            if word == "know" && idx > 0 && raw_norm[idx - 1] == "you" {
                continue;
            }
            if cue_present && VERIFY_CORRECTION_CUE_WORDS.contains(&word.as_str()) {
                continue;
            }
            if VERIFY_NUMBER_WORDS.contains(&word.as_str()) && !clean_nums.is_empty() {
                continue;
            }
            if hint_applied && hint_heard.iter().any(|h| h == word) {
                continue;
            }
            seen.push(word.as_str());
            raw_content += 1;
            if !verify_matches_pool(word.as_str(), &clean_norm, &hint_words) {
                dropped += 1;
            }
        }
        if (!cue_present && dropped >= 1)
            || (cue_present && dropped >= 2)
            || (raw_content >= 4 && dropped * 2 >= raw_content)
        {
            return VerifyVerdict {
                passed: false,
                reason: "drop",
            };
        }
    }

    // 5. Unexpected novel content-word insertion (>= 2 unmatched words; skipped in `Concise`).
    if cleanup_mode != CleanupMode::Concise {
        let novel = clean_norm
            .iter()
            .filter(|w| {
                let ws = w.as_str();
                ws.chars().count() >= 3
                    && !VERIFY_STOPWORDS.contains(&ws)
                    && !VERIFY_FILLERS.contains(&ws)
                    && !verify_matches_pool(ws, &raw_norm, &hint_words)
            })
            .count();
        if novel >= 2 {
            return VerifyVerdict {
                passed: false,
                reason: "insert",
            };
        }
    }

    VerifyVerdict {
        passed: true,
        reason: "ok",
    }
}

fn format_verify_telemetry(mode: FlowVerifyMode, verdict: VerifyVerdict) -> String {
    let verdict_label = if verdict.passed { "pass" } else { "fail" };
    format!(
        "[paratype] flow verify={} verdict={} reason={}",
        mode.as_str(),
        verdict_label,
        verdict.reason
    )
}

fn apply_verify_guardrail(
    mode: FlowVerifyMode,
    cleanup_mode: CleanupMode,
    raw: &str,
    candidate: String,
    hints: &[PhoneticHint],
) -> String {
    if mode == FlowVerifyMode::Off {
        return candidate;
    }
    let verdict = verify_cleanup(mode, cleanup_mode, raw, &candidate, hints);
    eprintln!("{}", format_verify_telemetry(mode, verdict));
    if verdict.passed {
        candidate
    } else {
        raw.to_string()
    }
}

pub(crate) fn run_pipeline(job: Job, tx: mpsc::Sender<WorkerMsg>) {
    let Job {
        cfg,
        engine,
        flow_engine,
        samples,
        sample_rate,
        recording,
        active_window,
        kind,
    } = job;
    let asked = Instant::now();
    let prev_model_path = cfg.model_path.clone();
    let cfg = if cfg.app_context_enabled {
        if let Some(win) = &active_window {
            if let Some(rule) = match_app_rule(win, &cfg.app_rules) {
                eprintln!(
                    "[paratype] app_context app_id={} rule={}",
                    log_text(&win.app_id),
                    log_text(&rule.name)
                );
                cfg.with_app_rule(rule)
            } else {
                cfg
            }
        } else {
            cfg
        }
    } else {
        cfg
    };
    let switched_local_engine = if cfg.stt.provider == SttProvider::Local
        && cfg.model_path != prev_model_path
        && std::path::Path::new(&cfg.model_path).exists()
    {
        Sleeper::<Engine>::open(&cfg.model_path).ok()
    } else {
        None
    };
    let engine = switched_local_engine.or(engine);
    // Both may still be loading after a rest; the recording is safe meanwhile.
    let engine = engine.map(|e| e.get()).transpose();
    let heard = engine.and_then(|e| recognise_detailed(&cfg, e.as_deref(), &samples, sample_rate));
    let rec = match heard {
        Ok(out) => out,
        Err(err) => {
            eprintln!("[paratype] STT failed: {err}");
            let _ = tx.send(WorkerMsg::Failed(err));
            return;
        }
    };
    let hypotheses = rec.hypotheses;
    let stt_ms = rec.stt_ms;
    let uncertain_words = rec.uncertain_words;
    let avg_conf = rec.avg_conf;
    let min_conf = rec.min_conf;

    let raw_asr = hypotheses
        .first()
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    eprintln!(
        "[paratype] stt={:.1}ms wait={:.1}ms hyps={} avg_conf={:.2} min_conf={:.2} uncertain={} consensus={} text={}",
        stt_ms,
        (asked.elapsed().as_secs_f64() * 1000.0 - stt_ms).max(0.0),
        hypotheses.len(),
        avg_conf.unwrap_or(-1.0),
        min_conf.unwrap_or(-1.0),
        uncertain_words.len(),
        rec.secondary_used,
        log_text(&raw_asr)
    );
    if let Some(wav) = &recording {
        recordings::update(wav, |note| note.heard = raw_asr.clone());
    }

    if raw_asr.is_empty() {
        let _ = tx.send(WorkerMsg::EmptyOrQuiet);
        return;
    }

    let aliased_hyps: Vec<String> = hypotheses
        .iter()
        .map(|h| apply_exact_aliases(h.trim(), &cfg.flow.replacements))
        .filter(|h| !h.is_empty())
        .collect();
    let hyp_refs: Vec<&str> = aliased_hyps.iter().map(String::as_str).collect();
    let alias_fallback = hyp_refs
        .first()
        .copied()
        .unwrap_or(raw_asr.as_str())
        .to_string();

    if let JobKind::Rewrite { selection } = kind {
        let instruction = alias_fallback.trim();
        let rewrite_res =
            rewrite_selection_text(&cfg, flow_engine.as_ref(), &selection, instruction);
        match rewrite_res {
            Ok((rewritten, flow_ms)) => {
                if let Some(wav) = &recording {
                    recordings::update(wav, |note| note.typed = rewritten.clone());
                }
                match inject_text_with_options(&rewritten, cfg.preserve_clipboard, true) {
                    Ok(backend) => {
                        eprintln!(
                            "[paratype] rewrite ok backend={backend} stt={:.1}ms flow={:.1}ms chars={}",
                            stt_ms,
                            flow_ms,
                            rewritten.chars().count()
                        );
                        let _ = tx.send(WorkerMsg::Finished {
                            raw_asr,
                            text: rewritten,
                            stt_ms,
                            flow_ms,
                            backend: backend.to_string(),
                            problem: None,
                            original_selection: Some(selection),
                        });
                    }
                    Err(err) => {
                        eprintln!("[paratype] rewrite inject failed: {err}");
                        let _ = tx.send(WorkerMsg::Failed(err.to_string()));
                    }
                }
            }
            Err(err) => {
                eprintln!("[paratype] rewrite failed (selection preserved): {err}");
                let _ = tx.send(WorkerMsg::Failed(format!("Rewrite failed: {err}")));
            }
        }
        return;
    }

    let mut problem = None;
    let (cleaned_text, flow_ms) = if cfg.flow.mode == CleanupMode::Off {
        (alias_fallback, 0.0)
    } else {
        let hints = retrieve_phonetic_hints(&hyp_refs, &cfg.flow.vocabulary, 5);
        if cfg.flow.fast_path_bypass
            && should_skip_llm_fast_path_with_limit(
                cfg.flow.mode,
                &hyp_refs,
                &hints,
                cfg.flow.fast_path_max_words as usize,
            )
        {
            eprintln!(
                "[paratype] flow=fast_path_bypass text={}",
                log_text(&alias_fallback)
            );
            (alias_fallback, 0.0)
        } else if should_skip_adaptive_flow(
            cfg.flow.mode,
            &hyp_refs,
            &hints,
            avg_conf,
            min_conf,
            &cfg.flow,
        ) {
            eprintln!(
                "[paratype] flow=adaptive_skip avg_conf={:.2} min_conf={:.2} text={}",
                avg_conf.unwrap_or(-1.0),
                min_conf.unwrap_or(-1.0),
                log_text(&alias_fallback)
            );
            (alias_fallback, 0.0)
        } else if let Some(flow) = flow_engine
            .as_ref()
            .filter(|_| cfg.flow.backend != FlowBackend::Http)
        {
            let spec_env = std::env::var("PARATYPE_FLOW_SPECULATIVE").ok();
            if cfg.flow.speculative != FlowSpeculativeMode::Off || spec_env.is_some() {
                let (spec_mode, spec_reason) =
                    effective_speculative_mode(&cfg.flow, spec_env.as_deref());
                eprintln!(
                    "[paratype] flow speculative={} reason={spec_reason}",
                    spec_mode.as_str()
                );
            }
            let cleaned = flow.get().and_then(|flow| {
                clean_locally_with_uncertainty(
                    &flow,
                    &cfg.flow,
                    &cfg.preferred_languages,
                    &hyp_refs,
                    &hints,
                    &uncertain_words,
                )
                .map_err(|e| e.to_string())
            });
            match cleaned {
                Ok((out, decision)) => {
                    let verified_text = apply_verify_guardrail(
                        cfg.flow_verify,
                        cfg.flow.mode,
                        &alias_fallback,
                        decision.text,
                        &hints,
                    );
                    eprintln!(
                        "[paratype] flow=in_process ms={:.1} hints={} rover={} guardrail={} text={}",
                        out.transcribe_ms,
                        hints.len(),
                        cfg.flow.rover_alignment && hyp_refs.len() > 1,
                        decision.reason,
                        log_text(&verified_text)
                    );
                    (verified_text, out.transcribe_ms)
                }
                Err(err) => {
                    eprintln!("[paratype] in-process Flow failed open: {err}");
                    (alias_fallback, 0.0)
                }
            }
        } else if cfg.flow.backend == FlowBackend::InProcess {
            eprintln!("[paratype] flow=in_process unavailable (not loaded); using raw");
            (alias_fallback, 0.0)
        } else {
            let flow_res = clean_hypotheses_with_http_uncertainty_fail_open(
                &cfg.flow,
                &hyp_refs,
                &cfg.preferred_languages,
                &uncertain_words,
            );
            let verified_text = if flow_res.cleaned {
                apply_verify_guardrail(
                    cfg.flow_verify,
                    cfg.flow.mode,
                    &alias_fallback,
                    flow_res.text,
                    &hints,
                )
            } else {
                flow_res.text
            };
            eprintln!(
                "[paratype] flow=http cleaned={} ms={:.1} fallback={:?}",
                flow_res.cleaned, flow_res.elapsed_ms, flow_res.fallback_reason
            );
            problem = flow_res.problem;
            (verified_text, flow_res.elapsed_ms)
        }
    };

    let (cleaned_text, allow_multiline) =
        apply_snippets(&cleaned_text, &cfg.flow.snippets, &LocalStamp::now());
    let mut cleaned_text =
        paratype_inject::apply_transform_rules(&cleaned_text, &cfg.flow.transform_rules);
    if !cfg.flow.transform_command.trim().is_empty() {
        let win_app = active_window
            .as_ref()
            .map(|w| w.app_id.as_str())
            .unwrap_or_default();
        let win_title = active_window
            .as_ref()
            .map(|w| w.title.as_str())
            .unwrap_or_default();
        let flow_mode = format!("{:?}", cfg.flow.mode).to_lowercase();
        let profile = cfg.active_profile_label();
        let tctx = paratype_inject::TransformContext {
            text: &cleaned_text,
            raw_asr: &raw_asr,
            app_id: win_app,
            window_title: win_title,
            profile: &profile,
            flow_mode: &flow_mode,
            kind: "dictation",
        };
        match paratype_inject::run_transform_command(
            &cfg.flow.transform_command,
            &tctx,
            paratype_inject::DEFAULT_TRANSFORM_TIMEOUT,
        ) {
            Ok(out) => cleaned_text = out,
            Err(err) => {
                eprintln!("[paratype] transform_command failed open: {err}");
            }
        }
    }

    let final_output = if cfg.append_trailing_space {
        format!("{cleaned_text} ")
    } else {
        cleaned_text
    };

    if let Some(wav) = &recording {
        recordings::update(wav, |note| note.typed = final_output.clone());
    }

    match inject_text_with_options(&final_output, cfg.preserve_clipboard, allow_multiline) {
        Ok(backend) => {
            eprintln!("[paratype] injected via backend={backend}");
            if backend == "wl-copy" {
                eprintln!(
                    "[paratype] note: copied to clipboard without auto-paste (ensure ydotoold has /dev/uinput / input group)"
                );
            }
            let _ = tx.send(WorkerMsg::Finished {
                raw_asr,
                text: final_output,
                stt_ms,
                flow_ms,
                backend: backend.to_string(),
                problem,
                original_selection: None,
            });
        }
        Err(err) => {
            eprintln!("[paratype] inject failed: {err}");
            let _ = tx.send(WorkerMsg::Failed(err.to_string()));
        }
    }
}

pub(crate) fn keep_recording(cfg: &AppConfig, audio: &CapturedAudio) -> Option<PathBuf> {
    let device = effective_bt_device_id(&cfg.audio_device);
    let note = recordings::Note {
        bluetooth_codec: device
            .as_ref()
            .map(|_| format!("{:?}", cfg.bluetooth_hfp_profile))
            .unwrap_or_default(),
        device: device.unwrap_or_else(|| cfg.audio_device.clone()),
        duration_secs: audio.duration_secs,
        peak_rms: audio.peak_rms,
        model: std::path::Path::new(&cfg.model_path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        ..recordings::Note::default()
    };
    match recordings::store(&recordings::dir(), &audio.samples, audio.sample_rate, &note) {
        Ok(wav) => Some(wav),
        Err(err) => {
            eprintln!("[paratype] could not keep recording: {err}");
            None
        }
    }
}

/// `PARATYPE_DEBUG_WAV=1` only: the last recording, in the user's private runtime dir.
pub(crate) fn write_debug_wav(samples: &[f32], sample_rate: u32) {
    let Some(dir) = dirs::runtime_dir() else {
        eprintln!("[paratype] debug wav skipped: XDG_RUNTIME_DIR is not set");
        return;
    };
    let path = dir.join("paratype-last.wav");
    match std::fs::write(&path, encode_wav_pcm16(samples, sample_rate)) {
        Ok(()) => eprintln!("[paratype] wrote {}", path.display()),
        Err(err) => eprintln!("[paratype] debug wav write failed: {err}"),
    }
}

fn rewrite_selection_text(
    cfg: &AppConfig,
    flow_engine: Option<&Arc<Sleeper<FlowEngine>>>,
    selection: &str,
    instruction: &str,
) -> Result<(String, f64), String> {
    let selection =
        paratype_inject::command_mode::validate_selection(selection).map_err(|e| e.to_string())?;
    let instruction = instruction.trim();
    if instruction.is_empty() {
        return Err("no rewrite instruction was heard".to_string());
    }
    if cfg.flow.backend != FlowBackend::Http {
        if let Some(sleeper) = flow_engine {
            let flow = sleeper.get()?;
            let pack = paratype_inject::command_mode::rewrite_prompt_pack(instruction);
            let max_tokens = compute_flow_max_tokens(&cfg.flow, &selection) as i32;
            let out = flow
                .clean_chat_fewshot(&pack.system, &pack.examples, &selection, max_tokens)
                .map_err(|e| e.to_string())?;
            let text = paratype_inject::command_mode::finalize_rewrite(&out.text)
                .map_err(|e| e.to_string())?;
            return Ok((text, out.transcribe_ms));
        }
        if cfg.flow.backend == FlowBackend::InProcess {
            return Err("no local cleanup model loaded for rewrite".to_string());
        }
    }
    let out =
        paratype_inject::command_mode::transform_selection(&cfg.flow, &selection, instruction)
            .map_err(|e| e.to_string())?;
    Ok((out.text, out.elapsed_ms))
}

pub(crate) fn rewrite_selection_headless(
    cfg: &AppConfig,
    selection: &str,
    instruction: &str,
) -> Result<(String, f64), String> {
    let local = if cfg.flow.backend != FlowBackend::Http
        && std::path::Path::new(&cfg.flow_model_path).exists()
    {
        Sleeper::<FlowEngine>::open(&cfg.flow_model_path).ok()
    } else {
        None
    };
    rewrite_selection_text(cfg, local.as_ref(), selection, instruction)
}

#[cfg(test)]
mod verify_tests {
    use super::*;

    #[test]
    fn off_mode_is_byte_identical_passthrough() {
        let raw = "Send the invoice to Henrik tomorrow.";
        let corrupted = "Completely different output.";
        let v = verify_cleanup(FlowVerifyMode::Off, CleanupMode::Clean, raw, corrupted, &[]);
        assert!(v.passed);
        assert_eq!(v.reason, "ok");
        assert_eq!(
            apply_verify_guardrail(
                FlowVerifyMode::Off,
                CleanupMode::Clean,
                raw,
                corrupted.to_string(),
                &[],
            ),
            corrupted
        );
    }

    #[test]
    fn diff_catches_drop_swap_and_insert_faults() {
        let dropped = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Clean,
            "Please upload the quarterly report before Friday.",
            "Please upload the report before Friday.",
            &[],
        );
        assert!(!dropped.passed);
        assert_eq!(dropped.reason, "drop");

        let swapped_num = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Clean,
            "Meet Henrik at 14:30 in room 204.",
            "Meet Henrik at 14:30 in room 207.",
            &[],
        );
        assert!(!swapped_num.passed);
        assert_eq!(swapped_num.reason, "swap");

        let swapped_name = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Clean,
            "Send the package to Aarhus tomorrow.",
            "Send the package to Bergen tomorrow.",
            &[],
        );
        assert!(!swapped_name.passed);
        assert_eq!(swapped_name.reason, "swap");

        let inserted_filler = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Clean,
            "Deploy the service after tests pass.",
            "Deploy um the service after tests pass.",
            &[],
        );
        assert!(!inserted_filler.passed);
        assert_eq!(inserted_filler.reason, "insert");

        let inserted_novel = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Clean,
            "Deploy the service now.",
            "Deploy the service now with extra bananas tomorrow.",
            &[],
        );
        assert!(!inserted_novel.passed);
        assert_eq!(inserted_novel.reason, "insert");
    }

    #[test]
    fn diff_allows_valid_cleanup_edits_and_concise_compression() {
        let cleaned_fillers = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Clean,
            "Um so the server is you know really slow today.",
            "The server is really slow today.",
            &[],
        );
        assert!(cleaned_fillers.passed);

        let self_correction = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Clean,
            "Vi tager toget på torsdag, nej vent, på fredag.",
            "Vi tager toget på fredag.",
            &[],
        );
        assert!(self_correction.passed);

        let code_flags = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Code,
            "run git commit dash dash amend dash dash no edit",
            "git commit --amend --no-edit",
            &[],
        );
        assert!(code_flags.passed);

        let hints = [PhoneticHint {
            heard: "Bowlin".to_string(),
            canonical: "Ballen".to_string(),
            score: 0.9,
        }];
        let hinted = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Clean,
            "Watch Mister Bowlin tonight.",
            "Watch Mister Ballen tonight.",
            &hints,
        );
        assert!(hinted.passed);

        let concise = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Concise,
            "Like honestly I feel like maybe we could benchmark all three models.",
            "Let us benchmark all three models.",
            &[],
        );
        assert!(concise.passed);
    }

    #[test]
    fn restt_proxy_and_telemetry_formatting() {
        let v_fail = verify_cleanup(
            FlowVerifyMode::Restt,
            CleanupMode::Clean,
            "Ship the build on Friday morning.",
            "Ship the morning.",
            &[],
        );
        assert!(!v_fail.passed);
        assert_eq!(v_fail.reason, "drop");
        assert_eq!(
            format_verify_telemetry(FlowVerifyMode::Restt, v_fail),
            "[paratype] flow verify=restt verdict=fail reason=drop"
        );

        let v_ok = verify_cleanup(
            FlowVerifyMode::Diff,
            CleanupMode::Clean,
            "Hello world.",
            "Hello world.",
            &[],
        );
        assert!(v_ok.passed);
        assert_eq!(
            format_verify_telemetry(FlowVerifyMode::Diff, v_ok),
            "[paratype] flow verify=diff verdict=pass reason=ok"
        );

        let fallback = apply_verify_guardrail(
            FlowVerifyMode::Diff,
            CleanupMode::Clean,
            "Upload the quarterly report.",
            "Upload the report.".to_string(),
            &[],
        );
        assert_eq!(fallback, "Upload the quarterly report.");
    }
}
