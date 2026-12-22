//! From a finished recording to typed text.

use super::*;

/// One recording on its way to text.
pub(crate) struct Job {
    pub(crate) cfg: AppConfig,
    pub(crate) engine: Option<Arc<Sleeper<Engine>>>,
    pub(crate) flow_engine: Option<Arc<Sleeper<FlowEngine>>>,
    pub(crate) samples: Vec<f32>,
    pub(crate) sample_rate: u32,
    pub(crate) recording: Option<PathBuf>,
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

/// Speech to text hypotheses, best first, exactly as a live dictation gets them.
pub(crate) fn recognise(
    cfg: &AppConfig,
    engine: Option<&Engine>,
    samples: &[f32],
    sample_rate: u32,
) -> Result<(Vec<String>, f64), String> {
    let lang = cfg.effective_asr_language();
    // API mode is an explicit choice. Local mode never falls back to the network.
    if cfg.stt.provider == SttProvider::Api {
        let t0 = Instant::now();
        let text =
            transcribe_via_api(&cfg.stt, samples, sample_rate, lang).map_err(|e| e.to_string())?;
        return Ok((vec![text], t0.elapsed().as_secs_f64() * 1000.0));
    }
    let engine = engine.ok_or("no ASR model loaded")?;
    let prompt = build_whisper_initial_prompt(&cfg.flow.vocabulary, &cfg.flow.replacements);
    let prompt = Some(prompt.as_str()).filter(|p| !p.is_empty());
    let (mut hypotheses, mut ms) = if cfg.flow.mode != CleanupMode::Off && cfg.flow.nbest_enabled {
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
        )
    } else {
        let out = engine
            .transcribe_pcm_with_prompt(samples, sample_rate, lang, prompt)
            .map_err(|e| e.to_string())?;
        (vec![out.text], out.transcribe_ms)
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
    }
    for text in &mut hypotheses {
        if let Some(collapsed) = collapse_loop(text) {
            *text = collapsed;
        }
    }
    Ok((hypotheses, ms))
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
    let pack = cfg.prompts.pack(cfg.mode, languages, hypotheses);
    let user_prompt = format_flow_user_prompt(hypotheses, hints);
    let first = hypotheses.first().copied().unwrap_or_default();
    let max_tokens = compute_flow_max_tokens(cfg, first) as i32;
    let out = flow.clean_chat_fewshot(&pack.system, &pack.examples, &user_prompt, max_tokens)?;
    let decision = verify_llm_output(hypotheses, &out.text, cfg.mode);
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

pub(crate) fn run_pipeline(
    cfg: AppConfig,
    engine: Option<Arc<Sleeper<Engine>>>,
    flow_engine: Option<Arc<Sleeper<FlowEngine>>>,
    samples: Vec<f32>,
    sample_rate: u32,
    recording: Option<PathBuf>,
    tx: mpsc::Sender<WorkerMsg>,
) {
    // Both may still be loading after a rest; the recording is safe meanwhile.
    let engine = engine.map(|e| e.get()).transpose();
    let heard = engine.and_then(|e| recognise(&cfg, e.as_deref(), &samples, sample_rate));
    let (hypotheses, stt_ms) = match heard {
        Ok(out) => out,
        Err(err) => {
            eprintln!("[paratype] STT failed: {err}");
            let _ = tx.send(WorkerMsg::Failed(err));
            return;
        }
    };

    let raw_asr = hypotheses
        .first()
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    eprintln!(
        "[paratype] stt={:.1}ms hyps={} text={}",
        stt_ms,
        hypotheses.len(),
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
        } else if cfg.flow.backend != FlowBackend::Http && flow_engine.is_some() {
            let flow = flow_engine.as_ref().expect("checked is_some");
            let cleaned = flow.get().and_then(|flow| {
                clean_locally(
                    &flow,
                    &cfg.flow,
                    &cfg.preferred_languages,
                    &hyp_refs,
                    &hints,
                )
                .map_err(|e| e.to_string())
            });
            match cleaned {
                Ok((out, decision)) => {
                    eprintln!(
                        "[paratype] flow=in_process ms={:.1} hints={} guardrail={} text={}",
                        out.transcribe_ms,
                        hints.len(),
                        decision.reason,
                        log_text(&decision.text)
                    );
                    (decision.text, out.transcribe_ms)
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
            let flow_res = clean_hypotheses_with_http_fail_open(
                &cfg.flow,
                &hyp_refs,
                &cfg.preferred_languages,
            );
            eprintln!(
                "[paratype] flow=http cleaned={} ms={:.1} fallback={:?}",
                flow_res.cleaned, flow_res.elapsed_ms, flow_res.fallback_reason
            );
            problem = flow_res.problem;
            (flow_res.text, flow_res.elapsed_ms)
        }
    };

    let final_output = if cfg.append_trailing_space {
        format!("{cleaned_text} ")
    } else {
        cleaned_text
    };

    if let Some(wav) = &recording {
        recordings::update(wav, |note| note.typed = final_output.clone());
    }

    match inject_text(&final_output, cfg.preserve_clipboard) {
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
