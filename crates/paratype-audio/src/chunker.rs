//! Energy/RMS pause-aware audio chunker for long dictations and meetings.
//!
//! Recordings shorter than `max_secs` pass through as a single zero-copy slice.
//! Longer recordings are split at the quietest contiguous valley inside
//! `[min_search_secs, max_secs]` so Whisper/Parakeet memory and WER stay bounded.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkConfig {
    pub target_secs: f32,
    pub max_secs: f32,
    pub min_search_secs: f32,
    pub silence_window_ms: u32,
    pub pad_secs: f32,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            target_secs: 25.0,
            max_secs: 30.0,
            min_search_secs: 18.0,
            silence_window_ms: 300,
            pad_secs: 0.15,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioChunk<'a> {
    pub samples: &'a [f32],
    pub start_secs: f32,
    pub end_secs: f32,
}

fn frame_rms(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = slice
        .iter()
        .map(|&s| {
            let v = f64::from(if s.is_finite() { s } else { 0.0 });
            v * v
        })
        .sum();
    (sum_sq / slice.len() as f64).sqrt() as f32
}

/// Splits mono PCM audio into bounded chunks centered on quiet pauses.
pub fn split_at_pauses<'a>(
    samples: &'a [f32],
    sample_rate: u32,
    cfg: &ChunkConfig,
) -> Vec<AudioChunk<'a>> {
    if samples.is_empty() {
        return Vec::new();
    }
    let rate = sample_rate.max(1) as f32;
    let total_len = samples.len();
    let max_s = cfg.max_secs.max(1.0);
    let max_samples = (max_s * rate).round() as usize;
    if total_len <= max_samples {
        return vec![AudioChunk {
            samples,
            start_secs: 0.0,
            end_secs: total_len as f32 / rate,
        }];
    }

    let min_s = cfg.min_search_secs.clamp(0.5, max_s - 0.5);
    let target_s = cfg.target_secs.clamp(min_s, max_s);
    let min_search_samples = (min_s * rate).round() as usize;
    let target_samples = (target_s * rate).round() as usize;
    let pad_samples = (cfg.pad_secs.max(0.0) * rate).round() as usize;
    let frame_samples = ((0.020 * rate).round() as usize).max(1);
    let win_frames = ((cfg.silence_window_ms.max(40) as f32 / 20.0).round() as usize).max(1);

    let mut chunks = Vec::new();
    let mut pos = 0usize;

    while pos < total_len {
        let remaining = total_len - pos;
        if remaining <= max_samples {
            let start = pos.saturating_sub(if pos == 0 { 0 } else { pad_samples });
            chunks.push(AudioChunk {
                samples: &samples[start..total_len],
                start_secs: start as f32 / rate,
                end_secs: total_len as f32 / rate,
            });
            break;
        }

        let search_start = (pos + min_search_samples).min(total_len);
        let search_end = (pos + max_samples).min(total_len);
        let search_slice = &samples[search_start..search_end];

        let split_at = if search_slice.len() >= frame_samples * win_frames {
            let n_frames = search_slice.len() / frame_samples;
            let energies: Vec<f32> = (0..n_frames)
                .map(|i| {
                    let s = i * frame_samples;
                    frame_rms(&search_slice[s..s + frame_samples])
                })
                .collect();

            let mut best_energy = f32::INFINITY;
            let mut best_idx = 0usize;
            let mut window_sum: f32 = energies[..win_frames].iter().sum();
            let mut best_dist = usize::MAX;
            let target_frame = (target_samples.saturating_sub(min_search_samples)) / frame_samples;

            for i in 0..=(n_frames - win_frames) {
                if i > 0 {
                    window_sum += energies[i + win_frames - 1] - energies[i - 1];
                }
                let center_frame = i + win_frames / 2;
                let dist = center_frame.abs_diff(target_frame);
                // Prefer clearly quieter valleys; break ties near target_secs.
                let better = window_sum < best_energy - 1e-5
                    || ((window_sum - best_energy).abs() <= 1e-5 && dist < best_dist);
                if better {
                    best_energy = window_sum;
                    best_idx = i;
                    best_dist = dist;
                }
            }
            let mid_frame = best_idx + win_frames / 2;
            (search_start + mid_frame * frame_samples + frame_samples / 2).min(search_end)
        } else {
            search_end
        };

        // Ensure strict forward progress even on pathological configs.
        let split_at = split_at.max(pos + 1).min(total_len);
        let start = pos.saturating_sub(if pos == 0 { 0 } else { pad_samples });
        let end = (split_at + pad_samples).min(total_len);

        chunks.push(AudioChunk {
            samples: &samples[start..end],
            start_secs: start as f32 / rate,
            end_secs: end as f32 / rate,
        });
        pos = split_at;
    }

    chunks
}

/// Joins chunk transcripts into a single clean string without duplicate whitespace.
pub fn stitch_transcripts(parts: &[String]) -> String {
    let mut out = String::new();
    for part in parts {
        for word in part.split_whitespace() {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(word);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_short_audio_pass_through() {
        let cfg = ChunkConfig::default();
        assert!(split_at_pauses(&[], 16_000, &cfg).is_empty());

        let short = vec![0.1f32; 16_000 * 30];
        let chunks = split_at_pauses(&short, 16_000, &cfg);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].samples.len(), short.len());
        assert_eq!(chunks[0].start_secs, 0.0);
        assert!((chunks[0].end_secs - 30.0).abs() < 1e-3);
    }

    #[test]
    fn splits_long_audio_at_quiet_valleys() {
        let sr = 16_000usize;
        let mut pcm = vec![0.25f32; sr * 65];
        // Insert clear silent valleys at 22.0-23.0s and 48.0-49.0s.
        pcm[sr * 22..sr * 23].fill(0.0);
        pcm[sr * 48..sr * 49].fill(0.0);

        let chunks = split_at_pauses(&pcm, sr as u32, &ChunkConfig::default());
        assert_eq!(chunks.len(), 3);
        assert!(
            (chunks[0].end_secs - 22.65).abs() < 0.5,
            "got {}",
            chunks[0].end_secs
        );
        assert!(
            (chunks[1].start_secs - 22.35).abs() < 0.5,
            "got {}",
            chunks[1].start_secs
        );
        assert!(
            (chunks[1].end_secs - 48.65).abs() < 0.5,
            "got {}",
            chunks[1].end_secs
        );
        assert!((chunks[2].end_secs - 65.0).abs() < 1e-3);
    }

    #[test]
    fn continuous_speech_caps_chunks_without_looping() {
        let sr = 16_000usize;
        let pcm: Vec<f32> = (0..sr * 65)
            .map(|i| ((i as f32 * 0.05).sin()) * 0.3)
            .collect();
        let chunks = split_at_pauses(&pcm, sr as u32, &ChunkConfig::default());
        assert!(chunks.len() >= 3);
        for chunk in &chunks {
            assert!(chunk.end_secs - chunk.start_secs <= 30.5);
            assert!(chunk.end_secs > chunk.start_secs);
        }
        assert!((chunks.last().unwrap().end_secs - 65.0).abs() < 1e-3);
    }

    #[test]
    fn stitches_transcripts_without_double_spaces() {
        let parts = vec![
            "  Hello   world. ".to_string(),
            "".to_string(),
            "   \t ".to_string(),
            "How are\nyou?".to_string(),
        ];
        assert_eq!(stitch_transcripts(&parts), "Hello world. How are you?");
    }

    #[test]
    fn split_at_pauses_handles_degenerate_max_secs_without_panicking() {
        let samples = vec![0.05_f32; 32_000];
        let cfg = ChunkConfig {
            max_secs: 0.5,
            min_search_secs: 2.0,
            target_secs: 1.5,
            ..ChunkConfig::default()
        };
        let chunks = split_at_pauses(&samples, 16_000, &cfg);
        assert!(!chunks.is_empty());
    }
}
