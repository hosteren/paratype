//! Curated speech and cleanup model catalog, aligned with `scripts/setup-models.sh`.

#[derive(Debug, Clone, Copy)]
pub struct DownloadSpec {
    pub repo: &'static str,
    pub revision: &'static str,
    pub path_in_repo: &'static str,
    pub sha256: &'static str,
}

impl DownloadSpec {
    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repo, self.revision, self.path_in_repo
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SpeechCatalogItem {
    pub title: &'static str,
    pub profile_name: &'static str,
    pub filename: &'static str,
    pub alt_filenames: &'static [&'static str],
    pub language: &'static str,
    pub badge: Option<&'static str>,
    pub summary: &'static str,
    pub size_label: &'static str,
    pub featured: bool,
    pub download: Option<DownloadSpec>,
}

impl SpeechCatalogItem {
    /// All filenames this catalog entry matches on disk.
    pub fn all_filenames(&self) -> impl Iterator<Item = &'static str> + '_ {
        std::iter::once(self.filename).chain(self.alt_filenames.iter().copied())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CleanupCatalogItem {
    pub title: &'static str,
    pub filename: &'static str,
    pub match_prefix: &'static str,
    pub badge: Option<&'static str>,
    pub summary: &'static str,
    pub size_label: &'static str,
    pub featured: bool,
    pub download: Option<DownloadSpec>,
}

pub const SPEECH_CATALOG: &[SpeechCatalogItem] = &[
    // --- Featured (3) ---
    SpeechCatalogItem {
        title: "Parakeet v3",
        profile_name: "EU·Parakeet",
        filename: "parakeet-tdt-0.6b-v3-Q8_0.gguf",
        alt_filenames: &[],
        language: "auto",
        badge: Some("Recommended"),
        summary: "25 European languages · Fast on CPU",
        size_label: "~740 MB",
        featured: true,
        download: Some(DownloadSpec {
            repo: "handy-computer/parakeet-tdt-0.6b-v3-gguf",
            revision: "d8d8c32cb2017c57e5307767343e97870f8a7f53",
            path_in_repo: "parakeet-tdt-0.6b-v3-Q8_0.gguf",
            sha256: "5859f77944efcd8eafa23a6350731960b2b55b2203df51f319665c807d802cc7",
        }),
    },
    SpeechCatalogItem {
        title: "Pianissimo (Danish)",
        profile_name: "DA·Pianissimo",
        filename: "pianissimo-da-Q8_0.gguf",
        alt_filenames: &[],
        language: "da",
        badge: Some("Best for Danish"),
        summary: "Danish only · Fast on CPU · 7.5% WER",
        size_label: "~740 MB",
        featured: true,
        download: Some(DownloadSpec {
            repo: "KlangAI/pianissimo-da-gguf",
            revision: "8527d8f1b0ecbcc126692828801fdd98fb7864bd",
            path_in_repo: "pianissimo-da-Q8_0.gguf",
            sha256: "37ba52ff29ce3d03e202df15fc80cf41653918eceb97a28694bf7675918b0cfb",
        }),
    },
    SpeechCatalogItem {
        title: "Whisper Large v3 Turbo",
        profile_name: "Multi·Whisper",
        filename: "ggml-large-v3-turbo-q5_0.bin",
        alt_filenames: &[],
        language: "auto",
        badge: Some("99 languages"),
        summary: "Multilingual · Best with GPU",
        size_label: "~574 MB",
        featured: true,
        download: Some(DownloadSpec {
            repo: "ggerganov/whisper.cpp",
            revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
            path_in_repo: "ggml-large-v3-turbo-q5_0.bin",
            sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        }),
    },
    // --- Extra (hidden in expander unless active) ---
    SpeechCatalogItem {
        title: "Edda v0.2 Danish (Q5)",
        profile_name: "DA·Edda",
        filename: "ggml-edda-v0.2-q5_0.bin",
        alt_filenames: &[],
        language: "da",
        badge: None,
        summary: "Danish Whisper · Fast",
        size_label: "~574 MB",
        featured: false,
        download: Some(DownloadSpec {
            repo: "ladll/edda-v0.2-ggml",
            revision: "2c4aaee895dcd155adc9adcab9ed07be5b1eed8a",
            path_in_repo: "ggml-edda-v0.2-q5_0.bin",
            sha256: "9bdfd79be6fad58b0a6f273526fe7e3fdc856bea7b31c19d032c8352d0bf0197",
        }),
    },
    SpeechCatalogItem {
        title: "Edda v0.2 Danish (Q8)",
        profile_name: "DA·Edda Q8",
        filename: "ggml-edda-v0.2-q8_0.bin",
        alt_filenames: &[],
        language: "da",
        badge: None,
        summary: "Danish Whisper · Higher precision",
        size_label: "~874 MB",
        featured: false,
        download: Some(DownloadSpec {
            repo: "emillykkegrann/edda-v0.2-GGML",
            revision: "a0b269db8f95e94a483a913e36ae1420e58d6819",
            path_in_repo: "ggml-edda-v0.2-q8_0.bin",
            sha256: "93b2a5650900275fce1a6bb1443623648e504ca6a2583453589b679d8330b716",
        }),
    },
    SpeechCatalogItem {
        title: "Parakeet Realtime EOU (EN)",
        profile_name: "EN·Parakeet-EOU",
        filename: "parakeet_realtime_eou_120m-v1-Q8_0.gguf",
        alt_filenames: &["parakeet-realtime-eou-120m.gguf"],
        language: "en",
        badge: None,
        summary: "English low-latency streaming",
        size_label: "Local",
        featured: false,
        download: None,
    },
    SpeechCatalogItem {
        title: "Parakeet Redux",
        profile_name: "EU·Redux",
        filename: "parakeet-redux-Q8_0.gguf",
        alt_filenames: &[],
        language: "auto",
        badge: None,
        summary: "European languages · Local",
        size_label: "Local",
        featured: false,
        download: None,
    },
    SpeechCatalogItem {
        title: "EddaTurbo (EN+DA)",
        profile_name: "EN+DA·EddaTurbo",
        filename: "ggml-edda-turbo-en-da-q5_0.bin",
        alt_filenames: &[],
        language: "auto",
        badge: None,
        summary: "Danish + English Whisper merge · Q5_0",
        size_label: "Local",
        featured: false,
        download: None,
    },
    SpeechCatalogItem {
        title: "EddaTurbo (EN+DA, K5)",
        profile_name: "EN+DA·EddaTurbo K5",
        filename: "ggml-edda-turbo-en-da-q5_k.bin",
        alt_filenames: &[],
        language: "auto",
        badge: None,
        summary: "Danish + English Whisper merge · Q5_K",
        size_label: "Local",
        featured: false,
        download: None,
    },
    SpeechCatalogItem {
        title: "EddaTurbo (EN+DA, K4)",
        profile_name: "EN+DA·EddaTurbo K4",
        filename: "ggml-edda-turbo-en-da-q4_k.bin",
        alt_filenames: &[],
        language: "auto",
        badge: None,
        summary: "Danish + English Whisper merge · Q4_K",
        size_label: "Local",
        featured: false,
        download: None,
    },
    SpeechCatalogItem {
        title: "EddaTurbo (EN+DA, Q8)",
        profile_name: "EN+DA·EddaTurbo Q8",
        filename: "ggml-edda-turbo-en-da-q8_0.bin",
        alt_filenames: &[],
        language: "auto",
        badge: None,
        summary: "Danish + English Whisper merge · Q8_0",
        size_label: "Local",
        featured: false,
        download: None,
    },
    SpeechCatalogItem {
        title: "Ekko v1 Tiny (Danish)",
        profile_name: "DA·Ekko (experimental)",
        filename: "ekko-v1-tiny-q5_0.gguf",
        alt_filenames: &[],
        language: "da",
        badge: Some("Experimental"),
        summary: "Experimental tiny Danish model",
        size_label: "~135 MB",
        featured: false,
        download: Some(DownloadSpec {
            repo: "RyeAI/ekko-v1-tiny",
            revision: "3658535e7b2fa98d5d9aad8114573c0fab1e6203",
            path_in_repo: "gguf-parakeet.cpp/ekko-v1-tiny-q5_0.gguf",
            sha256: "f5380485d80d552ae46313185126d7ade54b2e7360cb0d15b91f1ab26ced7791",
        }),
    },
    SpeechCatalogItem {
        title: "Whisper Large v3 Turbo (Q8)",
        profile_name: "Multi·Whisper Q8",
        filename: "ggml-large-v3-turbo-q8_0.bin",
        alt_filenames: &[],
        language: "auto",
        badge: None,
        summary: "99 languages · Higher precision",
        size_label: "Local",
        featured: false,
        download: None,
    },
];

pub const CLEANUP_CATALOG: &[CleanupCatalogItem] = &[
    // --- Featured (2, quality-ordered) ---
    CleanupCatalogItem {
        title: "Qwen3.5 4B",
        filename: "Qwen3.5-4B-Q4_K_M.gguf",
        match_prefix: "Qwen3.5-4B",
        badge: Some("Recommended"),
        summary: "Balanced · 7% messy-speech errors · ~3.2 GB VRAM",
        size_label: "~2.6 GB",
        featured: true,
        download: Some(DownloadSpec {
            repo: "unsloth/Qwen3.5-4B-GGUF",
            revision: "e87f176479d0855a907a41277aca2f8ee7a09523",
            path_in_repo: "Qwen3.5-4B-Q4_K_M.gguf",
            sha256: "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
        }),
    },
    CleanupCatalogItem {
        title: "Qwen3.5 9B",
        filename: "Qwen3.5-9B-Q4_K_M.gguf",
        match_prefix: "Qwen3.5-9B",
        badge: Some("Best quality"),
        summary: "Most accurate · 5% messy-speech errors · ~6 GB VRAM",
        size_label: "~5.4 GB",
        featured: true,
        download: Some(DownloadSpec {
            repo: "unsloth/Qwen3.5-9B-GGUF",
            revision: "3885219b6810b007914f3a7950a8d1b469d598a5",
            path_in_repo: "Qwen3.5-9B-Q4_K_M.gguf",
            sha256: "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
        }),
    },
    // --- Extra (hidden in expander unless active) ---
    CleanupCatalogItem {
        title: "Ternary-Bonsai-2 9B",
        filename: "Ternary-Bonsai-2-9B-Q2_0.gguf",
        match_prefix: "Ternary-Bonsai-2-9B",
        badge: None,
        summary: "10% messy-speech errors · ~3.0 GB VRAM",
        size_label: "Local",
        featured: false,
        download: None,
    },
    CleanupCatalogItem {
        title: "Ternary-Bonsai-2 4B",
        filename: "Ternary-Bonsai-2-4B-Q2_0.gguf",
        match_prefix: "Ternary-Bonsai-2-4B",
        badge: None,
        summary: "15% messy-speech errors · Qwen3.5 4B does better",
        size_label: "Local",
        featured: false,
        download: None,
    },
    CleanupCatalogItem {
        title: "Munin Qwen3.5 9B",
        filename: "munin-qwen3.5-9B.Q4_K_M.gguf",
        match_prefix: "munin-qwen3.5-9B",
        badge: None,
        summary: "14% messy-speech errors · Weak on English",
        size_label: "~5.5 GB",
        featured: false,
        download: Some(DownloadSpec {
            repo: "mradermacher/munin-qwen3.5-9B-GGUF",
            revision: "702a649212e0c901f0d8ce3a26ba5b81d28bdac2",
            path_in_repo: "munin-qwen3.5-9B.Q4_K_M.gguf",
            sha256: "16b4d433b8cb7fb07213b5a800d11f2154e9d8ab229dbcd215fd4aa8306af2c3",
        }),
    },
    CleanupCatalogItem {
        title: "Bonsai 8B Q1",
        filename: "Bonsai-8B-Q1_0.gguf",
        match_prefix: "Bonsai-8B",
        badge: None,
        summary: "20% messy-speech errors · Not recommended",
        size_label: "~1.1 GB",
        featured: false,
        download: Some(DownloadSpec {
            repo: "prism-ml/Bonsai-8B-gguf",
            revision: "48516770dd04643643e9f9019a2a349cf26c5dbd",
            path_in_repo: "Bonsai-8B-Q1_0.gguf",
            sha256: "284a335aa3fb2ced3b1b01fcb40b08aa783e3b70832767f0dd2e3fdfa134bd54",
        }),
    },
    CleanupCatalogItem {
        title: "Ternary-Bonsai-2 2B",
        filename: "Ternary-Bonsai-2-2B-Q2_0.gguf",
        match_prefix: "Ternary-Bonsai-2-2B",
        badge: None,
        summary: "Smallest · 24% messy-speech errors",
        size_label: "~521 MB",
        featured: false,
        download: Some(DownloadSpec {
            repo: "prism-ml/Ternary-Bonsai-2-2B-gguf",
            revision: "a6032a5089ac27e96be3a80c7b42d1ad0bd89887",
            path_in_repo: "Ternary-Bonsai-2-2B-Q2_0.gguf",
            sha256: "c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650",
        }),
    },
];

/// Quality-first sort rank for discovered cleanup models (`Qwen3.5-4B` first).
pub fn cleanup_rank(filename: &str) -> usize {
    CLEANUP_CATALOG
        .iter()
        .position(|item| filename.starts_with(item.match_prefix))
        .unwrap_or(CLEANUP_CATALOG.len())
}

/// Short benchmark verdict shown for a cleanup model path (`docs/BENCHMARKS.md`).
pub fn cleanup_verdict(path: &str) -> &'static str {
    let name = path.rsplit('/').next().unwrap_or_default();
    CLEANUP_CATALOG
        .iter()
        .find(|item| name.starts_with(item.match_prefix))
        .map_or("", |item| item.summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn catalog_download_specs_match_setup_models_script() {
        let script_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/setup-models.sh");
        let script = std::fs::read_to_string(&script_path).expect("read setup-models.sh");

        for item in SPEECH_CATALOG {
            if let Some(spec) = item.download {
                for field in [spec.repo, spec.revision, spec.path_in_repo, spec.sha256] {
                    assert!(
                        script.contains(field),
                        "speech item {} missing {field:?} in setup-models.sh",
                        item.title
                    );
                }
            }
        }
        for item in CLEANUP_CATALOG {
            if let Some(spec) = item.download {
                for field in [spec.repo, spec.revision, spec.path_in_repo, spec.sha256] {
                    assert!(
                        script.contains(field),
                        "cleanup item {} missing {field:?} in setup-models.sh",
                        item.title
                    );
                }
            }
        }
    }

    #[test]
    fn cleanup_rank_orders_qwen_before_bonsai() {
        assert!(cleanup_rank("Qwen3.5-4B-Q4_K_M.gguf") < cleanup_rank("Qwen3.5-9B-Q4_K_M.gguf"));
        assert!(cleanup_rank("Qwen3.5-9B-Q4_K_M.gguf") < cleanup_rank("Bonsai-8B-Q1_0.gguf"));
        assert!(cleanup_rank("Bonsai-8B-Q1_0.gguf") < cleanup_rank("custom-local.gguf"));
    }
}
