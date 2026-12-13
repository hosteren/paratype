#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/paratype/models"
mkdir -p "$MODELS_DIR"

usage() {
  cat <<'EOF'
Usage: scripts/setup-models.sh [FLAGS]

Downloads local GGML/GGUF ASR and Flow models into ~/.cache/paratype/models/:
  --parakeet       moondream/parakeet-redux Q8_0 GGUF (~706 MB, 25 European langs)
  --edda-q5        danish-foundation-models/edda-v0.2 Q5_0 GGML (~574 MB, #1 Danish Whisper turbo)
  --edda-q8        danish-foundation-models/edda-v0.2 Q8_0 GGML (~874 MB, near-lossless Danish)
  --ekko           RyeAI/ekko-v1-tiny Q5_0 GGUF (~135 MB, ultra-fast Danish RNN-T)
  --whisper-turbo  whisper-large-v3-turbo Q5_0 GGML (~574 MB, 99 languages, 6.67% E2E WER w/ Qwen3.5-9B)
  --qwen35-9b      unsloth/Qwen3.5-9B Q4_K_M GGUF (~5.4 GiB, #1 EN+DA E2E quality: 6.18% WER)
  --qwen35-4b      unsloth/Qwen3.5-4B Q4_K_M GGUF (~2.6 GiB, #1 fast / 4 GiB VRAM Flow: 7.17–7.42% E2E WER)
  --bonsai         prism-ml/Ternary-Bonsai-2-2B Q2_0 GGUF (~521 MiB, ultra-lightweight ternary Flow)
  --bonsai-8b-q1   prism-ml/Bonsai-8B Q1_0 GGUF (~1.1 GiB, 1-bit Flow)
  --munin-9b       mradermacher/munin-qwen3.5-9B Q4_K_M (~5.5 GiB, Nordic-tuned)
  --all-danish     Fetch both --edda-q5 and --ekko
  -h, --help       Show this help
EOF
}

fetch_model() {
  local url="$1"
  local dest="$MODELS_DIR/$2"
  if [[ -s "$dest" ]]; then
    echo "Already present: $dest"
    return 0
  fi
  echo "Downloading $2 -> $dest"
  local tmp="${dest}.part"
  rm -f "$tmp"
  curl -fL --progress-bar "$url" -o "$tmp"
  mv -f "$tmp" "$dest"
  echo "Saved: $dest ($(du -h "$dest" | cut -f1))"
}

if [[ $# -eq 0 ]]; then
  usage
  exit 0
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --parakeet)
      fetch_model "https://huggingface.co/moondream/parakeet-redux/resolve/main/parakeet-redux-Q8_0.gguf" "parakeet-redux-Q8_0.gguf"
      ;;
    --edda-q5)
      fetch_model "https://huggingface.co/ladll/edda-v0.2-ggml/resolve/main/ggml-edda-v0.2-q5_0.bin" "ggml-edda-v0.2-q5_0.bin"
      ;;
    --edda-q8)
      fetch_model "https://huggingface.co/emillykkegrann/edda-v0.2-GGML/resolve/main/ggml-edda-v0.2-q8_0.bin" "ggml-edda-v0.2-q8_0.bin"
      ;;
    --ekko)
      fetch_model "https://huggingface.co/RyeAI/ekko-v1-tiny/resolve/main/gguf-parakeet.cpp/ekko-v1-tiny-q5_0.gguf" "ekko-v1-tiny-q5_0.gguf"
      ;;
    --whisper-turbo)
      fetch_model "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin" "ggml-large-v3-turbo-q5_0.bin"
      ;;
    --qwen35-9b)
      fetch_model "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf" "Qwen3.5-9B-Q4_K_M.gguf"
      ;;
    --qwen35-4b)
      fetch_model "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf" "Qwen3.5-4B-Q4_K_M.gguf"
      ;;
    --bonsai)
      fetch_model "https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-Q2_0.gguf" "Ternary-Bonsai-2-2B-Q2_0.gguf"
      ;;
    --bonsai-8b-q1)
      fetch_model "https://huggingface.co/prism-ml/Bonsai-8B-gguf/resolve/main/Bonsai-8B-Q1_0.gguf" "Bonsai-8B-Q1_0.gguf"
      ;;
    --munin-9b)
      fetch_model "https://huggingface.co/mradermacher/munin-qwen3.5-9B-GGUF/resolve/main/munin-qwen3.5-9B.Q4_K_M.gguf" "munin-qwen3.5-9B.Q4_K_M.gguf"
      ;;
    --all-danish)
      fetch_model "https://huggingface.co/ladll/edda-v0.2-ggml/resolve/main/ggml-edda-v0.2-q5_0.bin" "ggml-edda-v0.2-q5_0.bin"
      fetch_model "https://huggingface.co/RyeAI/ekko-v1-tiny/resolve/main/gguf-parakeet.cpp/ekko-v1-tiny-q5_0.gguf" "ekko-v1-tiny-q5_0.gguf"
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done
