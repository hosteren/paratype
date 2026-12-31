#!/usr/bin/env bash
# Downloads models at pinned Hugging Face revisions and verifies their SHA-256.
set -euo pipefail

MODELS_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/paratype/models"

usage() {
  cat <<'EOF'
Usage: scripts/setup-models.sh [FLAGS]

Start here:
  --starter        Parakeet TDT 0.6B v3 Q8_0 (~740 MB, 25 European languages, CPU)

Other speech models:
  --pianissimo-da  Pianissimo Q8_0 by Klang (~740 MB, Danish only, CPU)
  --whisper-turbo  Whisper large-v3-turbo Q5_0 (~574 MB, 99 languages, GPU recommended)
  --edda-q5        Edda v0.2 Danish Whisper Q5_0 (~574 MB)
  --edda-q8        Edda v0.2 Danish Whisper Q8_0 (~874 MB)
  --ekko           Ekko v1 Tiny Danish (~135 MB, experimental: poor accuracy here)

Optional Flow cleanup models:
  --qwen35-4b      Qwen3.5-4B Q4_K_M (~2.6 GiB, recommended)
  --qwen35-9b      Qwen3.5-9B Q4_K_M (~5.4 GiB, best quality)
  --bonsai         Ternary-Bonsai-2-2B (~521 MiB, smallest)
  --bonsai-8b-q1   Bonsai-8B Q1_0 (~1.1 GiB)
  --munin-9b       munin-qwen3.5-9B Q4_K_M (~5.5 GiB, weak on English)

Models keep their own licences: see docs/NOTICES.md.
EOF
}

verify() {
  printf '%s  %s\n' "$2" "$1" | sha256sum --check --status
}

# repo revision file sha256
fetch_model() {
  local url="https://huggingface.co/$1/resolve/$2/$3"
  local name="${3##*/}"
  local dest="$MODELS_DIR/$name"
  mkdir -p "$MODELS_DIR"
  if [[ -s "$dest" ]]; then
    if verify "$dest" "$4"; then
      echo "Already present and verified: $dest"
    else
      echo "Present but different from the pinned file, left untouched: $dest" >&2
    fi
    return 0
  fi
  echo "Downloading $name from $1"
  curl --proto '=https' --tlsv1.2 -fL --progress-bar "$url" -o "$dest.part"
  if ! verify "$dest.part" "$4"; then
    rm -f "$dest.part"
    echo "Checksum mismatch for $name; nothing installed." >&2
    return 1
  fi
  mv -f "$dest.part" "$dest"
  echo "Saved: $dest ($(du -h "$dest" | cut -f1))"
}

if [[ $# -eq 0 ]]; then
  usage
  exit 0
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --starter|--parakeet)
      fetch_model "handy-computer/parakeet-tdt-0.6b-v3-gguf" "d8d8c32cb2017c57e5307767343e97870f8a7f53" "parakeet-tdt-0.6b-v3-Q8_0.gguf" \
        "5859f77944efcd8eafa23a6350731960b2b55b2203df51f319665c807d802cc7"
      ;;
    --pianissimo-da)
      fetch_model "KlangAI/pianissimo-da-gguf" "8527d8f1b0ecbcc126692828801fdd98fb7864bd" "pianissimo-da-Q8_0.gguf" \
        "37ba52ff29ce3d03e202df15fc80cf41653918eceb97a28694bf7675918b0cfb"
      ;;
    --edda-q5)
      fetch_model "ladll/edda-v0.2-ggml" "2c4aaee895dcd155adc9adcab9ed07be5b1eed8a" "ggml-edda-v0.2-q5_0.bin" \
        "9bdfd79be6fad58b0a6f273526fe7e3fdc856bea7b31c19d032c8352d0bf0197"
      ;;
    --edda-q8)
      fetch_model "emillykkegrann/edda-v0.2-GGML" "a0b269db8f95e94a483a913e36ae1420e58d6819" "ggml-edda-v0.2-q8_0.bin" \
        "93b2a5650900275fce1a6bb1443623648e504ca6a2583453589b679d8330b716"
      ;;
    --ekko)
      fetch_model "RyeAI/ekko-v1-tiny" "3658535e7b2fa98d5d9aad8114573c0fab1e6203" "gguf-parakeet.cpp/ekko-v1-tiny-q5_0.gguf" \
        "f5380485d80d552ae46313185126d7ade54b2e7360cb0d15b91f1ab26ced7791"
      ;;
    --whisper-turbo)
      fetch_model "ggerganov/whisper.cpp" "5359861c739e955e79d9a303bcbc70fb988958b1" "ggml-large-v3-turbo-q5_0.bin" \
        "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"
      ;;
    --qwen35-4b)
      fetch_model "unsloth/Qwen3.5-4B-GGUF" "e87f176479d0855a907a41277aca2f8ee7a09523" "Qwen3.5-4B-Q4_K_M.gguf" \
        "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
      ;;
    --qwen35-9b)
      fetch_model "unsloth/Qwen3.5-9B-GGUF" "3885219b6810b007914f3a7950a8d1b469d598a5" "Qwen3.5-9B-Q4_K_M.gguf" \
        "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"
      ;;
    --bonsai)
      fetch_model "prism-ml/Ternary-Bonsai-2-2B-gguf" "a6032a5089ac27e96be3a80c7b42d1ad0bd89887" "Ternary-Bonsai-2-2B-Q2_0.gguf" \
        "c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650"
      ;;
    --bonsai-8b-q1)
      fetch_model "prism-ml/Bonsai-8B-gguf" "48516770dd04643643e9f9019a2a349cf26c5dbd" "Bonsai-8B-Q1_0.gguf" \
        "284a335aa3fb2ced3b1b01fcb40b08aa783e3b70832767f0dd2e3fdfa134bd54"
      ;;
    --munin-9b)
      fetch_model "mradermacher/munin-qwen3.5-9B-GGUF" "702a649212e0c901f0d8ce3a26ba5b81d28bdac2" "munin-qwen3.5-9B.Q4_K_M.gguf" \
        "16b4d433b8cb7fb07213b5a800d11f2154e9d8ab229dbcd215fd4aa8306af2c3"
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
