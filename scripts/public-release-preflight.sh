#!/usr/bin/env bash
# Fails if the tree holds anything that must not be published.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

fail=0
problem() {
  echo "preflight: $1" >&2
  fail=1
}

first_party=(. ':!core/third_party' ':!scripts/public-release-preflight.sh')

if git grep -nIE '(^|[^0-9.])(192\.168|10\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7]))\.[0-9]{1,3}\.[0-9]{1,3}($|[^0-9.])' -- "${first_party[@]}"; then
  problem "private network address in a tracked file"
fi
if git grep -nIE '/(home|Users)/[a-z][a-z0-9_-]*/' -- "${first_party[@]}"; then
  problem "personal home directory path in a tracked file"
fi
if git ls-files | grep -E '\.(gguf|bin|wav|safetensors|pem|key)$|(^|/)\.env($|\.)' | grep -v '\.env\.example$'; then
  problem "model, audio or secret file is tracked"
fi
while IFS= read -r -d '' file; do
  [[ $file == core/third_party/* ]] && continue
  [[ -f $file && $(stat -c %s "$file") -gt 2000000 ]] && problem "large file: $file"
done < <(git ls-files -z)
for licence in LICENSE docs/NOTICES.md core/parakeet/LICENSE core/whisper/LICENSE core/third_party/ggml/LICENSE; do
  [[ -s $licence ]] || problem "missing $licence"
done

if command -v betterleaks >/dev/null; then
  betterleaks git --no-banner --redact=100 . || problem "betterleaks found a secret"
else
  problem "betterleaks is not installed (version pinned in .github/workflows/security-gate.yml)"
fi

[[ $fail -eq 0 ]] && echo "preflight: ok"
exit "$fail"
