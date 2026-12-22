#!/usr/bin/env bash
# Records you through a Bluetooth headset with both call codecs, so you can see
# which one Paratype should use. Your headset profile is restored afterwards.
set -euo pipefail

seconds=6
model="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/paratype/models/parakeet-tdt-0.6b-v3-Q8_0.gguf}"
bench="${PARATYPE_BENCH:-$(dirname "$0")/../core/build/paratype-bench}"

for tool in pactl pw-record pw-play; do
  command -v "$tool" >/dev/null || { echo "Missing tool: $tool" >&2; exit 1; }
done
[[ -x $bench ]] || { echo "Build the core first (scripts/install.sh)." >&2; exit 1; }
[[ -f $model ]] || { echo "No model at $model (scripts/setup-models.sh --starter)." >&2; exit 1; }

card=$(pactl list cards short | awk '$2 ~ /^bluez_card\./ { print $2; exit }')
[[ -n $card ]] || { echo "No Bluetooth headset connected." >&2; exit 1; }
mac=${card#bluez_card.}
source_id="bluez_input.${mac//_/:}"
previous=$(pactl list cards | awk -v card="$card" '
  $1 == "Name:" { found = ($2 == card) }
  found && /Active Profile:/ { print $3; exit }')

work=$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/paratype-bt.XXXXXX")
cleanup() {
  [[ -z $previous ]] || pactl set-card-profile "$card" "$previous" || true
  rm -rf "$work"
}
trap cleanup EXIT

declare -A label=([headset-head-unit]="mSBC" [headset-head-unit-cvsd]="CVSD")
recorded=()
for profile in headset-head-unit headset-head-unit-cvsd; do
  name=${label[$profile]}
  if ! pactl set-card-profile "$card" "$profile" 2>/dev/null; then
    echo "$name: not offered by this headset"
    continue
  fi
  sleep 2
  echo
  echo "$name: read this aloud now: 'Send the invoice before five and copy in the team.'"
  timeout -s INT "$seconds" pw-record --target "$source_id" --rate 16000 --channels 1 "$work/$name.wav" || true
  "$bench" "$model" "$work/$name.wav" 2>/dev/null | grep '^transcript=' || echo "transcript=(nothing)"
  recorded+=("$name")
done

[[ -z $previous ]] || pactl set-card-profile "$card" "$previous"
sleep 2
for name in "${recorded[@]}"; do
  echo "Playing the $name recording"
  pw-play "$work/$name.wav" || true
done
echo
echo "If mSBC sounds like static or transcribes badly and CVSD does not, set"
echo "Settings -> General -> Keep the Bluetooth mic open, and Settings -> Advanced -> Bluetooth call codec to CVSD."
