#!/usr/bin/env bash
# Removes what scripts/install.sh put under ~/.local.
# Usage: scripts/uninstall.sh [--purge]
#   --purge also deletes your settings, themes, recordings and downloaded models.
set -euo pipefail

purge=0
case "${1:-}" in
  --purge) purge=1 ;;
  "") ;;
  *) echo "Usage: $0 [--purge]" >&2; exit 2 ;;
esac

data="${XDG_DATA_HOME:-$HOME/.local/share}"
config="${XDG_CONFIG_HOME:-$HOME/.config}/paratype"
cache="${XDG_CACHE_HOME:-$HOME/.cache}/paratype"

if command -v pgrep >/dev/null && pgrep -x paratype >/dev/null; then
  echo "Paratype is running: quit it first." >&2
  exit 1
fi

rm -f "$HOME/.local/bin/paratype" "$data/applications/tech.trolle.Paratype.desktop" \
  "${XDG_CONFIG_HOME:-$HOME/.config}/autostart/tech.trolle.Paratype.desktop"
rm -rf "$HOME/.local/lib/paratype"
echo "Removed the program."

if [[ $purge -eq 1 ]]; then
  rm -rf "$config" "$data/paratype" "$cache"
  echo "Removed settings, recordings and models."
else
  echo "Kept your files: $config, $data/paratype, $cache (use --purge to delete them)."
fi

cat <<'DONE'

Not changed, because you set these up yourself. Undo them if nothing else needs them:
  sudo rm /etc/udev/rules.d/70-paratype-uinput.rules   # typing into windows
  sudo gpasswd -d "$USER" input                        # reading the hotkey
  systemctl --user disable --now ydotool.service
  and the desktop shortcut for `paratype toggle`
DONE
