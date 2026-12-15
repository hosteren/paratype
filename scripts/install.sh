#!/usr/bin/env bash
# Builds Paratype and installs it for the current user under ~/.local.
# Usage: scripts/install.sh [--vulkan] [--autostart]
#   --vulkan     build with GPU (Vulkan) support
#   --autostart  start Paratype when you log in (a file in ~/.config/autostart)
set -euo pipefail
cd "$(dirname "$0")/.."

vulkan=OFF
autostart=no
for arg in "$@"; do
  case "$arg" in
    --vulkan) vulkan=ON ;;
    --autostart) autostart=yes ;;
    *) echo "Usage: $0 [--vulkan] [--autostart]" >&2; exit 2 ;;
  esac
done

cmake -S core -B core/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPARATYPE_VULKAN="$vulkan"
PARATYPE_INSTALL_BUILD=1 cargo build --release --locked -p paratype-app

lib_dir="$HOME/.local/lib/paratype"
bin_dir="$HOME/.local/bin"
apps_dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$lib_dir" "$bin_dir" "$apps_dir"
install -m 755 target/release/paratype core/build/libparatype_core.so "$lib_dir/"
ln -sfn "$lib_dir/paratype" "$bin_dir/paratype"
cat >"$apps_dir/tech.trolle.Paratype.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Paratype
Comment=Local-first voice dictation
Exec=$bin_dir/paratype
Icon=audio-input-microphone
Categories=Utility;Accessibility;
Terminal=false
DESKTOP

if [ "$autostart" = yes ]; then
  autostart_dir="${XDG_CONFIG_HOME:-$HOME/.config}/autostart"
  mkdir -p "$autostart_dir"
  cp "$apps_dir/tech.trolle.Paratype.desktop" "$autostart_dir/"
  echo "Paratype will start when you log in ($autostart_dir/tech.trolle.Paratype.desktop)"
fi

echo "Installed $bin_dir/paratype"
echo "Next: scripts/setup-models.sh --starter && paratype --doctor"
