#!/usr/bin/env bash
# Builds Paratype from this folder, installs it and restarts it if it was running.
# If the build fails, the installed version stays as it is.
# Usage: scripts/rebuild.sh [--no-restart] [--on HOST] [--vulkan]
#   --no-restart  leave a running Paratype alone; the new version starts next time
#   --on HOST     do it on another computer over ssh, in the same folder there
#   --vulkan      build with GPU support; remembered after the first time
set -euo pipefail
cd "$(dirname "$0")/.."

restart=yes
host=
options=()
while [ $# -gt 0 ]; do
  case "$1" in
    --no-restart) restart=no; options+=("$1") ;;
    --vulkan) options+=("$1") ;;
    --on) host="${2:?--on needs a host name}"; shift ;;
    *) sed -n '2,/^set /{/^#/s/^# \{0,1\}//p}' "$0" >&2; exit 2 ;;
  esac
  shift
done

if [ -n "$host" ]; then
  # Quoted here on purpose: the remote shell receives the exact path, spaces and all.
  here=$(printf %q "$PWD")
  remote_options=
  for option in ${options[@]+"${options[@]}"}; do
    remote_options+=" $(printf %q "$option")"
  done
  # Files may reach the other computer by syncing, which can lag behind.
  # shellcheck disable=SC2029 # $here is already quoted for the remote shell above.
  if ! git ls-files -z --cached --others --exclude-standard \
      Cargo.toml Cargo.lock crates core themes art prompts scripts |
      xargs -0 sha256sum | ssh "$host" "cd $here && sha256sum --check --quiet"; then
    echo "The files on $host differ from the ones here. Sync them, then try again." >&2
    exit 1
  fi
  # shellcheck disable=SC2029 # $here and $remote_options are already quoted for the remote shell.
  exec ssh "$host" "cd $here && scripts/rebuild.sh$remote_options"
fi

build=()
if [[ " ${options[*]} " == *" --vulkan "* ]] ||
    grep -qs '^PARATYPE_VULKAN:BOOL=ON' core/build/CMakeCache.txt; then
  build=(--vulkan)
fi
scripts/install.sh "${build[@]}"

bin="$HOME/.local/bin/paratype"
echo
if ! "$bin" doctor; then
  echo "Installed, but the check above found a problem. A running Paratype was left alone." >&2
  exit 1
fi

pid=$(pgrep -o -x -u "$(id -u)" paratype || true)
if [ -z "$pid" ]; then
  echo "Done. Start it with: paratype"
  exit 0
fi
if [ "$restart" = no ]; then
  echo "Done. Quit and reopen Paratype to get the new version."
  exit 0
fi

if [[ $("$bin" status || true) == *recording* ]]; then
  echo "Waiting for you to finish speaking..."
  while [[ $("$bin" status || true) == *recording* ]]; do sleep 1; done
  sleep 5 # the words still have to be typed
fi
kill "$pid"
for _ in {1..50}; do
  kill -0 "$pid" 2>/dev/null || break
  sleep 0.1
done
if kill -0 "$pid" 2>/dev/null; then
  echo "Installed, but the old Paratype does not quit. Quit it yourself and reopen it." >&2
  exit 1
fi
# The desktop session starts it, so it also works over ssh and outlives this terminal.
systemd-run --user --quiet --collect --slice=app.slice "$bin"
sleep 2
if ! pgrep -x -u "$(id -u)" paratype >/dev/null; then
  echo "Installed, but Paratype did not start again. Start it with: paratype" >&2
  exit 1
fi
echo "Done. The new Paratype is running."
