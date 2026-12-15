#!/usr/bin/env bash
# Runs the hostile-model tests against a core built with AddressSanitizer and
# UndefinedBehaviorSanitizer. Works on a copy, so core/build and target/ are
# left alone. Usage: scripts/sanitize-loader.sh
set -euo pipefail
cd "$(dirname "$0")/.."

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp -R Cargo.toml Cargo.lock crates themes "$work/"
mkdir "$work/core"
cp -R core/CMakeLists.txt core/include core/src core/bonsai core/parakeet \
  core/whisper core/third_party core/tools "$work/core/"

flags="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
cmake -S "$work/core" -B "$work/core/build" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" -DGGML_NATIVE=OFF

cd "$work"
log="$work/build.log"
cargo test --locked -p paratype-core-sys --test bad_models --no-run 2>&1 | tee "$log"
test_binary="$(sed -n 's/.*Executable .*(\(.*bad_models-[0-9a-f]*\))$/\1/p' "$log")"

# The sanitizer runtime has to be loaded first; leak checking would report the
# graphics drivers, not this code.
LD_PRELOAD="$(gcc -print-file-name=libasan.so)" ASAN_OPTIONS=detect_leaks=0 \
  "$test_binary" --test-threads=1
