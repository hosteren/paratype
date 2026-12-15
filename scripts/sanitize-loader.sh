#!/usr/bin/env bash
# Runs the hostile-model tests (Bonsai and Whisper loaders, Parakeet header checks)
# against a core built with AddressSanitizer and UndefinedBehaviorSanitizer. Works
# on a copy, so core/build and target/ are left alone. Usage: scripts/sanitize-loader.sh
set -euo pipefail
cd "$(dirname "$0")/.."

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp -R Cargo.toml Cargo.lock crates themes "$work/"
mkdir "$work/core"
cp -R core/CMakeLists.txt core/include core/src core/bonsai core/parakeet \
  core/whisper core/third_party core/tools core/tests "$work/core/"

flags="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
cmake -S "$work/core" -B "$work/core/build" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" -DGGML_NATIVE=OFF

cd "$work"
cmake --build core/build --target parakeet-header-test
log="$work/build.log"
cargo test --locked -p paratype-core-sys --test bad_models --test bad_whisper_models \
  --no-run 2>&1 | tee "$log"

# The sanitizer runtime has to be loaded first; leak checking would report the
# graphics drivers, not this code.
export LD_PRELOAD ASAN_OPTIONS=detect_leaks=0
LD_PRELOAD="$(gcc -print-file-name=libasan.so)"
core/build/parakeet-header-test
sed -n 's/.*Executable .*(\(.*bad_[a-z_]*-[0-9a-f]*\))$/\1/p' "$log" | while read -r test_binary; do
  "$test_binary" --test-threads=1
done
