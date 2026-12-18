#!/bin/sh
# Usage: scripts/sync-r-package.sh <path-to-soilmotif>
# Regenerates <pkg>/src/rust/ with the R backend and its path dependencies.
set -eu

[ $# -eq 1 ] && [ -d "$1" ] || { echo "usage: $0 <path-to-soilmotif>" >&2; exit 2; }
pkg=$(cd "$1" && pwd)
cd "$(dirname "$0")/.."

if [ -n "$(git status --porcelain -- crates Cargo.lock)" ]; then
  echo "error: uncommitted changes in crates/ or Cargo.lock" >&2
  exit 1
fi

edition=$(sed -n 's/^edition *= *"\(.*\)"/\1/p' Cargo.toml)
msrv=$(sed -n 's/^rust-version *= *"\(.*\)"/\1/p' Cargo.toml)

out="$pkg/src/rust"
rm -rf "$out"
mkdir -p "$out"

for c in soilmotif-core soilmotif-r soilmotif-arrow soilmotif-simd; do
  mkdir "$out/$c"
  cp -R "crates/$c/src" "$out/$c/src"
  # drop dev-dependencies/test/bench tables; make workspace keys literal
  awk -v ed="$edition" -v rv="$msrv" '
    /^\[/ { skip = ($0 ~ /^\[\[(test|bench|example)\]\]/ || $0 ~ /^\[dev-dependencies\]/) }
    skip { next }
    /^edition\.workspace *= *true/ { print "edition = \"" ed "\""; next }
    /^rust-version\.workspace *= *true/ { print "rust-version = \"" rv "\""; next }
    { print }
  ' "crates/$c/Cargo.toml" > "$out/$c/Cargo.toml"
done

cat > "$out/Cargo.toml" <<TOML
[workspace]
members = ["soilmotif-core", "soilmotif-r", "soilmotif-arrow", "soilmotif-simd"]
default-members = ["soilmotif-core", "soilmotif-r"]
resolver = "2"

[workspace.package]
edition = "$edition"
rust-version = "$msrv"

[profile.release]
opt-level = 3
lto = true
TOML

cp Cargo.lock "$out/Cargo.lock"
# prunes unused lock entries only; offline, so no new versions are resolved.
# --filter-platform: metadata otherwise downloads crates for every target
host=$(rustc -vV | sed -n "s/^host: //p")
${CARGO:-cargo} metadata --offline --filter-platform "$host" --format-version 1 --manifest-path "$out/Cargo.toml" >/dev/null
git rev-parse HEAD > "$out/SOURCE_COMMIT"
