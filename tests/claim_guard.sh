#!/usr/bin/env bash
# Build and run claim_guard against a built plugin .so. No card, no model, no container: it only
# reads the plugin's claim table and the engine's op schemas, so it runs anywhere the plugin builds.
#
#   tests/claim_guard.sh [PLUGIN.so]     defaults to $Q4G_SO, then the newest kernels/ in RADIANCE_HOME
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
so="${1:-${Q4G_SO:-}}"
[[ -n "$so" ]] || { echo "usage: claim_guard.sh PLUGIN.so  (or set Q4G_SO)" >&2; exit 2; }
: "${RADIANCE_SRC:?set RADIANCE_SRC to the radiance checkout (its abi/ is read)}"

cxx="${CXX:-$(ls -d /nix/store/*gcc-wrapper*/bin/g++ 2>/dev/null | head -1)}"
[[ -x "$cxx" ]] || cxx=g++
bin="$(mktemp -d)/claim_guard"
"$cxx" -std=c++17 -O1 -I"$RADIANCE_SRC/abi" "$here/claim_guard.cpp" -ldl -o "$bin"
# Both publication modes: the default must be clean on its own, the gated one must justify each
# extra row in tests/claim_manifest.txt.
"$bin" "$so" "$here/claim_manifest.txt" || exit 1
"$bin" "$so" "$here/claim_manifest.txt" --gated || exit 1