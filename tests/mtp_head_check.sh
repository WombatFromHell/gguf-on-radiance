#!/bin/sh
# Rebuild the ggufimport plugin and assert it resolves the MTP head's weights from its own GGUF
# (head rules by tail: hc_attn/hc_ffn/hc_head parts, and the fused indexer). Fails if a rule name
# silently falls back to the trunk GGUF.
# Usage: tests/mtp_head_check.sh [head.gguf]
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
gguf=${1:-/var/mnt/data0/strata/models/gyro-Gyro-S/mtp-Qwen3.8-Flash-Next-draft.gguf}
out="$here/build"
mkdir -p "$out"

nix build "$here#pluginQuant"
so=$(find -H "$here/result" -name ggufimport.so | head -1)
sdk=$(nix build "$here#radianceSdk" --no-link --print-out-paths)
nix develop "$here" --command bash -c "
    g++ -O2 -std=c++20 -I'$sdk/include' '$here/tests/mtp_head_check.cpp' -ldl -o '$out/mtp_head_check'"

"$out/mtp_head_check" "$so" "$gguf"
