#!/bin/sh
# tools/plan_gate.sh GGUF WORKDIR [-- extra rad-convert arguments]
#
# tests/plan_check.sh's host half: the nix SDK's rad-convert (ABI 52) in place of the ABI-51
# container image, and the flags this fork's models need (a dequantised ple_key, BF16 stubs).
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
gguf=$1; work=$2; shift 2
sdk=$(ls -d /nix/store/*-radiance-sdk-2.12.0 2>/dev/null | head -1)
[ -n "$sdk" ] || { echo "no radiance-sdk-2.12.0 in /nix/store" >&2; exit 1; }

rm -rf "$work/skel"
python3 -I "$here/tools/skeleton.py" "$gguf" "$work/skel" \
    --ple-key /var/mnt/data0/temp/radiance/workspace/ple_key-bf16.bin --stub-dtype BF16
sh "$here/tools/tok_gate.sh" "$work/skel"

RADIANCE_HOME=$here/build/cmake/radiance_home:$here/build/stub_home:$sdk/share/radiance \
    "$sdk/bin/rad-convert" "$work/skel" --recipe "$work/skel/recipe.txt" --plan-only --cpu \
    --sources "$work/sources.jsonl" -o "$work/model.rad" "$@" > "$work/plan.log" 2>&1
tail -30 "$work/plan.log"