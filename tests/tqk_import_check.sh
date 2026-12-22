#!/bin/sh
# Phase 7 T2 check: rebuild the ggufimport plugin and assert it accepts real Gyro-S trellis
# tensors (types 145/146): q_encoding RAD_OK, q_quantize past make_plan.
# Usage: tests/tqk_import_check.sh [gyro.gguf]
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
gguf=${1:-/var/mnt/data0/strata/models/gyro-Gyro-S/Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf}
out="$here/build"
mkdir -p "$out"

nix build "$here#pluginQuant"
so=$(find -H "$here/result" -name ggufimport.so | head -1)
sdk=$(nix build "$here#radianceSdk" --no-link --print-out-paths)
nix develop "$here" --command bash -c "
    g++ -O2 -std=c++20 -I'$sdk/include' '$here/tests/tqk_import_check.cpp' -ldl -o '$out/tqk_import_check'"

# One real tensor per trellis type: name + shape for the harness.
for t in 145 146; do
    eval "$(python3 -c "
import sys, os
sys.path.insert(0, os.path.join('$here', 'tools'))
from gguflib import GGUF
g = GGUF('$gguf')
for name, t_ in g.tensors.items():
    if t_.type == $t:
        print('NAME=' + repr(name))
        print('NE=\"' + ' '.join(str(x) for x in t_.ne) + '\"')
        break
")"
    "$out/tqk_import_check" "$so" "$gguf" "$NAME" $NE
done