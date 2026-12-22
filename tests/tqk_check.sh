#!/bin/sh
# Phase 7 T1 check: plugins/q4g_ref/tqk_ref.h must reproduce the Agention fork's
# dequantize_row_tqk6/7 bit-for-bit on sampled real Gyro-S blocks.
# Usage: tests/tqk_check.sh [gyro.gguf]
# Env:   AGENTION (default /var/mnt/data0/temp/agention-llama.cpp)
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
agg=${AGENTION:-/var/mnt/data0/temp/agention-llama.cpp}
gguf=${1:-/var/mnt/data0/strata/models/gyro-Gyro-S/Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf}
out="$here/build"
mkdir -p "$out"

python3 "$here/tests/tqk_sample.py" "$gguf" "$out/tqk_blocks.bin"

if [ ! -f "$agg/build-oracle/ggml/src/libggml-base.a" ]; then
    nix develop "$here" --command bash -c "
        cmake -S '$agg' -B '$agg/build-oracle' -G Ninja \
            -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF \
            -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF >/dev/null &&
        cmake --build '$agg/build-oracle' --target ggml -j"
fi

nix develop "$here" --command bash -c "
    g++ -O2 -std=c++20 '$here/tests/tqk_check.cpp' \
        '$agg/build-oracle/ggml/src/libggml-base.a' \
        '$agg/build-oracle/ggml/src/libggml-cpu.a' \
        -pthread -fopenmp -o '$out/tqk_check'"

"$out/tqk_check" "$out/tqk_blocks.bin"