#!/bin/sh
# tests/decoder_check.sh [SHARD.gguf ...]  -- see decoder_check.py. LLAMA_DIR holds libggml-base.so.
set -e
cd "$(dirname "$0")/.."
LLAMA_DIR=${LLAMA_DIR:-${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR or LLAMA_DIR to a directory holding libggml-base.so}}
python3 -I tests/decoder_check.py build
podman run --rm --network none -v "$PWD:/p" localhost/radiance-sdk:2.10.1 \
    g++-14 -DQ4G_I8 -std=c++17 -O1 -ffp-contract=off -shared -fPIC -o /p/build/dec/dec.so /p/build/dec/dec.cpp
exec python3 -I tests/decoder_check.py run "$LLAMA_DIR" "$@"
