#!/bin/sh
# tests/tqk_planes_check.sh: the trellis expert types' host round trip. See tests/tqk_planes_check.cpp.
# RAD_ABI points at the engine's abi/ headers when they are not at the default sibling checkout.
set -e
cd "$(dirname "$0")/.."
abi=${RAD_ABI:-../radiance/abi}
mkdir -p build/dec
nix develop --command bash -c "
    g++ -std=c++20 -O1 -I vendor/libquant -I '$abi' \
        tests/tqk_planes_check.cpp vendor/libquant/lq_ggml_planes.cpp \
        vendor/libquant/lq_ggml_tables.cpp -o build/dec/tqk_planes &&
    build/dec/tqk_planes"