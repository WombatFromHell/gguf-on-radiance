#!/bin/sh
# Builds the test-only stub rows into build/stub_home/kernels, with the real layout hooks.
set -e
cd "$(dirname "$0")/.."
mkdir -p build/stub_home/kernels
podman run --rm --network none -v "$PWD:/p" localhost/radiance-sdk:2.10.1 sh -c '
  g++-14 -std=c++20 -O1 -shared -fPIC -I/opt/radiance/include/radiance -I/p/vendor/libquant \
    -Wl,--version-script=/p/exports.map -o /p/build/stub_home/kernels/q4g_stub.so \
    /p/tests/stub_kernels.cpp /p/plugins/q4g_kernels/q4g_layout.cpp \
    /p/vendor/libquant/lq_ggml_planes.cpp /p/vendor/libquant/lq_ggml_tables.cpp'
