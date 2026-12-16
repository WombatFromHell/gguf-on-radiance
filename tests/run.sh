#!/bin/sh
# Build the plugin and the checker in the SDK image and run the checks on one GGUF.
#   tests/run.sh FILE.gguf [LLAMA_CPP_DIR]      (RADIANCE_SRC: a Radiance v2.9.0 checkout)
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
gguf=$(readlink -f "$1")
llama=${2:-${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR or pass the directory holding libggml-base.so}}
radiance=${RADIANCE_SRC:?set RADIANCE_SRC to a Radiance v2.9.0 checkout}
mkdir -p "$here/build"
python3 -I "$here/tests/jobs.py" "$gguf" > "$here/build/jobs.txt"
podman run --rm --network none \
  -v "$here:/p" -v "$radiance:/radiance:ro" -v "$llama:/llama:ro" -v "$(dirname "$gguf"):/data:ro" \
  localhost/radiance-sdk:2.10.1 sh -ec '
    cmake -G Ninja -S /p -B /p/build/cmake -Dradiance_DIR=/opt/radiance/lib/cmake/radiance > /p/build/configure.log
    cmake --build /p/build/cmake -j2
    so=$(find /p/build/cmake -name "*ggufimport*.so" | head -1)
    g++-14 -std=c++20 -O2 -o /p/build/p1_check /p/tests/p1_check.cpp /radiance/core/format/encoding.cpp \
      /p/vendor/libquant/lq_ggml_planes.cpp /p/vendor/libquant/lq_ggml_tables.cpp \
      -I /radiance/core -I /radiance/core/format -I /opt/radiance/include/radiance \
      -I /p/plugins/ggufimport -I /p/vendor/libquant -ldl
    /p/build/p1_check "$so" /llama/libggml-base.so /data/'"$(basename "$gguf")"' < /p/build/jobs.txt'
