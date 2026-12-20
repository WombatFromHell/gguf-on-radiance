#!/bin/sh
# tests/host_check.sh: the int8 dots, matrix-core fragments, packers and rescoring formulas on the CPU. See host_check.py.
set -e
cd "$(dirname "$0")/.."
python3 -I tests/host_check.py
exec podman run --rm --network none -v "$PWD:/p" localhost/radiance-sdk:2.10.1 sh -ec '
  c=$(command -v clang++ || ls /opt/rocm/llvm/bin/clang++)
  i="-I /p/vendor/libquant -I /p/plugins/q4g_kernels -I /opt/radiance/include/radiance"
  for f in lq_ggml_planes lq_ggml_tables; do   # g++, as the plugin build (clang refuses the out-of-enum Q2_0 type)
    g++-14 -std=c++20 -O1 $i -c /p/vendor/libquant/$f.cpp -o /p/build/dec/$f.o
  done
  $c -std=c++20 -O1 -ffp-contract=off -w $i /p/build/dec/host.cpp /p/build/dec/lq_ggml_planes.o /p/build/dec/lq_ggml_tables.o -o /p/build/dec/host
  /p/build/dec/host'
