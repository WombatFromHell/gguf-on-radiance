#!/bin/sh
# G10: build tests/moe_bench twice from the same source, wave32 (build/moe_bench_g10_w32) and wave64 (build/moe_bench_g10_w64:
# -mwavefrontsize64 -DQ4G_W64_BENCH for q4g_kernels.hip and the bench; q4g_wmma.hip stays wave32, it needs matrix cores).
# Compile only, no card. Both are int8 builds (-DQ4G_I8, token cap 4). Run them with tests/moe_bench_w64_ab.sh (card must be free).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$here/build"
exec podman run --rm --network none --name q4g-moebench-build --memory 12g -v "$here:/p" localhost/radiance-sdk:2.10.1 sh -ec '
  k=/p/plugins/q4g_kernels; o=/p/build/g10obj; mkdir -p $o
  f="--offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off -DQ4G_I8 -DQ4G_I8_MAXM=4 -I $k -I /opt/radiance/include/radiance -include /p/tests/wmma_shim.h"
  hipcc $f -x hip -c $k/q4g_wmma.hip -o $o/wmma.o
  for w in 32 64; do
    x=""; [ $w = 64 ] && x="-mwavefrontsize64 -DQ4G_W64_BENCH"
    hipcc $f $x -x hip -c $k/q4g_kernels.hip -o $o/kern$w.o
    # wave64 defines apply here too: the shim's ballot changes with Q4G_W64_BENCH
    hipcc $f $x -x hip -c $k/q4g_fam_i8.hip -o $o/fam$w.o
    hipcc $f $x -x hip -c $k/q4g_fam_gemv.hip -o $o/fam_gemv$w.o
    hipcc $f $x -x hip -c $k/q4g_fam_gemvx.hip -o $o/fam_gemvx$w.o
    hipcc $f $x -x hip -c /p/tests/moe_bench.cpp -o $o/bench$w.o
    hipcc --offload-arch=gfx1201 $o/wmma.o $o/kern$w.o $o/fam$w.o $o/fam_gemv$w.o $o/fam_gemvx$w.o $o/bench$w.o -o /p/build/moe_bench_g10_w$w -ldl
  done
  ls -la /p/build/moe_bench_g10_w32 /p/build/moe_bench_g10_w64'
