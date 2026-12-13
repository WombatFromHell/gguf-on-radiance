#!/bin/sh
# The q4g hc_read / hc_write_read decode forms (Q4G_HC, q4g_hc.hip) on the card, outside the server: every output
# byte of HC0, HC1 and HC2 against libr4d's own entry points, and the time of each. Nothing else may be using the card.
#   tests/hc_bench.sh                      build only (build/hc_bench)
#   tests/hc_bench.sh 2560 4 320 200       N HC LOWRANK ITERS; exit 1 on any byte that differs
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$here/build"
exec podman run --rm --network none --name q4g-hcbench --memory 8g \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
  -v "$here:/p" localhost/radiance-sdk:2.9.0 sh -ec '
    k=/p/plugins/q4g_kernels; b=/p/build/hc_bench
    if [ ! -x $b ] || [ -n "$(find $k /p/tests/hc_bench.cpp -newer $b -print -quit)" ]; then
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off -I $k -I /opt/radiance/include/radiance \
        -x hip $k/q4g_hc.hip -x hip /p/tests/hc_bench.cpp -o $b -ldl
    fi
    [ $# -eq 0 ] && exit 0
    r=$(find /opt/radiance -name "libr4d*.so*" 2>/dev/null | head -1)
    [ -n "$r" ] && export LD_LIBRARY_PATH="$(dirname "$r")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    $b "$@"' sh "$@"
