#!/bin/sh
# Checksums and timing for the dense decode rows (gg_gemv_kernel at M = 1, 2) with each Q4G_GV_* setting, outside
# the server. Built with -DQ4G_I8, as the served plugin is. Nothing else may be using the card.
#   tests/gemv_bench.sh [-Dname=v ...] -- ARGS of gemv_bench ... ; with no ARGS: build only
#   tests/gemv_bench.sh q4_K 6144 2560 1           (PF 0 1 2 3; exit 3 if a checksum differs from PF 0)
#   tests/gemv_bench.sh q4_K 6144 2560 1 env       (only the setting the Q4G_GV_* variables give)
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
defs="-DQ4G_I8"; while [ $# -gt 0 ] && [ "${1#-D}" != "$1" ]; do defs="$defs $1"; shift; done
mkdir -p "$here/build"
exec podman run --rm --network none --name q4g-gemvbench --memory 8g \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
  --entrypoint '' -v "$here:/p" localhost/radiance-sdk:2.10.1 sh -ec '
    # The image's ENTRYPOINT is `radiance`, so without this the command below becomes its arguments.
    k=/p/plugins/q4g_kernels; b=/p/build/gemv_bench'"$(echo $defs | tr -dc 'A-Za-z0-9=' | sed 's/^/_/')"'
    if [ ! -x $b ] || [ -n "$(find $k /p/tests/gemv_bench.cpp /p/tests/wmma_shim.h -newer $b -print -quit)" ]; then
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off '"$defs"' -I $k -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip $k/q4g_wmma.hip -x hip $k/q4g_kernels.hip -x hip $k/q4g_fam_i8.hip -x hip $k/q4g_fam_gemv.hip -x hip $k/q4g_fam_gemvx.hip -x hip /p/tests/gemv_bench.cpp -o $b -ldl
    fi
    [ $# -eq 0 ] && exit 0
    $b "$@"' sh "$@"
