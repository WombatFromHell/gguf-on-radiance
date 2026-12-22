#!/bin/sh
# Time the expert decode kernel on the card, outside the server. Nothing else may be using the card.
#   tests/moe_bench.sh [-DQ4G_ABL=n] -- ARGS of moe_bench ... ; with no ARGS: build only
#   tests/moe_bench.sh iq2_s 1280 2560 1 10 table
#   Q4G_IQ2S_SB2=1 tests/moe_bench.sh ...: the same with the sb2 expert form (q4g_sb2.h); the checksum must not change
#   Q4G_I8, Q4G_I8_QUAD, Q4G_I8_HOLD, Q4G_I8_TRI and Q4G_I8_WIDE are passed through too (tests/quad_check.sh).
#   Without Q4G_I8=1 an int8 build still times libr4d's exact expert kernels, not the int8 ones.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
defs=""; while [ $# -gt 0 ] && [ "${1#-D}" != "$1" ]; do defs="$defs $1"; shift; done
mkdir -p "$here/build"
exec podman run --rm --network none --name q4g-moebench --memory 8g ${Q4G_IQ2S_SB2:+-e Q4G_IQ2S_SB2=$Q4G_IQ2S_SB2} \
  ${Q4G_I8:+-e Q4G_I8=$Q4G_I8} ${Q4G_I8_QUAD:+-e Q4G_I8_QUAD=$Q4G_I8_QUAD} ${Q4G_I8_HOLD:+-e Q4G_I8_HOLD=$Q4G_I8_HOLD} ${Q4G_I8_TRI:+-e Q4G_I8_TRI=$Q4G_I8_TRI} ${Q4G_I8_WIDE:+-e Q4G_I8_WIDE=$Q4G_I8_WIDE} \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
  -v "$here:/p" localhost/radiance-sdk:2.10.1 sh -ec '
    k=/p/plugins/q4g_kernels; b=/p/build/moe_bench'"${defs:+_$(echo $defs | tr -dc 'A-Za-z0-9=')}"'
    if [ ! -x $b ] || [ -n "$(find $k /p/tests/moe_bench.cpp /p/tests/wmma_shim.h -newer $b -print -quit)" ]; then
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off '"$defs"' -I $k -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip $k/q4g_wmma.hip -x hip $k/q4g_kernels.hip -x hip $k/q4g_fam_i8.hip -x hip $k/q4g_fam_gemv.hip -x hip $k/q4g_fam_gemvx.hip -x hip /p/tests/moe_bench.cpp -o $b -ldl
    fi
    [ $# -eq 0 ] && exit 0
    $b "$@"' sh "$@"
