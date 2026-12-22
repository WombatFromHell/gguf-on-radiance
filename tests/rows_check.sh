#!/bin/sh
# Does a token's expert output depend on how many tokens share the step? Card-only; nothing else may use the card.
#   tests/rows_check.sh [-D...] -- TYPE N K [TOP_K] [M...]     e.g. tests/rows_check.sh -DQ4G_I8 -DQ4G_I8_MAXM=16 -- iq2_s 1280 2560 10
#   with no ARGS after --: build only. Q4G_I8, Q4G_I8_ROWS, Q4G_I8_QUAD, Q4G_I8_HOLD, Q4G_I8_TRI, Q4G_I8_WIDE pass through.
# Exit 1 when any step size gives a row other bits than the same token alone (tests/rows_check.cpp).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
defs=""; while [ $# -gt 0 ] && [ "${1#-D}" != "$1" ]; do defs="$defs $1"; shift; done
[ "${1:-}" = "--" ] && shift
mkdir -p "$here/build"
exec podman run --rm --network none --name q4g-rowscheck --memory 8g \
  ${Q4G_I8:+-e Q4G_I8=$Q4G_I8} ${Q4G_I8_ROWS:+-e Q4G_I8_ROWS=$Q4G_I8_ROWS} ${Q4G_I8_QUAD:+-e Q4G_I8_QUAD=$Q4G_I8_QUAD} \
  ${Q4G_I8_HOLD:+-e Q4G_I8_HOLD=$Q4G_I8_HOLD} ${Q4G_I8_TRI:+-e Q4G_I8_TRI=$Q4G_I8_TRI} ${Q4G_I8_WIDE:+-e Q4G_I8_WIDE=$Q4G_I8_WIDE} \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
  -v "$here:/p" localhost/radiance-sdk:2.10.1 sh -ec '
    k=/p/plugins/q4g_kernels; b=/p/build/rows_check'"${defs:+_$(echo $defs | tr -dc 'A-Za-z0-9=')}"'
    if [ ! -x $b ] || [ -n "$(find $k /p/tests/rows_check.cpp /p/tests/wmma_shim.h -newer $b -print -quit)" ]; then
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off '"$defs"' -I $k -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip $k/q4g_wmma.hip -x hip $k/q4g_kernels.hip -x hip $k/q4g_fam_i8.hip -x hip $k/q4g_fam_gemv.hip -x hip $k/q4g_fam_gemvx.hip -x hip /p/tests/rows_check.cpp -o $b -ldl
    fi
    [ $# -eq 0 ] && exit 0
    $b "$@"' sh "$@"
