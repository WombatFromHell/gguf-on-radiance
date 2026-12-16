#!/bin/sh
# Check q4g_wmma.hip's kernels on the GPU against llama.cpp's dequantiser. Seconds on the card,
# a few minutes to compile. Nothing else may be using the card.
#   tests/wmma_check.sh TYPE... (iq2_s iq3_s q2_0 iq4_nl q4_K iq4_xs); no TYPE: compile only
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
llama=${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR to a directory holding libggml-base.so from a llama.cpp release}
mkdir -p "$here/build"
exec podman run --rm --network none --name q4g-wmcheck --memory 8g \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
  ${Q4G_NO_WMMA:+-e Q4G_NO_WMMA=1} -v "$here:/p" -v "$llama:/llama:ro" localhost/radiance-sdk:2.10.0 sh -ec '
    k=/p/plugins/q4g_kernels
    b=/p/build/wmma_check
    if [ ! -x $b ] || [ -n "$(find $k /p/tests/wmma_check.cpp /p/tests/wmma_shim.h -newer $b -print -quit)" ]; then
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off -I $k -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip $k/q4g_wmma.hip -x hip $k/q4g_kernels.hip -x hip /p/tests/wmma_check.cpp -o $b -ldl
    fi
    [ $# -eq 0 ] && exit 0
    LD_LIBRARY_PATH=/llama:/opt/rocm/lib $b /llama/libggml-base.so "$@"' sh "$@"
