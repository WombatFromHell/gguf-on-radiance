#!/bin/sh
# Check q4g_wmma.hip's kernels on the GPU against llama.cpp's dequantiser. Seconds on the card,
# a few minutes to compile. Nothing else may be using the card.
#   tests/wmma_check.sh [-DQ4G_I8] [TYPE...]; no TYPE: compile only
#   TYPE: iq2_s iq3_s iq2_xxs iq2_xs iq1_m iq4_nl q4_K iq4_xs q3_K q4_0 q5_0 (q2_0 needs a ggml that has it)
#   Built with -DQ4G_I8 and run with Q4G_I8=1, the expert decode cases use the int8 kernels and are judged by rms error
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
llama=${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR to a directory holding libggml-base.so from a llama.cpp release}
defs=""; while [ $# -gt 0 ] && [ "${1#-D}" != "$1" ]; do defs="$defs $1"; shift; done
mkdir -p "$here/build"
exec podman run --rm --network none --name q4g-wmcheck --memory 8g \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
  ${Q4G_NO_WMMA:+-e Q4G_NO_WMMA=1} ${Q4G_I8:+-e Q4G_I8=$Q4G_I8} ${Q4G_I8_HOLD:+-e Q4G_I8_HOLD=$Q4G_I8_HOLD} ${Q4G_I8_WIDE:+-e Q4G_I8_WIDE=$Q4G_I8_WIDE} -v "$here:/p" -v "$llama:/llama:ro" localhost/radiance-sdk:2.10.1 sh -ec '
    k=/p/plugins/q4g_kernels
    b=/p/build/wmma_check'"${defs:+_$(echo $defs | tr -dc 'A-Za-z0-9=')}"'
    if [ ! -x $b ] || [ -n "$(find $k /p/tests/wmma_check.cpp /p/tests/wmma_shim.h -newer $b -print -quit)" ]; then
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off '"$defs"' -I $k -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip $k/q4g_wmma.hip -x hip $k/q4g_kernels.hip -x hip $k/q4g_fam_i8.hip -x hip $k/q4g_fam_gemv.hip -x hip $k/q4g_fam_gemvx.hip -x hip /p/tests/wmma_check.cpp -o $b -ldl
    fi
    [ $# -eq 0 ] && exit 0
    LD_LIBRARY_PATH=/llama:/opt/rocm/lib $b /llama/libggml-base.so "$@"' sh "$@"
