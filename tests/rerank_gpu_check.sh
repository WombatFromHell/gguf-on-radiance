#!/bin/sh
# Run q4g_kernels' logit_rerank rows over a GGUF head on the GPU, on one case file of
# tests/rerank_ref_test.cpp's format. Seconds on the card, a few minutes to compile the first time.
# Normally called by tests/rerank_ref_test.py --gpu, which compares it bit for bit with the
# host's run of the kernel's order:
#   python3 tests/rerank_ref_test.py --gpu tests/rerank_gpu_check.sh
#   tests/rerank_gpu_check.sh CASE.bin OUT.bin    (paths under the checkout); no arguments: compile only
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$here/build"
args=""
for a in "$@"; do args="$args /p/$(realpath --relative-to="$here" "$a")"; done
exec podman run --rm --network none --name q4g-rrcheck --memory 8g \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
  -v "$here:/p" localhost/radiance-sdk:2.10.1 sh -ec '
    k=/p/plugins/q4g_kernels
    b=/p/build/rerank_gpu_check
    if [ ! -x $b ] || [ -n "$(find $k /p/tests/rerank_gpu_check.cpp /p/tests/wmma_shim.h -newer $b -print -quit)" ]; then
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off -I $k -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip $k/q4g_wmma.hip -x hip $k/q4g_kernels.hip -x hip $k/q4g_fam_i8.hip -x hip $k/q4g_fam_gemv.hip -x hip $k/q4g_fam_gemvx.hip -x hip /p/tests/rerank_gpu_check.cpp -o $b -ldl
    fi
    [ $# -eq 0 ] && exit 0
    LD_LIBRARY_PATH=/opt/rocm/lib $b "$@"' sh $args
