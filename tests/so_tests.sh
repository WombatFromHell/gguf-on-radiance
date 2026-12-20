#!/bin/sh
# Build the card tests against a finished plugin (tests/so_shim.cpp): seconds, no kernel is compiled.
#   tests/so_tests.sh                     build build/so/{wmma_check,rows_check,moe_bench,gemv_bench,rerank_gpu_check}
#   SO=PLUGIN.so tests/so_tests.sh TEST ARGS...    run one; Q4G_* are passed through. Nothing else may be using the card.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$here/build/so"
run="podman run --rm --network none --memory 12g -v $here:/p"
if [ $# -eq 0 ]; then
  exec $run localhost/radiance-sdk:2.10.1 sh -ec '
    for t in wmma_check rows_check moe_bench gemv_bench rerank_gpu_check; do
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off -DQ4G_I8 -DQ4G_I8_MAXM=4 -I /p/plugins/q4g_kernels -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip /p/tests/so_shim.cpp -x hip /p/tests/$t.cpp -o /p/build/so/$t -ldl & done; wait
    ls /p/build/so'
fi
t=$1; shift
if [ "$t" = rerank_gpu_check ]; then   # its case files: paths under the checkout, as seen in the container
  [ $# -gt 0 ] || exit 0
  set -- "/p/$(realpath --relative-to="$here" "$1")" "/p/$(realpath --relative-to="$here" "$2")"
fi
env | grep "^Q4G_" | grep -v "^Q4G_SO=" > "$here/build/so/env.$$" || true
trap 'rm -f "$here/build/so/env.$$"' EXIT
so=$(realpath "${SO:-$here/build/release/radiance_home/kernels/q4g_kernels.so}")
[ "$t" = wmma_check ] && set -- /llama/libggml-base.so "$@"
$run --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host --env-file "$here/build/so/env.$$" \
  -v "$so:/plugin/q4g_kernels.so:ro" -e Q4G_SO=/plugin/q4g_kernels.so ${LLAMA_CPP_DIR:+-v "$LLAMA_CPP_DIR:/llama:ro"} \
  localhost/radiance-sdk:2.10.1 sh -c 'LD_LIBRARY_PATH=/opt/radiance/lib:/llama:/opt/rocm/lib exec "$@"' sh /p/build/so/$t "$@"
