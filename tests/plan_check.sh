#!/bin/bash
# Declare the whole model from a real GGUF with the plugins, on the CPU, in the stock runtime
# image: no weights are converted and the GPU is not touched.
#
#   tests/plan_check.sh WORKDIR SHARD1.gguf [MMPROJ.gguf] [-- extra rad-convert arguments]
#
# Needs a built tree (build/cmake/radiance_home) and the stub rows (build/stub_home), which stand
# in for the kernels that are not written yet. WORKDIR gets skel/, sources.jsonl and plan.log.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(realpath "$1"); gguf=$(realpath "$2"); shift 2
mm=""
if [ $# -gt 0 ] && [ "$1" != -- ]; then mm=$(realpath "$1"); shift; fi
[ "${1:-}" = -- ] && shift
rm -rf "$work/skel"
python3 -I "$here/tools/skeleton.py" "$gguf" "$work/skel" ${mm:+--mmproj "$mm"} \
    --src-path "/m/$(basename "$gguf")"
rc=0
podman run --rm --network none --memory 4g --entrypoint /opt/radiance/bin/rad-convert \
    -v "$here/build:/b:ro" -v "$work:/w" -v "$(dirname "$gguf"):/m:ro" \
    -e RADIANCE_HOME=/b/cmake/radiance_home:/b/stub_home:/opt/radiance/share/radiance \
    docker.io/stilldeadcode/radiance:2.10.1 \
    /w/skel --recipe /w/skel/recipe.txt --plan-only --cpu --sources /w/sources.jsonl \
    -o /w/model.rad "$@" > "$work/plan.log" 2>&1 || rc=$?
tail -30 "$work/plan.log"
echo "rad-convert rc=$rc"
exit $rc
