#!/bin/bash
# rad-kbench on the GPU over the new ops, with the real container's weights, against q4g_ref.
# Nothing else may be using the card.
#
#   tests/kbench_gpu.sh MODEL.rad --op NAME [more rad-kbench arguments]
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
model=$(realpath "$1"); shift
exec podman run --rm --network none --name q4g-kbench --memory 24g \
    --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
    -v "$here/build:/b:ro" -v "$(dirname "$model"):/model:ro" \
    -e RADIANCE_HOME=/b/cmake/radiance_home:/b/cmake/ref_home:/opt/radiance/share/radiance \
    -t --entrypoint /opt/radiance/bin/rad-kbench docker.io/stilldeadcode/radiance:2.10.0 \
    -m "/model/$(basename "$model")" --ref q4g_ref --cache-dir /tmp/kbench \
    "$@"
