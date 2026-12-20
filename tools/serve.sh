#!/bin/bash
# Serve a converted model with these plugins in the stock Radiance image, in the foreground.
# Nothing else may be using the card.
#
#   tools/serve.sh MODEL.rad [CONFIG.yaml] [--check]
# Q4G_HOME=DIR serves another build of the plugins; Q4G_ENV passes extra podman flags,
# Q4G_MEMORY the container's memory limit (31g).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
model=$(realpath "$1"); shift
config=$here/serve/coder.yaml
if [ $# -gt 0 ] && [ "$1" != --check ]; then config=$(realpath "$1"); shift; fi
mkdir -p "$here/build/cache" "$here/build/tune"
exec podman run --rm --replace --name q4g-serve --memory "${Q4G_MEMORY:-31g}" \
    --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
    -p 127.0.0.1:5810:5810 \
    -v "${Q4G_HOME:-$here/build/cmake/radiance_home}:/plugins:ro" -v "$(dirname "$model"):/model:ro" \
    -v "$here/build/cache:/cache" -v "$here/build/tune:/opt/radiance/share/radiance/tune" \
    -v "$config:/config.yaml:ro" \
    -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance ${RAD_R4D_TRACE:+-e RAD_R4D_TRACE=1} ${Q4G_ENV:-} \
    docker.io/stilldeadcode/radiance:2.10.1 --config /config.yaml "$@"
