#!/bin/bash
# Write the .rad from the Coder GGUF, on the CPU, in the stock runtime image.
#
#   tools/convert.sh WORKDIR SHARD1.gguf MMPROJ.gguf OUT.rad
#
# Needs a built tree and the stub rows (tests/build_stubs.sh): declare asks for kernel rows even
# though a CPU conversion launches none. WORKDIR gets skel/ and convert.log.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(realpath "$1"); gguf=$(realpath "$2"); mm=$(realpath "$3")
mkdir -p "$(dirname "$4")"; out=$(realpath "$4")
rm -rf "$work/skel"
python3 -I "$here/tools/skeleton.py" "$gguf" "$work/skel" --mmproj "$mm" \
    --src-path "/m/$(basename "$gguf")"
podman run --rm --network none --memory 24g --name q4g-convert --entrypoint /opt/radiance/bin/rad-convert \
    -v "$here/build:/b:ro" -v "$work:/w" -v "$(dirname "$gguf"):/m:ro" -v "$(dirname "$out"):/o" \
    -e RADIANCE_HOME=/b/cmake/radiance_home:/b/stub_home:/opt/radiance/share/radiance \
    docker.io/stilldeadcode/radiance:2.10.1 \
    /w/skel --recipe /w/skel/recipe.txt --cpu -o "/o/$(basename "$out")" > "$work/convert.log" 2>&1
