#!/bin/bash
# tools/build.sh: build everything the default setup needs, in the SDK image (long the first time: the
# large kernel units take many minutes uncached; build/ccache keeps later builds short).
#
#   build/release/radiance_home   the served plugins: -DQ4G_I8 (int8 expert decode, token cap 4)
#   build/cmake/radiance_home     the exact plugins: conversion and the checks use them
#   build/stub_home               test-only stub rows that a CPU conversion needs declared
#
# The SDK image is built first if podman doesn't have it (about 25 GB with the runtime and ROCm images).
# Nothing here touches the card.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
SDK=localhost/radiance-sdk:2.10.1
podman image exists "$SDK" || podman build -t "$SDK" -f sdk/Containerfile sdk
mkdir -p build/ccache
src=$(tools/source_id.sh)          # before the build: an edit made while it runs must not pass for built
build() {  # build DIR "FLAGS"
  podman run --rm --network none -v "$here:/p" -e CCACHE_DIR=/p/build/ccache "$SDK" sh -c "
    cmake -G Ninja -S /p -B /p/build/$1 -Dradiance_DIR=/opt/radiance/lib/cmake/radiance \\
          -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \\
          '-DCMAKE_CXX_FLAGS=$2' '-DCMAKE_HIP_FLAGS=$2' > /p/build/$1.configure.log &&
    cmake --build /p/build/$1 -j${JOBS:-2}"
}
build release "-DQ4G_I8"
build cmake ""
tests/build_stubs.sh
git rev-parse HEAD > build/release/COMMIT
echo "$src" > build/release/SOURCES      # tools/package.sh checks it
git status --short --untracked-files=no | grep -q . && echo "dirty" >> build/release/COMMIT
echo "built $(head -1 build/release/COMMIT): build/release/radiance_home (served), build/cmake/radiance_home, build/stub_home"
