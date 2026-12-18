#!/bin/sh
# run gemv_so_bench in the SDK image against a plugin build. ENV passed through: Q4G_GV_RPW Q4G_GV_K56.
here=/home/pat/source/gguf-on-radiance/build/rows/src
exec podman run --rm --network none --name q4g-sob --memory 8g --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ulimit memlock=-1:-1 --ipc=host -e Q4G_GV_RPW=${Q4G_GV_RPW:-0} -e Q4G_GV_K56=${Q4G_GV_K56:-0} -e Q4G_GV_RPW_M2=${Q4G_GV_RPW_M2:-1} -e Q4G_GV_RPW_M3=${Q4G_GV_RPW_M3:-2} -e SOB_ROW=${SOB_ROW:-} \
  -v "$here:/p" localhost/radiance-sdk:2.10.1 /p/build/gemv_so_bench ${SO:-/p/build/cmake-i8m4/radiance_home/kernels/q4g_kernels.so} "$@"
