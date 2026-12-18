#!/bin/bash
# tests/build_variants.sh [VARIANT...]: the builds the test and serve scripts expect, in the SDK image (long: many minutes uncached).
#   exact   build/cmake                 stock decode kernels only (the reference for KLD and the "exact" arm of the overnight pass)
#   i8      build/cmake-i8, copied to build/serve-i8-5   -DQ4G_I8: int8 expert decode, token cap 4 (Q4G_I8_MAXM default). THE SERVED BUILD.
#                                        Turn the kernels on at run time with Q4G_I8=1 (tests/serve_i8_five.sh does).
#   i8m4    build/cmake-i8m4            -DQ4G_I8 -DQ4G_I8_MAXM=4: int8 up to 4 token rows (the same cap as i8 now)
#   i8m16   build/cmake-i8m16           -DQ4G_I8 -DQ4G_I8_MAXM=16 -DQ4G_HC_MAXM=16: int8 experts and the plugin's hc rows on
#                                        steps of up to 16 rows (eight requests at MTP depth 1). Run-time caps Q4G_I8_ROWS
#                                        (default 16) and Q4G_HC_ROWS (default 8); Q4G_I8_ROWS=2 gives the earlier cap's bits.
#   i8x     build/cmake-i8x             -DQ4G_I8 -DQ4G_I8_XXS_ALLM: iq3_xxs int8 at any token count, for the KLD test (tests/kld_run.sh)
# Default: exact and i8. Needs the SDK image (podman build -t localhost/radiance-sdk:2.10.1 -f sdk/Containerfile sdk).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
mkdir -p build/ccache
build() {  # build DIR "FLAGS"
  podman run --rm --network none -v "$here:/p" -e CCACHE_DIR=/p/build/ccache localhost/radiance-sdk:2.10.1 sh -c "
    cmake -G Ninja -S /p -B /p/build/$1 -Dradiance_DIR=/opt/radiance/lib/cmake/radiance \\
          -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \\
          '-DCMAKE_CXX_FLAGS=$2' '-DCMAKE_HIP_FLAGS=$2' > /p/build/$1.configure.log &&
    cmake --build /p/build/$1 -j2"
}
for v in ${*:-exact i8}; do
  case $v in
    exact) build cmake "" ;;
    i8)    build cmake-i8 "-DQ4G_I8"; rm -rf build/serve-i8-5; mkdir -p build/serve-i8-5; cp -a build/cmake-i8/radiance_home build/serve-i8-5/ ;;
    i8m4)  build cmake-i8m4 "-DQ4G_I8 -DQ4G_I8_MAXM=4" ;;
    i8m16) build cmake-i8m16 "-DQ4G_I8 -DQ4G_I8_MAXM=16 -DQ4G_HC_MAXM=16" ;;
    i8x)   build cmake-i8x "-DQ4G_I8 -DQ4G_I8_XXS_ALLM" ;;
    fma)   build cmake-fma "-DQ4G_I8 -DQ4G_I8_MAXM=4 -DQ4G_FMA" ;;   # sizing only: fused multiply-add, not the same bits
    *) echo "unknown variant $v"; exit 1 ;;
  esac
done
