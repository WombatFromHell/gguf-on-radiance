#!/bin/sh
# Host-only tests of Q4G_IQ2S_SB2 (no GPU, no Radiance install): tests/sb2/run.sh ABI_INCLUDE_DIR
#   ABI_INCLUDE_DIR: Radiance's abi headers (rad_abi.h, rad_plugin.h, rad_encoding.h), e.g. /opt/radiance/include/radiance
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd); abi=${1:?abi include dir}; out=${TMPDIR:-/tmp}/q4g_sb2_test; mkdir -p "$out"
k=$here/plugins/q4g_kernels; q=$here/vendor/libquant
${CXX:-g++} -O2 -std=c++20 -Wall -I "$k" "$here/tests/sb2/sb2_roundtrip.cpp" -o "$out/roundtrip"
${CXX:-g++} -O1 -std=c++20 -Wall -I "$k" -I "$abi" -I "$q" "$here/tests/sb2/layout_hook_test.cpp" "$k/q4g_layout.cpp" \
  "$q/lq_ggml_planes.cpp" "$q/lq_ggml_tables.cpp" -o "$out/layout_hook"
"$out/roundtrip"
env -u Q4G_IQ2S_SB2 "$out/layout_hook"
Q4G_IQ2S_SB2=1 "$out/layout_hook"
