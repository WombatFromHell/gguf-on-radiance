#!/bin/sh
# T3 check: the kernel's Gg<T> trellis decode ON DEVICE == the T1 host oracle, bit-exact fp32,
# on sampled real Gyro-S blocks. Host samples the blocks (python/gguflib); the binary comes from
# the flake package tqkDeviceCheck -- same TheRock hipcc + ccache bucket + env as the plugin
# build, so consumers reproduce it with `nix build .#tqkDeviceCheck` and reruns hit ccache.
# The run needs the card (no GPU in the nix sandbox), so this script only samples and execs.
#   tests/tqk_device_check.sh [gyro.gguf]
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
gguf=${1:-/var/mnt/data0/strata/models/gyro-Gyro-S/Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf}
blob="$here/build/tqk_blocks.bin"
mkdir -p "$here/build"
python3 "$here/tests/tqk_sample.py" "$gguf" "$blob" --blocks 32
exec "$(nix build "$here#tqkDeviceCheck" --no-link --print-out-paths)/bin/tqk_device_check" "$blob"