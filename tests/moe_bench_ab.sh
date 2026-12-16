#!/bin/sh
# tests/moe_bench_ab.sh: build/moe_bench_before vs build/moe_bench_after (tests/moe_bench.sh -DQ4G_I8 builds of two kernel versions),
# every type, M=1,2, 10 and 20 experts, 3 interleaved rounds. Prints checksum equality and the geomean of the medians. Card must be free.
here=$(cd "$(dirname "$0")/.." && pwd)
exec podman run --rm --network none --name q4g-moebench --memory 8g --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ulimit memlock=-1:-1 --ipc=host -v "$here:/p" localhost/radiance-sdk:2.10.0 sh -c '
for round in 1 2 3; do for v in before after; do
  for cfg in "iq2_s 1280 2560" "iq3_s 1280 2560" "iq3_xxs 1280 2560" "iq4_nl 2560 640" "q2_0 2560 640"; do
    for mu in "1 10" "2 10" "2 20"; do
      set -- $cfg $mu; echo "$round $v $1 $4 $5 $(/p/build/moe_bench_$v $1 $2 $3 $4 $5 table | tr "\n" " ")"
    done; done; done; done'
