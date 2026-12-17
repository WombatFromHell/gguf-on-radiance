#!/bin/sh
# G10: wave32 (Q4G_I8_UNI=0 and default UNI) vs wave64 moe_bench, every type, 3 interleaved rounds. Needs the card free. Prints median us per line.
here=$(cd "$(dirname "$0")/.." && pwd)
exec podman run --rm --network none --name q4g-moebench --memory 8g --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ulimit memlock=-1:-1 --ipc=host -v "$here:/p" localhost/radiance-sdk:2.10.1 sh -c '
for round in 1 2 3; do for v in w32:0 w32:1 w64:0; do
  b=${v%%:*}; u=${v##*:}
  for cfg in "iq2_s 1280 2560" "iq3_s 1280 2560" "iq3_xxs 1280 2560" "iq4_nl 2560 640" "q2_0 2560 640"; do
    for mu in "1 10" "2 10" "4 10" "2 20" "4 20"; do
      set -- $cfg $mu; echo "$round $v $1 $4 $5 $(Q4G_I8_UNI=$u /p/build/moe_bench_g10_$b $1 $2 $3 $4 $5 table | tr "\n" " ")"
    done; done; done; done'
