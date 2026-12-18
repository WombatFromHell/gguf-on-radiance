#!/bin/bash
cd /home/pat/source/gguf-on-radiance/build/rows/run
for sh in "10240 2560" "6144 2560" "2560 6144"; do for ty in q6_K q5_K q4_K iq4_xs; do for M in 1 2 3 4 6; do for R in 0 1; do
  [ $M -le 2 ] && [ $R = 1 ] && continue
  out=$(Q4G_GV_K56=1 Q4G_GV_RPW=$R ./sob.sh $ty $sh $M 2>&1)
  echo "$ty $sh M=$M RPW1=$R $(echo "$out" | grep -o 'checksum [0-9a-f]*') $(echo "$out" | grep -o 'median *[0-9.]* us' | tr -s ' ') $(echo "$out" | grep -o '[0-9]* GB/s')"
done; done; done; done
