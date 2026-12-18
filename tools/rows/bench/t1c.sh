#!/bin/bash
cd /home/pat/source/gguf-on-radiance/build/rows/run
for sh in "10240 2560" "6144 2560" "2560 6144" "12288 2560"; do for ty in q6_K q5_K q4_K iq4_xs; do
  for M in 2 3 4 6; do
    if [ $M = 2 ]; then sets="M2=1 M2=2"; else sets="M3=2 M3=4"; fi
    for st in $sets; do
      v=${st#*=}; k=${st%%=*}
      if [ $k = M2 ]; then out=$(Q4G_GV_K56=1 Q4G_GV_RPW_M2=$v ./sob.sh $ty $sh $M 2>&1); else out=$(Q4G_GV_K56=1 Q4G_GV_RPW_M3=$v ./sob.sh $ty $sh $M 2>&1); fi
      echo "$ty $sh M=$M $st $(echo "$out" | grep -o 'checksum [0-9a-f]*') $(echo "$out" | grep -o 'median *[0-9.]* us' | tr -s ' ') $(echo "$out" | grep -o '[0-9]* GB/s')"
    done
  done
done; done
