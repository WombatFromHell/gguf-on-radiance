#!/bin/bash
# T1: dense decode rows against token rows, RPW1 off/on (checksums must match), q5_K/q6_K via the K56 traits.
cd /home/pat/source/gguf-on-radiance/build/rows/src
for sh in "10240 2560" "6144 2560" "2560 6144" "12288 2560"; do
  for ty in q6_K q5_K q4_K iq4_xs; do
    for M in 1 2 3 4 6 8; do
      tests/gemv_bench.sh $ty $sh $M rpw 2>&1 | grep -E "identical|DIFFERENT|median|refused|error" | sed 's/  */ /g'
    done
  done
done
