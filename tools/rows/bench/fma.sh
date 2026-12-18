#!/bin/bash
# fma.sh: exact build (-ffp-contract=off) against the -DQ4G_FMA sizing build (-ffp-contract=fast), dense decode rows at
# 1-3 token rows, through sob.sh. Results differ in bits by design; only the time is compared.
cd "$(dirname "$0")"
for sh in "10240 2560" "2560 6144"; do for ty in q6_K q4_K iq4_xs; do for M in 1 2 3; do
  e=$(Q4G_GV_K56=1 ./sob.sh $ty $sh $M 2>&1 | grep -o 'median *[0-9.]* us' | tr -s ' ')
  f=$(SO=/p/build/cmake-fma/radiance_home/kernels/q4g_kernels.so Q4G_GV_K56=1 ./sob.sh $ty $sh $M 2>&1 | grep -o 'median *[0-9.]* us' | tr -s ' ')
  echo "$ty $sh M=$M exact[$e] fma[$f]"
done; done; done
