#!/bin/bash
# T4: int8 experts up to 16 rows (i8m16) for two streams at MTP2; coupled configs from r9. llama-swap stays stopped.
G=/home/pat/source/gguf-on-radiance/build; N=$G/rows/src; O=$G/rows/run/r10; R9=$G/rows/run/r9; C=$G/conc/src; LONG=$G/attn/sweep/long-context.txt
MODEL=/home/pat/models/ISTA-DASLab/qwen3.8-flash-next-coder-iq1m-radiance/qwen3.8-flash-next-coder-iq1_m.rad
for r in ${ROUNDS:-1 2}; do for a in ${ARMS:-m4:S1c:4 m16:S1c:16 m16:S2c:16 m16:S2:16 m4:S2c:4}; do
  IFS=: read bld cfg rows <<< "$a"; tag=r$r-$bld-$cfg; echo "==== $tag $(date +%T)"; t0=$SECONDS
  REL=$N/build/cmake-i8$bld/radiance_home
  Q4G_HOME=$REL Q4G_ENV="--env-file $N/serve/coder-default.env -e Q4G_I8_ROWS=$rows" $N/tools/serve.sh $MODEL $R9/cfg-$cfg.yaml > $O/serve-$tag.log 2>&1 &
  SP=$!
  until curl -sf 127.0.0.1:5810/v1/models >/dev/null; do
    kill -0 $SP 2>/dev/null || { echo "SERVER EXITED $tag"; break; }
    [ $((SECONDS-t0)) -gt 900 ] && { echo "boot timeout"; break; }; sleep 3
  done
  if curl -sf 127.0.0.1:5810/v1/models >/dev/null; then
    timeout 900 python3 -I $G/rows/run/w5.py $O/s1-$tag.json --seeds 2
    timeout 900 python3 -I $G/rows/run/w5.py $O/s2-$tag.json --seeds 2 --conc 2
    timeout 900 python3 -I $C/tests/conc_bench.py conc 2 $O/conc-$tag.json $G/rows/run/r7/ref-r1-A.json --long $LONG --runs 1 > $O/conc-$tag.txt 2>&1; grep "run 0: total" $O/conc-$tag.txt | sed 's/^/greedy /'
  fi
  podman stop -t 60 q4g-serve >/dev/null 2>&1; wait $SP
done; done
echo DONE
