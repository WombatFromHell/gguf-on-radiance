#!/bin/bash
# GPU (pat 2026-12-18: "take the gpu as dedicated to this effort and stop llama-swap"). T2 served A/B on rows-scale.
# Arms (env): A d1 base | K d1 K56 | D d2 base | DR d2 RPW1 | DKR d2 K56+RPW1. 3 interleaved rounds. llama-swap stays stopped.
G=/home/pat/source/gguf-on-radiance/build; N=$G/rows/src; O=$G/rows/run/r7; A3=$G/attn/run3; P=$G/attn/prof; C=$G/conc/src; LONG=$G/attn/sweep/long-context.txt
MODEL=/home/pat/models/ISTA-DASLab/qwen3.8-flash-next-coder-iq1m-radiance/qwen3.8-flash-next-coder-iq1_m.rad
REL=$N/build/cmake-i8m4/radiance_home
mkdir -p $O; cp $A3/cfg-d1.yaml $A3/cfg-d2.yaml $O/
systemctl is-active -q llama-swap && { echo "llama-swap is running; stop it first"; exit 1; }
arms="${ARMS:-A:d1: K:d1:K56 D:d2: DR:d2:RPW DKR:d2:K56,RPW}"
for r in ${ROUNDS:-1 2 3}; do for a in $arms; do
  IFS=: read name d sw <<< "$a"; tag=r$r-$name; echo "==== $tag ($d ${sw:-base}) $(date +%T)"; t0=$SECONDS
  E1=""; [[ $sw == *K56* ]] && E1="$E1 -e Q4G_GV_K56=1"; [[ $sw == *RPW* ]] && E1="$E1 -e Q4G_GV_RPW=1"
  Q4G_HOME=$REL Q4G_ENV="--env-file $N/serve/coder-default.env -e Q4G_I8_ROWS=4 $E1" $N/tools/serve.sh $MODEL $O/cfg-$d.yaml > $O/serve-$tag.log 2>&1 &
  SP=$!
  until curl -sf 127.0.0.1:5810/v1/models >/dev/null; do
    kill -0 $SP 2>/dev/null || { echo "SERVER EXITED $tag"; tail -8 $O/serve-$tag.log; break; }
    [ $((SECONDS-t0)) -gt 1800 ] && { echo "boot timeout"; break; }
    sleep 3
  done
  if curl -sf 127.0.0.1:5810/v1/models >/dev/null; then
    echo "booted in $((SECONDS-t0)) s"; grep -h "Q4G_GV_K56\|Q4G_GV_RPW" $O/serve-$tag.log | head -2
    timeout 900 python3 -I $P/w4.py $O/m-$tag.json
    timeout 1500 python3 -I $C/tests/conc_bench.py ref $O/ref-$tag.json --long $LONG > $O/ref-$tag.txt 2>&1
    timeout 900 python3 -I $A3/cross_bench.py $O/cross-$tag.json $LONG > $O/cross-$tag.txt 2>&1
    timeout 900 python3 -I $C/tests/conc_bench.py conc 2 $O/conc-$tag.json $O/ref-$tag.json --long $LONG --runs 2 > $O/conc-$tag.txt 2>&1; grep "run 1: total" $O/conc-$tag.txt
  fi
  podman stop -t 60 q4g-serve >/dev/null 2>&1; wait $SP
done; done
echo DONE
