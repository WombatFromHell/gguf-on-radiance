#!/bin/bash
# T5: sampled requests (temp 1.0), draft coupling / adaptive depth / block verify, against fixed MTP1 and MTP2. llama-swap stays stopped.
G=/home/pat/source/gguf-on-radiance/build; N=$G/rows/src; O=$G/rows/run/r9
MODEL=/home/pat/models/ISTA-DASLab/qwen3.8-flash-next-coder-iq1m-radiance/qwen3.8-flash-next-coder-iq1_m.rad
REL=${REL:-$G/attn/src/build/cmake-i8m4/radiance_home}
systemctl is-active -q llama-swap && { echo "llama-swap is running"; exit 1; }
for r in ${ROUNDS:-1 2}; do for a in ${ARMS:-S1 S1c S2 S2c S2a S2b S3a}; do
  tag=r$r-$a; echo "==== $tag $(date +%T)"; t0=$SECONDS
  Q4G_HOME=$REL Q4G_ENV="--env-file $N/serve/coder-default.env -e Q4G_I8_ROWS=4 -e Q4G_ATTN_ROWS=0" $N/tools/serve.sh $MODEL $O/cfg-$a.yaml > $O/serve-$tag.log 2>&1 &
  SP=$!
  until curl -sf 127.0.0.1:5810/v1/models >/dev/null; do
    kill -0 $SP 2>/dev/null || { echo "SERVER EXITED $tag"; grep -m3 -i "error\|refus\|unknown" $O/serve-$tag.log | cut -c1-200; break; }
    [ $((SECONDS-t0)) -gt 900 ] && { echo "boot timeout"; break; }; sleep 3
  done
  if curl -sf 127.0.0.1:5810/v1/models >/dev/null; then
    grep -m2 -i "coupl\|draft-depth\|draft depth\|verify" $O/serve-$tag.log | cut -c1-160
    timeout 900 python3 -I $G/rows/run/w5.py $O/s1-$tag.json --seeds 2
    timeout 900 python3 -I $G/rows/run/w5.py $O/s2-$tag.json --seeds 2 --conc 2
  fi
  podman stop -t 60 q4g-serve >/dev/null 2>&1; wait $SP
done; done
echo DONE
