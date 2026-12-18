#!/bin/bash
# trace.sh TAG CFG(d1|d2) "EXTRA -e FLAGS" [conc]: one traced boot (rocprofv3 kernel trace in the SDK image), w4.py (or conc 2).
G=/home/pat/source/gguf-on-radiance/build; N=$G/rows/src; P=$G/attn/prof; O=$G/rows/run/tr; C=$G/conc/src; LONG=$G/attn/sweep/long-context.txt
MODEL=/home/pat/models/ISTA-DASLab/qwen3.8-flash-next-coder-iq1m-radiance/qwen3.8-flash-next-coder-iq1_m.rad
REL=${REL:-$N/build/cmake-i8m4/radiance_home}; SDK=localhost/radiance-sdk:2.10.1
tag=$1; d=$2; extra=$3; mode=${4:-w4}
mkdir -p $O/out-$tag; cp $G/attn/run3/cfg-$d.yaml $O/cfg-$d.yaml; t0=$SECONDS
SRV=(--rm --replace --name q4g-serve --memory 31g --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host
     -p 127.0.0.1:5810:5810 -v $REL:/plugins:ro -v $(dirname $MODEL):/model:ro -v $N/build/cache:/cache -v $N/build/tune:/opt/radiance/share/radiance/tune
     -v $O/cfg-$d.yaml:/config.yaml:ro -v $O/out-$tag:/o -v $P/radiance:/opt/radiance:ro
     -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance --env-file $N/serve/coder-default.env -e Q4G_I8_ROWS=4 $extra)
podman run "${SRV[@]}" --entrypoint /opt/rocm/bin/rocprofv3 $SDK --kernel-trace --output-format csv -d /o/trace -- /opt/radiance/bin/radiance --config /config.yaml > $O/serve-$tag.log 2>&1 &
SP=$!
until curl -sf 127.0.0.1:5810/v1/models >/dev/null; do
  kill -0 $SP 2>/dev/null || { echo "SERVER EXITED $tag"; tail -8 $O/serve-$tag.log; break; }
  [ $((SECONDS-t0)) -gt 900 ] && { echo "boot timeout"; break; }; sleep 3
done
if curl -sf 127.0.0.1:5810/v1/models >/dev/null; then
  echo "$tag booted in $((SECONDS-t0)) s"
  if [ $mode = conc ]; then timeout 900 python3 -I $C/tests/conc_bench.py conc 2 $O/conc-$tag.json $G/rows/run/r7/ref-r1-A.json --long $LONG --runs 1 > $O/conc-$tag.txt 2>&1; grep "run 0: total" $O/conc-$tag.txt
  else timeout 900 python3 -I $P/w4.py $O/m-$tag.json; fi
fi
podman stop -t 120 q4g-serve >/dev/null 2>&1; wait $SP
find $O/out-$tag -name '*kernel_trace.csv' -exec ls -la {} \;
