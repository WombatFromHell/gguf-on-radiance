#!/bin/bash
# GPU window (pat 2026-12-18 "Yes, run it", relayed): RADIANCE_DS41_CHAIN=1 test. Arms E d1 off | F d1 chain | G d2 chain; always restarts llama-swap.
G=/home/pat/source/gguf-on-radiance/build; N=$G/attn/src; O=$G/attn/run6; R3=$G/attn/run3; P=$G/attn/prof; C=$G/conc/src; HC=$G/hc2101; LONG=$G/attn/sweep/long-context.txt
MODEL=/home/pat/models/ISTA-DASLab/qwen3.8-flash-next-coder-iq1m-radiance/qwen3.8-flash-next-coder-iq1_m.rad
REL=$N/build/cmake-i8m4/radiance_home; SDK=localhost/radiance-sdk:2.10.1
LIVE=/home/pat/config/radiance-2.9-coder-iq1m-mtp1-s2.yaml
cp $R3/cfg-d1.yaml $O/cfg-d1.yaml; cp $R3/cfg-d2.yaml $O/cfg-d2.yaml
sha256sum /home/pat/config/config.yaml $LIVE > $O/config.sha
restore() {
  podman stop -t 60 q4g-serve >/dev/null 2>&1; sudo -n systemctl start llama-swap; sleep 3
  echo "llama-swap: $(systemctl is-active llama-swap)"; sha256sum -c $O/config.sha
  curl -s -m 600 -o /dev/null -w 'coder reload: HTTP %{http_code}\n' http://127.0.0.1:1234/upstream/qwen3.8-flash-next-coder/v1/models
}
trap restore EXIT
sudo -n systemctl stop llama-swap || exit 1
for i in $(seq 60); do [ -z "$(podman ps -q)" ] && break; sleep 2; done
[ -z "$(podman ps -q)" ] || { echo "a container is still running:"; podman ps --format '{{.Names}}'; exit 1; }
arms="E:d1:0 F:d1:1 E:d1:0 F:d1:1 E:d1:0 F:d1:1 G:d2:1"
n=0
for a in $arms; do
  n=$((n+1)); IFS=: read name d ch <<< "$a"; tag=b$n-$name; echo "==== $tag ($d chain=$ch) $(date +%T)"; t0=$SECONDS
  Q4G_HOME=$REL Q4G_ENV="--env-file $N/serve/coder-default.env -e Q4G_I8_ROWS=4 -e Q4G_ATTN_ROWS=0 -e RADIANCE_DS41_CHAIN=$ch" $N/tools/serve.sh $MODEL $O/cfg-$d.yaml > $O/serve-$tag.log 2>&1 &
  SP=$!
  until curl -sf 127.0.0.1:5810/v1/models >/dev/null; do
    kill -0 $SP 2>/dev/null || { echo "SERVER EXITED $tag"; tail -8 $O/serve-$tag.log; break; }
    [ $((SECONDS-t0)) -gt 1800 ] && { echo "boot timeout"; break; }
    sleep 3
  done
  if curl -sf 127.0.0.1:5810/v1/models >/dev/null; then
    echo "booted in $((SECONDS-t0)) s"
    timeout 900 python3 -I $P/w4.py $O/m-$tag.json
    timeout 1500 python3 -I $C/tests/conc_bench.py ref $O/ref-$tag.json --long $LONG
    timeout 900 python3 -I $R3/cross_bench.py $O/cross-$tag.json $LONG
    timeout 900 python3 -I $C/tests/conc_bench.py conc 2 $O/conc-$tag.json $O/ref-$tag.json --long $LONG --runs 2 > $O/conc-$tag.txt 2>&1; tail -4 $O/conc-$tag.txt
  fi
  podman stop -t 60 q4g-serve >/dev/null 2>&1; wait $SP
done
# traced boot, chain on, depth 1 (run5's method)
tag=trF; echo "==== $tag $(date +%T)"; mkdir -p $O/out-$tag; t0=$SECONDS
SRV=(--rm --replace --name q4g-serve --memory 31g --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host
     -p 127.0.0.1:5810:5810 -v $REL:/plugins:ro -v $(dirname $MODEL):/model:ro -v $N/build/cache:/cache -v $N/build/tune:/opt/radiance/share/radiance/tune
     -v $O/cfg-d1.yaml:/config.yaml:ro -v $O/out-$tag:/o -v $P/radiance:/opt/radiance:ro
     -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance --env-file $N/serve/coder-default.env -e Q4G_I8_ROWS=4 -e Q4G_ATTN_ROWS=0 -e RADIANCE_DS41_CHAIN=1)
podman run "${SRV[@]}" --entrypoint /opt/rocm/bin/rocprofv3 $SDK --kernel-trace --output-format csv -d /o/trace -- /opt/radiance/bin/radiance --config /config.yaml > $O/serve-$tag.log 2>&1 &
SP=$!
until curl -sf 127.0.0.1:5810/v1/models >/dev/null; do
  kill -0 $SP 2>/dev/null || { echo "SERVER EXITED $tag"; tail -8 $O/serve-$tag.log; break; }
  [ $((SECONDS-t0)) -gt 900 ] && { echo "boot timeout"; break; }; sleep 3
done
curl -sf 127.0.0.1:5810/v1/models >/dev/null && { echo "booted in $((SECONDS-t0)) s"; timeout 900 python3 -I $P/w4.py $O/m-$tag.json; }
podman stop -t 120 q4g-serve >/dev/null 2>&1; wait $SP
find $O/out-$tag -name '*kernel_trace.csv' -exec ls -la {} \;
echo DONE
