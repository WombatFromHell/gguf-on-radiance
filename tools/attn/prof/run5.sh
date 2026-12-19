#!/bin/bash
# GPU window (pat 2026-12-17 "Yes, go ahead"), second try with the repo's own method (tools/g9/CACHE.md T1, tools/drafter/RUNBOOK.md D0):
# the server in the SDK image under rocprofv3 --kernel-trace, the radiance binary mounted from the runtime image. Always restarts llama-swap.
G=/home/pat/source/gguf-on-radiance/build; N=$G/attn/src; P=$G/attn/prof; O=$P/run5; HC=$G/hc2101
MODEL=/home/pat/models/ISTA-DASLab/qwen3.8-flash-next-coder-iq1m-radiance/qwen3.8-flash-next-coder-iq1_m.rad
REL=$N/build/cmake-i8m4/radiance_home; SDK=localhost/radiance-sdk:2.10.1
LIVE=/home/pat/config/radiance-2.9-coder-iq1m-mtp1-s2.yaml
mkdir -p $O; cp $HC/cfg.yaml $O/cfg-d1.yaml; sed 's/num-speculative-tokens: 1/num-speculative-tokens: 2/' $HC/cfg.yaml > $O/cfg-d2.yaml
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
for a in s1a:d1:s t1a:d1:t s1b:d1:s t1b:d1:t s2:d2:s t2:d2:t; do
  IFS=: read tag d mode <<< "$a"; echo "==== $tag ($d $mode) $(date +%T)"; t0=$SECONDS
  mkdir -p $O/out-$tag
  SRV=(--rm --replace --name q4g-serve --memory 31g --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host
       -p 127.0.0.1:5810:5810 -v $REL:/plugins:ro -v $(dirname $MODEL):/model:ro -v $N/build/cache:/cache -v $N/build/tune:/opt/radiance/share/radiance/tune
       -v $O/cfg-$d.yaml:/config.yaml:ro -v $O/out-$tag:/o -v $P/radiance:/opt/radiance:ro
       -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance --env-file $N/serve/coder-default.env -e Q4G_I8_ROWS=4 -e Q4G_ATTN_ROWS=0)
  if [ $mode = t ]; then
    podman run "${SRV[@]}" --entrypoint /opt/rocm/bin/rocprofv3 $SDK --kernel-trace --output-format csv -d /o/trace -- /opt/radiance/bin/radiance --config /config.yaml > $O/serve-$tag.log 2>&1 &
  else
    podman run "${SRV[@]}" --entrypoint /opt/radiance/bin/radiance $SDK --config /config.yaml > $O/serve-$tag.log 2>&1 &
  fi
  SP=$!
  until curl -sf 127.0.0.1:5810/v1/models >/dev/null; do
    kill -0 $SP 2>/dev/null || { echo "SERVER EXITED $tag"; tail -8 $O/serve-$tag.log | cut -c1-200; break; }
    [ $((SECONDS-t0)) -gt 900 ] && { echo "boot timeout"; break; }
    sleep 3
  done
  curl -sf 127.0.0.1:5810/v1/models >/dev/null && { echo "booted in $((SECONDS-t0)) s"; grep -m1 'chained launches' $O/serve-$tag.log; timeout 900 python3 -I $P/w4.py $O/m-$tag.json; }
  podman stop -t 120 q4g-serve >/dev/null 2>&1; wait $SP
  [ $mode = t ] && find $O/out-$tag -name '*kernel_trace.csv' -exec ls -la {} \;
done
echo DONE
