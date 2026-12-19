#!/bin/bash
# GPU window (pat 2026-12-17, relayed): attention rows A/B. Four arms x 3 interleaved boots; always restarts llama-swap.
#  A d1 off | B d1 Q4G_ATTN_ROWS=1 | C d2 on | D d2 off.  Each boot: ref (8 requests + long), cross-length prompts, 2 concurrent x2 runs.
G=/home/pat/source/gguf-on-radiance/build; N=$G/attn/src; O=$G/attn/run3; C=$G/conc/src; HC=$G/hc2101; LONG=$G/attn/sweep/long-context.txt
MODEL=/home/pat/models/ISTA-DASLab/qwen3.8-flash-next-coder-iq1m-radiance/qwen3.8-flash-next-coder-iq1_m.rad
REL=$N/build/cmake-i8m4/radiance_home
LIVE=/home/pat/config/radiance-2.9-coder-iq1m-mtp1-s2.yaml
cp $HC/cfg.yaml $O/cfg-d1.yaml; sed 's/num-speculative-tokens: 1/num-speculative-tokens: 2/' $HC/cfg.yaml > $O/cfg-d2.yaml
grep -q 'num-speculative-tokens: 2' $O/cfg-d2.yaml || { echo "d2 cfg not made"; exit 1; }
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
arms="A:d1:0 B:d1:1 C:d2:1 D:d2:0"
for r in 1 2 3; do for a in $arms; do
  IFS=: read name d rows <<< "$a"; tag=r$r-$name; echo "==== $tag ($d rows=$rows) $(date +%T)"; t0=$SECONDS
  Q4G_HOME=$REL Q4G_ENV="--env-file $N/serve/coder-default.env -e Q4G_I8_ROWS=4 -e Q4G_ATTN_ROWS=$rows" $N/tools/serve.sh $MODEL $O/cfg-$d.yaml > $O/serve-$tag.log 2>&1 &
  SP=$!
  until curl -sf 127.0.0.1:5810/v1/models >/dev/null; do
    kill -0 $SP 2>/dev/null || { echo "SERVER EXITED $tag"; tail -8 $O/serve-$tag.log; break; }
    [ $((SECONDS-t0)) -gt 1800 ] && { echo "boot timeout"; break; }
    sleep 3
  done
  if curl -sf 127.0.0.1:5810/v1/models >/dev/null; then
    echo "booted in $((SECONDS-t0)) s"
    timeout 1500 python3 -I $C/tests/conc_bench.py ref $O/ref-$tag.json --long $LONG
    timeout 900 python3 -I $O/cross_bench.py $O/cross-$tag.json $LONG
    timeout 900 python3 -I $C/tests/conc_bench.py conc 2 $O/conc-$tag.json $O/ref-$tag.json --long $LONG --runs 2 > $O/conc-$tag.txt 2>&1; tail -6 $O/conc-$tag.txt
  fi
  podman stop -t 60 q4g-serve >/dev/null 2>&1; wait $SP
done; done
echo DONE
