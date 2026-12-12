#!/bin/bash
# tests/mtp_sweep.sh [ROUNDS=3] [LABELS...]: the MTP depth sweep. For each round, each config: restart the server on the config, run
# tests/mtp_sweep.py once (warm-up + code/prose/tool/long). Results: build/sweep/OUT/<label>-r<round>.json, serve logs beside them.
# Configs (only num-speculative-tokens and the build differ from serve/coder-mtp.yaml):
#   A d0, B d1, C d2, D d3, E auto, X d1 with Q4G_I8=0 (control), C4 d2 and D4 d3 on the build whose int8 kernels take up to 4 token rows.
# Stops only q4g-serve (what tests/start_server.sh restarts). The server is left stopped; restore it yourself (tests/serve_i8_five.sh).
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
rounds=${1:-3}; shift
labels=${*:-A B C D E X C4 D4}
out=${SWEEP_OUT:-$here/build/sweep/$(date +%Y%m%d-%H%M)}; mkdir -p "$out"
commit=$(git rev-parse --short HEAD)
M2=$here/build/serve-i8-5/radiance_home; M4=$here/build/cmake-i8m4/radiance_home
cfg() {  # label -> "home depth q4g_i8"
  case $1 in A) echo "$M2 0 1";; B) echo "$M2 1 1";; C) echo "$M2 2 1";; D) echo "$M2 3 1";; E) echo "$M2 auto 1";;
    X) echo "$M2 1 0";; C4) echo "$M4 2 1";; D4) echo "$M4 3 1";; esac; }
for r in $(seq 1 "$rounds"); do
  for l in $labels; do
    read home depth i8 <<< "$(cfg $l)"
    sed "s/num-speculative-tokens: 1/num-speculative-tokens: $depth/" serve/coder-mtp.yaml > "$out/cfg-$l.yaml"
    echo "$(date +%T) round $r config $l depth $depth Q4G_I8=$i8 build $(basename $(dirname $home)) commit $commit" | tee -a "$out/sweep.log"
    Q4G_HOME=$home Q4G_ENV="-e Q4G_I8=$i8" SERVE_LOG=$out/$l-r$r.serve.log tests/start_server.sh "$out/cfg-$l.yaml" >> "$out/sweep.log" 2>&1 || { echo "$l r$r: server failed" >> "$out/sweep.log"; continue; }
    timeout -k 30 900 python3 -I tests/mtp_sweep.py "$l" "$r" "$out/$l-r$r.json" 2>&1 | tee -a "$out/sweep.log"
  done
done
podman stop -t 10 q4g-serve >/dev/null 2>&1
echo "$(date +%T) sweep done" | tee -a "$out/sweep.log"
