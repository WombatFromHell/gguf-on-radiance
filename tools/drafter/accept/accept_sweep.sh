#!/bin/bash
# accept_sweep.sh [ROUNDS=3] [LABELS...]: Radiance 2.9.0's own drafting switches, on the same build and model file,
# against plain depth 1. Run from the gguf-on-radiance checkout on the host. Each config is serve/coder-mtp.yaml with
# a few model keys added; the repo's configs are not changed (the copies go to OUT).
#   R     reference: serve/coder-mtp.yaml as it is (depth 1), with BASE_ENV's switches (rescoring included on the default)
#   S1    + draft-suffix on, draft-suffix-max 1   (lookup replaces the head's one draft; still 2 verify rows)
#   S4    + draft-suffix on, draft-suffix-max 4   (history lookup, at most 4 drafts a lookup step)
#   S7    + draft-suffix on                       (default: at most 7)
#   H     + draft-hybrid on                       (prompt lookup of 8+ tokens replaces the head's draft)
#   W2    (out: changes the output, G8) num-speculative-tokens 2 + draft-window adaptive (each request picks depth 1 or 2 by its own acceptance)
#   W2S4  W2 and S4 together
#   K6/K4 R with Q4G_DRAFT_TOPK=6 / 4 (the draft pass routes to 6 or 4 experts; only acceptance may move)
#   D2/D3 depth 2 / 3 (needs the i8m4 build as Q4G_HOME, and R on that same build); D2Q/D3Q the same with
#         Q4G_I8_QUAD=1 (the int8 expert kernel takes 4 rows a pass). Text against R decides whether depth 2-3 is usable.
#   R0    R with Q4G_DRAFT_RERANK=0: plain drafting, now that serve/coder-default.env turns rescoring on (so R = RR there)
#   RR    R with Q4G_DRAFT_RERANK=1 (the draft head's top 8 rescored against the q6_K head; needs a build with the
#         rescoring commits, main after the final merge, so set Q4G_HOME to it, and run R0 or R on the same build)
# Env: Q4G_HOME (default build/serve-i8-5/radiance_home; use the dev build for the H0 comparison), LONG (default
# build/sweep/long-context.txt), SWEEP_OUT, BASE_ENV (default "--env-file serve/coder-default.env", the release default: B1, B2-W, B19.h3, HC1; on a
# g9-stack build; set BASE_ENV= for an older build without those switches). Forced chaining and int8 experts as in the reference runs.
# Stops only q4g-serve (what tests/start_server.sh restarts) and leaves it stopped.
set -u
here=$(pwd); [ -f tests/start_server.sh ] || { echo "run from the gguf-on-radiance checkout"; exit 1; }
kit=$(cd "$(dirname "$0")" && pwd)
rounds=${1:-3}; shift
labels=${*:-R S1 S4 S7 H}
home=${Q4G_HOME:-$here/build/serve-i8-5/radiance_home}
base_env=${BASE_ENV-"--env-file $here/serve/coder-default.env"}
long=${LONG:-$here/build/sweep/long-context.txt}
[ -f "$long" ] || { echo "no $long"; exit 1; }
out=${SWEEP_OUT:-$here/build/accept/$(date +%Y%m%d-%H%M)}; mkdir -p "$out"
keys() {
  case $1 in
    R|R0|RR|K6|K4|D2|D3|D2Q|D3Q) ;;
    S1) printf '    draft-suffix: on\n    draft-suffix-max: 1\n' ;;
    S4) printf '    draft-suffix: on\n    draft-suffix-max: 4\n' ;;
    S7) printf '    draft-suffix: on\n' ;;
    H) printf '    draft-hybrid: on\n' ;;
    W2) printf '    draft-window: adaptive\n' ;;
    W2S4) printf '    draft-window: adaptive\n    draft-suffix: on\n    draft-suffix-max: 4\n' ;;
    *) return 1 ;;
  esac; }
env_of() { case $1 in R0) echo "-e Q4G_DRAFT_RERANK=0" ;; RR) echo "-e Q4G_DRAFT_RERANK=1" ;; K6) echo "-e Q4G_DRAFT_TOPK=6" ;; K4) echo "-e Q4G_DRAFT_TOPK=4" ;;
                       D2Q|D3Q) echo "-e Q4G_I8_QUAD=1" ;; esac; }
depth() { case $1 in W2*|D2*) echo 2 ;; D3*) echo 3 ;; *) echo 1 ;; esac; }
for l in $labels; do
  keys "$l" > "$out/keys-$l" || { echo "unknown config $l"; exit 1; }
  sed "s/num-speculative-tokens: 1/num-speculative-tokens: $(depth "$l")/" serve/coder-mtp.yaml \
    | sed "/num-speculative-tokens:/r $out/keys-$l" > "$out/cfg-$l.yaml"
  grep -q "num-speculative-tokens: $(depth "$l")" "$out/cfg-$l.yaml" || { echo "$l: config not made"; exit 1; }
done
for r in $(seq 1 "$rounds"); do
  for l in $labels; do
    echo "$(date +%T) round $r config $l build $home env $base_env $(env_of "$l")" | tee -a "$out/sweep.log"
    Q4G_HOME=$home Q4G_ENV="-e Q4G_I8=1 -e RADIANCE_AQL_HOST_CHAIN=1 $base_env $(env_of "$l")" SERVE_LOG=$out/$l-r$r.serve.log \
      tests/start_server.sh "$out/cfg-$l.yaml" >> "$out/sweep.log" 2>&1 || { echo "$l r$r: server failed" | tee -a "$out/sweep.log"; continue; }
    grep -iE "draft (suffix|window|depth)|hybrid|Q4G_DRAFT_RERANK|Q4G_DRAFT_TOPK|chained launches|gpu errors" "$out/$l-r$r.serve.log" | head -8 >> "$out/sweep.log"
    timeout -k 30 1500 python3 -I "$kit/accept_bench.py" "$l" "$r" "$out/$l-r$r.json" "$long" 2>&1 | tee -a "$out/sweep.log"
  done
done
podman stop -t 10 q4g-serve >/dev/null 2>&1
python3 -I "$kit/accept_report.py" "$out" | tee "$out/report.txt"
