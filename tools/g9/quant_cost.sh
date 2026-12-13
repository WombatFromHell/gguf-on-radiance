#!/bin/sh
# quant_cost.sh: plan 0n test T5, the cost of the int8 expert kernels' activation quantise (drop before merge).
# The int8 gate_up kernels quantise the same one or two token rows again in every workgroup. This times the gate_up
# benches as they are against a bench-only build (-DQ4G_I8_SKIPQ) whose staging is a plain copy of rows taken as
# already quantised: the most a quantise-once kernel could save, less its own launch (about 0.7-0.9 us chained).
# The SKIPQ build's output is wrong by design, so its checksum is not compared; nothing served is touched.
#   bash tools/g9/quant_cost.sh            (repo root, card free; ROUNDS=3 by default)
# Builds build/moe_bench_DQ4GI8 and build/moe_bench_DQ4GI8DQ4GI8SKIPQ in this checkout if they are missing or older
# than the sources (each compiles the whole kernel file, like the kernel bench's own build; no plugin build), then
# prints one line a bench row:
#   TYPE tokens experts  as-is us  copy us  saved us  (medians of the rounds' medians; spread = max - min of as-is)
set -eu
here=$(pwd)
[ -f "$here/tests/moe_bench.sh" ] || { echo "run from the gguf-on-radiance repo root" >&2; exit 64; }
R=${ROUNDS:-3}
# The two builds use no GPU time, so they may run while the card serves something else (BUILD_ONLY=1 stops after them).
sh tests/moe_bench.sh -DQ4G_I8
sh tests/moe_bench.sh -DQ4G_I8 -DQ4G_I8_SKIPQ
[ "${BUILD_ONLY:-0}" = 1 ] && { echo "built build/moe_bench_DQ4GI8 and build/moe_bench_DQ4GI8DQ4GI8SKIPQ"; exit 0; }
if podman ps --format '{{.Names}}' | grep -Eq 'q4g|radiance'; then echo "the card is in use (a q4g/radiance container runs): stop" >&2; exit 65; fi
out=build/quant-cost-$(date +%Y%m%d-%H%M).txt
podman run --rm --network none --name q4g-quantcost --memory 8g --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ulimit memlock=-1:-1 --ipc=host -e Q4G_I8=1 -e R="$R" -v "$here:/p" localhost/radiance-sdk:2.9.0 sh -c '
for round in $(seq 1 $R); do for v in asis copy; do
  b=/p/build/moe_bench_DQ4GI8; [ $v = copy ] && b=/p/build/moe_bench_DQ4GI8DQ4GI8SKIPQ
  for cfg in "iq2_s 1280 2560" "iq3_s 1280 2560" "iq3_xxs 1280 2560"; do
    for mu in "1 10" "2 10" "2 20"; do
      set -- $cfg $mu
      r=$($b $1 $2 $3 $4 $5 table | grep -m1 " median ") || { echo "bench failed: $v $*"; exit 9; }
      echo "$round $v $1 $4 $5 $r"
    done; done; done; done' | tee "$out"
echo "raw lines in $out"
python3 -I - "$out" <<'EOF'
import re, sys, statistics as st
rows = {}
for ln in open(sys.argv[1]):
    m = re.match(r"(\d+) (asis|copy) (\S+) (\d+) (\d+) .* median +([\d.]+) us", ln)
    if m:
        rows.setdefault((m[3], m[4], m[5]), {}).setdefault(m[2], []).append(float(m[6]))
tot = 0.0
print("type     tok exp   as-is us   copy us  saved us  as-is spread")
for k, v in rows.items():
    a, c = st.median(v.get("asis", [0])), st.median(v.get("copy", [0]))
    sp = max(v["asis"]) - min(v["asis"]) if v.get("asis") else 0
    print(f"{k[0]:8} {k[1]:>3} {k[2]:>3}  {a:9.1f} {c:9.1f} {a - c:9.1f}  {sp:9.1f}")
    if k[1] == "2" and k[2] == "20":
        tot += a - c
print(f"depth-1 rows (2 tokens, 20 experts), summed over the three types: {tot:.1f} us saved a launch of each")
EOF
