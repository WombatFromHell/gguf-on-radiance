#!/bin/sh
# The 16-row build's kernel checks on the card, outside the server (tools/concurrency/RUNBOOK.md step 3).
# Nothing else may be using the card. Writes OUT/rows-check.txt and OUT/hc-bench.txt; exit 1 on any difference.
#   tools/concurrency/rows_checks.sh OUT
# rows_check: every int8 expert type with the release forms (gate_up HOLD=3 + WIDE, down TRI) and passes of 4,
# steps of 1, 2, 4, 8, 12 and 16 token rows against each token alone; with Q4G_I8_ROWS=2 the lines past 2 rows show
# today's change. hc_bench: the plugin's hc rows at 1-16 rows, each row against itself alone and against libr4d.
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd); O=$1; mkdir -p "$O"
D="-DQ4G_I8 -DQ4G_I8_MAXM=16 -DQ4G_HC_MAXM=16"
"$here/tests/rows_check.sh" $D --                 # build once
st=0
for rows in 16 2; do
  for cfg in "iq2_s 1280 2560 3" "iq3_s 1280 2560 3" "iq3_xxs 1280 2560 3" "iq4_nl 2560 640 0" "q2_0 2560 640 0"; do
    set -- $cfg
    echo "== Q4G_I8_ROWS=$rows $1"
    Q4G_I8=1 Q4G_I8_ROWS=$rows Q4G_I8_QUAD=1 Q4G_I8_HOLD=$4 Q4G_I8_WIDE=1 Q4G_I8_TRI=1 \
      "$here/tests/rows_check.sh" $D -- $1 $2 $3 10 1 2 4 8 12 16 2>&1 || true
  done
done | tee "$O/rows-check.txt"
# The 16-row cap must give identical rows at every step size; the cap of 2 is expected to differ past 2 rows.
sed -n '/^== Q4G_I8_ROWS=16/,/^== Q4G_I8_ROWS=2 /p' "$O/rows-check.txt" | grep -qE "^FAIL|refused" && st=1
Q4G_HC_ROWS=16 "$here/tests/hc_bench.sh" -DQ4G_HC_MAXM=16 -- 2560 4 320 200 2>&1 | tee "$O/hc-bench.txt" || true
grep -q "all identical" "$O/hc-bench.txt" || st=1
echo "rows checks: $([ $st = 0 ] && echo passed || echo FAILED)" | tee -a "$O/rows-check.txt"
exit $st
