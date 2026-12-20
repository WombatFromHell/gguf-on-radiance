#!/bin/sh
# The expert row check on the card, outside the server (tools/concurrency/RUNBOOK.md step 3).
# Nothing else may be using the card. Writes OUT/rows-check.txt; exit 1 on any difference.
#   tools/concurrency/rows_checks.sh OUT [MAXM]
# rows_check, built at -DQ4G_I8_MAXM=MAXM (default 4, the two-slot build): every int8 expert type with the release
# forms (gate_up HOLD=3 + WIDE, down TRI), steps of 1 to MAXM token rows (and 8, 12, 16 when MAXM is 16) against each
# token alone, with Q4G_I8_ROWS=MAXM and then 2; the lines past 2 rows at 2 show today's change. At MAXM 16 it also
# runs hc_bench, the plugin's hc rows at 1-16 rows, each row against itself alone.
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd); O=$1; M=${2:-4}; mkdir -p "$O"
D="-DQ4G_I8 -DQ4G_I8_MAXM=$M"; [ "$M" -gt 8 ] && D="$D -DQ4G_HC_MAXM=16"
case $M in 16) MS="1 2 4 8 12 16" ;; *) MS=$(seq -s ' ' 1 "$M") ;; esac
"$here/tests/rows_check.sh" $D --                 # build once
st=0
for rows in $M 2; do
  for cfg in "iq2_s 1280 2560 3" "iq3_s 1280 2560 3" "iq3_xxs 1280 2560 3" "iq2_xxs 1280 2560 3" "iq2_xs 1280 2560 3" "iq1_m 1280 2560 3" "q2_0 1280 2560 3" \
           "iq4_nl 2560 640 0" "q2_0 2560 640 0"; do
    set -- $cfg
    echo "== Q4G_I8_ROWS=$rows $1"
    Q4G_I8=1 Q4G_I8_ROWS=$rows Q4G_I8_HOLD=$4 Q4G_I8_WIDE=1 Q4G_I8_TRI=1 \
      "$here/tests/rows_check.sh" $D -- $1 $2 $3 10 $MS 2>&1 || true
  done
done | tee "$O/rows-check.txt"
# The build's own cap must give identical rows at every step size; the cap of 2 is expected to differ past 2 rows.
sed -n "/^== Q4G_I8_ROWS=$M /,/^== Q4G_I8_ROWS=2 /p" "$O/rows-check.txt" | grep -qE "^FAIL|refused" && st=1
if [ "$M" -gt 8 ]; then
  Q4G_HC_ROWS=16 "$here/tests/hc_bench.sh" -DQ4G_HC_MAXM=16 -- 2560 4 320 200 2>&1 | tee "$O/hc-bench.txt" || true
  grep -q "all identical" "$O/hc-bench.txt" || st=1
fi
echo "rows checks: $([ $st = 0 ] && echo passed || echo FAILED)" | tee -a "$O/rows-check.txt"
exit $st
