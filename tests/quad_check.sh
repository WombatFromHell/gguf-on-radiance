#!/bin/sh
# Q4G_I8_QUAD (passes of 4 token rows in the int8 expert kernel) against passes of 2, on the card, outside the
# server. Nothing else may be using the card. Builds moe_bench as the i8m4 variant (-DQ4G_I8 -DQ4G_I8_MAXM=4).
#   tests/quad_check.sh            every int8 type, tokens 1-4, 10 experts used; the release forms (gate_up: HOLD=3 +
#                                  WIDE, down: TRI), as serve/coder-default.env sets them
# Each line pair must print the same checksum (the same bits); the medians show what the single weight read saves.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
D="-DQ4G_I8 -DQ4G_I8_MAXM=4"
"$here/tests/moe_bench.sh" $D                     # build once
for cfg in "iq2_s 1280 2560 3" "iq3_s 1280 2560 3" "iq3_xxs 1280 2560 3" "iq2_xxs 1280 2560 3" "iq2_xs 1280 2560 3" "iq1_m 1280 2560 3" "q2_0 1280 2560 3" \
           "iq4_nl 2560 640 0" "q2_0 2560 640 0"; do
    set -- $cfg; hold=$4
    for m in 1 2 3 4; do
        for q in 0 1; do
            out=$(Q4G_I8=1 Q4G_I8_QUAD=$q Q4G_I8_HOLD=$hold Q4G_I8_WIDE=1 Q4G_I8_TRI=1 "$here/tests/moe_bench.sh" $D $1 $2 $3 $m 10 table 2>&1)
            sum=$(echo "$out" | sed -n 's/^checksum //p')
            med=$(echo "$out" | sed -n 's/.*median *\([0-9.]*\) us.*/\1/p')
            echo "$1 tokens=$m quad=$q checksum=$sum median_us=$med"
        done
    done
done
