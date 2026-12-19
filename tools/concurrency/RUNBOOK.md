# Two requests at once, on llama

> Kept as it was run in December 2026. `llama` is the test host; its paths, and branches since merged or dropped, won't
> exist elsewhere. Read it as a record. To build and serve, start from the [README](../../README.md).

What this measures: the Coder serving two requests at once (MTP depth 1, so 4 token rows a step) on the 4-row build
of branch `claude/project-thread-6nnhx0` (`i8m4`, int8 experts up to 4 rows), against one request: each request's
speed, text and drafts accepted against the same request alone, the total tok/s, and whether two full-length contexts
fit on the card. The 4- and 8-request runs and the 16-row build are left out (Patrick, 16 Dec); the runbook with them
is at commit `fedb083`. Background and the open questions are in [docs/CONCURRENCY.md](../../docs/CONCURRENCY.md).

Nothing here pushes, changes `serve/`, the model files or the served plugins in `~/engine/releases`. llama-swap is
stopped for steps 2-5b and started again at the end with its config as it was (a dated copy is kept first).
Everything written goes under `$O` and the worktree's `build/`. About 2 h: setup and the build 30-60 min with the card
still serving, then about 75 min with the card to itself (step 2 15 min, row check 5 min, memory plan 5 min, benches
about 45 min, restore 5 min).

## 0. Setup (the card can keep serving)

```
cd ~/source/gguf-on-radiance; R=$PWD                     # or wherever the checkout is
O=$R/build/conc/run-$(date +%Y%m%d-%H%M); mkdir -p $O
# llama-swap's config: the entry that serves the Coder, with its env and serving YAML
SWAP=$(systemctl --user cat llama-swap 2>/dev/null | sed -n 's/.*--config[= ]\([^ ]*\).*/\1/p' | head -1); echo "$SWAP"
cp -a "$SWAP" "$SWAP.bak-$(date +%Y%m%d-%H%M)"; cp -a "$SWAP" $O/llama-swap-config.yaml
grep -n -A25 'coder' "$SWAP" | tee $O/swap-coder-entry.txt   # the release dir, the YAML in ~/config, the env
df -h ~ | tail -1                                         # about 71 GB free on 14 Dec; this run needs about 2 GB
```
If `$SWAP` is empty, find the file with `ps -ef | grep llama-swap` and set it by hand.

From the Coder's entry, set these three (the paths below are examples):
```
REL=~/engine/releases/<the release the entry uses>/radiance_home   # the served plugins (main 33b2bbb)
YAML=~/config/<the Coder's serving yaml>                            # max-num-seqs 1, as served
MODEL=~/models/<dir>/qwen3.8-flash-next-coder-iq1_m.rad
ENVF=$R/serve/coder-default.env    # or the env file the entry passes, if it differs; rescoring must be on
ls -d $REL $YAML $MODEL $ENVF; grep -n 'RERANK' $ENVF
# tools/serve.sh mounts the model's folder at /model, so the copy used here names the file there
sed -E "s#^( *model: ).*\.rad#\1/model/$(basename $MODEL)#" $YAML > $O/cfg-s1.yaml
diff $YAML $O/cfg-s1.yaml; grep -nE 'model:|max-num-seqs|max-model-len|num-speculative' $O/cfg-s1.yaml
```
The diff must show only the `model:` line. Steps below use `$O/cfg-s1.yaml` as the served config.

Then the branch, in its own worktree:
```
git fetch origin claude/project-thread-6nnhx0
WT=$R/build/conc/src; git worktree add --detach $WT FETCH_HEAD || git -C $WT checkout --detach FETCH_HEAD
git -C $WT log --oneline -3
mkdir -p $WT/build; ln -sfn $R/build/ccache $WT/build/ccache
```

## 1. Build (no GPU; llama-swap can keep running)

```
(cd $WT && tests/build_variants.sh i8m4) 2>&1 | tee $O/build.log
H4=$WT/build/cmake-i8m4/radiance_home; ls -d $H4
```
It needs the SDK image `localhost/radiance-sdk:2.10.1` (`podman images | grep radiance-sdk`); if it is missing, build
it as tools/build.sh does. On 16 Dec `i8m4` compiled in the cloud with this SDK image in about 25 min (one warning, `cumode` at
`q4g_kernels.hip:965`, which main has too), the mixed-step split included; it loads in `rad-info --plugins`, and it
holds every kernel of the served build with the same instructions, registers and LDS (`tools/concurrency/kernel_resources.sh`). If the build fails here, stop and send `build.log`.

## 2. Stop llama-swap; the 4-row build alone must equal the served one (about 15 min)

```
systemctl --user stop llama-swap                          # nothing may start the Coder during the run
podman ps --format '{{.Names}}' | grep -E 'q4g|radiance' && echo "CARD BUSY: stop here"
```
If llama-swap runs another way (a system unit, a container), stop it that way and note how, for step 6.

Same config, one request, `Q4G_I8_ROWS=2` (the served cap) on the new build, then the served release:
```
srv() {  # srv HOME YAML LOG [extra podman flags...]
  local h=$1 y=$2 l=$3; shift 3
  Q4G_HOME=$h Q4G_ENV="--env-file $ENVF $*" $WT/tools/serve.sh $MODEL $y > $l 2>&1 &
  until curl -sf 127.0.0.1:5810/v1/models > /dev/null; do sleep 3; done
}
stop() { podman stop -t 60 q4g-serve; wait; }
same() {  # same A.json B.json: each request's text and tok/s, a line a request
  python3 -I -c 'import json, sys
a, b = (json.load(open(p))["requests"] for p in sys.argv[1:3])
for k in a: print(k, "same" if a[k].get("text") == b[k].get("text") else "DIFFERS", "%.1f %.1f tok/s" % (a[k].get("decode_tps", 0), b[k].get("decode_tps", 0)))' "$1" "$2"
}
srv $REL $O/cfg-s1.yaml $O/serve-rel.log;                     python3 -I $WT/tests/conc_bench.py ref $O/ref-rel.json; stop
srv $H4 $O/cfg-s1.yaml $O/serve-h4-r2.log -e Q4G_I8_ROWS=2;   python3 -I $WT/tests/conc_bench.py ref $O/ref-h4-r2.json; stop
same $O/ref-rel.json $O/ref-h4-r2.json | tee $O/step2.txt
```
Pass: every line `same`, and the tok/s within about 1 %. If not, stop here, put llama back (step 6) and send both
logs.

## 3. The expert row check on the card (about 5 min)

```
(cd $WT && tools/concurrency/rows_checks.sh $O 4) ; tail -1 $O/rows-check.txt
```
Pass: the last line reads `rows checks: passed`. In `rows-check.txt` the `Q4G_I8_ROWS=4` lines must all say
`identical` at 1-4 rows; the `Q4G_I8_ROWS=2` lines at 3 and 4 rows are expected to say `DIFFER` (that is today's
change when a second request joins). The `median` and `experts touched` columns show what 4 rows cost against 2.

## 4. Two full-length contexts: the engine's memory plan (about 5 min, no requests sent)

```
sed -E "s/(max-num-seqs:) *1( .*)?$/\1 2/" $O/cfg-s1.yaml > $O/cfg-s2.yaml; grep -nE 'max-num-seqs|max-model-len' $O/cfg-s2.yaml
for n in 1 2; do
  Q4G_HOME=$H4 Q4G_ENV="--env-file $ENVF" $WT/tools/serve.sh $MODEL $O/cfg-s$n.yaml --check > $O/check-s$n.log 2>&1
  echo "s$n: rc=$?"; grep -iE 'kv|vram|placed|expert|refus|error' $O/check-s$n.log | tail -12
done
```
This keeps `max-model-len` as served (262,144), so it asks whether two sequences of the full length fit beside the
weights. Compare the two logs: the KV size, and how many experts stay on the card (fewer on the card means more
host-pool reads at every step). If the two-slot check refuses for memory, set `max-model-len: 131072` in
`cfg-s2.yaml`, run its check again and note it; the benches then use that length.

## 5. Benches: one request, then two at once (about 25 min)

On the two-slot server (`max-num-seqs: 2`, int8 cap 4): first the 8 requests alone (so a `max-num-seqs` effect shows
apart from a batching effect), then two at a time. Then today's cap of 2 for comparison.
```
srv $H4 $O/cfg-s2.yaml $O/serve-s2.log -e Q4G_I8_ROWS=4
python3 -I $WT/tests/conc_bench.py ref $O/ref-s2.json
python3 -I $WT/tests/conc_bench.py conc 2 $O/conc-s2.json $O/ref-rel.json --runs 3 | tee $O/conc-s2.txt
stop
same $O/ref-rel.json $O/ref-s2.json | tee $O/ref-s2-vs-rel.txt
# Today's cap for comparison: two requests, int8 only up to 2 rows (4-row steps take the exact kernels)
srv $H4 $O/cfg-s2.yaml $O/serve-s2-r2.log -e Q4G_I8_ROWS=2
python3 -I $WT/tests/conc_bench.py conc 2 $O/conc-s2-r2.json $O/ref-rel.json --runs 2 | tee $O/conc-s2-r2.txt; stop
grep -h 'Q4G_I8_ROWS\|chained launches' $O/serve-s2*.log | sort | uniq -c
```
`serve-s2-r2.log` should show `q4g: Q4G_I8_ROWS=2: int8 expert kernels on steps of up to 2 token rows` (the cap of 4
is the build's own and prints nothing), and both logs `chained launches: on`.

Read: the `total` tok/s in `conc-s2.txt` against one request's tok/s in `ref-rel.json` (about 91 on 14 Dec); each
request's tok/s against `alone`; `same text` or `DIFFERS at char` for each request against the served release alone;
the drafts accepted against one request's. `ref-s2-vs-rel.txt` should read `same` everywhere: a difference there comes
from `max-num-seqs` alone (Radiance's split-KV sizing), not from batching. In `conc-s2-r2.txt`, today's cap, texts are
expected to differ and the steps to be slower.

## 5b. A request that arrives while the other generates: the mixed-step split (about 20 min)

Two requests started 3 seconds apart, so the second prompt prefills beside the first request's decode, with the
expert split off and then on (`Q4G_MOE_MIXED_SPLIT=1`):
```
srv $H4 $O/cfg-s2.yaml $O/serve-s2-st.log -e Q4G_I8_ROWS=4
python3 -I $WT/tests/conc_bench.py conc 2 $O/conc-s2-st.json $O/ref-rel.json --runs 2 --stagger 3 | tee $O/conc-s2-st.txt; stop
srv $H4 $O/cfg-s2.yaml $O/serve-s2-split.log -e Q4G_I8_ROWS=4 -e Q4G_MOE_MIXED_SPLIT=1
python3 -I $WT/tests/conc_bench.py conc 2 $O/conc-s2-split.json $O/ref-rel.json --runs 2 --stagger 3 | tee $O/conc-s2-split.txt; stop
grep -h 'MIXED_SPLIT' $O/serve-s2-split.log | sort | uniq -c
```
The split log must show `q4g: Q4G_MOE_MIXED_SPLIT=1: a mixed step's decode rows get a routed-expert pass of their
own`; if not, no step mixed (the run line's `mixed` count says so too). Read, with the split off and on: the `mixed`
step count, the `ms/step`, the `total` tok/s, and which requests say `same text`. The split covers only the experts,
so `DIFFERS` can remain with it on; fewer differences, or later first differences, show it helping.

## 6. Put llama back

```
podman stop q4g-serve 2>/dev/null; cmp "$SWAP" $O/llama-swap-config.yaml && echo "llama-swap config unchanged"
systemctl --user start llama-swap; systemctl --user status llama-swap --no-pager | head -3
```
The worktree can stay (`git worktree remove build/conc/src` frees it later).

## Results to send

`step2.txt`, `rows-check.txt`, the `check-s1.log` and `check-s2.log` lines from step 4 (and the `max-model-len` if you
changed it), `conc-s2.txt`, `ref-s2-vs-rel.txt`, `conc-s2-r2.txt`, `conc-s2-st.txt`, `conc-s2-split.txt`, and any step
that stopped with its log.
