# Several requests at once, on llama

What this measures: the Coder serving 1, 2, 4 and 8 requests at once (2, 4, 8 and 16 token rows a step at MTP depth
1) on the 16-row build of branch `claude/project-thread-6nnhx0`, each request's speed and text against the same
request alone, the total tok/s and the drafts accepted. Background and the open questions are in
[docs/CONCURRENCY.md](../../docs/CONCURRENCY.md).

Nothing here pushes, changes `serve/`, the model files or the served plugins in `~/engine/releases`. llama-swap is
stopped for the run and started again at the end with its config as it was (a dated copy is kept first). Everything
written goes under `$O` and the worktree's `build/`. About 3.5 h: build 30-60 min (no GPU), kernel checks 15 min,
the engine's plan 10 min, benches about 2 h (step 5b included).

## 0. Card, llama-swap and setup

```
cd ~/source/gguf-on-radiance; R=$PWD                     # or wherever the checkout is
O=$R/build/conc/run-$(date +%Y%m%d-%H%M); mkdir -p $O
# llama-swap's config: the entry that serves the Coder, with its env and serving YAML
SWAP=$(systemctl --user cat llama-swap 2>/dev/null | sed -n 's/.*--config[= ]\([^ ]*\).*/\1/p' | head -1); echo "$SWAP"
cp -a "$SWAP" "$SWAP.bak-$(date +%Y%m%d-%H%M)"; cp -a "$SWAP" $O/llama-swap-config.yaml
grep -n -A25 'coder' "$SWAP" | tee $O/swap-coder-entry.txt   # the release dir, the YAML in ~/config, the env
systemctl --user stop llama-swap                          # nothing may start the Coder during the run
podman ps --format '{{.Names}}' | grep -E 'q4g|radiance' && echo "CARD BUSY: stop here"
df -h ~ | tail -1                                         # about 71 GB free on 14 Dec; this run needs about 3 GB
```
If llama-swap runs another way (a system unit, a container), stop it that way and note how, for step 6. If `$SWAP`
is empty, find the file with `ps -ef | grep llama-swap` and set it by hand.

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

## 1. Build (no GPU, 30-60 min)

```
(cd $WT && tests/build_variants.sh i8m16) 2>&1 | tee $O/build.log
H16=$WT/build/cmake-i8m16/radiance_home; ls -d $H16
```
It needs the SDK image `localhost/radiance-sdk:2.9.0` (`podman images | grep radiance-sdk`); if it is missing, build
it as tools/build.sh does. Both the served build (`i8`) and `i8m16` compiled in the cloud on 16 Dec with the same SDK image (again with the mixed-step split), as did
`tests/rows_check` and `tests/hc_bench` at 16 rows (one warning, `cumode` at `q4g_kernels.hip:965`, which main has
too), and both builds load in `rad-info --plugins` with the caps read as set. If the build still fails here, stop
and send `build.log`.

## 2. The 16-row build alone must equal the served one

Same config, one request, `Q4G_I8_ROWS=2` (the served cap) on the new build, then the served release:
```
srv() {  # srv HOME YAML LOG [extra podman flags...]
  local h=$1 y=$2 l=$3; shift 3
  Q4G_HOME=$h Q4G_ENV="--env-file $ENVF $*" $WT/tools/serve.sh $MODEL $y > $l 2>&1 &
  until curl -sf 127.0.0.1:5810/v1/models > /dev/null; do sleep 3; done
}
stop() { podman stop -t 60 q4g-serve; wait; }
srv $REL $O/cfg-s1.yaml $O/serve-rel.log;                        python3 -I $WT/tests/conc_bench.py ref $O/ref-rel.json; stop
srv $H16 $O/cfg-s1.yaml $O/serve-h16-r2.log -e Q4G_I8_ROWS=2;    python3 -I $WT/tests/conc_bench.py ref $O/ref-h16-r2.json; stop
python3 -I - $O/ref-rel.json $O/ref-h16-r2.json <<'EOF'
import json, sys; a, b = (json.load(open(p))["requests"] for p in sys.argv[1:3])
for k in a: print(k, "same" if a[k].get("text") == b[k].get("text") else "DIFFERS", f"{a[k].get('decode_tps',0):.1f} {b[k].get('decode_tps',0):.1f} tok/s")
EOF
```
Pass: every line `same`, and the tok/s within about 1 %. If not, stop here and send both logs.

## 3. Kernel checks on the card (about 15 min)

```
(cd $WT && tools/concurrency/rows_checks.sh $O) ; tail -1 $O/rows-check.txt
```
Pass: the last line reads `rows checks: passed`. In `rows-check.txt` the `Q4G_I8_ROWS=16` lines must all say
`rows identical`; the `Q4G_I8_ROWS=2` lines past 2 rows are expected to say `DIFFER` (that is today's change when a
second request joins). The `median` and `experts touched` columns show how expert time grows with the rows.
`hc-bench.txt` must end `all identical`, with a `rows` column of `same` at 1-16 rows.

## 4. The engine's plan for N requests (about 10 min, no requests sent)

```
for n in 2 4 8; do
  sed -E "s/(max-num-seqs:) *1( .*)?$/\1 $n/" $O/cfg-s1.yaml > $O/cfg-s$n.yaml
  Q4G_HOME=$H16 Q4G_ENV="--env-file $ENVF" $WT/tools/serve.sh $MODEL $O/cfg-s$n.yaml --check > $O/check-s$n.log 2>&1
  echo "s$n: rc=$?"; grep -iE 'kv|vram|placed|refus|error' $O/check-s$n.log | tail -8
done
grep -n 'max-num-seqs' $O/cfg-s*.yaml
```
If a check refuses for memory, lower that file's `max-model-len` (`131072` for 2, `65536` for 4, `32768` for 8)
and run its check again; note the length you used.

## 5. Benches: 1, 2, 4 and 8 requests (about 90 min)

Each N on its own server with `max-num-seqs: N` and the int8 cap at 2 × N, in passes of 2 rows (the served kernels;
passes of 4 cost occupancy, docs/CONCURRENCY.md, and are compared once at 8 requests below). First the same requests alone on that
server (so a `max-num-seqs` effect shows apart from a batching effect), then all N at once.
```
for n in 2 4 8; do
  rows=$((2 * n))
  F="-e Q4G_I8_ROWS=$rows -e Q4G_HC_ROWS=$([ $rows -gt 8 ] && echo 16 || echo 8)"
  srv $H16 $O/cfg-s$n.yaml $O/serve-s$n.log $F
  python3 -I $WT/tests/conc_bench.py ref $O/ref-s$n.json
  python3 -I $WT/tests/conc_bench.py conc $n $O/conc-s$n.json $O/ref-rel.json --runs 2 | tee $O/conc-s$n.txt
  stop
done
# Today's cap for comparison: two requests, int8 only up to 2 rows (4-row steps take the exact kernels)
srv $H16 $O/cfg-s2.yaml $O/serve-s2-r2.log -e Q4G_I8_ROWS=2
python3 -I $WT/tests/conc_bench.py conc 2 $O/conc-s2-r2.json $O/ref-rel.json --runs 2 | tee $O/conc-s2-r2.txt; stop
# Passes of 4 rows (speed only, same bits): eight requests with Q4G_I8_QUAD=1
srv $H16 $O/cfg-s8.yaml $O/serve-s8-q4.log -e Q4G_I8_ROWS=16 -e Q4G_I8_QUAD=1 -e Q4G_HC_ROWS=16
python3 -I $WT/tests/conc_bench.py conc 8 $O/conc-s8-q4.json $O/ref-rel.json --runs 2 | tee $O/conc-s8-q4.txt; stop
# Chaining wider steps (speed only): eight requests with chained launches up to 16 rows
srv $H16 $O/cfg-s8.yaml $O/serve-s8-c16.log -e Q4G_I8_ROWS=16 -e Q4G_HC_ROWS=16 -e Q4G_MOE_CHAIN_ROWS=16
python3 -I $WT/tests/conc_bench.py conc 8 $O/conc-s8-c16.json $O/ref-rel.json --runs 2 | tee $O/conc-s8-c16.txt; stop
grep -h 'Q4G_I8_ROWS\|chained launches' $O/serve-s*.log | sort | uniq -c
```
Each log should show `q4g: Q4G_I8_ROWS=N: int8 expert kernels on steps of up to N token rows` (not for the cap of 16,
the build's own) and `chained launches: on`.

Read, per N: the `total` tok/s and the per-request tok/s against `alone`; `same text` or `DIFFERS at char` for each
request against the served release alone (`ref-rel.json`). Also compare `ref-s$n.json` with `ref-rel.json` as in step
2: a difference there comes from `max-num-seqs` alone (Radiance's split-KV sizing), not from batching. In
`conc-s2-r2.txt`, today's cap, texts are expected to differ and the steps to be slower.

## 5b. Requests that arrive while others generate: the mixed-step split (about 30 min)

Two and four requests started 3 seconds apart, so each later prompt prefills beside the earlier requests' decode, with
the expert split off and then on (`Q4G_MOE_MIXED_SPLIT=1`):
```
for n in 2 4; do
  rows=$((2 * n)); F="-e Q4G_I8_ROWS=$rows"
  srv $H16 $O/cfg-s$n.yaml $O/serve-s$n-st.log $F
  python3 -I $WT/tests/conc_bench.py conc $n $O/conc-s$n-st.json $O/ref-rel.json --runs 2 --stagger 3 | tee $O/conc-s$n-st.txt; stop
  srv $H16 $O/cfg-s$n.yaml $O/serve-s$n-split.log $F -e Q4G_MOE_MIXED_SPLIT=1
  python3 -I $WT/tests/conc_bench.py conc $n $O/conc-s$n-split.json $O/ref-rel.json --runs 2 --stagger 3 | tee $O/conc-s$n-split.txt; stop
done
grep -h 'MIXED_SPLIT' $O/serve-s*-split.log | sort | uniq -c
```
The split logs must show `q4g: Q4G_MOE_MIXED_SPLIT=1: a mixed step's decode rows get a routed-expert pass of their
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

`rows-check.txt`, `hc-bench.txt`, step 2's lines, the `check-s*.log` lines from step 4 (and any `max-model-len` you
changed), `conc-s2.txt`, `conc-s4.txt`, `conc-s8.txt`, `conc-s2-r2.txt`, `conc-s8-q4.txt`, `conc-s8-c16.txt`, the four `conc-s*-st.txt` and
`conc-s*-split.txt` files from step 5b, the `ref-s*` against
`ref-rel` comparison, and any step that stopped with its log.
