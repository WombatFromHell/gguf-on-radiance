# Drafter rounds on llama

> Kept as it was run in December 2026. `llama` is the test host; its paths, and branches since merged or dropped, won't
> exist elsewhere. Read it as a record. To build and serve, start from the [README](../../README.md).

**Done.** Three rounds ran on llama on 14 Dec; the third confirmed rescoring, which is in the final config
(`Q4G_DRAFT_RERANK=1` in `serve/coder-default.env`). The results are in [docs/attempts/history/RELEASE-2026-12-15.md](../../docs/attempts/history/RELEASE-2026-12-15.md)
and [docs/attempts/README.md](../../docs/attempts/README.md). The steps below are kept as they were run, newest
first. They fetch the drafter branch `claude/project-thread-s5pac5`; once it is merged, run them from main. Since
the default env now turns rescoring on, `accept_sweep.sh`'s config R includes it: use R0 for plain drafting.

## Round 3: rescoring against plain depth 1, 5 rounds alternating (Patrick, 14 Dec: "Confirm, then add it")

Same build and variables (`R`, `WT`, `H1`) as round 2 (6f32943, i8 build), with the card's used VRAM read after
loading each way first:

```
O=build/drafter/run-$(date +%Y%m%d-%H%M)-confirm; mkdir -p $O
BASE="--env-file $R/$WT/serve/coder-default.env"
BASE_ENV="$BASE" Q4G_HOME=$H1 SWEEP_OUT=$R/$O/sweep $WT/tools/drafter/accept/accept_sweep.sh 5 R RR
python3 -I $WT/tools/drafter/accept/accept_report.py $O/sweep | tee $O/sweep-report.txt
```

The bar was RR's text equal to R's in every output, RR faster in at least 4 of 5 rounds and by 2 % or more over all
5, and used VRAM within 0.5 GB of R's. Result: R 86.78, RR 94.92 tok/s geomean, faster in 4 of 5 rounds, 1.749
against 1.856 tokens a step, 0 of 30 outputs changed, VRAM 12 KB apart. (Run on the branch before the default env
held rescoring, so R there is plain depth 1.)

## Round 2: the two crash fixes (Patrick said "Fix them" on 14 Dec)

Result: both crashes fixed, the GPU check passed (35 cases). RR 94.41 against R 90.49 tok/s geomean, acceptance
86.0 % against 76.1 %, the same text in 18 of 18; K6 87.42 and K4 90.26, no gain.

Round 1 (below, run 14 Dec as build/drafter/run-20261214-2054) left RR, K6 and K4 unmeasured: each stopped the
server on the first draft step. Both causes are fixed on this branch:
- RR: the rescoring kernel only took the head as `[rows, row bytes]`; a served model hands it over as declared,
  `[rows, n_embd]` u8 (the other GGUF kernels take both). The GPU check now runs every case both ways.
- K6/K4: the draft pass sliced its k routing columns out of the trunk's 10-wide rows, which `moe_gather` refuses as
  not contiguous. The head now gets its own k-wide routing rows when it routes to fewer experts.
Depths 2 and 3 are settled (no faster, text changes), so this round is depth 1 on the served build only.
About 1.5-2 h: build 30-60 min, GPU check 5 min, sweep about 45 min.

```
cd ~/source/gguf-on-radiance; R=$PWD
podman ps --format '{{.Names}}' | grep -E 'q4g|radiance' && echo "CARD BUSY: stop here"   # unload from llama-swap first
git fetch origin claude/project-thread-s5pac5
WT=build/drafter/src; git -C $WT checkout --detach FETCH_HEAD      # or `git worktree add --detach $WT FETCH_HEAD`
git -C $WT log --oneline -3                                        # the crash-fix commit on top
O=build/drafter/run-$(date +%Y%m%d-%H%M); mkdir -p $O
(cd $WT && tests/build_variants.sh i8) 2>&1 | tee $O/build.log
H1=$R/$WT/build/serve-i8-5/radiance_home; ls -d $H1
(cd $WT && python3 tests/rerank_ref_test.py --gpu tests/rerank_gpu_check.sh) 2>&1 | tee $O/rerank-gpu.txt
BASE_ENV="--env-file $R/$WT/serve/coder-default.env -e RAD_R4D_TRACE=1" Q4G_HOME=$H1 SWEEP_OUT=$R/$O/sweep \
  $WT/tools/drafter/accept/accept_sweep.sh 3 R RR K6 K4
python3 -I $WT/tools/drafter/accept/accept_report.py $O/sweep | tee $O/sweep-report.txt
grep -hE 'Q4G_DRAFT_(RERANK|TOPK)|\[r4d\].*refused' $O/sweep/*-r1.serve.log | sort | uniq -c
```
`rerank-gpu.txt` must end `all passed`; a line `the declared head shape gives different output` or `launch failed`
means skip RR. `RAD_R4D_TRACE=1` prints the exact refusing check (`[r4d] FILE:LINE refused`) if a kernel still
refuses; it costs nothing otherwise. Read: RR, K6 and K4 text against R (`!R` in the report), then tok/s and
acceptance against R. Send `rerank-gpu.txt`, `sweep-report.txt`, the grep's lines and any serve log that stopped.
Put llama-swap back afterwards.

## Round 1 (14 Dec): where the draft's time goes, rescoring, one-token lookup

Result: RR, K6 and K4 crashed at the first draft step (fixed for round 2). Depth 2 and 3 were slower than depth 1
and changed the text, with or without `Q4G_I8_QUAD`; S1 matched depth 1 with no gain, S4 was slower and changed every
output. Kernel time a step: 13.6, 17.6, 22.9 and 26.2 ms at depth 0 to 3.

Patrick said yes on 14 Dec ("Yes, run them"). Run after the prefill check of the release config, with the card
free. Nothing here pushes, deletes, changes `serve/` or touches the model file: configs are copied under `$O`, the
serve config is mounted read-only as `tools/serve.sh` does, and everything written goes under `$O` or `$WT/build`.
Not in this round: B11 and the head conversions (h2c, h2s, hx), which need about 26 GiB more disk (Patrick's call).

Base for every run: the release default on main 37133fd, `serve/coder-default.env` (Q4G_I8, forced chaining, B1
`Q4G_I8_TRI=1`, B2-W `Q4G_I8_WIDE=1`, B19.h3 `Q4G_I8_HOLD=3`, HC.1 `Q4G_HC=2`). Baseline to beat: 92.85 tok/s
geomean, about 18.7 ms a step on code (the 6dd89f4 greedy run in the release docs).
Serving stays depth 1; the depth-2 and depth-3 runs here are measurements only (Patrick, 14 Dec: aim at 1, 2 and 3
drafted tokens and find where the cutover is).

Switches built for this round (all off by default): `Q4G_DRAFT_TOPK=N` (the draft pass routes to N experts; only
acceptance may move), `Q4G_I8_QUAD=1` (i8m4 build only: the int8 expert kernel takes 4 token rows a pass, so a depth-2
or depth-3 step reads each weight row once; same bits per row), `Q4G_DRAFT_RERANK=1` (rescoring).

About 4-4.5 h in all: builds 30-60 min (no GPU), GPU checks 15 min, traces 65 min, routing 10 min, two sweeps
90-120 min.

## 0. Setup (one shell, from the main checkout)

```
cd ~/source/gguf-on-radiance; R=$PWD
git fetch origin claude/project-thread-s5pac5
WT=build/drafter/src; git worktree add --detach $WT FETCH_HEAD     # main 37133fd + the drafter commits
git -C $WT log --oneline -5
O=build/drafter/run-$(date +%Y%m%d-%H%M); mkdir -p $O $WT/build
ln -s $R/build/ccache $WT/build/ccache                                # reuse the main checkout's compile cache
podman ps --format '{{.Names}}' | grep -E 'q4g|radiance' && echo "CARD BUSY: stop here"
BASE="--env-file $R/$WT/serve/coder-default.env"   # the release default, as tools/serve_default.sh uses it
```

## 1. Build (no GPU, 30-60 min)

```
(cd $WT && tests/build_variants.sh i8 i8m4) 2>&1 | tee $O/build.log
H1=$R/$WT/build/serve-i8-5/radiance_home      # int8 up to 2 rows: the served form
H4=$R/$WT/build/cmake-i8m4/radiance_home      # int8 up to 4 rows: for the depth-2 measurement only
ls -d $H1 $H4
```
If the build fails in `q4g_kernels.hip`, `q4g_plugin.cpp` or `qwen4exp_gguf.cpp`, stop and send the log: those are
the files the drafter commits touch (the cloud could only syntax-check them on this base).

## 2. Rescoring kernel on the card (5 min)

```
(cd $WT && python3 tests/rerank_ref_test.py --gpu tests/rerank_gpu_check.sh) 2>&1 | tee $O/rerank-gpu.txt
```
Pass: the last line reads `all passed` (18 host checks and 17 GPU checks, each GPU run equal to the host's bit for
bit). If any GPU line fails, skip config RR in step 5.

## 2b. Four-row expert pass on the card (about 10 min)

```
(cd $WT && tests/quad_check.sh) 2>&1 | tee $O/quad-check.txt
```
Pass: for every type and token count, the `quad=0` and `quad=1` lines print the same checksum. At tokens 3 and 4 the
`quad=1` median should be lower (one weight read instead of two); at 1 and 2 they should tie. If any checksum
differs, leave out D2Q and D3Q in step 5 and the QUAD switch in step 3.

## 3. D0: kernel traces at depth 0, 1, 2 and 3 (about 65 min)

Same method as tools/g9/CACHE.md T1 (server in the SDK image under `rocprofv3 --kernel-trace`), on build `$H4` for
all three depths so only the depth changes.

```
SDK=localhost/radiance-sdk:2.10.1
E=$(podman inspect --format '{{index .Config.Entrypoint 0}}' docker.io/stilldeadcode/radiance:2.10.1); echo $E
sed 's/num-speculative-tokens: 1/num-speculative-tokens: 2/' serve/coder-mtp.yaml > $O/cfg-d2.yaml
sed 's/num-speculative-tokens: 1/num-speculative-tokens: 3/' serve/coder-mtp.yaml > $O/cfg-d3.yaml
cp serve/coder-d0.yaml $O/cfg-d0.yaml; cp serve/coder-mtp.yaml $O/cfg-d1.yaml
grep -n 'num-speculative-tokens' $O/cfg-d*.yaml
up() { until curl -sf 127.0.0.1:5810/v1/models > /dev/null; do sleep 3; done; grep -m1 'chained launches' "$1"; }
for d in d0 d1 d2 d3; do
  SRV=(--rm --replace --name q4g-serve --memory 31g --device /dev/kfd --device /dev/dri --group-add keep-groups
    --ulimit memlock=-1:-1 --ipc=host -p 127.0.0.1:5810:5810
    -v $H4:/plugins:ro -v $R/build/model:/model:ro -v $R/build/cache:/cache
    -v $R/build/tune:/opt/radiance/share/radiance/tune -v $R/$O/cfg-$d.yaml:/config.yaml:ro -v $R/$O:/o
    -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance $BASE -e Q4G_I8_QUAD=1)
  podman run "${SRV[@]}" --entrypoint /opt/rocm/bin/rocprofv3 $SDK --kernel-trace --output-format csv \
    -d /o/trace-$d -- "$E" --config /config.yaml > $O/trace-$d.log 2>&1 &
  up $O/trace-$d.log
  python3 -I tests/mtp_bench.py $O/trace-$d.json
  podman stop -t 60 q4g-serve; wait
done
K() { find $O/trace-$1 -name '*kernel_trace.csv' | head -1; }
python3 -I $WT/tools/drafter/trace_diff.py d0=$(K d0) d1=$(K d1) d2=$(K d2) d3=$(K d3) 60 | tee $O/d0-split.txt
```
The SDK image may have no radiance binary (llama, 14 Dec): if `$E` is missing there, copy it from the runtime image
(`c=$(podman create docker.io/stilldeadcode/radiance:2.10.1); podman cp $c:/opt/radiance $O/radiance; podman rm $c`)
and add `-v $R/$O/radiance:/opt/radiance:ro` to `SRV`.
If `up` prints anything but `chained launches: on`, stop that depth. If the entrypoint has more words after the
first, put them before `--config` (as in CACHE.md).

Read: the `d1-d0` column is what one draft costs, kernel by kernel; rows marked `draft only` are the MTP block and
the draft head. The `d2-d1` column on the expert (`gg_i8`), dense and logits rows is what one more verify row
costs: that decides whether D3/D4 could make depth 2 pay.

## 4. Expert overlap between verify rows (about 10 min)

```
for d in d1 d2; do
  Q4G_HOME=$H4 Q4G_ENV="$BASE -e RADIANCE_DEBUG_ROUTING=1" SERVE_LOG=$O/routing-$d.log \
    tests/start_server.sh $O/cfg-$d.yaml
  python3 -I tests/mtp_bench.py $O/routing-$d.json
done
podman stop -t 10 q4g-serve
for d in d1 d2; do python3 -I $WT/tools/drafter/routing_overlap.py $O/routing-$d.log | tee $O/overlap-$d.txt; done
```
If it says `no routing lines`, say so: the trunk's router does not report, and overlap needs a plugin counter later.

## 5. Rescoring (RR), lookup (S1), fewer draft experts (K6, K4), then depths 2 and 3 (90-120 min)

```
Q4G_HOME=$H1 SWEEP_OUT=$R/$O/sweep $WT/tools/drafter/accept/accept_sweep.sh 3 R RR S1 S4 K6 K4
Q4G_HOME=$H4 SWEEP_OUT=$R/$O/sweep-depth $WT/tools/drafter/accept/accept_sweep.sh 2 R D2 D2Q D3 D3Q
python3 -I $WT/tools/drafter/accept/accept_report.py $O/sweep <the release (37133fd / 6dd89f4) reference sweep dir, if llama has one> | tee $O/sweep-report.txt
grep -E 'Q4G_DRAFT_RERANK|draft suffix|VRAM|placed' $O/sweep/RR-r1.serve.log | head
```
`accept_sweep.sh` adds the release default (`serve/coder-default.env`) itself. Configs: R plain depth 1; RR with `Q4G_DRAFT_RERANK=1`
(the log must show `Q4G_DRAFT_RERANK: the draft head's candidates are rescored against the q6_K head`); S1 the
history lookup capped at one draft; S4 the lookup at up to 4 (verifies more rows, so it may change the output).

K6 and K4 must equal R's text too; the log shows `Q4G_DRAFT_TOPK: the draft pass uses 6 of 10 experts`. Their
gain is tok/s, with acceptance a little lower. In `sweep-depth`, R is depth 1 on the i8m4 build: D2Q and D3Q are the
depths with the single weight read; whether their text equals R's decides if depth 2 or 3 could be served.

Read: RR and S1 text must equal R's (`!R` in the report means it does not); tok/s, tok/step and acceptance against
R. For S1 and S4, the `edit` and `redo` prompts are the copy-heavy case. Compare RR's startup VRAM lines with R's: a
gap near 0.5 GB means the rescoring rows placed the q6_K head a second time.

## Results

Send `$O/d0-split.txt`, `quad-check.txt`, `overlap-d1.txt`, `overlap-d2.txt`, `rerank-gpu.txt`,
`sweep-report.txt` and `sweep-depth/report.txt`, the ms a step
from each `trace-*.json`, and any step that stopped. Then `podman stop q4g-serve` if it still runs; the worktree can
stay (`git worktree remove build/drafter/src` frees it later).
