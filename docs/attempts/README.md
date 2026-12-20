# Tried and dropped: tests and code attempts on Flash-Next Coder

A record of the speedup ideas that were tried, or written and then set aside, so they aren't tried again by
accident. Every result is for Flash-Next Coder on one R9700, Radiance 2.9.0, dev at `b4fdbf7`, served at
MTP depth 1 with forced chaining (`RADIANCE_AQL_HOST_CHAIN=1`) and `Q4G_I8=1`, unless the entry says otherwise.

**Reference (H0, 13 Dec 2026):** `build/ab-i8` (b4fdbf7), code 89.9 / prose 81.1 / tool 87.3 / long 77.1 tok/s,
**geomean 86.03**, about 20.2-21.4 ms a step, round spread 0.13 % (3 rounds resolve about 0.29 %). Every
change has to match H0's depth-1 output byte for byte. The keep rule (Patrick, 13 Dec) has no minimum gain: a switch
is kept when its kernel bench is faster beyond that bench's own spread and ms a step is not slower than H0 beyond
H0's spread. With no kernel bench, ms a step must drop beyond the spread.

Kept, so not listed here: B1 (three down rows a wave, `Q4G_I8_TRI`, 86.61, +0.7 %), B2-W (gate_up row loads issued
together, `Q4G_I8_WIDE`, 86.32, +0.3 %), B19.h3 (gate_up activations held in registers, `Q4G_I8_HOLD=3`, 91.40, +5.0
%) and HC1 (the plugin's hc rows with the prologue loaded up front, `Q4G_HC=2`, 88.21, +1.5 %). B19.h3 and HC1 were
measured on top of B1 and B2-W; all four together are the 14 Dec release default (`history/RELEASE-2026-12-15.md`).
The final config adds G7, drafter rescoring (`Q4G_DRAFT_RERANK=1`): 1.856 tokens a step against 1.749, acceptance 85.4
% against 74.7 %, the same text (14 Dec, the drafter round below). v0.1.1 adds draft coupling (`draft-coupling: on`,
18 Dec, below): on sampled requests acceptance rose from 66 % to 76-79 % and one request from 91.6 to 97.3 tok/s, with
greedy text unchanged.

v0.1.2 adds no speed: it drops four scheduler settings and enlarges the host-RAM prefix cache (19 Dec, below).

Where things live: the switch commits (hashes below) are in main's history, most of them from the merged `g9-stack`
and `g10-stack` branches, each behind a runtime switch that is off by default. Code that was never merged is copied
into `patches/` here; no other branch is needed. `build/...` paths and the write-ups in the "shared folder" are on the
author's machines and not published. "Patrick" is the repository's owner, whose calls these were.

## The 13 Dec sitting (build 6d6a9b2, each switch served alone against H0)

All of these were byte-identical to H0. The kernel benches ran afterwards (second round, below); B2-1's and B10's
bench numbers aren't recorded here, and both stay off in the release.

| Idea | Switch (env) | Served result | Why dropped | Code |
|---|---|---|---|---|
| Every switch on at once (yolo) | all below, B1 included, drafter left out | 82.23 (-4.4 %), 0.7-0.96 ms a step slower; acceptance unchanged | All switches off on the same build gave 85.92, matching H0, so the switches cost the time, not the build | `tools/g9` yolo mode |
| B2-1, gate_up first-row loads issued early | `Q4G_I8_EARLY=1` | 85.89 (-0.2 %), within spread, so level; VGPRs unchanged (95 / 106 / 95) | Not proven either way; stays off | `b0d8178` |
| B2-2, next-row loads (double buffer) | `Q4G_I8_PIPE=1` | Not served: its kernel bench was slower (second round, below) | Over the register budget, 123-127 VGPRs; the older Q4G_PIPE was slower on the same kernel | `b0d8178` |
| B3, routed silu_mul folded into the expert down's staging | `Q4G_FOLD_SILU=1` | 85.38 (-0.8 %), 0.11-0.17 ms slower | int8 down kernel +20 VGPRs (75-86 to 96-106), so fewer waves; a fold saves about 0.04 ms with chaining on | `39ce125` |
| B4, shared act_mul folded into its down's staging | `Q4G_FOLD_SHACT=1` | Not run alone; on only inside B13.b4 and the yolo run | Went with B13.b4 | `a1c4aba` |
| B5, regroup read folded into ssm_out | `Q4G_FOLD_REGROUP=1` | 85.75 (-0.3 %), 0.06-0.08 ms slower | Up to +25 VGPRs (iq2_s); costs more than the launch it removes | `3943529` |
| B6.early on q4_K, dense first loads issued together | `Q4G_GV_EARLY=1` | 85.78 (-0.3 %), 0.04-0.06 ms slower; q4_K 64 to 83 VGPRs | Slower; the iq4-only form lost too (second round, below) | `3443844` |
| B6.next on q4_K, next weight group loaded before the current one decodes | `Q4G_GV_NEXT=1` | 83.17 (-3.3 %), about 0.6-0.7 ms slower; q4_K 64 to 83-99 VGPRs | Largest single loss: registers cut waves, and decode is already bandwidth-bound; the iq4-only form lost too (below) | `9b84f18` |
| B7.ahead, n-gram rows fetched a step ahead | `Q4G_NGRAM=ahead` | 84.69 (-1.6 %), 0.29-0.34 ms slower on code, prose and tool, 0.05 ms on long | The look-ahead sits on the step's path | `6643587` |
| B7.lock, n-gram table locked in page cache | `Q4G_NGRAM=lock` | 13 Dec: stopped with `mlock error: Cannot allocate memory` after 0.25 of 23.84 GiB. 14 Dec: +0.3 % | It pins about 24 GiB of host memory and needs a permanent memory-lock change on the host; dropped by Patrick on 14 Dec | `af1e12b` |
| B8.moe, non-temporal expert weight reads | `Q4G_NT_MOE=1` | 85.66 (-0.4 %) | At depth 1 two token rows read the same weights; non-temporal reads throw that reuse out of L2 and the Infinity Cache | `0828531` |
| B8.dense, non-temporal dense weight reads | `Q4G_NT_DENSE=1` | 85.75 (-0.3 %), 0.05-0.07 ms slower | As B8.moe | `0828531` |
| B9, host pool and VRAM placement | serve options only (expert stats and profile, vision tower to RAM, smaller pool) | Not run then | Dropped untested by Patrick; the expert profile was run on 19 Dec (below) | shared folder `coder-builds/g5-placement/README.md` |
| B10, iq2_s experts stored as two-block super-blocks at load | `Q4G_IQ2S_SB2=1` | 85.88 (-0.2 %), level; int8 kernel 96 to 105 VGPRs (16 to 12 waves a SIMD) | Occupancy cost larger than the layout gain; stays off | `16bedf9` |
| B13.b4, shared gate and up in one launch, with B4 | `Q4G_FOLD_SHGU=1 Q4G_FOLD_SHACT=1` | 85.66 (-0.4 %) | Slower; B13 alone and B4 alone were optional and not run | `5e85b67` (+ `a1c4aba`) |

The singles' losses overlap: on code they add up to 1.43 ms, but the all-on run lost 0.96 ms. The lesson from B1
against the rest: fitting a kernel to its shape (filling idle lanes) won, while prefetch and folds that add
registers lost.

## The 13 Dec second round (kernel benches, then the winners served)

| Idea | Switch (env) | Result | Why dropped | Code |
|---|---|---|---|---|
| B6 on the iq4 types only (iq4_xs, iq4_nl), early loads | `Q4G_GV_EARLY=1 Q4G_GV_TYPES=iq4_xs,iq4_nl` | Served 85.97, level with H0 | No gain | `g9-stack` |
| B6 on the iq4 types only, next-group loads, and both together | `Q4G_GV_NEXT=1` (with or without `Q4G_GV_EARLY=1`), `Q4G_GV_TYPES=iq4_xs,iq4_nl` | Kernel bench slower; not served | Slower | `g9-stack` |
| B14.r3, dense iq4_nl rows three a wave | `Q4G_GV_ROWS=3` | Kernel bench slower; not served | Slower (B14.r2, two a wave, gained nothing either: 14 Dec, below) | `g9-stack` |
| B16, token rows quantised to int8 once a layer instead of once a launch | bench only (`Q4G_I8_SKIPQ` sized it) | 0.3 µs a step saved, inside the 0.6-1.9 µs run spread (`tools/g9/quant_cost.sh`) | Too small to measure, so no patch | `tools/g9/quant_cost.sh` |
| B17, cheaper unpack instructions in the int8 kernels | not written | The trace showed the unpack isn't where the time goes | Nothing to gain | |

## The 14 Dec round (G11; built on g9-stack 3278047 and 6dd89f4)

Served on top of the release switches of the time (B1 and B2-W), three rounds a form, every output byte-identical to
H0. Control: 87.03 tok/s geomean on 3278047 and 86.91 on 6dd89f4. The kernel benches ran first against the release
kernel; a form that lost there was not served.

| Idea | Switch (env) | Result | Why dropped | Code |
|---|---|---|---|---|
| B19.h1, gate_up activation scales held in registers | `Q4G_I8_HOLD=1` | Kernel bench flat (2 of 9 rows slightly faster); not served | h3, which holds more, won | `84fe2cf` |
| B19.h2, scales and the first unit's int8 activations held | `Q4G_I8_HOLD=2` | 90.34 (+3.8 %) | Below h3 (91.40, kept) | `84fe2cf` |
| C1, int8 expert kernel in CU mode (two SIMDs a block) | `Q4G_I8_CU=1` | +2.6 % alone, nothing on top of B19.h3 | C1 does not apply while B19 is on: those launches stay in the normal mode | `84fe2cf` |
| SGB.1, set step schedules in the matrix-core prompt rows | `Q4G_WMMA_SGB=1` | -0.2 % served, prefill -0.2 to -0.8 % | No prefill gain, which was its point | `3278047` |
| SGB.2, as SGB.1 with vector work between the WMMAs | `Q4G_WMMA_SGB=2` | Kernel bench mixed (1 row faster, 2 slower, 1 flat); not served | No net gain | `3278047` |
| B18, dense rows at N <= 1024 in four-wave blocks | `Q4G_GV_W4=1` | Kernel bench slower or flat; not served | Slower | `8e51292` |
| B14.r2, dense iq4_nl rows two a wave | `Q4G_GV_ROWS=2` | +0.06 % in the all-off run on its own build | Inside the spread: the 13 Dec gain was the build's | `g9-stack` |
| HC0, the plugin's hc rows with Radiance's kernels copied as they are | `Q4G_HC=1` | Flat; `tests/hc_bench.sh` matched libr4d byte for byte | A check, not a speed form: it proved the rows | `3c1eae9` |
| HC2, hc kernel A and the up-mix as one grid at 1-7 rows | `Q4G_HC=3` | +0.4 % (on B1 and B2-W) | Faster at 1-4 rows, slower at 7; HC1 is simpler and nearly as fast | `3c1eae9` |
| HC2f8, the one grid up to 8 rows | `Q4G_HC=3 Q4G_HC_FMAX=8` | +0.4 %, slower at 8 rows | As HC2 | `3c1eae9` |
| Prompt batches of 4096 tokens | serve setting | Out of memory at boot | 3072 was tried on 19 Dec (below) and is slower | settings only |

## The 14 Dec drafter round (on the release 37133fd; builds 6f32943 and earlier on the drafter branch)

Served on the test host with the release default switches, MTP depth 1 unless the row says otherwise, measured with
`tools/drafter/accept/accept_sweep.sh` against plain depth 1 (R) on the same build. Geomean of the code, prose,
tool-call and long prompts; text compared with R's, 18 outputs a config. The run sheet is
`tools/drafter/RUNBOOK.md`, the plan behind it `tools/drafter/DRAFT-COST-PLAN.md`.

| Idea | Switch (env) or setting | Result | Why dropped | Code |
|---|---|---|---|---|
| D1, the draft pass routes to fewer experts | `Q4G_DRAFT_TOPK=6`, `4` | 87.42 and 90.26 against R's 90.49 (round 2) | No gain. Round 1 crashed in `moe_gather` (the routing rows were not contiguous); fixed in `6ace7ca` | `73df59c`, `6ace7ca` |
| MTP depth 2 and 3 | `num-speculative-tokens: 2`, `3` (i8m4 build) | 81.2 and 86.4 against depth 1's 90.7 on the same build; text changed in 9 and 8 of 18 | Slower, and the output differs from depth 1 | settings only |
| Int8 expert passes of 4 token rows for depth 2 and 3 | `Q4G_I8_QUAD=1` (i8m4 build, `-DQ4G_I8_MAXM=4`) | 87.6 and 89.8 at depth 2 and 3 | Still below depth 1, and depth 2-3 change the text | `d95e75c` |
| D6, history lookup in place of the head's one draft | `draft-suffix: on`, `draft-suffix-max: 1` | The same text as depth 1, no gain | No gain | settings only |
| History lookup, up to 4 drafts | `draft-suffix-max: 4` | Slower; all 18 outputs changed | Slower, and it verifies more rows | settings only |
| Draft-head re-encodings h2c, h2s, hx | converter variants (shared folder `coder-builds/g7-drafter`) | Not served | Each needs a second full copy of the pack (about 57 GiB); not run | not in this repo |

Kernel time a step at depth 0, 1, 2 and 3 (round 1, `trace_diff.py`): 13.6, 17.6, 22.9 and 26.2 ms. The step from
depth 0 to 1 was mostly the dense rows (+1.55 ms) and the int8 expert rows (+1.48 ms) taking a second row.

## The 17 Dec round (G10; branch g10-stack, built on the release 2.10.1 plugins)

Served three boots a form, interleaved, on the default Flash-Next Coder config (MTP depth 1, int8 KV, two slots);
every one of the 15 boots gave the same text as the 2.10.1 `Q4G_HC=2` reference (8 of 8 requests). Control:
`Q4G_I8_UNI=1`, now the default, at 18.61 ms a step (18.57, 18.61, 18.61); UNI off was 18.66 (the first boot, 21.38,
was a warm-up outlier). Gaps under 0.1 ms are inside the boot-to-boot spread. Results are in `build/g10/run2/`
(`ref-r*-*.json`, `wavebench.txt`).

| Idea | Switch (env) | Result against UNI at 18.61 ms a step | Why dropped | Code |
|---|---|---|---|---|
| G10.unip, expert weight base pointer held in scalar registers (Radiance's `uniform()`) | `Q4G_I8_UNI=1 Q4G_I8_UNIP=1` | 18.56 ms (18.57, 18.56, 18.56), 0.3 % faster, inside the spread; VGPRs 1-2 lower, SGPRs about 2 higher, no spills | Too small to measure; stays off. Safe to turn on, but not a win to claim | `82866d8` |
| G10.waves10, gate_up int8 kernels pinned to 10 waves a SIMD | `Q4G_I8_UNI=1 Q4G_I8_WAVES=10` | 18.56 ms (18.56, 18.56, 18.49), level; the big form (162 to 144 VGPRs) spills 13 slots, small forms unchanged | No gain, and it spills on the big form | `82866d8` |
| G10.waves12, the same pinned to 12 waves | `Q4G_I8_UNI=1 Q4G_I8_WAVES=12` | 18.62 ms (18.62, 18.63, 18.57), level; big form 120 VGPRs with 57-61 spill slots | No gain, and heavy spills; 14 (96 VGPRs, 105-111 spills) was compiled but not served | `82866d8` |
| G10.w64, expert kernels built for wave64 (whole file, `-mwavefrontsize64 -DQ4G_W64_BENCH`) | bench only: `tests/moe_bench_w64.sh`, `tests/moe_bench_w64_ab.sh` | Kernel bench, 5 types by 5 shapes, 3 rounds: outputs byte-identical to wave32, geomean 0.9975 of wave32, single shapes 0.88-1.10; not served | Flat overall, mixed per shape, and it needs a wave64 build of the whole plugin: a per-function wave64 kernel fails because the always-inline helpers require wavefrontsize32 (`build/g10/run/w64-attempt.patch`) | `82866d8` |

## The 17-18 Dec attention, gap and chaining round (on the 2.10.1 plugins)

Served on the default Flash-Next Coder config of the day (MTP depth 1, int8 KV, two slots, `Q4G_HC=2`), greedy, three
interleaved boots a form; text compared byte for byte on 10 requests (four short prompts twice, a long prompt twice)
and on 7 prompts of 744 to 3,351 tokens. Control: 18.77 ms a step at depth 1 (median of 3 boots), 133.1 tok/s total
with 2 requests. Scripts: `tools/attn/`.

What the kernel trace measured (`rocprofv3 --kernel-trace`, depth 1, about 2 % tracing cost): 18.5 ms a step with
about 1.0 ms idle between kernels, of which about 790 µs is 3.5 µs gaps beside Radiance's own unchained q6_K and q5_K
dense rows and about 550 µs the hand-off between steps. Against the card's 640 GB/s, a step moves its bytes at about
46-49 % of peak (a floor of about 9.5-10.4 ms at 85-90 %); the logits head runs at about 77 %, the draft head at
about 95 % and the dense rows at 51-64 %.

| Idea | Switch (env) | Result | Why dropped | Code |
|---|---|---|---|---|
| Verify rows below the sparse-attention bound issued as one-row queries, so each row's sums depend only on its own position (meant to make depth 2 give depth 1's text) | `Q4G_ATTN_ROWS=1` | Depth 1: 18.79 ms a step, level; the 10 requests unchanged, but 3 of the 7 length prompts (744-1,799 tokens) changed. Depth 2 with it matched depth 1 on 5 of 10 and 1 of 7 | It does not make depth 2 match depth 1 (the text still differs below 1,024 tokens and past 2,051), and at depth 1 it changes short-context text | `patches/attn-rows-switch.patch` |
| Radiance's own q6_K and q5_K dense decode rows chained | `RADIANCE_DS41_CHAIN=1` (a Radiance switch) | Text identical (10 of 10, 7 of 7); 18.50 against 18.52 ms a step, 2 requests 132.0 against 133.3 tok/s (medians of 3 boots). The trace showed the gaps gone, but the chained calls ran 6-9 % slower | No gain | settings only; `tools/attn/run6` |

## The 18 Dec round (row scaling and drafting; v0.1.1's build fd5831c)

Built on main `78696ef` with the 2.10.1 plugins; served on the default config of the day (MTP depth 1, two slots,
the i8m4 build), the card to itself. Control: 18.38 ms a step greedy at depth 1 (one boot), 23.96 ms at depth 2;
sampled requests (temperature 1.0, top_p 0.95, top_k 20, fixed seeds) 91.6 tok/s at one request and 123-127 tok/s
total at two, 66 % of drafts accepted. Kernel benches with `tests/gemv_so_bench.cpp`, which times a built plugin's
dense row (or Radiance's) without recompiling the kernels. Every same-bits form kept its checksums or text. Scripts:
`tools/rows/`; results in `build/rows/run/` on the test host.

What the round measured: the dense decode rows are compute-bound per token row, not bound by memory. Each extra token
row adds about 12-16 µs on a 21 MB weight (the step from 2 to 3 rows about +25 %), because every weight value takes a
separate multiply and add per row (`-ffp-contract=off`, which keeps llama.cpp's rounding) and the compiler pairs none
of them (no `v_dual` or packed ops in the dense kernel). MTP depth 2 costs 5.1 ms a step more than depth 1: dense rows
+2.3 ms for the same bytes, the int8 expert rows +1.9 ms, the second draft +0.5 ms. Two requests at depth 2 make 6 token
rows, over the i8m4 build's int8 cap of 4, so the experts fall to the exact kernels (about 22 ms a step against 6.9 ms).

Kept: draft coupling (`draft-coupling: on`, `fd5831c`). The architecture plugin had refused Radiance's coupling over a
GGUF output layer; with `Q4G_DRAFT_RERANK=1` the head's reranked top 8 is what the coupled proposal reads. Sampled:
acceptance 66 % to 76-79 %, one request 91.6 to 97.3 tok/s, two 123-127 to 130-136 tok/s, the same time a step; greedy
text identical (10 of 10, 7 of 7).

| Idea | Switch (env) or setting | Result | Why dropped | Code |
|---|---|---|---|---|
| One weight row a wave at 3+ token rows | `Q4G_GV_RPW=1` | Kernel bench 3-35 % slower, same bits | Slower | `fd5831c` |
| Rows a wave chosen by token rows: 2 at 2 rows, 4 at 3+ | `Q4G_GV_RPW_M2=2`, `Q4G_GV_RPW_M3=4` | Kernel bench slower at 2 rows for every type but iq4_xs (+8 %); 4 a wave slower at 3-4 rows, about 5 % faster at 6; same bits | The built-in rule is best overall | `fd5831c` |
| The plugin serves the q5_K and q6_K dense decode rows (a copy of Radiance's, chained) | `Q4G_GV_K56=1` | Text identical (10 of 10, 7 of 7); 18.75 against 18.38 ms a step at depth 1, 24.45 against 23.96 at depth 2 (one boot each). Kernel bench, q6_K 10240x2560: 44.2 against Radiance's 42.9 µs at 1 row, 56.3 against 55.0 at 2 | Slower: the copy uses 80 VGPRs against 72, and chained calls run 6-9 % slower | `fd5831c` |
| Fused multiply-add in the dense rows (sizing only) | `-DQ4G_FMA` build (`tests/build_variants.sh fma`) | Kernel bench 1-5 % faster a call at 1-2 token rows, about 10 % at 3; about 0.3 ms a step | Changes the bits (out under the no-accuracy-loss rule), and small | `fd5831c` |
| MTP depth 2, sampled | `num-speculative-tokens: 2` | 87.0 tok/s at one request (52 % of drafts accepted), 92-94 total at two | Slower than depth 1, and the text differs from depth 1 | settings only |
| MTP depth 2 with draft coupling, adaptive depth, or coupling with block verify | `draft-coupling: on`, `draft-depth: adaptive`, `draft-verify: block` | 94-96.5 tok/s at one request (62-63 %), 94-99 total at two | Below coupled depth 1 (97.3 and 130-136) | settings only |
| MTP depth 3, adaptive depth | `num-speculative-tokens: 3`, `draft-depth: adaptive` | 97.6 tok/s at one request (59 %), 92-93 total at two | Level with coupled depth 1 at one request, far below at two | settings only |
| Int8 experts up to 16 token rows, for two requests at depth 2 | i8m16 build (`-DQ4G_I8_MAXM=16 -DQ4G_HC_MAXM=16`), `Q4G_I8_ROWS=16` | Two requests at depth 2: 44 to 33.9 ms a step; coupled, 124-128 tok/s sampled and 133-136 greedy, against coupled depth 1's 130-136 and 134-137 | Only ties depth 1 greedy and loses sampled; depth 2 changes the text | settings and build only |

## The 19-20 Dec lever sitting (Radiance 2.10.1, plugins `fd5831c`, `-DQ4G_I8 -DQ4G_I8_MAXM=4`)

Reference for this sitting: v0.1.1's default config with the larger prefix cache and `reasoning-effort: low`, depth 1,
a 700-token greedy decode at 18.3-18.6 ms a step (363 steps, 1.93 tokens a step, accepted 336/363), conc 2 about 135
tok/s. Text gates: the 300-token greedy hash `20184dd7630e39e1` and the 600-token `d8754f73b343d67c`. Every A/B below
is interleaved rounds with the arms rotated, from one build for the arms that compare (a plain rebuild of the same
source ran 0.15 ms a step slower than the served `.so` with no switch on, so never compare across builds). The raw
numbers are in a ledger on the test host, under the lever names given. No kernel or plugin change here was kept.

Kept, both settings in v0.1.2's default config: the scheduler keys' removal (first row), and the larger host-RAM prefix
cache (`prefix-cache-mib: 7168`, `prefix-cache-ttl: 0`, `checkpoint-slots: 30`;
[CONCURRENCY.md](../CONCURRENCY.md#the-elastic-kv-pool-two-full-length-requests) has its figures).

| Idea | Switch / how | Result | Why dropped | Code |
|---|---|---|---|---|
| Scheduler keys (busy-prefill-chunk 1024, prefill-interleave auto:0.25, prefill-room-gate, preempt-wait-ms 30000) in the Flash-Next Coder YAML | the four YAML keys | A 50K-token prompt landing 3 s into a 600-token decode, 4 rounds: 16.8 chunks/s with the keys, 31.9 without; p99 gap 476 against 227 ms; longest gap 548 against 732 ms | Worse than the defaults on this model. **Kept: removed from the default config in v0.1.2** (Patrick, 19 Dec) | ledger `g2-sched` |
| Verify attention as one-row queries | `Q4G_ATTN_ROWS=1` | Two rounds looked 2 ms faster at 128K and 249K; 6 interleaved rounds: 128K 24.95 against 24.98 ms, 249K 30.78 against 30.77; text identical, 300-token hash identical in 12 boots | Noise: the first boot of each arm ran 0.7-1.2 ms slow | ledger `g3-rows` |
| Host pool page-locked in the harness | `prlimit` memlock raised for the test shell (it capped at 4.9 GiB so the 9.15 GiB pool was half locked) | 5 rounds: 18.77 locked against 18.55 capped, 1K context 18.96 against 18.98, 128K 25.49 against 24.95; inside the spread | No effect, so earlier lever numbers are not distorted by the cap | ledger `g4-pin` |
| Needle test through the host tier | `build/levers/needle.py` | Message hashes identical after eviction from VRAM and reload from the host tier (98K `c8a6a3c159c2`, 248K `82e72df63a09`; 96K of 98K tokens from cache) | A correctness gate that passed, not a lever | not in the ledger |
| The 600-token gate and "text drift" | `texthash600.py`; repeated and streamed requests | 600-token hash `d8754f73b343d67c` in all 10 pin boots; non-streamed and streamed repeats gave one hash each; the varying context-run hashes were prompts built from repo files that grew (fix: freeze the document). 90+60+16 repeat runs: no divergence. One unexplained case: two different 600-token streams back to back after another request, 1 of about 15 boots | Not reproduced; the 300-token gate is too short to see run-to-run differences, so run both gates in a fresh boot and treat a differing long stream as unproven, not failed | ledger `g4-drift`, `g6-drift` |
| Lever 6, VOPD pairing in the plugin (post-link patcher) | patcher rewrites mul+add pairs into `v_dual` in the linked `.so` | Bit-exact; 6 rounds: 18.290 (served) against 18.315 (patched) ms a step, paired +0.015; conc 2 137.8 against 137.5; text gates identical | No gain: the dense rows are not limited by VALU issue slots, so the 0.5-1.5 ms estimate does not hold. The patched `.so` is not served | `patches/vopd-postlink-patcher.py`, `patches/vopd-census.py`; ledger `g5-vopd` |
| R3, the plugin built with Radiance's repeatable VOPD compiler setting | `-DRAD_HIP_VOPD_REPEATABLE=ON` (no source change; worktree at `fd5831c`) | 1,095,549 `v_dual` against 0 in the served `.so`; bits unchanged; 4 rounds V minus S -0.01 -0.04 -0.07 -0.08 (median -0.055 ms, 0.3 %); conc 2 135.9 against 134.6; gates and acceptance identical | Inside the noise; not served. The SDK compiler may not pair repeatably, so a served build would also need that check | ledger `r3-vopd` |
| stew675 RDNA4 launch tricks: one-block grid pad, pre-wait L2 touch, int8 grid cap 248 | `Q4G_GRID_PAD=8`, `Q4G_PF_SELF=1`, `Q4G_I8_GRID=248` | 4 rounds, 5 arms, w4 ms a step: control 18.26, pad 18.28, L2 touch 18.35 (+0.075), grid 18.28, all three 18.335 (+0.08); conc 2 135.4-136.6; text gate identical in all 20 boots, 336/363 | No gain. The stall is real in a microbench (+9 µs at exactly 1280 and 1536 blocks) but chained serving hides it. Long-context A/B not run (no arm earned it) | `patches/dec19-launch-and-lds-switches.patch`; ledger `g7-stew` |
| stew675 GDN verify-step launch folds | none | Not written | Not applicable: Radiance runs GDN as one launch | |
| Verify attention profile (traced, depth 1 against depth 0, frozen document at 1K / 32K / 128K / 246K) | `rocprofv3` kernel traces | ms a step d1 18.81 / 22.22 / 25.54 / 29.55, d0 15.09 / 16.5 / 17.61 / 19.39; the attention kernels cost the same at both depths (+0.14 ms on the critical path at 246K); the extra is in the `gg_i8` expert kernels, +6.2 ms a step at 246K and +1.9 ms at 1K | Not a lever: it located the cost. Verify attention is not it | ledger `g8-vattn` |
| Expert kernel slowdown with context: does the KV scan evict expert weights from cache or TLB | `moe_bench` with `EXPERT_DECOY_MB` and `EXPERT_FIXED` (a scan of n MB before every launch) | iq2_s 1280x2560, 2 rows, 20 experts: after 0.25 / 1 / 4 / 6 GB scans the kernel moved +0.1..+4.9 / -2.3..+2.0 / -1.0 / +0.3 µs on 67-72 µs alone | Eviction refuted (at most 0.4 ms a step of the 6.2). The bench keeps every expert in VRAM, so it could not show the likely cause, experts read from host RAM: see "Why decode slows with context" below | `patches/dec19-moe-bench-decoy.patch`; ledger `g11-expert-ctx` and its correction |
| R1, kernel arguments in host memory (ReBAR off): skip the post-wait scalar flush on dense rows | `Q4G_WAITVEC=1` | Microbench: dependent tiny kernels 2.9 µs with or without the flush, `HIP_FORCE_DEV_KERNARG` 0 or 1 alike; a refetch after the flush costs 0.85 µs a kernel. 4 rounds against control (control drifted 18.26 to 18.43): W 18.365, S 18.39; W minus control +0.08 -0.02 -0.07 -0.06 | Noise (median -0.04); text and acceptance identical; no `chain_scalar_audit` in this tree, so not safe-audited either | `patches/dec19-launch-and-lds-switches.patch`; ledger `r1-kernarg` |
| R2, `rad-tune` on Flash-Next Coder's shapes | tuned file in a scratch home | 23 shapes, all on Radiance's own GEMMs (bf16 m16 and m64, lm-head w2a8, rowtopk), none of the plugin's kernels; 18.375 against 18.39 ms | Rejected: the tuned file changes the text (300-token `3b719cc1dbe8efe0`, 600-token `50f5372dcc8b54aa`, accepted 333/366) because it picks split-K widths, and gains nothing | ledger `r2-radtune` |
| R4, lossless repack of the hc weights (exponent window) | standalone ceiling test only | Exponent entropy 2.7-3.3 bits of 8; the hc tensors 1.292 GB, ideal 0.876 GB. A 13.33-bit form (8-bit sign and mantissa plane plus a 5-bit exponent window, no escapes): hc_down shape 14.42 to 13.78 µs (-4 %), hc_up shape 14.36 to 12.18 µs (-15 %), about 0.27 ms a step (1.5 %) at best | Not built: a per-tensor window misses 0.85 % of values and 1.6 % of 64-value groups spread over 32 exponents, so it needs an escape path, a second 0.88 GB copy of the hc tensors out of KV capacity, and new read_aw and up_mix kernels. Reopen only if the engine can lay the hc weights out at load | `patches/hc-exponent-repack-ceiling.hip`; ledger `r4-hcrepack` |
| R5, per-shape dense forms (rows a wave) | bench `gemv_so_bench` on the served `.so`; then `Q4G_GV_RPW_M2_IQ4XS=1` | Bench: only iq4_xs at 2 rows with 2 weight rows a wave wins (-1.69 / -3.57 / -4.36 µs at N 6144 / 10240 / 12288, about 0.09 ms a step); everything else under 0.7 µs; W4 never. Served, 4 rounds, same build: switch on minus off +0.17 +0.04 +0.09 +0.05 (median +0.07 ms); text and acceptance identical in 12 boots | Slower in the chain than in the bench. Not served | `patches/dec19-launch-and-lds-switches.patch`; ledger `r5-pershape`, `r5-iq4xs-rpw2` |
| R6, activation-stage LDS caps the waves | `Q4G_LDS_PAD` probe; `Q4G_XBF16=1` (bf16 staging, widened on read) | Occupancy by LDS is real: iq4_xs N=10240 at 2 rows 47.7 / 51.9 / 59.2 / 76.4 µs at +0 / 8 / 16 / 32 KB. The bf16 form gives the same bits (36 checksums) but is slower where it matters (48.19 to 54.31 µs at N=10240, 31.85 to 38.19 at N=6144) | Slower; not served | `patches/dec19-launch-and-lds-switches.patch`; ledger `r6-lds` |

The same two days also settled these. Served figures are medians of interleaved boots, and text was byte-identical
unless the row says otherwise:

| Idea | Switch / how | Result | Why dropped |
|---|---|---|---|
| The busiest experts kept on the card | `expert-profile` from measured decode counts; the same plus `expert-pin-top 0.6` | 18.22 and 18.22 against 18.21 ms a step | No gain on short prompts, where nearly every expert is on the card already. Not tested at long context |
| Radiance's weight prefetch on one card (it is gated to two) | one-line patch lifting the gate (`Q4G_PF1=1`), not kept | 18.48 against 18.21 ms | Slower |
| Radiance's q6_K and q5_K rows chained, traced | `RADIANCE_DS41_CHAIN=1` | The gaps go, the rows get longer by as much; 18.76 ms both ways | The gap is waiting for the previous result, not launch cost |
| Draft head over a shortlist of token ids | sized from 2,990 greedy tokens | Ids under 24,576 cover 88.6 % of tokens, under 98,304 99.93 %. The larger list would save about 0.17 ms (0.9 %) | Not built: it needs a new draft-head row and a fallback |
| Two weight rows a wave on the q6_K head | `Q4G_GV_K56=1 Q4G_GV_RPW_M2=2` | The head alone 782 against 852 µs; served 18.91 (K56 alone 18.48) against 18.22 ms | Slower overall |
| A screen before the full verify head | sized only | At most 0.65 ms, all of it bytes | No exact bound on the skipped rows, so the text could change |
| Recurrent-state copies on rejected steps; faster MTP block | traced | 0.04 ms or less; the block's own kernels about 0.25 ms | Too small |
| Decode rows' experts in a pass of their own in mixed steps | `Q4G_MOE_MIXED_SPLIT=1` | With a 30K-token prompt landing beside a decode: 18.52 against 18.29 s. The decoding request's text varies from run to run either way | No gain |
| Prompt batches of 3072 tokens | `max-num-batched-tokens: 3072`, `checkpoint-interval: 3072` | 16K prompt 5.7 against 4.8 s, 32K 9.9 against 9.6, 64K 19.5 against 19.1; the text changes | Slower |
| Row blocks of the prompt expert GEMM | 2 or 4 tiles a block instead of 3 | 2 tiles 3-4 % slower, 4 tiles 1-2 % slower. That kernel is 52 % of prefill time | 3 is best |
| Three and four requests at once | i8m16 build, four slots | 158-160 tok/s in total at four, against 128-142 at two ([CONCURRENCY.md](../CONCURRENCY.md#three-and-four-requests-19-dec-2026)) | Small gain, half the context |
| `Q4G_I8_UNIP=1` again | | 18.23 against 18.17 ms | No gain |
| Retraining the MTP head on Flash-Next Coder | sized only | Guess: 3-8 points of acceptance (2-5 %). 8M tokens of hidden states are about 40 GB | Not started: it needs a training setup |

What the sitting shows: nothing in the launch path, the compiler setting or the dense forms is worth serving; the
candidates that looked 0.1-0.3 ms better in a bench came out level or slower in the chain, or were not built.

### Why decode slows with context

The likely cause is **experts read from host RAM over PCIe 3.0**: the KV pool lends up to 3,564 expert slots
to the weights and takes them back as a request's KV grows, and the displaced experts are then in the host pool. The
depth-1 and depth-0 traces of `g8-vattn`, re-read launch by launch (about 95 `gg_i8` launches a step; own time is the
time after every earlier-started kernel has ended):

| Context | Experts off the card (estimate) | Own time, median | Launches over 120 µs, depth 1 | Same, depth 0 | Step, depth 1 |
|---|---|---|---|---|---|
| 1K | 0 % | 41 µs | 0.3 a step, 0.06 ms | 0.2, 0.03 ms | 18.81 ms |
| 32K | 0 % | 43 µs | 4.0 a step, 0.97 ms | 2.1, 0.43 ms | 22.22 ms |
| 128K | 4.8 % | 45 µs | 12.7 a step, 4.11 ms | 5.2, 1.26 ms | 25.54 ms |
| 246K | 11.0 % | 49 µs | 21.8 a step, 7.75 ms | 9.3, 2.40 ms | 29.55 ms |

- The typical launch barely changes; the slow tail carries about all of the growth in expert time (3.90 to 11.52 ms a
  step at depth 1). One 2.09 MB expert takes about 0.18 ms over the link (11.9 GB/s measured).
- An earlier test points the same way at short context: after two 246K sessions, short requests ran 21-23 ms a step
  while the finished sessions' KV stayed on the card, and 18.3 ms with `prefix-cache-ttl: 10`, which released it.
- Not proven: `radiance_fleet_host_read_bytes` reads 0 at every sample, so host reads have not been counted. The
  off-card share is arithmetic from the boot log's slot counts, and it does not explain the tail at 32K.
- Ceiling if the whole tail went away: about 35 % more tok/s at 246K and 19 % at 128K. Only part is reachable, since
  the KV needs the room.
- Left untested: expert placement (`expert-profile`, `expert-pin-top`) at 128K and 246K. The 19 Dec run used only short
  prompts, where nearly every expert fits on the card.

## Earlier write-offs

| Idea | Result | Why dropped | Code |
|---|---|---|---|
| B11, smaller MTP drafter (the head's 512 routed experts re-encoded) | Not run; expected about 0.2 % [guess] | Patrick kept the current drafter (13 Dec) | `d62de23`, `93cbfb2` (`tools/g7`); shared folder `coder-builds/g7-drafter` |
| DFlash2 drafter, 3 and 7 tokens | 55.9 and 33.1 tok/s (12 Dec, unchained), well below MTP | Patrick stays with MTP (13 Dec). The tap fix (layer output averaged over the hc streams) was written but never run | `patches/dflash2-tap-mean.patch` (applies at b4fdbf7, `RADIANCE_DF2_TAP=mean`) |
| B12, adaptive MTP depth | Not run. Radiance 2.9.0 has it as settings; `draft-depth: adaptive` does nothing adaptive at temperature 0, and `draft-window: adaptive` could only choose depth 0 or 1 | Depth 2-3 and depth 0 both change the text against the depth-1 reference; likely gain 0 on code and tool, 0-3 % on prose [guess] | settings only; shared folder `coder-builds/g8-adaptive/README.md` |
| MTP depth 2 and 3 | 66.0 and 65.2 tok/s unchained against 82.5 at depth 1; 81.7 and 80.8 with the int8 cap at 4 | Slower, and the output differs from depth 1 | settings only |
| int8 token cap 4 | Built, not served: depth 2 and 3 only tie depth 1 | No gain; out under the no-accuracy-loss rule | |
| Fused MoE step B (one quantise a token, SwiGLU in the gate_up epilogue) | Bit-identical, about 1 % slower unchained; tested again 12 Dec | Not kept (run R5 dropped) | `patches/moe-fuse-0001-step-B.patch` (`Q4G_MOE_FUSE=b`), then `patches/moe-fuse-0003-step-B-fixes.patch`, without which it doesn't load in a server (step B alone, without step A) |
| Fused MoE step A (shared expert folded into the routed launches) | Runs the shared expert in int8 | Failed the accuracy gate | `patches/moe-fuse-0002-step-A.patch` (needs step B) |
| Occupancy hint for the fused kernels | Spilled the step B kernels to scratch in the cloud compile | Not worth a run | `-DQ4G_I8F_WAVES=1` in step B's patch |
| Software-pipelined row loads on the exact kernel (Q4G_PIPE) | Slower | Register pressure | earlier work, not kept |
| Expert kernel grid cap 256 to 1024 or 4096 | No change, or slower | No gain | earlier work, not kept |
| Spill fix by volatile kernarg reload | 20 % slower | Rejected | earlier work, not kept |
| Spill fix by a per-item record | Spills halved, no speed change | Dropped as a build of its own; 0002 only if the SDK compiler shows spills in `gg_i8_kernel` | `patches/spill-0001-gemv-per-item-record.patch`, `patches/spill-0002-i8-per-item-record.patch` |
| LDS swizzle | Not built | Cannot raise resident rows at these shapes | |
| Regroup fusion (first try) | Sized at 0.4-1.5 % of a step | Dropped as small; came back as B5, which lost (above) | `3943529` |
| Chained matrix-core (wmma) prefill kernels | Not built | Prefill kernels never launch at chain heights | |
| 20 GiB host pool | Prompts 10-20 % slower | Pool set back to 4 GiB (8 GiB since 16 Dec, for two full-length requests) | settings only |
| Host pool A/B for a longer context (run R4) | Not run | The context stays at 262,144 (Patrick, 13 Dec) | |
| Prefill profile, chained (run R6) | Not run then; done on 19 Dec (below) | | |
| Resizable BAR | Not possible | The BAR stays at 256 MiB on this host | |
| int8 activations on dense rows, int8 matrix cores for prefill, expert kernels that reorder sums | Not tried | Out under the no-accuracy-loss rule (output must stay byte-identical) | |

## Tests that couldn't measure

| Test | Result | What it means | Where |
|---|---|---|---|
| Cache counters on the expert and dense benches (T2 of `tools/g9/CACHE.md`, 13 Dec) under `rocprofv3 --pmc` in `radiance-sdk:2.9.0` on gfx1201 | `FETCH_SIZE`, `GL2C_HIT`, `GL2C_MISS`, `GL2C_EA_WRREQ` and `GL2C_EA_WRREQ_64B` read zero on every dispatch; `WRITE_SIZE` isn't offered | These counters can't size cache traffic on this card with this profiler, so bytes fetched and L2 hits stay unmeasured | `tools/g9/CACHE.md` T2 |

## Earlier write-ups

`history/` keeps documents as they stood when later ones replaced them: the repository's README of 13 Dec 2026
(every check, A/B and audit note of the build up to then) and of 17 Dec 2026 (the v0.1.0 README, whose results
section compared the 13-16 Dec runs), the roadmap of 12 Dec 2026, the release notes of 13-15 Dec 2026
(`RELEASE-2026-12-15.md`, before the per-version notes in `docs/releases/`) and the steps that filled the 14 Dec
release's numbers (`FILL-G12-2026-12-14.md`).

## Adding an entry

One row for each idea: what it was, its switch, the measured result against the reference of the day (say which),
why it was dropped, and where the code lives. Copy the code into `patches/` when it isn't on a
published branch (a patch, or the script or bench itself).
