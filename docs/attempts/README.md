# Tried and dropped: tests and code attempts on the Coder

A record of the speedup ideas that were tried, or written and then set aside, so they aren't tried again by
accident. Every result is for Qwen3.8 Flash-Next Coder on one R9700, Radiance 2.9.0, dev at `b4fdbf7`, served at
MTP depth 1 with forced chaining (`RADIANCE_AQL_HOST_CHAIN=1`) and `Q4G_I8=1`, unless the entry says otherwise.

**Reference (H0, 13 Dec 2026):** `build/ab-i8` (b4fdbf7), code 89.9 / prose 81.1 / tool 87.3 / long 77.1 tok/s,
**geomean 86.03**, about 20.2-21.4 ms a step, round spread 0.13 % (3 rounds resolve about 0.29 %). Every
change has to match H0's depth-1 output byte for byte. The keep rule (Patrick, 13 Dec) has no minimum gain: a switch
is kept when its kernel bench is faster beyond that bench's own spread and ms a step is not slower than H0 beyond
H0's spread. With no kernel bench, ms a step must drop beyond the spread.

Kept, so not listed here: B1 (three down rows a wave, `Q4G_I8_TRI`, 86.61, +0.7 %), B2-W (gate_up row loads issued
together, `Q4G_I8_WIDE`, 86.32, +0.3 %), B19.h3 (gate_up activations held in registers, `Q4G_I8_HOLD=3`, 91.40,
+5.0 %) and HC1 (the plugin's hc rows with the prologue loaded up front, `Q4G_HC=2`, 88.21, +1.5 %). B19.h3 and HC1
were measured on top of B1 and B2-W; all four together are the 14 Dec release default (`docs/RELEASE.md`). The
final config adds G7, drafter rescoring (`Q4G_DRAFT_RERANK=1`): 1.856 tokens a step against 1.749, acceptance 85.4 %
against 74.7 %, the same text (14 Dec, the drafter round below).

Where things live: switch commits are on the `g9-stack` branch (hashes below), each behind a runtime switch that is
off by default. Patches that never reached a branch are copied into `patches/` here. The cloud write-ups named in
the last column sit in the project's shared folder, not in this repo.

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
| B9, host pool and VRAM placement | serve options only (expert stats and profile, vision tower to RAM, smaller pool) | Not run | Dropped untested by Patrick; placement is Radiance's, so no plugin patch was written | shared folder `coder-builds/g5-placement/README.md` |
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
| B14.r3, dense iq4_nl rows three a wave | `Q4G_GV_ROWS=3` | Kernel bench slower; not served | Slower (B14.r2, two a wave, is still open) | `g9-stack` |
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
| Prompt batches of 4096 tokens | serve setting | Out of memory at boot | 3072 untried; a serve setting | settings only |

## The 14 Dec drafter round (on the release 37133fd; builds 6f32943 and earlier on the drafter branch)

Served on llama with the release default switches, MTP depth 1 unless the row says otherwise, measured with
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

Served three boots a form, interleaved, on the default Coder config (MTP depth 1, int8 KV, two slots); every one of the
15 boots gave the same text as the 2.10.1 `Q4G_HC=2` reference (8 of 8 requests). Control: `Q4G_I8_UNI=1`, now the default,
at 18.61 ms a step (18.57, 18.61, 18.61); UNI off was 18.66 (the first boot, 21.38, was a warm-up outlier). Gaps under
0.1 ms are inside the boot-to-boot spread. Results are in `build/g10/run2/` (`ref-r*-*.json`, `wavebench.txt`).

| Idea | Switch (env) | Result against UNI at 18.61 ms a step | Why dropped | Code |
|---|---|---|---|---|
| G10.unip, expert weight base pointer held in scalar registers (Radiance's `uniform()`) | `Q4G_I8_UNI=1 Q4G_I8_UNIP=1` | 18.56 ms (18.57, 18.56, 18.56), 0.3 % faster, inside the spread; VGPRs 1-2 lower, SGPRs about 2 higher, no spills | Too small to measure; stays off. Safe to turn on, but not a win to claim | `5e1826b` |
| G10.waves10, gate_up int8 kernels pinned to 10 waves a SIMD | `Q4G_I8_UNI=1 Q4G_I8_WAVES=10` | 18.56 ms (18.56, 18.56, 18.49), level; the big form (162 to 144 VGPRs) spills 13 slots, small forms unchanged | No gain, and it spills on the big form | `5e1826b` |
| G10.waves12, the same pinned to 12 waves | `Q4G_I8_UNI=1 Q4G_I8_WAVES=12` | 18.62 ms (18.62, 18.63, 18.57), level; big form 120 VGPRs with 57-61 spill slots | No gain, and heavy spills; 14 (96 VGPRs, 105-111 spills) was compiled but not served | `5e1826b` |
| G10.w64, expert kernels built for wave64 (whole file, `-mwavefrontsize64 -DQ4G_W64_BENCH`) | bench only: `tests/moe_bench_w64.sh`, `tests/moe_bench_w64_ab.sh` | Kernel bench, 5 types by 5 shapes, 3 rounds: outputs byte-identical to wave32, geomean 0.9975 of wave32, single shapes 0.88-1.10; not served | Flat overall, mixed per shape, and it needs a wave64 build of the whole plugin: a per-function wave64 kernel fails because the always-inline helpers require wavefrontsize32 (`build/g10/run/w64-attempt.patch`) | `5e1826b` |

## Earlier write-offs

| Idea | Result | Why dropped | Code |
|---|---|---|---|
| B11, smaller MTP drafter (the head's 512 routed experts re-encoded) | Not run; expected about 0.2 % [guess] | Patrick kept the current drafter (13 Dec) | `d62de23`, `93cbfb2` (`tools/g7`); shared folder `coder-builds/g7-drafter` |
| DFlash2 drafter, 3 and 7 tokens | 55.9 and 33.1 tok/s (12 Dec, unchained), well below MTP | Patrick stays with MTP (13 Dec). The tap fix (layer output averaged over the hc streams) was written but never run | `patches/dflash2-tap-mean.patch` (applies at b4fdbf7, `RADIANCE_DF2_TAP=mean`) |
| B12, adaptive MTP depth | Not run. Radiance 2.9.0 has it as settings; `draft-depth: adaptive` does nothing adaptive at temperature 0, and `draft-window: adaptive` could only choose depth 0 or 1 | Depth 2-3 and depth 0 both change the text against the depth-1 reference; likely gain 0 on code and tool, 0-3 % on prose [guess] | settings only; shared folder `coder-builds/g8-adaptive/README.md` |
| MTP depth 2 and 3 | 66.0 and 65.2 tok/s unchained against 82.5 at depth 1; 81.7 and 80.8 with the int8 cap at 4 | Slower, and the output differs from depth 1 | settings only |
| int8 token cap 4 | Built, not served: depth 2 and 3 only tie depth 1 | No gain; out under the no-accuracy-loss rule | |
| Fused MoE step B (one quantise a token, SwiGLU in the gate_up epilogue) | Bit-identical, about 1 % slower unchained; tested again 12 Dec | Not kept (run R5 dropped) | `patches/moe-fuse-0001-step-B.patch` (`Q4G_MOE_FUSE=b`) |
| Fused MoE step A (shared expert folded into the routed launches) | Runs the shared expert in int8 | Failed the accuracy gate | `patches/moe-fuse-0002-step-A.patch` (needs step B) |
| Occupancy hint for the fused kernels | Spilled the step B kernels to scratch in the cloud compile | Not worth a run | `-DQ4G_I8F_WAVES=1` in step B's patch |
| Software-pipelined row loads on the exact kernel (Q4G_PIPE) | Slower | Register pressure | earlier work, not kept |
| Expert kernel grid cap 256 to 1024 or 4096 | No change, or slower | No gain | earlier work, not kept |
| Spill fix by volatile kernarg reload | 20 % slower | Rejected | earlier work, not kept |
| Spill fix by a per-item record | Spills halved, no speed change | Dropped as a build of its own; 0002 only if the SDK compiler shows spills in `gg_i8_kernel` | `patches/spill-0001-gemv-per-item-record.patch`, `patches/spill-0002-i8-per-item-record.patch` |
| LDS swizzle | Not built | Cannot raise resident rows at these shapes | |
| Regroup fusion (first try) | Sized at 0.4-1.5 % of a step | Dropped as small; came back as B5, which lost (above) | `3943529` |
| Chained matrix-core (wmma) prefill kernels | Not built | Prefill kernels never launch at chain heights | |
| 20 GiB host pool | Prompts 10-20 % slower | Pool set back to 4 GiB | settings only |
| Host pool A/B for a longer context (run R4) | Not run | The context stays at 262,144 (Patrick, 13 Dec) | |
| Prefill profile, chained (run R6) | Not run | Prefill comes later | |
| Resizable BAR | Not possible | The BAR stays at 256 MiB on this host | |
| int8 activations on dense rows, int8 matrix cores for prefill, expert kernels that reorder sums | Not tried | Out under the no-accuracy-loss rule (output must stay byte-identical) | |

## Tests that couldn't measure

| Test | Result | What it means | Where |
|---|---|---|---|
| Cache counters on the expert and dense benches (T2 of `tools/g9/CACHE.md`, 13 Dec) under `rocprofv3 --pmc` in `radiance-sdk:2.9.0` on gfx1201 | `FETCH_SIZE`, `GL2C_HIT`, `GL2C_MISS`, `GL2C_EA_WRREQ` and `GL2C_EA_WRREQ_64B` read zero on every dispatch; `WRITE_SIZE` isn't offered | These counters can't size cache traffic on this card with this profiler, so bytes fetched and L2 hits stay unmeasured | `tools/g9/CACHE.md` T2 |

## Earlier write-ups

`history/` keeps the repository's README as it stood on 13 Dec 2026 (every check, A/B and audit note of
the build up to then) and the roadmap of 12 Dec 2026. The release documents replaced both.

## Adding an entry

One row for each idea: what it was, its switch, the measured result against the reference of the day (say which),
why it was dropped, and where the code lives. Copy a patch into `patches/` when it isn't on any branch.
