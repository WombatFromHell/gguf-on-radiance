# Serving several requests at once

The default config serves two requests at once: 127 tok/s in total against 93 for one (BetterBench, v0.1.1). Three or
four at once were tested on 19 Dec and add little: 148-154 and 158-160 tok/s in total, 40 tok/s each at four
([below](#three-and-four-requests-19-dec-2026)). More than four were never run.

This page is the analysis behind that setup, written on 16 Dec 2026 when the int8 row cap went from 2 to 4, with the
measurements added since. Figures marked *estimate* come from the cost model, not from the card. Code line numbers are
those of commit `73cc917`.

A step's token rows are the requests in it times (1 + the draft depth). At MTP depth 1 (served): one request is 2
rows, two are 4, four are 8, eight are 16.

## The limits, kernel by kernel

| rows of a step | kernel | limit before 16 Dec | why | now |
|---|---|---|---|---|
| expert matmuls (gate_up, down) | plugin int8 kernel (`gg_i8_kernel`) | 2 (`Q4G_I8_MAXM`, compiled) | a step past it fell to the exact expert kernels: other bits, slower | built up to 16 (`-DQ4G_I8_MAXM=16`), cap chosen at run time (`Q4G_I8_ROWS`) |
| | iq3_xxs row constraint | 2 | the same cap, declared to the engine | follows `Q4G_I8_ROWS` |
| | int8 rows a pass | 2, or 4 with `Q4G_I8_QUAD=1` | VGPRs: the hold form keeps 24 a row, so 8 a pass would need 192 | a pass is over one expert's rows, so passes of 2 serve any step; an expert rarely has more than 2 rows of a 16-row step, and passes of 4 cost occupancy (below) |
| | chained launch | 4 rows | launched-ahead blocks hold CUs | run time `Q4G_MOE_CHAIN_ROWS` (default 4), to measure |
| hc_read, hc_write_read | plugin hc rows | 8 (`kQ4gHcMaxRows`) | past 8, Radiance's own rows serve, and they switch to their tiled forms at 9 (other order) | built up to 16 (`-DQ4G_HC_MAXM=16`), run time `Q4G_HC_ROWS`; rows 9-16 run as a second row group |
| dense decode rows (gemv, folds) | plugin decode band | 16 (`BAND`) | past 16 the prompt kernels (tiled, WMMA) serve | unchanged: this is the ceiling |
| exact expert / dense gemv | libr4d decode kernels | 8 rows a pass, 16 in two | | unchanged, row-invariant |
| q6_K logits head | Radiance's `logits_gemm_ggml` decode band | 48 rows (from the libr4d copy) | row-invariant inside the band | unchanged |
| drafter rescoring (`logit_rerank`) | plugin | any rows, 32 candidates | | unchanged |
| qkv projections | Radiance's multi int8 launch | 16 rows (`kMultiMaxM`) | | unchanged |

So the answer to "4, 8 or 16 rows?" is 16, and it is a limit of the code, not of the card: 16 is where every decode
kernel here hands over to the prompt kernels. Nothing on the R9700 stops at 4 or 8. Going past 16 would mean
widening the decode band of every row, which is a larger change and, by the cost model, not worth it before the
16-row step is measured. (It never was, and at 8 rows the gain had already flattened.)

## Where the output changes when a second request joins

At temperature 0, a request's text stays the same only if its logits keep the same bits whatever else is in the step.

**Fixed on 16 Dec (plugin):** the int8 expert kernel gives every row its own activation quantisation, dot,
multiply-add order and wave sum, so a row's bits do not depend on how many rows share the step or the pass
(`tests/quad_check.sh` showed passes of 2 and 4 give the same bits; `tests/rows_check.sh` checks 1 to 16 rows
against each token alone). The change came from the cap: a 4-row step took the exact kernels instead, which differ
from int8 by about 0.56 % rms. With `Q4G_I8_ROWS` at 2 × requests, every request's expert rows stay on the int8
kernel. The plugin's hc rows give each row its own workgroups, which should keep a row's bits the same at any row count;
at 9-16 Radiance's tiled forms took over, and the 16-row build keeps those rows in the plugin.
`tests/hc_bench.sh` checks each row against itself alone.

**Still open (plugin, can be fixed):** the attention block picks the dense or the sparse kernel for the whole step
from the step's furthest reach (`qsa_reach` = longest context + longest query, `rad_block_attn_gated_q.h` 246 and
1060). The two kernels agree on the keys but not on the last bit of the sum. So a short request batched with a long
one (past `qsa_exact_to`, the sparse budget) takes the sparse kernel, and its bits change from when it ran alone.
The fix would be to split the launch by sequence, each by its own reach. It was not done.

**Still open (Radiance, cannot be fixed in the plugin):** the decode attention's split-KV scratch is sized from
`max_seqs` at declare (comment at line 100). If Radiance's split count follows `max_seqs` or the live sequence
count, a request's attention sum can change with the server's `max-num-seqs` alone, or with how many requests are
live. Between one slot and two it did not: each request alone gave the same text on both (16 Dec, below).

**Does not change the text:** the drafter (MTP block, draft head, rescoring). At temperature 0 it only decides how
many drafts are accepted, never the committed tokens.

Batch-invariant kernels would keep text byte-identical at a speed cost only where a kernel's order follows the
batch: the int8 experts and hc rows cost nothing (they already are). Splitting attention by sequence costs one more
launch a layer when the step mixes short and long contexts.

## The drafter's acceptance cost

The cap of 2 rows was "the original token plus one draft" for one request. With several requests it is the original
plus one draft per request. Raising the cap to 2 × requests keeps each request's verify rows on the same kernel as
when it runs alone, so each request drafts and accepts as it would alone (about 1.86 tokens a step on the code prompt,
14 Dec). Without the change, a two-request step would verify on the exact kernels: slower, and the slightly different
logits can move both the text and which drafts are accepted. Depth stays 1: depths 2 and 3 were slower and changed
the text (docs/attempts/README.md), and with more requests a deeper draft adds rows to every step.

## A 2-request and an 8-request step, kernel by kernel

Depth 1, the `i8m16` build with `Q4G_I8_ROWS` = 2 × requests and (for 8 requests) `Q4G_HC_ROWS=16`.
"Fast" means the kernel a single request uses; "falls back" means another kernel, with other bits or speed. Traced from
the code; only the 2-request column has been run.

| part of the step | rows (2 req / 8 req) | cap | 2 requests | 8 requests |
|---|---|---|---|---|
| expert gate_up and down, int8 (`q4g_kernels.hip:1703`) | 4 / 16 | `Q4G_I8_ROWS` | fast | fast |
| the same with the cap of 2 used before 16 Dec | | 2 | falls back to the exact kernels | falls back |
| hold, tri and wide forms (`q4g_kernels.hip:1715-1721`, `Q4G_I8_HOLD=3`) | | none of their own | fast, in passes of 2 rows an expert | fast |
| iq3_xxs expert row (`q4g_plugin.cpp:69`) | | `Q4G_I8_ROWS` | fast | fast |
| expert chaining (`q4g_kernels.hip:1674`) | | `Q4G_MOE_CHAIN_ROWS`, 4 | chained | launched plain (speed only, same bits) unless the cap is raised |
| dense decode rows: gemv, folds (`q4g_plugin.cpp:47`) | 4 / 16 | 16 | fast | fast, at the edge |
| qkv projections, one int8 launch (`rad_block_attn_gated_q.h:141, 971`) | 4 / 16 | 16 | fast | fast |
| hc_read, hc_write_read (`q4g_plugin.cpp:256`, `q4g_hc.hip:1343`) | 4 / 16 | `Q4G_HC_ROWS`, 8 | fast | fast with `Q4G_HC_ROWS=16`; at 8 it falls to Radiance's tiled forms |
| attention, dense or sparse (`rad_block_attn_gated_q.h:246, 1060`) | 4 / 16 | none | depends on the longest request in the step | the same |
| gated delta net layers (`rad_block_gdn_q.h:688-705`) | per sequence | none | fast: one workgroup a sequence and head, each with its own state and accepted count | fast |
| q6_K logits head (Radiance's `logits_gemm_ggml`) | 4 / 16 | 48 | fast | fast |
| MTP head, history pass and draft round 1 (`rad_block_mtp_hc.h:36-42, 514-521`) | one row a sequence: 2 / 8 | | Radiance's kernels (its experts are trellis weights) | the same |
| 2-bit draft head (Radiance's `logits_gemm`, `rad_draft_head.h`) | 2 / 8 | | Radiance's | Radiance's |
| rescoring against the q6_K head (`q4g_plugin.cpp:184`, top 8: `rad_block_mtp_hc.h:94`) | 2 / 8 | any rows, 32 candidates | fast | fast |
| k-wide draft routing rows (`qwen4exp_gguf.cpp:659`) | | | only with `Q4G_DRAFT_TOPK`, not served | |
| accept and roll back | per sequence | | Radiance's scheduler; the delta net takes each sequence's accepted count | the same |

**The main fallback left: a step that mixes one request's prompt with another's decode.** When a request arrives
while others are generating, the engine runs its prompt chunk in the same step as their decode rows (the
`RAD_PHASE_MIXED` steps that attention and the delta net split by sequence, `rad_block_gdn_q.h:812-820`). A prompt
chunk is at least one chunk quantum (the attention block and the delta net's chunk), far more than 16 rows, so in that
step the decoding requests' rows go through the prompt kernels: slower, and other bits, so their text can change from
the run alone.

The routed experts now have a split for this, off unless `Q4G_MOE_MIXED_SPLIT=1` (`MoeQ::mixed_split` and
`step_rows` in `rad_block_moe_q.h`). In a mixed step whose decode rows are 16 or fewer, the expert block runs those
rows as a pass of their own, the height a decode-only step of the same requests has, so their experts take the decode
kernels; the prompt rows follow in their own passes, as the checkpoint split already does. It stays off where the
caller routes the step (an external router or scatter) or a checkpoint cuts the step, and the engine log prints a
`Q4G_MOE_MIXED_SPLIT=1` line the first time it is used.

What it does not fix: the step's dense layers (the delta net's and attention's projections, the shared expert, the hc
rows) still run all T rows at once, on the prompt kernels. So a decoding request's text in a mixed step can still
differ from its run alone; the split removes the expert part of that difference, which is most of the step's weights.
It also costs something on those steps: the decode rows' experts are read in their own pass, and the prompt pass reads
most of the same experts again (a 64-row pass, for example, touches about 236 of 256) [estimate: about a sixth more
expert reads on a mixed step]. Decode-only steps are untouched. It does not pay: on 19 Dec, with a 30K-token prompt
landing beside a decode (3 boots a side), the decoding request took 18.52 s with it and 18.29 s without, and its text
still varied from run to run either way.

Radiance has no switch to keep prompts out of decode steps altogether (its options, read from the 2.9.0 binary).
`--prefill-interleave N` runs N decode-only steps after each prompt chunk that shares a step with decoding requests,
which makes mixed steps rarer but leaves the chunk's own step mixed; `--busy-prefill-chunk` caps how much of a shared
step a chunk takes, down to one quantum. v0.1.1's default config set both, and that halved the decode rate beside a long
prompt, so v0.1.2 leaves them at Radiance's defaults ([release notes](releases/v0.1.2.md)).

**Draft acceptance.** The change touches nothing a single request runs: at one request every decode step is 2 rows,
under every cap. Batched, a request's verify rows stay
on its own kernels (the table), so the drafts it is checked against are checked the same way. The drafts themselves
come from the MTP head and the 2-bit draft head, which run on Radiance's kernels at one row a sequence; if those
sum differently with more rows, a draft can change, which moves acceptance but never the committed text. Rescoring
against the q6_K head picks among each row's 8 best candidates on the plugin's per-row kernel, which makes a
changed draft unlikely. One thing does move with a raised cap: a prompt chunk of up to `Q4G_I8_ROWS` tokens takes
the int8 kernels too (the expert op does not know prompt from decode), so a short follow-up prompt's cache can
differ from a cap-2 build's by the int8 error. That changes no kernel at decode.

## Registers, LDS and the card's caches (read from the 16 Dec builds)

From the gfx1201 code objects of the build served then (`i8`, with a cap of 2) and the 16-row build (`i8m16`), read with
`tools/concurrency/kernel_resources.sh` (metadata and disassembly; no GPU needed).

**The card, as these figures use it.** 64 CUs, 640 GB/s of GDDR6 on a 256-bit bus, 64 MB Infinity Cache (AMD's
R9700 page), 8 MB L2 (RDNA 4 deep dives). From the gfx1201 compiler's own occupancy report on test kernels: 1536
wave32 VGPRs a SIMD (192 KB), allocated in steps of 24, at most 16 waves a SIMD; 128 KB of LDS a work-group processor
(a 256-thread block of 16 KB allows 16 waves a SIMD, 22.5 KB 10, 32 KB 8).

**The served kernels are unchanged in the 16-row build.** All 886 kernels of the served build are in the 16-row
build with the same instructions (pc-relative offsets masked) and the same VGPR, SGPR and LDS counts; the hc kernels'
code object is byte-identical. The row caps live in the host code that picks a kernel, not in the kernels. The 16-row
build adds 72 kernels: the passes-of-4 (`Q4G_I8_QUAD`) forms, which only a cap above 2 compiles.

**No decode kernel spills.** No kernel in the main or hc code object has a VGPR spill or scratch, in either build.
The only spills are in nine of the matrix-core prompt kernels for iq3_s (`gg_wm_kernel`, `gg_wm_sgb_kernel`: 256
VGPRs, 1-4 spilled), the same in both builds and not on the decode path.

**The int8 expert kernels, as served** (`Q4G_I8_HOLD=3`, `WIDE`, `TRI`), passes of 2 rows, and the same with passes
of 4:

| kernel | VGPRs | LDS a block | waves a SIMD | passes of 4: VGPRs, LDS, waves |
|---|---|---|---|---|
| iq2_s gate_up | 119 | 15.6 KB | 12 | 176-180, 22.0 KB, 8 |
| iq3_s gate_up | 135-139 | 9.5 KB | 10 | 191, 15.9 KB, 8 |
| iq3_xxs gate_up | 114-118 | 8.4 KB | 12 | 167-177, 14.8 KB, 8-9 |
| q2_0 and iq4_nl down (`TRI`) | 80-86 | 2.7 KB | 16 | 79-85, 4.3 KB, 16 |

A pass is over the rows routed to one expert, not over the step: a 4-row step of two requests runs each expert's
one or two rows in one pass of 2, with the same kernel, registers and occupancy as one request. Passes of 4 only
help an expert routed by 3 or 4 rows, which is rare across different requests, and cost the gate_up kernels a fifth to a
third of their waves; the two-slot runbook leaves them off.

**Weight bytes a step against the caches** [estimate: the routed experts are about 26 GB over 48 layers × 256
experts, 2.1 MB an expert a layer, docs/UNPRUNED.md; distinct experts from random routing]. Dense linears are about
1.6 GB a step whatever the rows.

| rows | distinct experts a layer | expert MB a layer | expert GB a step | step's expert time at the measured rate |
|---|---|---|---|---|
| 2 (1 request, depth 1) | 19.6 | 41 | 2.0 | measured base |
| 3 (1 request, depth 2) | 28.9 | 61 | 2.9 | +1.4 ms |
| 4 (2 requests, or depth 3) | 37.7 | 79 | 3.8 | +2.8 ms |
| 8 | 70 | 147 | 7.1 | +7.8 ms |
| 16 | 120 | 252 | 12.1 | +15.5 ms |

The measured rate is from 14 Dec's trace: the expert rows took +1.48 ms from depth 0 to 1 (1 to 2 rows), for about
0.97 GB more, about 1.5 ms a GB. One layer's experts at 2 rows (41 MB) already fill most of the Infinity Cache, and a
step's 3.6-5.4 GB (2 and 4 rows, dense linears included) is 55-85 times it, so nothing a step reads is still cached at
the next step: every step streams its experts from VRAM, and a wider step costs its extra distinct experts. Inside a
layer, an expert shared by two rows is read once. Experts in the host pool (2.4 GiB of the 26 GB then; up to 7.31 GiB
at a full KV cache now) cost more per read, and a wider step reaches more of them.

## Deeper drafts for one request

The higher cap does not make depth 2 or 3 cheaper. With the cap at 4 (`Q4G_I8_ROWS=4`) a depth-2 or depth-3 verify step
stays on the int8 kernels, as the 14 Dec `i8m4` build already allowed, and with the same kernels (above). The 14 Dec
runs on that build measured 81.2 and 86.4 tok/s at depth 2 and 3 (87.6 and 89.8 with passes of 4) against 90.7 at
depth 1, and kernel time a step of 17.6, 22.9 and 26.2 ms at depth 1, 2 and 3. The experts explain only part of the
5.3 ms from depth 1 to 2: about 1.4 ms (the table). The rest is the dense rows (+1.55 ms a row from depth 0 to 1), a
second serial round of the MTP head and draft head, and attention over 3 query rows a sequence.

Nor does it bring depth 2-3's text back to depth 1's. The int8 rows keep their bits at any pass (`tests/quad_check.sh`
on the card, and the code: each row has its own staging, dot and wave sum), so the change seen on 14 Dec (9 and 8 of
18 outputs) comes from elsewhere. The one input in this plugin's code that changes with depth and not with the request
count is the query length: attention is launched at `max_q_len` (`rad_block_attn_gated_q.h:1241-1252`), so Radiance
picks its attention kernel for 3 or 4 query rows a sequence instead of 2, and the dense/sparse reach grows by one a
draft. Two requests at depth 1 keep 2 query rows a sequence, which is why they are the safer way to widen a step.
Which Radiance kernel differs at 3 query rows can't be read from here (its source isn't in the SDK).

## Where more rows stop paying (estimate)

Each layer has 256 experts and a token reads 10. A step of T rows touches about 256 × (1 − (1 − 10/256)^T) distinct
experts: 10, 19.6, 37.7, 70 and 120 at 1, 2, 4, 8 and 16 rows. Decode is bound by reading those experts, so a step's
expert time grows nearly with the rows until about 8, then more slowly; the rest of the step (attention per request,
the dense layers, the draft) grows less. Rough step times, from the 18.7 ms a step measured alone:

| requests | rows | step (ms) | tok/s each | total tok/s | measured since, total |
|---|---|---|---|---|---|
| 1 | 2 | 19 (measured 18.7) | 91 | 91 | 93-100 |
| 2 | 4 | 25 | 74 | 147 | 127-142 |
| 4 | 8 | 36 | 51 | 203 | 158-160 |
| 8 | 16 | 55 | 34 | 270 | not run |

All but the last column are estimates from 16 Dec, and they were too high from two requests up. Experts that live in the
host pool (`expert_tiered`, PCIe) make wider steps cost more than the model allows for.

## Measured: two slots, 16 Dec 2026

One R9700, `max-num-seqs: 2`, `max-model-len` 262,144, the 4-row int8 build, mixed split off.

**Row check.** With the cap at 4, rows are identical at 1 to 4 rows for iq2_s, iq3_s, iq3_xxs, iq4_nl and q2_0. With
the cap at 2, steps of 3 and 4 rows differ and take about 1.8 to 3.6 times as long.

**BetterBench** (`benchmark/archive/2026-12-16-two-slot/`, 20 passes a category, served through llama-swap):

| requests at once | aggregate tok/s | decode per request, tok/s (median) | TTFT p50 |
|---|---|---|---|
| 1 | 87.9 | 94.6 | 129 ms |
| 2 | 119.3 | 63.1 | 147 ms |

Single-stream: 88.8 tok/s weighted decode, 133 ms TTFT p50, prefill 2,123 / 2,546 / 2,733 / 2,831 / 2,968 tok/s at the
2K to 64K targets. The one-slot release run (15 Dec) gave 91.3 tok/s and 3,137 to 3,216 tok/s prefill. The prefill
gap is not from the second slot: BetterBench's prefill sweep alone, sent straight to the server twice for each setting,
gave 2,923 to 3,144 tok/s with one slot and 2,962 to 3,230 with two. Its cause is not known.

**Greedy, two prompts** (code and prose, 600 tokens): 121 to 134 tok/s in total at the 4-row cap, 89 to 93 at a cap of
2. Each request alone gives the same text on one slot and on two; batched, the text differed at the cap of 4 and of 2.

**Second request 3 s after the first.** `Q4G_MOE_MIXED_SPLIT=1` showed no gain (110 to 112 tok/s with it, 111 to 112
without), but each run had one mixed step, so this hardly tests it.

**Memory.** The KV cache holds up to 291,500 tokens (4.30 GiB; 262,212 with one slot), 1.1 full-length sessions.
Experts on the card go from 21.89 to 21.19 GiB. Two 251,060-token requests sent together ran one after the other (first
token at 177 s and 269 s; one alone 101 s), with no preemption and no error.

## Three and four requests, 19 Dec 2026

The 16-row build (`i8m16`) with `max-num-seqs: 4`, `max-model-len: 131072`, `Q4G_I8_ROWS=8` and `Q4G_MOE_CHAIN_ROWS=8`,
against the default build with two slots; 500-token greedy code prompts, 2 boots a side:

| requests at once | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| default, two slots, total tok/s | 94-100 | 128-142 | | |
| four slots, total tok/s | 98-101 | 135-138 | 148-154 | 158-160 |

Four requests give about 15-18 % more in total than two, at 40 tok/s each against 65-70, and half the context. A single
request's text is the same on both; with several, the text depends on which requests share a step. Not worth making the
default, but it works if you need it.

## The elastic KV pool: two full-length requests

The Memory figures above are with `host-pool-mib: 4096` and no `flex` keys. The default config now has:

```yaml
    max-model-len: 262144        # each request up to 256K
    max-num-seqs: 2
    flex:
      kv:
        min-tokens: 131072       # 128K
        max-tokens: 524288       # 512K
    host-pool-mib: 8192          # was 4096
```

The KV cache is one pool that both requests share; what no request holds is lent to the experts. The larger host pool
is needed because experts that leave the card as the cache grows go there: with 4096 it was nearly full and the cache
stopped at 291,500 tokens. The test server ran this within `tools/serve.sh`'s 31 GB memory limit, on a 39 GiB host.

| | before | now |
|---|---|---|
| KV cache, tokens | 291,500 (4.30 GiB) | 524,352 (7.39 GiB), 2.0 full-length sessions |
| experts read from host memory at full cache | 3.96 GiB | 7.31 GiB |
| two 251,060-token requests sent together, first tokens | 177 s, 269 s (the second waited) | 166 s, 168 s on the test server; 167 s, 167 s through llama-swap |
| decode of each of those two, tok/s | 59, 68.5 (one after the other) | 29 to 34 (together) |

**Slower right after long sessions.** Straight after those long requests, short requests gave 67 to 70 tok/s alone
(94 to 102 before the change), and two at once 84 to 98 tok/s in total (132 before). After a fresh load they were back
to 93 to 102 alone and 132 for two. The cause was the finished conversations' KV staying on the card and keeping
experts off it.

**Fixed in v0.1.2 (19 Dec).** `prefix-cache-mib` went from 1024 to 7168, so two full sessions fit in host RAM and their
VRAM goes back to the experts. After two 246K-token prompts:

| | 1024 (v0.1.1) | 7168 (v0.1.2) |
|---|---|---|
| short requests afterwards, ms a step (about 18.5 fresh) | 23.2, 20.9, 20.9 | 18.37, 18.31, 18.37 |
| the same two prompts sent again | 7.8 s and 95.6 s | 5.5 s each |

`max-tokens` 262144 against 524288 and a 60 s idle gap changed nothing.
