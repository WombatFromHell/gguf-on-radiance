# Serving several requests at once

Today the Coder serves one request at a time (`max-num-seqs: 1`). This page says what limits a step of several
requests, what this branch changes, and what is still open. Figures marked *estimate* come from the cost model at
the end, not from the card; [tools/concurrency/RUNBOOK.md](../tools/concurrency/RUNBOOK.md) measures them on llama.

A step's token rows are the requests in it times (1 + the draft depth). At MTP depth 1 (served): one request is 2
rows, two are 4, four are 8, eight are 16.

## The limits, kernel by kernel

| rows of a step | kernel | limit before this branch | why | now |
|---|---|---|---|---|
| expert matmuls (gate_up, down) | plugin int8 kernel (`gg_i8_kernel`) | 2 (`Q4G_I8_MAXM`, compiled) | a step past it fell to the exact expert kernels: other bits, slower | built up to 16 (`-DQ4G_I8_MAXM=16`), cap chosen at run time (`Q4G_I8_ROWS`) |
| | iq3_xxs row constraint | 2 | the same cap, declared to the engine | follows `Q4G_I8_ROWS` |
| | int8 rows a pass | 2, or 4 with `Q4G_I8_QUAD=1` | VGPRs: the hold form keeps 24 a row, so 8 a pass would need 192 | passes of 4 cover 16 rows in 4 passes; an expert rarely has more than 2 rows of a 16-row step |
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
16-row step is measured.

## Where the output changes when a second request joins

At temperature 0, a request's text stays the same only if its logits keep the same bits whatever else is in the step.

**Fixed on this branch (plugin):** the int8 expert kernel gives every row its own activation quantisation, dot,
multiply-add order and wave sum, so a row's bits do not depend on how many rows share the step or the pass
(`tests/quad_check.sh` showed passes of 2 and 4 give the same bits; `tests/rows_check.sh` checks 1 to 16 rows
against each token alone). The change came from the cap: a 4-row step took the exact kernels instead, which differ
from int8 by about 0.56 % rms. With `Q4G_I8_ROWS` at 2 × requests, every request's expert rows stay on the int8
kernel. The plugin's hc rows are the same per row up to 8; at 9-16 Radiance's tiled forms took over, and the
16-row build keeps them in the plugin (`tests/hc_bench.sh` checks each row against itself alone).

**Still open (plugin, can be fixed):** the attention block picks the dense or the sparse kernel for the whole step
from the step's furthest reach (`qsa_reach` = longest context + longest query, `rad_block_attn_gated_q.h` 246 and
1060). The two kernels agree on the keys but not on the last bit of the sum. So a short request batched with a long
one (past `qsa_exact_to`, the sparse budget) takes the sparse kernel, and its bits change from when it ran alone.
The fix is to split the launch by sequence, each by its own reach. Not done here: it touches the served attention
path and wants the runbook's numbers first.

**Still open (Radiance, cannot be fixed in the plugin):** the decode attention's split-KV scratch is sized from
`max_seqs` at declare (comment at line 100). If Radiance's split count follows `max_seqs` or the live sequence
count, a request's attention sum can change with the server's `max-num-seqs` alone, or with how many requests are
live. I could not read Radiance 2.9.0's source from here to confirm it, so the runbook tests it directly: the same
single request on a `max-num-seqs: 1` and a `max-num-seqs: N` server.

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

## Where more rows stop paying (estimate)

Each layer has 256 experts and a token reads 10. A step of T rows touches about 256 × (1 − (1 − 10/256)^T) distinct
experts: 10, 19.6, 37.7, 70 and 120 at 1, 2, 4, 8 and 16 rows. Decode is bound by reading those experts, so a step's
expert time grows nearly with the rows until about 8, then more slowly; the rest of the step (attention per request,
the dense layers, the draft) grows less. Rough step times, from the 18.7 ms a step measured alone:

| requests | rows | step (ms) | tok/s each | total tok/s |
|---|---|---|---|---|
| 1 | 2 | 19 (measured 18.7) | 91 | 91 |
| 2 | 4 | 25 | 74 | 147 |
| 4 | 8 | 36 | 51 | 203 |
| 8 | 16 | 55 | 34 | 270 |

All estimates. Experts that live in the host pool (`expert_tiered`, PCIe) make wider steps cost more than this. KV for
a 262,144-token context already fills most of the card, so several requests may need a shorter `max-model-len` each;
the runbook checks the engine's plan first.
