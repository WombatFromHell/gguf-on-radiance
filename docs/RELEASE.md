# Release notes

## Final config, 15 Dec 2026: drafter rescoring

The final config is the 14 Dec release below with one switch added to `serve/coder-default.env`:
`Q4G_DRAFT_RERANK=1`. Every other setting and switch is unchanged.

### What changed

- **Drafter rescoring in the default** (`Q4G_DRAFT_RERANK=1`, G7). The MTP block's 2-bit draft head proposes its
  top 8 tokens; they are now rescored against the Coder's own q6_K output layer before the draft is taken, as
  Radiance's stock path does over an int8 or bf16 head. Before, over a GGUF head, the draft was the 2-bit head's raw
  top-1. The trunk still verifies every draft, so the output keeps the same bits; only how many drafts are accepted
  changes. The rows are the plugin's (`q4g_logit_rerank_q6_K` and `_q8_0`, `plugins/q4g_kernels/q4g_rerank.h`),
  checked against a host run of the same order by `tests/rerank_ref_test.py` (on the card with `--gpu`).
- **Left in the code, off by default:** `Q4G_DRAFT_TOPK=N` (the draft pass routes to N experts) and `Q4G_I8_QUAD=1`
  (int8 expert passes of 4 token rows, i8m4 build only). Neither gained; [attempts/README.md](attempts/README.md)
  has the figures.
- **New tools:** `tools/drafter/` (the acceptance sweep, kernel-trace split and routing overlap, with the run sheet
  and the cost plan), `tests/rerank_ref_test.py`, `tests/rerank_gpu_check.sh` and `tests/quad_check.sh`.
  `tests/moe_bench.sh` now passes `Q4G_I8` and the int8 form switches through to its container.

### Measured

Greedy, MTP depth 1, forced chaining, the 14 Dec switches, on llama, build `6f32943` (the drafter branch on the
release `37133fd`), `tools/drafter/accept/accept_sweep.sh`, rescoring off (R) and on (RR) in the same rounds:

| run | R tok/s | RR tok/s | tokens a step, R / RR | acceptance, R / RR | text |
|---|---|---|---|---|---|
| round 2, 3 rounds | 90.49 | 94.41 (+4.3 %) | 1.763 / 1.863 | 76.1 % / 86.0 % | 18 of 18 identical |
| confirmation, 5 rounds alternating | 86.78 | 94.92 (+9.4 %, faster in 4 of 5) | 1.749 / 1.856 (+6.1 %) | 74.7 % / 85.4 % | 30 of 30 identical |

Geomean over the code, prose, tool-call and long prompts. In round 2 the time a step was within 0.2 ms of R's, so
the gain is the extra tokens a step, about 6 %; the tok/s gap moved with R's spread between the two runs. With rescoring on, the card's
used VRAM was within 12 KB of R's: the rows read the output layer already in place, not a second copy. These
figures come from the sweep's own prompts and are not comparable with the 92.85 tok/s sitting figure below.

The BetterBench run of the final config (no concurrency phase, 20 passes a category, 15 Dec 2026, build `6f32943`
with switches `Q4G_I8`, `RADIANCE_AQL_HOST_CHAIN`, `Q4G_I8_TRI`, `Q4G_I8_WIDE`, `Q4G_I8_HOLD=3`, `Q4G_HC=2` and
`Q4G_DRAFT_RERANK`, served through llama-swap, `benchmark/release/`): 91.3 tok/s weighted decode, 125 ms TTFT p50,
TODO-BETTERBENCH-UPDATE-P99 ms update p99, prefill 3,137 / 3,182 / 3,181 / 3,167 / 3,216 tok/s at 2K-64K; 118 of 160 decode runs
stopped at the token limit. Against the 14 Dec quick run (82.4 tok/s, 5 passes, straight to the server) that is
+10.8 %, but only part of it is rescoring: weighted tokens an update rose 5.2 %, matching rescoring's measured gain,
while the updates also came about 2.5 % faster and prefill rose (2,662-3,100 to 3,137-3,216 tok/s), which rescoring
does not touch. The rest is run to run, so the per-category differences are not gains to quote.

### Tried in the drafter round and left off

| item | switch or setting | result |
|---|---|---|
| fewer experts in the draft pass | `Q4G_DRAFT_TOPK=6`, `4` | 87.42 and 90.26 against R's 90.49: no gain |
| MTP depth 2 and 3 | `num-speculative-tokens: 2`, `3` | slower than depth 1 (81.2 and 86.4 against 90.7, i8m4 build), and the text changed in 9 and 8 of 18 outputs |
| depth 2 and 3 with 4-row int8 passes | `Q4G_I8_QUAD=1` | 87.6 and 89.8, still below depth 1 |
| history lookup, one draft | `draft-suffix: on`, `draft-suffix-max: 1` | the same text as depth 1, no gain |
| history lookup, up to 4 drafts | `draft-suffix-max: 4` | slower, all 18 outputs changed |
| draft-head re-encodings h2c, h2s and hx, and the smaller MTP block (B11) | converter variants | never served: each needs a second full copy of the pack (about 57 GiB), which the test host had no disk for. B11's converter is `tools/g7`; the head variants' converter is not in this repository |

## 14 Dec 2026: the base for the drafter work

This release replaces the 13 Dec one (main at `c64e10d`, B1 and B2-W). It adds two kernel changes to the default,
both byte-identical to the depth-1 reference, and ships the hc mixing kernels as a plugin copy. The drafter work
starts from here.

### 1. What changed

- **B19.h3 in the default** (`Q4G_I8_HOLD=3`). The int8 gate_up kernels load the activation scales and all three
  units' int8 activations into registers once a pass, instead of reading them from LDS for every weight row. The
  same values are used in the same order, so the output keeps the same bits. A thread trace on 13 Dec showed the
  iq2_s gate_up kernel waiting on LDS for about half its time; this removes most of those reads.
- **HC1 in the default** (`Q4G_HC=2`). The plugin now declares its own `hc_read` and `hc_write_read` rows for
  bf16 mixes at up to 8 rows. Their kernel A loads all of a thread's h and gain values (and y, for the write)
  before the norm. Radiance 2.9.0 does this only for E4M3 mixes. Larger batches and prefill stay on Radiance's rows.
- **The hc kernels ship as a plugin copy.** `plugins/q4g_kernels/q4g_hc.hip` holds the bf16 decode path of
  Radiance 2.9.0's `libr4d/r4d_hc_bf16.hip`, under `LICENSE.radiance` and listed in `THIRD_PARTY.md`, with the
  plugin's names and its new forms behind `Q4G_HC`. Radiance itself is still not patched, and none of its
  binaries are copied. `tests/hc_bench.sh` checks every form against libr4d byte for byte.
- **Left in the code, off by default:** the other G11 forms (B19.h1 and h2, B18, CU mode, the WMMA schedules,
  HC0, HC2), each behind its switch. [attempts/README.md](attempts/README.md) has their results.
- **B7's n-gram lock is dropped.** It gave +0.3 % but pins about 24 GiB of host memory and needs a permanent
  memory-lock change on the host.
- **The 13 Dec BetterBench run** moved from `benchmark/final/` to
  `benchmark/archive/2026-12-13-release-b1-b2w/`; this release's run went in `benchmark/release/` (now
  `benchmark/archive/2026-12-14-release-b19h3-hc1/`).

### 2. The default switches

Served results, MTP depth 1, forced chaining, three rounds, every output byte-identical.

| item | switch | measured | build |
|---|---|---|---|
| int8 expert kernels | `Q4G_I8=1` | the reference H0: 86.03 tok/s geomean | b4fdbf7 |
| chained launches | `RADIANCE_AQL_HOST_CHAIN=1` | in H0 | |
| B1, int8 down kernels three rows a wave | `Q4G_I8_TRI=1` | 86.61 (+0.7 % on H0) | 6d6a9b2 |
| B2-W, int8 gate_up row loads issued together | `Q4G_I8_WIDE=1` | 86.32 (+0.3 % on H0); with B1, 86.97 | 6d6a9b2 |
| B19.h3, gate_up activations held in registers | `Q4G_I8_HOLD=3` | 91.40 (+5.0 % on B1 and B2-W at 87.03) | 3278047 |
| HC1, the plugin's hc rows, prologue loaded up front | `Q4G_HC=2` | 88.21 (+1.5 % on B1 and B2-W at 86.91) | 6dd89f4 |
| **B19.h3 with HC1, on B1 and B2-W** | both | **92.85 (+6.8 % on 86.91)**, 18.7 ms a step on code | 6dd89f4 |

On 6dd89f4, code, prose and tool calls went from about 89, 82 and 87 tok/s to about 95, 88 and 93. Prefill with
both on was level with both off, within the spread, from 2K to 64K tokens (about 3,080-3,250 tok/s).

On the release build (`fb9269e`), one untimed round of the sitting's prompts was byte-identical to the
reference. The three timed rounds were not repeated there, so the greedy figures above are the `6dd89f4` ones; the
kernels are the same in both.

The keep rule is unchanged: output byte-identical to the reference, the switch's kernel bench faster beyond that
bench's spread, and ms a step not slower than the reference beyond the reference's spread.

### 3. Tried in the 14 Dec round and left off

| item | switch | result |
|---|---|---|
| HC0, Radiance's hc kernels as copied | `Q4G_HC=1` | flat (a check, not a speed form) |
| HC2 and HC2f8, kernel A and the up-mix as one grid | `Q4G_HC=3` (`Q4G_HC_FMAX=8`) | +0.4 % |
| CU mode for the int8 expert kernel | `Q4G_I8_CU=1` | +2.6 % alone, nothing on top of B19.h3 |
| SGB.1 and SGB.2, step schedules in the prompt rows | `Q4G_WMMA_SGB=1`, `2` | -0.2 % served, no prefill gain; SGB.2 mixed in its bench |
| B18, small dense rows in four-wave blocks | `Q4G_GV_W4=1` | slower or flat in its bench |
| B19.h1 and B19.h2 | `Q4G_I8_HOLD=1`, `2` | h1 flat in its bench; h2 +3.8 %, below h3 |
| B14.r2, dense iq4_nl rows two a wave | `Q4G_GV_ROWS=2` | +0.06 %, inside the spread |
| B7 lock, the n-gram table locked in memory | `Q4G_NGRAM=lock` | +0.3 %; dropped (above) |
| prompt batches of 4096 | serve setting | out of memory at boot |

[attempts/README.md](attempts/README.md) has every attempt, with the reasons.

### 4. The release build's own runs

- Build `fb9269e` with `tools/build.sh`; `tools/serve_default.sh --check` passed.
- The greedy sweep was stopped after its untimed first round, on Patrick's instruction. That round's four greedy
  outputs and three `mtp_bench` outputs were byte-identical to the reference's.
- BetterBench ran once, `--quick --no-concurrency` (5 passes a category), saved in `benchmark/release/` (now `benchmark/archive/2026-12-14-release-b19h3-hc1/`). It is a
  thinner run than the 13 Dec one (20 passes).
- The sitting tools in `tools/g9/` and `tools/g7/` stay in the release ([TESTS.md](TESTS.md)).

### 5. What comes next

- **The drafter.** Higher acceptance (65-82 % today) is the largest gain that fits the current rules: each 5 points
  is worth roughly 3-4 % (a guess). The draft-head variants, a draft rescoring kernel and the smaller MTP block
  (B11, `tools/g7`) come first. (Done for the final config: rescoring, above.)
- **Radiance's dense rows as plugin copies.** The q6_K and q5_K rows and the logits head, copied the way hc was
  and then sped up: 0.4-1.1 ms a step (a guess). Then B19's register hold for the dense rows and the downs
  (0.1-0.3 ms each, a guess).
- **Prefill.** Matrix-core tiles sized for about 80 rows an expert, and the fixed ~127 ms a request with MTP on.

Each still has to be byte-identical to the depth-1 reference, keep the base weights and the 256 MiB BAR as they
are, and stay at a 262,144-token context.
