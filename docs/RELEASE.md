# Release notes, 14 Dec 2026: the base for the drafter work

This release replaces the 13 Dec one (main at `c64e10d`, B1 and B2-W). It adds two kernel changes to the default,
both byte-identical to the depth-1 reference, and ships the hc mixing kernels as a plugin copy. The drafter work
starts from here.

The numbers this release's own runs produce are placeholders in double braces (G12_CODE_TOKS and so on) until
llama has run them;
[FILL-G12.md](FILL-G12.md) lists each one, the command that makes it and where the result is.

## 1. What changed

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
  `benchmark/archive/2026-12-13-release-b1-b2w/`; this release's run goes in `benchmark/release/`.

## 2. The default switches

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

This release's own greedy run, on `{{G12_COMMIT}}`: code {{G12_CODE_TOKS}}, prose {{G12_PROSE_TOKS}}, tool calls
{{G12_TOOL_TOKS}}, long {{G12_LONG_TOKS}} tok/s, geomean {{G12_GEOMEAN}}; {{G12_CODE_MS}} ms a step on code.

The keep rule is unchanged: output byte-identical to the reference, the switch's kernel bench faster beyond that
bench's spread, and ms a step not slower than the reference beyond the reference's spread.

## 3. Tried in the 14 Dec round and left off

| item | switch | result |
|---|---|---|
| HC0, Radiance's hc kernels as copied | `Q4G_HC=1` | flat (a check, not a speed form) |
| HC2 and HC2f8, kernel A and the up-mix as one grid | `Q4G_HC=3` (`Q4G_HC_FMAX=8`) | +0.4 % |
| CU mode for the int8 expert kernel | `Q4G_I8_CU=1` | +2.6 % alone, nothing on top of B19.h3 |
| SGB.1 and SGB.2, step schedules in the prompt rows | `Q4G_WMMA_SGB=1`, `2` | -0.2 % served, no prefill gain; SGB.2 slower in its bench |
| B18, small dense rows in four-wave blocks | `Q4G_GV_W4=1` | slower or flat in its bench |
| B19.h1 and B19.h2 | `Q4G_I8_HOLD=1`, `2` | h1 slower or flat; h2 +3.8 %, below h3 |
| B14.r2, dense iq4_nl rows two a wave | `Q4G_GV_ROWS=2` | +0.06 %, inside the spread |
| B7 lock, the n-gram table locked in memory | `Q4G_NGRAM=lock` | +0.3 %; dropped (above) |
| prompt batches of 4096 | serve setting | out of memory at boot |

[attempts/README.md](attempts/README.md) has every attempt, with the reasons.

## 4. Finishing on the test host

Llama's steps, in order, are in [FILL-G12.md](FILL-G12.md): build this commit, check the config, run the greedy
sweep and BetterBench, then write the numbers into the docs with `tools/fill_placeholders.py`. The serve config
(`serve/coder-default.yaml` and `serve/coder-default.env`) comes from llama's commit `fd5924d`, which turns on
`Q4G_I8_HOLD=3` and `Q4G_HC=2`; this branch changes only documents.

Before the merge into main:
- `python3 tools/fill_placeholders.py build/g12-values.txt --check` ends with `no placeholders left`.
- `benchmark/release/` holds the run, with `run.txt` naming the same commit as the README.
- The merge goes through a pull request, on Patrick's yes.
- The sitting tools in `tools/g9/` and `tools/g7/` stay in the release ([TESTS.md](TESTS.md)).

## 5. What comes next

- **The drafter.** Higher acceptance (65-82 % today) is the largest gain that fits the current rules: each 5 points
  is worth roughly 3-4 % (a guess). The draft-head variants, a draft rescoring kernel and the smaller MTP block
  (B11, `tools/g7`) come first.
- **Radiance's dense rows as plugin copies.** The q6_K and q5_K rows and the logits head, copied the way hc was
  and then sped up: 0.4-1.1 ms a step (a guess). Then B19's register hold for the dense rows and the downs
  (0.1-0.3 ms each, a guess).
- **Prefill.** Matrix-core tiles sized for about 80 rows an expert, and the fixed ~127 ms a request with MTP on.

Each still has to be byte-identical to the depth-1 reference, keep the base weights and the 256 MiB BAR as they
are, and stay at a 262,144-token context.
