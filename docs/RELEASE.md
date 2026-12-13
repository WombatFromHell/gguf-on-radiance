# Finishing the release

The steps from this branch to the release, with a place for each result still in flight. A result that
lands fills its row here and its line in `serve/coder-default.env`; the README's numbers come last, from the
final benchmark run.

## 1. Kernel and config results

A switch joins `serve/coder-default.env` only if it is kept under the keep rule: output byte-identical to the
reference, its own kernel bench faster beyond that bench's spread, and ms a step not slower than the reference
beyond the reference's spread. A dropped switch gets its row in [attempts/README.md](attempts/README.md).

| item | switch | result | in the default |
|---|---|---|---|
| B1, int8 down kernels three rows a wave | `Q4G_I8_TRI=1` | kept: geomean 86.03 to 86.61 tok/s (+0.7 %) | yes |
| B15, more gate_up rows in flight | `Q4G_I8_PIPE=1` or `Q4G_I8_WIDE=1` | _pending: kernel bench_ | _pending_ |
| B14, dense iq4_nl rows two or three a wave | `Q4G_GV_ROWS=2` or `3` | _pending: kernel bench, then one served run_ | _pending_ |
| B16, token rows quantised once a layer (convert-once) | _set by its patch_ | _pending: cost bench (`tools/g9/quant_cost.sh`), then the patch_ | _pending_ |
| B6 on the iq4 types only (dense early or next loads) | `Q4G_GV_EARLY=1` and/or `Q4G_GV_NEXT=1`, with `Q4G_GV_TYPES=iq4_xs,iq4_nl` | _pending: kernel bench_ | _pending_ |
| traces: own time per kernel, instruction counters, one thread trace | none | _pending: sizes B17 and the hyper-connection decision_ | |

<!-- FINAL-SWITCHES: when a row above is settled, write its result here, then edit serve/coder-default.env. -->

## 2. Build, pack and check on the test host

```
git switch release-prep && git pull --ff-only
tools/build.sh
tools/serve_default.sh --check
```

The pack needs rebuilding only if a change touches the conversion (`tools/skeleton.py`, `tools/drafter.py`,
`tools/vision.py`, `tools/tokenizer.py`, `plugins/ggufimport`); otherwise the existing
`build/model/qwen3.8-flash-next-coder-iq1_m.rad` serves.

## 3. The final benchmark

On the test host, with the card free and nothing else running:

```
tools/bench_default.sh final
git add benchmark/final && git commit -m "benchmark: final BetterBench run, default setup"
```

[benchmark/README.md](../benchmark/README.md) lists what lands in the folder.

## 4. Fill in the numbers

- README "Results": the four rows, from `benchmark/final/summary.md`, and the run's date.
- `benchmark/README.md`: the headline line for `final/`.

## 5. Before merging into main

- The sitting tools in `tools/g9/` and `tools/g7/` were marked "drop before merge" on `g9-stack`. Decide
  whether they stay in the release as tools or leave with the merge (they are documented in [TESTS.md](TESTS.md)).
- Code for dropped switches stays behind its switch, off by default, unless you choose to remove it.
- The merge into main goes through a pull request.
