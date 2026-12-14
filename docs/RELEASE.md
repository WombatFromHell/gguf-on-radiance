# Finishing the release

The steps from this branch to the release, with a place for each result still in flight. A result that
lands fills its row here and its line in `serve/coder-default.env`; the README's numbers come last, from the
final benchmark run.

## 1. Kernel and config results

A switch joins `serve/coder-default.env` only if it is kept under the keep rule: output byte-identical to the
reference, its own kernel bench faster beyond that bench's spread, and ms a step not slower than the reference
beyond the reference's spread. A dropped switch gets its row in [attempts/README.md](attempts/README.md).

Served results on build 6d6a9b2, MTP depth 1, forced chaining, against the reference with every switch off
(geomean 86.03 tok/s). All byte-identical.

| item | switch | geomean tok/s | in the default |
|---|---|---|---|
| B1, int8 down kernels three rows a wave | `Q4G_I8_TRI=1` | 86.61 (+0.7 %) | yes |
| B2-W, int8 gate_up row loads issued together | `Q4G_I8_WIDE=1` | 86.32 (+0.3 %); kernel bench 14.6 µs saved | yes |
| **B1 with B2-W** | both | **86.97 (+1.1 %)**: code 90.9, prose 82.1, tool 88.2, long 77.9 | **the release default** |
| B14.r2, dense iq4_nl rows two a wave | `Q4G_GV_ROWS=2` | 86.34 alone, 86.74 with B1 (build aed6407) | not yet: aed6407 has never been served with every switch off, so part of the gain may be the build's |

Dropped (B16, B17, B2-2, B14.r3, B6 on the iq4 types) are in [attempts/README.md](attempts/README.md).

<!-- FINAL-SWITCHES: B14.r2 joins serve/coder-default.env only if an all-off run on its build shows the gain is the switch's. -->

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

- The sitting tools in `tools/g9/` and `tools/g7/` stay in the release ([TESTS.md](TESTS.md)).
- Code for dropped switches stays behind its switch, off by default, unless you choose to remove it.
- The merge into main goes through a pull request.
