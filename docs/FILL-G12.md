# Filling in the 14 Dec release numbers (G12)

**Done on 14 Dec, with two changes:** the greedy sweep was stopped after its untimed first round, so the greedy
figures are the `6dd89f4` run's, and BetterBench ran with `QUICK=1`. [RELEASE.md](RELEASE.md) (14 Dec, section 4)
has the details. That run has since moved to `benchmark/archive/2026-12-14-release-b19h3-hc1/`, and
`benchmark/release/` holds the final config's run. The steps below are kept as written.

The release documents hold placeholders, written as the name in double braces, for every number that the
release's own runs produce. Llama runs the steps below on the release commit, writes one `NAME=value` line for
each placeholder into `build/g12-values.txt`, and fills them all with one command (step 5).

The placeholders sit in `README.md` (Results), `docs/RELEASE.md` (section 2) and `benchmark/README.md` (the
`release/` line).

## 1. The release commit

The release is llama's `fd5924d` (main merged into g9-stack, with `Q4G_I8_HOLD=3` and `Q4G_HC=2` in
`serve/coder-default.env`) with this documents branch merged in:

```
git fetch github g12-docs && git merge --no-edit FETCH_HEAD     # on fd5924d; documents only, no conflicts expected
grep -E '^Q4G_(I8_HOLD|HC)=' serve/coder-default.env              # expect Q4G_I8_HOLD=3 and Q4G_HC=2
REL=$(git rev-parse --short HEAD); echo $REL                      # G12_COMMIT
```

Every run below uses this commit, with no local edits (`git status --short` empty).

## 2. Build and check

```
tools/build.sh                         # build/release, with -DQ4G_I8; build/release/COMMIT must name $REL
tools/serve_default.sh --check
```

## 3. Greedy sweep: tok/s and ms a step

The same sitting script and prompts as every earlier served result (3 rounds, depth 1, forced chaining, vision
tower in VRAM through `serve/coder-mtp.yaml`), with the release switches on, against the recorded H0 reference:

```
BASE="-e Q4G_I8=1 -e RADIANCE_AQL_HOST_CHAIN=1 -e Q4G_I8_TRI=1 -e Q4G_I8_WIDE=1"
BASE_ENV="$BASE" SHA_QUICK=1 YOLO_DRAFTER=none YOLO_IDS="B19.h3 HC.1" BRANCH=$REL OUT=build/g9/g12-release \
  bash tools/g9/g9_sitting.sh yolo
```

It must end `yolo done: output matches the reference byte for byte`, and its serve log must hold
`Q4G_HC=2 (HC1 preload)`. The numbers are in `build/g9/g12-release/results.md`, row `yolo`.

| placeholder | value | where in results.md (row `yolo`) | format |
|---|---|---|---|
| `G12_DATE` | the day of the run | | `14 Dec 2026` |
| `G12_CODE_TOKS` | code tok/s | column Code | one decimal |
| `G12_PROSE_TOKS` | prose tok/s | column Prose | one decimal |
| `G12_TOOL_TOKS` | tool-call tok/s | column Tool | one decimal |
| `G12_LONG_TOKS` | long-prompt tok/s | column Long | one decimal |
| `G12_GEOMEAN` | geomean tok/s | column Geomean | two decimals |
| `G12_CODE_MS` | ms a step, code | column ms/step c/p/t/l, first value | as printed |
| `G12_PROSE_MS` | ms a step, prose | the same column, second value | as printed |
| `G12_TOOL_MS` | ms a step, tool calls | third value | as printed |
| `G12_LONG_MS` | ms a step, long prompt | fourth value | as printed |
| `G12_COMMIT` | the release commit | `$REL` from step 1 | seven characters |

## 4. BetterBench, no concurrency phase (about an hour)

With the card free and nothing else running:

```
tools/bench_default.sh release
```

The run lands in `benchmark/release/`. The numbers are in `benchmark/release/summary.md`:

| placeholder | value | where in summary.md | format |
|---|---|---|---|
| `G12_BB_DATE` | the day of the run | `run.txt`, line `date:` | `14 Dec 2026` |
| `G12_BB_DECODE` | weighted decode tok/s | the **Combined** line, `decode t/s median ≈` | one decimal |
| `G12_BB_TTFT` | time to first token, p50, ms | the **Combined** line, `TTFT p50 ≈` | whole ms |
| `G12_BB_UPDATE_P99` | update gap p99, ms | the **Combined** line, `update p99 ≈` | one decimal |
| `G12_BB_PP_2K` | prefill tok/s at the 2K target | prefill table, row 2000, `PP t/s median` | whole, with a comma (`2,883`) |
| `G12_BB_PP_8K` | at 8K | row 8000 | as above |
| `G12_BB_PP_16K` | at 16K | row 16000 | as above |
| `G12_BB_PP_32K` | at 32K | row 32000 | as above |
| `G12_BB_PP_64K` | at 64K | row 64000 | as above |
| `G12_BB_TRUNC` | runs stopped at the token limit | line `Stopped at max_tokens`, the number before `/160` | whole number |

Check `run.txt`: `repo commit` and `build commit` must both be `$REL`, and `switches` must list
`Q4G_I8_HOLD=3 Q4G_HC=2` beside the other four.

## 5. Fill in and commit

```
cat > build/g12-values.txt <<'EOF'
G12_COMMIT=...
G12_DATE=...
...
EOF
python3 tools/fill_placeholders.py build/g12-values.txt --check   # lists what it would replace and what is left
python3 tools/fill_placeholders.py build/g12-values.txt           # must end: no placeholders left
git add README.md docs benchmark/README.md benchmark/release
git commit -m "release: G12 greedy and BetterBench numbers ($REL)"
```

The script refuses a name that no document uses, so a typo shows up at once. If the greedy run is not identical to
the reference, or either run stops on an error, fill nothing and report it.
