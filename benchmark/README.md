# Benchmark

BetterBench (<https://github.com/GGZ14/BetterBench>) runs against the default setup, one folder a run.

| folder | run |
|---|---|
| `release/` | the final config, TODO-BETTERBENCH-PASSES, TODO-BETTERBENCH-DATE on `TODO-BETTERBENCH-BUILD` (B1, B2-W, B19.h3, HC1, rescoring): TODO-BETTERBENCH-DECODE tok/s weighted decode, TODO-BETTERBENCH-TTFT ms TTFT p50, prefill TODO-BETTERBENCH-PP-LOW to TODO-BETTERBENCH-PP-HIGH tok/s; TODO-BETTERBENCH-TRUNC runs hit the token limit |
| `archive/2026-12-14-release-b19h3-hc1/` | the 14 Dec release, a quick run (5 passes a category), on `fb9269e` (B1, B2-W, B19.h3, HC1; no rescoring): 82.4 tok/s weighted decode, 137 ms TTFT p50, prefill 2,662 to 3,100 tok/s; 29 of 40 runs hit the token limit |
| `archive/2026-12-13-release-b1-b2w/` | the previous release, 13 Dec 2026 on `38d2f73` (B1, B2-W): 79.6 tok/s weighted decode, 125 ms TTFT p50, prefill 2,883 to 3,126 tok/s; 120 of 160 runs hit the token limit |
| `archive/` (the rest) | earlier runs (12 Dec 2026, MTP depth 1, before forced chaining and B1) |

## Running it

On the host with the card, with the pack built and nothing else using the card:

```
tools/bench_default.sh release
```

It starts the default config (`tools/serve_default.sh --bg`), sends three short untimed requests so the card
settles, then runs

```
betterbench run --endpoint http://127.0.0.1:5810/v1 --model qwen3.8-flash-next-coder --no-concurrency \
  --name flashnext-coder-release --out benchmark/release/results.json --note ...
```

and stops the server. A full run is 20 measured passes for each category (about an hour); `QUICK=1` takes
BetterBench's 5-pass `--quick` instead. `KEEP=1` leaves the server running. `BETTERBENCH=PATH` if it isn't on
`PATH`. It refuses to start while any container runs or a `tools/g9/g9_sitting.sh` run is going, and refuses
a folder that already holds results.

The phases are BetterBench's single-stream decode (eight categories, weighted code 0.3, reasoning 0.2,
prose 0.15, json 0.15, file_edit 0.1, summarization 0.1) and the prefill sweep at 2K, 8K, 16K, 32K and 64K
prompt tokens. `--no-concurrency` leaves out the load sweep, which a one-request server can't use.

## What a run folder holds

| file | what |
|---|---|
| `results.json` | BetterBench's raw results, with the run's notes |
| `results.html` | its charted report, one offline file |
| `summary.md` | `betterbench report results.json` |
| `run.txt` | date, repo and build commits, switches, BetterBench version and options |
| `coder-default.yaml`, `coder-default.env` | the config and switches served |
| `serve-notes.txt` | the server log's lines on placement, chaining, warnings and errors (the full log stays in `build/`) |
| `betterbench.log` | BetterBench's console output |

Notes recorded in each run: `engine=radiance`, `engine_version=2.9.0`, `quant=iq1_m`, `kv=i8`, `spec=mtp1`,
`tp=1`, `seqs=1`, `ctx=262144`, `vision=ram`, `chain=forced`, `phase`, `switches`, `patch`,
`plugins_commit`, `build_commit`. The `host` field in the JSON is the machine's hostname.

The model is ISTA-DASLab's GSQ-RCO IQ1_M quant of Qwen3.8-Flash-Next Coder, used as released; every number
depends on it.
