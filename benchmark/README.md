# Benchmark

BetterBench (<https://github.com/GGZ14/BetterBench>) runs against the default setup, one folder a run. `release/` is
v0.1.1's run and the newest one: v0.1.2 changed only the config and has no run of its own. Earlier runs are in `archive/`.

| folder | run |
|---|---|
| `release/` | v0.1.1, its default config (the scheduler keys and 1 GiB prefix cache that v0.1.2 replaced; two slots, MTP depth 1 with draft coupling, rescoring), a full run (20 passes a category) with a concurrency sweep at 1 and 2 requests, 18 Dec 2026 on `fd5831c`, Radiance 2.10.1, served through llama-swap: 96.0 tok/s weighted single-stream decode, 124 ms TTFT p50, prefill 2,675 to 3,215 tok/s; 93.3 tok/s at one request and 127.1 tok/s total at two; 97 of 160 runs hit the token limit |
| `archive/2026-12-16-two-slot/` | two slots on Radiance 2.9.0 (`max-num-seqs: 2`, the 4-row int8 cap, `host-pool-mib: 4096`, no `flex` keys), a full run with a concurrency sweep at 1 and 2 requests, 16 Dec 2026 on `6897baa`: 119.3 tok/s total at two requests and 87.9 at one; 88.8 tok/s weighted single-stream decode, 133 ms TTFT p50, prefill 2,123 to 2,968 tok/s |
| `archive/2026-12-15-release-rerank/` | the 15 Dec final config on Radiance 2.9.0 (one slot; B1, B2-W, B19.h3, HC1, rescoring), a full run, no concurrency phase, on `6f32943`: 91.3 tok/s weighted decode, 125 ms TTFT p50, prefill 3,137 to 3,216 tok/s |
| `archive/2026-12-14-release-b19h3-hc1/` | the 14 Dec release, a quick run (5 passes a category), on `fb9269e` (B1, B2-W, B19.h3, HC1; no rescoring): 82.4 tok/s weighted decode, 137 ms TTFT p50, prefill 2,662 to 3,100 tok/s |
| `archive/2026-12-13-release-b1-b2w/` | the 13 Dec release on `38d2f73` (B1, B2-W): 79.6 tok/s weighted decode, 125 ms TTFT p50, prefill 2,883 to 3,126 tok/s |
| `archive/` (the rest) | the 12 Dec runs (MTP depth 1, before forced chaining and B1) |

Runs before `release/` used Radiance 2.9.0 and other builds and settings, so their figures are not a measure of any one change.

## Running it

On the host with the card, with the pack built and nothing else using the card:

```
tools/bench_default.sh my-run      # any folder name that holds no results yet
```

It starts the default config (`tools/serve_default.sh --bg`), sends three short untimed requests so the card
settles, then runs

```
betterbench run --endpoint http://127.0.0.1:5810/v1 --model qwen3.8-flash-next-coder --no-concurrency \
  --name flashnext-coder-my-run --out benchmark/my-run/results.json --note ...
```

and stops the server. A full run is 20 measured passes for each category (24 minutes for `release/`, with the concurrency sweep); `QUICK=1` takes
BetterBench's 5-pass `--quick` instead. `KEEP=1` leaves the server running. `BETTERBENCH=PATH` if it isn't on
`PATH`. It refuses to start while any container runs or a `tools/g9/g9_sitting.sh` run is going, and refuses
a folder that already holds results.

The phases are BetterBench's single-stream decode (eight categories, weighted code 0.3, reasoning 0.2,
prose 0.15, json 0.15, file_edit 0.1, summarization 0.1) and the prefill sweep at 2K, 8K, 16K, 32K and 64K
prompt tokens. `--no-concurrency` leaves out the load sweep. `release/` was run through llama-swap with the
sweep at 1 and 2 requests instead (`--config config.json`, which holds `{"concurrency_levels": [1, 2]}`); its
`run.txt` has the options.

## What a run folder holds

| file | what |
|---|---|
| `results.json` | BetterBench's raw results, with the run's notes |
| `results.html` | its charted report, one offline file |
| `summary.md` | `betterbench report results.json` |
| `run.txt` | date, repo and build commits, switches, BetterBench version and options |
| `coder-default.yaml`, `coder-default.env` | the config and switches served |
| `config.json` | BetterBench's config, where the run set one (the concurrency levels) |
| `serve-notes.txt` | the server log's lines on placement, chaining, warnings and errors (the full log stays in `build/`) |
| `betterbench.log` | BetterBench's console output |

Notes recorded in each run: `engine`, `engine_version`, `quant`, `kv`, `spec`, `tp`, `seqs`, `ctx`, `vision`, `chain`,
`phase`, `switches`, `patch`, `plugins_commit`, and `served_by` where the run went through llama-swap. `release/`
records `engine_version=2.10.1`, `spec=mtp1-coupled` and `draft_coupling=on`. The `host` field in the JSON is the
machine's hostname.

The model is ISTA-DASLab's GSQ-RCO IQ1_M quant of Qwen3.8-Flash-Next Coder, used as released; every number
depends on it.
