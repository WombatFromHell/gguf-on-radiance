# tools/rows: the 18 Dec 2026 row-scaling and drafting test scripts

Scripts and small configs only. Results, traces and logs are not included; the figures are in
[docs/attempts/README.md](../../docs/attempts/README.md) (the 18 Dec round) and
[docs/releases/v0.1.1.md](../../docs/releases/v0.1.1.md). The scripts use absolute paths under `build/` of the test
host, and the served ones need the card to themselves (llama-swap stopped).

| path | does |
|---|---|
| `bench/sob.sh` | runs `tests/gemv_so_bench.cpp` (built to `build/gemv_so_bench`) in the SDK image against a plugin `.so`, passing `Q4G_GV_RPW`, `Q4G_GV_K56`, `Q4G_GV_RPW_M2`, `Q4G_GV_RPW_M3` and `SOB_ROW` through; `SO=` picks the `.so` |
| `bench/t1.sh`, `bench/t1b.sh`, `bench/t1c.sh` | the dense decode rows at 1-8 token rows: one weight row a wave (`Q4G_GV_RPW=1`) and the rows-per-wave choices at 2 and 3+ token rows (`Q4G_GV_RPW_M2`, `Q4G_GV_RPW_M3`) against the built-in rule; checksums must match |
| `bench/fma.sh` | the exact build against the `-DQ4G_FMA` sizing build (`tests/build_variants.sh fma`), time only |
| `serve/run7.sh` | served A/B of `Q4G_GV_K56=1` (and `Q4G_GV_RPW=1`) at MTP depth 1 and 2: `w4.py` ms a step, the greedy reference prompts, the 7 cross-length prompts and 2 requests at once, text compared byte for byte; it takes `cfg-d1.yaml`, `cfg-d2.yaml`, `w4.py` and `cross_bench.py` from `tools/attn` (branch `attn-rows`) |
| `serve/run9.sh`, `serve/w5.py`, `serve/cfg/` | sampled requests (temperature 1.0, top_p 0.95, top_k 20, fixed seeds, the code, prose, tool-call and SQL prompts) one and two at a time: tok/s, ms a step, tokens a step and draft acceptance from `/metrics`, for each config in `serve/cfg/` (depth 1 and 2, draft coupling, adaptive depth, block verify, depth 3 adaptive) |
| `serve/run10.sh` | the same sampled workload plus greedy 2-at-once, on the i8m4 and i8m16 builds |
| `prof/trace.sh` | one traced boot under `rocprofv3 --kernel-trace` in the SDK image, as `tools/attn/prof/run5.sh` (branch `attn-rows`), with its `w4.py` workload |
| `prof/trace_mid.py` | each kernel's own time a decode step, compared across traces (the middle 60 steps of the last 240) |
| `prof/shapes.py` | kernel time grouped by name and grid, from a trace CSV |
| `prof/gv_isa.py SO DIR` | instruction counts of a kernel in a plugin `.so` (`v_dual`, packed ops, `s_delay_alu`) |

`serve/run7.sh`, `serve/run10.sh` and `prof/trace.sh` read `tests/conc_bench.py` from a checkout at `build/conc/src` and the
long-context file `build/attn/sweep/long-context.txt` (not committed; any ~60,000-character source file), as the
`tools/attn` scripts do.
