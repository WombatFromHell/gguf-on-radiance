> Moved here from `benchmark/` on the release branch. The first run is now `2026-12-12-direct-vision-vram/`,
> the second `2026-12-12-llama-swap-vision-ram/`.
> `2026-12-13-release-b1-b2w/` is the 13 Dec release run (B1 and B2-W, build `38d2f73`), moved here from
> `benchmark/final/` when the 14 Dec release replaced it; it has its own `summary.md` and `run.txt`.
> `2026-12-14-release-b19h3-hc1/` is the 14 Dec release run (B1, B2-W, B19.h3 and HC1, build `fb9269e`, a quick
> run of 5 passes a category), moved here from `benchmark/release/` when the final config (with drafter rescoring)
> replaced it; it has its own `summary.md` and `run.txt`.

# BetterBench runs: the final MTP depth 1 setup

`results.json` (raw data) and `results.html` (charted report) of one `betterbench run --quick --no-concurrency`, 2026-12-12,
named `flashnext-coder-iq1m-i8-d1-final`.

**The model is an ISTA-DASLab quant, used as released.** It is the GSQ-RCO IQ1_M GGUF of Qwen3.8-Flash-Next Coder
(<https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF>), converted to Radiance's `.rad` container by this
repository's tools without requantising its blocks. Everything measured here depends on that quant: the speed (IQ1_M blocks are small),
and the quality, which this run does not measure.

Setup: Radiance 2.9.0, one R9700, the five-format int8 build (`Q4G_I8=1`, token cap 2), MTP head, 1 token a step
(`serve/coder-mtp.yaml`), KV `i8`, one sequence. Notes recorded in the run: engine, engine_version, quant, kv, spec=mtp1, tp, seqs, phase, patch, plugins_commit.
The `host` field in the JSON is the machine's hostname.

Headline (this run): weighted decode median **74.9 tok/s**, TTFT p50 144 ms, update p99 36.1 ms; 26 of 40 decode runs stopped at
`max_tokens` (a thinking model, so those measure the thinking phase). Prefill median tok/s at 2K / 8K / 16K / 32K / 64K targets
(1,552 / 5,970 / 11,852 / 23,620 / 47,136 prompt tokens): 2,423 / 2,842 / 2,967 / 3,094 / 3,169.

The README's speed table comes from two earlier runs on the same build and setup (depth 1 at 2K: 2,772; weighted decode 75.7). This run's 2K
prefill is lower (2,423); the first prefill points vary with how settled the card is, and nothing was changed between runs.

## Second run: through llama-swap, vision tower in RAM (`llama-swap-vision-ram/`)

Same model (the ISTA-DASLab GSQ-RCO IQ1_M quant, as released), same build and settings, served by llama-swap as `qwen3.8-flash-next-coder`
with `vision-tower-placement: ram` (the 857 MiB encoder tower pinned in host RAM instead of VRAM; the token embedding is in host RAM by
default). Run: `betterbench run --quick --no-concurrency`, notes include `vision=ram` and `served_via=llama-swap`.

| | first run (direct, tower in VRAM) | second run (llama-swap, tower in RAM) |
|---|---|---|
| weighted decode | 74.9 tok/s | 77.6 tok/s |
| TTFT p50 | 144 ms | 127 ms |
| update p99 | 36.1 ms | 33.4 ms |
| prefill 2K / 8K / 16K / 32K / 64K | 2,423 / 2,842 / 2,967 / 3,094 / 3,169 | 3,228 / 3,238 / 3,215 / 3,219 / 3,227 |

29 of 40 decode runs hit `max_tokens` (26 in the first run). The decode difference is inside the run-to-run spread seen earlier (75.7 and 74.9 for
the same setup); the 2K prefill difference is more likely the card being settled than the placement. Two changes at once (route and placement), so this
is not a clean A/B of the placement.
> `2026-12-15-release-rerank/` is the 15 Dec final config's run (drafter rescoring, one slot, build `6f32943`, Radiance
> 2.9.0), moved here from `benchmark/release/` when the v0.1.1 run replaced it; it has its own `summary.md` and `run.txt`.
> `2026-12-16-two-slot/` is the 16 Dec two-slot run with its concurrency sweep (build `6897baa`, Radiance 2.9.0), moved
> here from `benchmark/two-slot/` at the same time.
