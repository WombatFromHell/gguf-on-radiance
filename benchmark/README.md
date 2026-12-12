# BetterBench run: the final MTP depth 1 setup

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
