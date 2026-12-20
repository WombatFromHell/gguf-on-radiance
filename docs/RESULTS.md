# Results

One row per pack, every row measured the same way, so a new model or quant is one more row. A dash is not measured yet.

Measured on:

- One R9700 (32 GB) in a QEMU guest with a 256 MiB BAR, 40 GB of RAM (39 GiB visible), Linux, rootless
  podman, the ROCm kernel driver on the host.
- Radiance 2.10.1, pinned: `docker.io/stilldeadcode/radiance:2.10.1`, source tag `v2.10.1`, commit `fb0b4a3c`.
  The plugins use Radiance's plugin ABI and copy parts of its headers and kernels, so each Radiance release
  needs a rebuild and may need changes.

<!-- table: tools/results.py -->
| model | quant | cards | VRAM for all weights, GiB | KL mean | KL p99 | top-1 | decode, tok/s | two requests, total tok/s | prefill at 32K, tok/s | KV tokens | system RAM for 2 x 256K, GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next (StillDeadcode) | iqr-v4 | 2 | 62.0 | 0.0224 | 0.29 | 94.93 % | - | - | - | - | - |
| Qwen3.8-Flash-Next (StillDeadcode) | fp8-iq4r-moe | 2 | 62.3 | 0.0250 | 0.34 | 94.54 % | - | - | - | - | - |
| Qwen3.8-Flash-Next | GSQ-RCO IQ3_S | 1 | 50.7 | - | - | - | - | - | - | - | 46 (48 GB machine) |
| Qwen3.8-Flash-Next | GSQ-RCO IQ3_XXS | 1 | 43.5 | - | - | - | - | - | - | - | 38 (40 GB machine) |
| Qwen3.8-Flash-Next | GSQ-RCO IQ2_XS | 1 | 36.2 | - | - | - | - | - | - | - | 31 (32 GB machine) |
| Qwen3.8-Flash-Next | GSQ-RCO Q2_0 | 1 | 34.8 | - | - | - | - | - | - | - | 30 (32 GB machine) |
| Qwen3.8-Flash-Next Coder | GSQ-RCO IQ1_M | 1 | 27.2 | - | - | - | 96.0 | 127.1 | 3,124 | 524,288 (i8) | 22 (24 GB machine) |
| Qwen3.8-27B | GSQ-RCO IQ3_XXS (llama.cpp) | 1 | 9.0 | 0.0629 | 0.67 | 90.86 % | - | - | - | - | - |
| Qwen3.8-27B (StillDeadcode) | iq4r-v4 | 1 | 13.5 | 0.0046 | 0.04 | 97.82 % | - | - | - | - | - |
<!-- end -->

- **VRAM for all weights**: the bytes of the weights the GPU computes with, the size to compare KL by. Not in it: what the engine
  keeps out of VRAM (the token embedding and the vision tower in system RAM, the n-gram table on disk) and the draft head. For
  the 27B it is what the engine loaded. Flash-Next's experts don't all fit on one card: the rest of these bytes sit in system RAM.
- **KL**: how far the pack's next-token predictions are from the bf16 model's, in nats; lower is better. It is the mean over
  the text the model wrote itself, with Radiance's own tool (`kld-ref`) on StillDeadcode's reference recording, the one
  behind the figures on the Radiance packs' cards. KV cache bf16, no drafts. p99 is the worst 1 % of positions; top-1 is how
  often the most likely token is the same. The tool reads documents as prompts, so the int8 expert decode kernels are not in
  it; `tests/kld.py` measures those. [KL.md](KL.md) says how to do it yourself. Each model has
  its own reference, so compare KL only between quants of one model. Flash-Next Coder is scored against the unpruned model, so its pruning counts.
- The **Qwen3.8-27B** rows are KL only, on the public set of StillDeadcode's
  [challenge](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge): 1,167,650 positions. Its card gives
  iq4r-v4 0.0044 on the private set, so the two sets agree to about 5 %.
- **Speed**: [BetterBench](../benchmark/README.md), 20 passes a category, on one R9700, with two requests of 128K tokens
  each configured and MTP depth 1. Decode is the weighted single-stream figure. The n-gram rows its prompts read are already
  in RAM, as they come from a fast SSD; a pack on a hard disk is far slower on new text.
- The **Flash-Next Coder** speeds are the release run's ([benchmark/release](../benchmark/release/summary.md)): two requests of 256K each, so
  its KV pool is twice the size.
- **KV tokens**: what the KV pool holds in the speed run, and its format.
- **System RAM**: worked out, not measured: the least a machine needs for two requests of 256K each with an `i8` KV cache, 20 GDN
  snapshots a request, a 1 GiB prefix cache and 6 GiB for the rest of the system, and the next usual size up. It comes
  from the sizes in the GGUF and Radiance's startup figures (`system_ram` in `tools/results.py`).

## Add a row

```
MODEL=PACK.rad tools/measure.sh NAME speed
MODEL=PACK.rad tools/measure.sh NAME kl REFDIR
tools/results.py sizes PACK FIRST-SHARD.gguf       # for the system RAM column
```

`NAME` is a `tools/serve_default.sh` name. The figures go to `benchmark/results/PACK.json`, where `model`, `quant`, `cards` and
`order` are filled in by hand, and `tools/results.py table` redraws the table.

## Flash-Next Coder in detail

Measured on one R9700 with Radiance 2.10.1 and v0.1.1's default config. v0.1.2 and v0.1.3 have the same plugin code, v0.1.4's
kernels time the same,
and the config changes were measured separately ([docs/releases/v0.1.2.md](releases/v0.1.2.md)). Earlier figures,
on Radiance 2.9.0, are in `benchmark/archive/` and [docs/attempts/history/](attempts/history/).

BetterBench, 20 passes a category, with its concurrency sweep at 1 and 2 requests (`benchmark/release/`, 18 Dec
2026, build `fd5831c`, served through llama-swap with `reasoning-effort: low`, temp 0.7):

| | value |
|---|---|
| weighted single-stream decode, tok/s | 96.0 |
| time to first token, p50 | 124 ms |
| update gap, p99 | 30.1 ms |
| prefill 2K / 8K / 16K / 32K / 64K, tok/s | 2,675 / 2,969 / 3,003 / 3,124 / 3,215 |

| requests at once | total tok/s | decode per request, tok/s (median) | TTFT p50 |
|---|---|---|---|
| 1 | 93.3 | 99.9 | 123 ms |
| 2 | 127.1 | 67.7 | 143 ms |

97 of the 160 decode runs stopped at the token limit, many of them still in the thinking phase, so the decode
figure mostly measures thinking. The prefill targets are nominal: BetterBench's prompts come out shorter (medians
1.6K, 6.0K, 11.8K, 23.6K and 47.1K tokens). Two requests give 1.36 times the total of one, and each runs a third
slower; a request's text can differ from what it gives alone. Two full-length (251K-token) requests run together,
and with v0.1.2's prefix cache short requests sent right after them keep their speed
([docs/CONCURRENCY.md](CONCURRENCY.md#the-elastic-kv-pool-two-full-length-requests)).

Draft coupling, the same build and config with it off and on, sampled requests at the server defaults (temperature
1.0, top_p 0.95, top_k 20; code, prose, tool-call and SQL prompts, fixed seeds; 2 rounds):

| | coupling off | coupling on |
|---|---|---|
| drafts accepted | 66 % | 76-79 % |
| one request, tok/s | 91.6 | 97.3 |
| two requests at once, total tok/s | 123-127 | 130-136 |

The time a step is the same either way; the gain is the extra drafts accepted. Greedy requests are not coupled and
give the same text with it off and on.

Greedy decode, one request at a time, MTP depth 1 (`tests/conc_bench.py ref`, each prompt sent twice, the mean of the
second and third of 3 boots; 17 Dec 2026 on main `78696ef`, whose default kernels v0.1.1 keeps):

| prompt | tok/s | ms a step | tokens a step |
|---|---|---|---|
| code | 98.6 | 18.6 | 1.84 |
| prose | 94.8 | 18.6 | 1.77 |
| tool calls | 101.7 | 18.7 | 1.91 |
| SQL | 94.0 | 18.6 | 1.76 |
| a long-context prompt | 94.8 | 19.5 | 1.86 |

Decode slows as a request's context grows (greedy, one request, measured under a kernel tracer, which adds a little):

| context | ms a step |
|---|---|
| 1K | 18.8 |
| 32K | 22.2 |
| 128K | 25.5 |
| 246K | 29.6 |

The likely cause is experts moving to host RAM as the KV cache grows
([docs/attempts/README.md](attempts/README.md#why-decode-slows-with-context)).

Drafter rescoring (`Q4G_DRAFT_RERANK=1`), measured greedy on Radiance 2.9.0 against the same build with it off,
raised acceptance from 74.7 % to 85.4 % and tokens a step from 1.749 to 1.856, with identical text.
