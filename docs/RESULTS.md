# Results

One row per pack, every row measured the same way, so a new model or quant is one more row. A dash is not measured yet.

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
