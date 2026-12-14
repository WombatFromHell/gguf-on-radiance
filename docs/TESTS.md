# Checks and test tools

None of these is needed to build, pack or serve. They check the plugins against llama.cpp and time the
kernels. Several need references you supply: a Radiance v2.9.0 checkout (`RADIANCE_SRC`, from
<https://codeberg.org/StillDeadcode/radiance>, tag `v2.9.0`) and a llama.cpp release directory with
`libggml-base.so` (`LLAMA_CPP_DIR`, tested with build b12738).

## Builds

`tests/build_variants.sh [VARIANT...]`, in the SDK image:

| variant | output | flags |
|---|---|---|
| `exact` | `build/cmake` | none |
| `i8` | `build/cmake-i8`, copied to `build/serve-i8-5` | `-DQ4G_I8` |
| `i8m4` | `build/cmake-i8m4` | `-DQ4G_I8 -DQ4G_I8_MAXM=4` |
| `i8x` | `build/cmake-i8x` | `-DQ4G_I8 -DQ4G_I8_XXS_ALLM` |

## Correctness

| script | needs | checks |
|---|---|---|
| `tests/run.sh GGUF`, `tests/decoder_check.sh`, `tests/plan_check.sh`, `tests/tokenizer_check.sh` | CPU, `LLAMA_CPP_DIR`, `RADIANCE_SRC` | import, the block decoders (bit-exact against llama.cpp), the conversion plan, the tokenizer |
| `tests/wmma_check.sh TYPE...` | the card, `LLAMA_CPP_DIR` | the matrix-core kernels against llama.cpp's dequantiser, plain and expert-routed |
| `tests/kld_run.sh`, `tests/kld_refs.sh`, `tests/kld.py` | a running server, numpy, `RADIANCE_SRC` | full next-token distributions from a build, and the KL divergence between builds |
| `tests/quality.sh`, `tests/gsm8k_raw.py` | `LM_EVAL_DIR`, `NLTK_DATA` | GSM8K 5-shot and IFEval through lm-eval; GSM8K one question at a time with every reply kept |
| `tests/overnight.sh` | all of the above | KLD, speed and GSM8K in one unattended pass |

## Speed

| script | needs | measures |
|---|---|---|
| `tests/moe_bench.sh [i8]`, `tests/moe_bench_ab.sh` | the card | the expert decode kernel outside the server |
| `tests/gemv_bench.sh` | the card | the dense decode rows, with checksums |
| `tests/hc_bench.sh N HC LOWRANK ITERS` (`tests/hc_bench.cpp`) | the card, the SDK image | the plugin's hc forms (HC0, HC1, HC2) against libr4d's own `hc_read` and `hc_write_read`, every output byte at 1-8 rows, and a time a launch; it must end `all identical`. The served shape is `2560 4 320 200` |
| `tests/wmma_peak.cpp` | the card | sustained matrix-core rate (bf16, f16, fp8, int8) |
| `tests/mtp_bench.py`, `tests/mtp_sweep.sh`, `tests/mtp_sweep.py`, `tests/mtp_sweep_report.py` | the card | greedy decode speed and draft acceptance on code, prose, tool-call and long prompts; the MTP depth sweep (the long prompt is `build/sweep/long-context.txt`, a ~32K-token file you supply) |
| `tests/speed_table.sh` | the card, `betterbench` | BetterBench quick runs at depth 0 and 1 |
| `tests/spill_count.py`, `tests/prof_delta.py` | a kernel assembly, a profile log | register spills per kernel; device time per op a step |

## Sitting tools

Part of the release, for anyone repeating the speedup work recorded in [attempts/README.md](attempts/README.md).

| folder | does | run sheet |
|---|---|---|
| `tools/g9/` | a full A/B sitting on the test host: the reference, every switch alone and all together, kernel benches (`kbench`), register and occupancy counts (`regs`), cache and trace tests, the quantise-cost bench (`quant_cost.sh`) | `tools/g9/RUN.md`, `tools/g9/CACHE.md`, `tools/g9/NEXT.md` (section 0 and 0b: the 14 Dec round) |
| `tools/g7/` | re-encodes the MTP head's routed experts in a copy of the pack (the smaller-drafter test, B11) | `tools/g7/README.md` |

Both need the card except `regs` and `tools/g7`'s conversion, which run on the CPU. `tools/g9/dryrun.sh` and
`tools/g7/test/g7_test.py` check the scripts without a GPU.
