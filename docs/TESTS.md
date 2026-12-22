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
| `i8m4` | `build/cmake-i8m4` | `-DQ4G_I8 -DQ4G_I8_MAXM=4` (the same as `i8` since the cap's default became 4) |
| `i8m16` | `build/cmake-i8m16` | `-DQ4G_I8 -DQ4G_I8_MAXM=16 -DQ4G_HC_MAXM=16` (several requests at once) |
| `i8x` | `build/cmake-i8x` | `-DQ4G_I8 -DQ4G_I8_XXS_ALLM` |
| `fma` | `build/cmake-fma` | `-DQ4G_I8 -DQ4G_I8_MAXM=4 -DQ4G_FMA`: the kernels with fused multiply-add (`-ffp-contract=fast`), to size what exact rounding costs. Not the same bits; not for serving |

## Correctness

| script | needs | checks |
|---|---|---|
| `tests/run.sh GGUF`, `tests/decoder_check.sh`, `tests/host_check.sh`, `tests/plan_check.sh`, `tests/tokenizer_check.sh` | CPU, `LLAMA_CPP_DIR`, `RADIANCE_SRC` | import, the block decoders (bit-exact against llama.cpp), the int8 dots, prompt fragments and packers, the conversion plan, the tokenizer |
| `tests/rerank_ref_test.py` (`tests/rerank_ref_test.cpp`) | CPU, a C++ compiler, numpy | the `logit_rerank` rows over q6_K and q8_0 heads: the kernel's order run on the host against a float64 dot product, ties, pads and rescoring in place |
| `tests/rerank_ref_test.py --gpu tests/rerank_gpu_check.sh` | the card, the SDK image | the same cases on the GPU, which must match the host's run bit for bit, with the head given both as `[rows, row bytes]` and as declared (`[rows, n_embd]`); it must end `all passed` |
| `tests/wmma_check.sh TYPE...` | the card, `LLAMA_CPP_DIR` | the matrix-core kernels against llama.cpp's dequantiser, plain and expert-routed |
| `tests/kld_run.sh`, `tests/kld_refs.sh`, `tests/kld.py` | a running server, numpy, `RADIANCE_SRC` | full next-token distributions from a build, and the KL divergence between builds |
| `tests/quality.sh`, `tests/gsm8k_raw.py` | `LM_EVAL_DIR`, `NLTK_DATA` | GSM8K 5-shot and IFEval through lm-eval; GSM8K one question at a time with every reply kept |
| `tests/overnight.sh` | all of the above | KLD, speed and GSM8K in one unattended pass |

## Speed

| script | needs | measures |
|---|---|---|
| `tests/moe_bench.sh [i8]`, `tests/moe_bench_ab.sh` | the card | the expert decode kernel outside the server. It passes `Q4G_I8`, `Q4G_I8_HOLD`, `Q4G_I8_TRI`, `Q4G_I8_WIDE` and `Q4G_I8_QUAD` through; without `Q4G_I8=1` an int8 build still times libr4d's exact expert kernels |
| `SO=PLUGIN.so tests/so_tests.sh TEST ARGS...` (`tests/so_shim.cpp`) | the card, the SDK image | `wmma_check`, `rows_check`, `moe_bench` or `gemv_bench` against a finished plugin, as the engine loads it; no arguments builds them, in half a minute instead of the 40 the kernel files take. `wmma_check` needs `LLAMA_CPP_DIR`. `python3 tests/rerank_ref_test.py --gpu tests/rerank_so_check.sh` does the same for the rescoring rows. The matrix-core cases that call a kernel directly are skipped; the entry-point cases reach the same kernels |
| `tests/claim_guard.sh PLUGIN.so` | nothing: it only reads the plugin's claim table | every row the plugin publishes, against the engine's op schemas (`RADIANCE_SRC`). A row on a stock op the schema has no `type` param for is selected on geometry alone, so it can take another model's op — the plain embed rows were selected for a bf16 token embedding and the step aborted. The default publication must be clean on its own; `--gated` publishes the `Q4G_GGML_ROWS` rows and checks each against `tests/claim_manifest.txt`. Exit 1 on anything unjustified |
| `tests/quad_check.sh` | the card | `Q4G_I8_QUAD` (int8 expert passes of 4 token rows, i8m4 build) against passes of 2, every int8 type at 1-4 tokens, with the release forms; each pair must print the same checksum |
| `tests/rows_check.sh [-D...] -- TYPE N K [TOP_K] [M...]` (`tests/rows_check.cpp`) | the card, the SDK image | whether a token's expert output depends on how many tokens share the step: a routing like the model's, every row of an M-token launch against the same token alone, bit for bit, at M = 1-16, with the experts touched and the time; exit 1 on a difference. `tools/concurrency/rows_checks.sh OUT [MAXM]` runs it on every int8 type with the release forms, at 1-4 rows by default (the two-slot build) |
| `tests/conc_bench.py ref OUT` / `conc N OUT REF [--stagger S]` | a running server | N requests at once (or S seconds apart, so prompts prefill beside decode in mixed steps): each one's tok/s and text against the same request alone, the total tok/s, drafts accepted, mixed steps ([tools/concurrency/RUNBOOK.md](../tools/concurrency/RUNBOOK.md)) |
| `tools/concurrency/kernel_resources.sh OUT BUILD...` | the SDK image, no GPU | each build's gfx1201 kernels: VGPRs, SGPRs, LDS, spills and the waves a SIMD they allow, and whether two builds hold the same instructions |
| `tests/moe_bench_w64.sh`, `tests/moe_bench_w64_ab.sh` | the SDK image; the card for `_ab` | the expert kernels built for wave64 against wave32 |
| `tests/gemv_bench.sh` | the card | the dense decode rows (q4_K, iq4_xs, iq4_nl, q5_K, q6_K), with checksums; recompiles the kernel file |
| `tests/gemv_so_bench.cpp` | the card, the SDK image | a built plugin's dense decode row, loaded from its `.so` as the engine does, so no kernel file is recompiled; `SOB_ROW=NAME` times another row, such as Radiance's `gemm_nt_ggml_qk256_gemv` in `libr4d.so`. Prints a checksum and the median µs; `tools/rows/bench/sob.sh` runs it |
| `tests/hc_bench.sh N HC LOWRANK ITERS` (`tests/hc_bench.cpp`) | the card, the SDK image | the plugin's hc forms (HC0, HC1, HC2) against libr4d's own `hc_read` and `hc_write_read`, every output byte at 1-8 rows (1-16 on a `-DQ4G_HC_MAXM=16` build with `Q4G_HC_ROWS=16`), every row against itself alone, and a time a launch; it must end `all identical`. The served shape is `2560 4 320 200` |
| `tests/wmma_peak.cpp` | the card | sustained matrix-core rate (bf16, f16, fp8, int8) |
| `tests/mtp_bench.py`, `tests/mtp_sweep.sh`, `tests/mtp_sweep.py`, `tests/mtp_sweep_report.py` | the card | greedy decode speed and draft acceptance on code, prose, tool-call and long prompts; the MTP depth sweep (the long prompt is `build/sweep/long-context.txt`, a ~32K-token file you supply) |
| `tests/speed_table.sh` | the card, `betterbench` | BetterBench quick runs at depth 0 and 1 |
| `tests/spill_count.py`, `tests/prof_delta.py` | a kernel assembly, a profile log | register spills per kernel; device time per op a step |

## Sitting tools

For anyone repeating the speedup work recorded in [attempts/README.md](attempts/README.md). The run sheets are kept as they
were run: they name the test host (`llama`), its paths and branches that have since been merged or dropped, so read them
as records, not as instructions.

| folder | does | run sheet |
|---|---|---|
| `tools/g9/` | a full A/B sitting on the test host: the reference, every switch alone and all together, kernel benches (`kbench`), register and occupancy counts (`regs`), cache and trace tests, the quantise-cost bench (`quant_cost.sh`) | `tools/g9/RUN.md`, `tools/g9/CACHE.md`, `tools/g9/NEXT.md` (section 0 and 0b: the 14 Dec round) |
| `tools/g7/` | re-encodes the MTP head's routed experts in a copy of the pack (the smaller-drafter test, B11) | `tools/g7/README.md` |
| `tools/drafter/` | the drafter round: `accept/accept_sweep.sh` serves configs in turn against plain depth 1 and reports tok/s, tokens a step, acceptance and whether each text matches (`accept_report.py`); `trace_diff.py` splits kernel traces by depth; `routing_overlap.py` reads expert overlap from a routing log | `tools/drafter/RUNBOOK.md`, `tools/drafter/DRAFT-COST-PLAN.md` |
| `tools/attn/` | the 17-18 Dec round: served A/Bs of one-row verify attention and of Radiance's chained dense rows, and the kernel trace and gap reports | `tools/attn/README.md` |
| `tools/rows/` | the 18 Dec round: dense-row benches at 1-8 token rows, served A/Bs, the sampled-request workload (`serve/w5.py`) that measured draft coupling, and kernel-trace scripts | `tools/rows/README.md` |

All need the card except `regs`, `tools/g7`'s conversion and `tools/drafter`'s report scripts, which run on the CPU.
`tools/g9/dryrun.sh` and `tools/g7/test/g7_test.py` check the scripts without a GPU.

## Support files and dropped paths

| file | what |
|---|---|
| `tests/build_stubs.sh`, `tests/stub_kernels.cpp` | the stub rows a CPU conversion needs (`tools/build.sh` runs it) |
| `tests/make_synthetic.py`, `tests/subset_gguf.py`, `tests/jobs.py`, `tests/tok_corpus.py`, `tests/p1_check.cpp` | inputs and checkers of the correctness scripts above |
| `tests/kbench_gpu.sh` | Radiance's `rad-kbench` over the plugin's ops, with the pack's weights, against `q4g_ref` |
| `tests/start_server.sh`, `tests/serve_i8_five.sh`, `tests/serve_i8.sh` | start a test server on a given build, with all five int8 expert types or four |
| `tests/sb2/run.sh` | host-only checks of the dropped `Q4G_IQ2S_SB2` layout |
| `tools/fetch_mtp_head.py` | the donor for `tools/pack.sh`: the MTP head's byte ranges of StillDeadcode's container, as a sparse file |
| `tools/changed.py` | run by `tools/pack.sh`: the tensors the converter must not copy from the donor |
| `tools/check_pack.py` | run by `tools/pack.sh`: fails if any weight of a pack is all zeros |
| `tools/convert.sh` | the conversion without the MTP head; `tools/pack.sh` replaced it, and `tests/dflash_convert.sh` still builds on it |
| `tests/dflash_convert.sh`, `tools/dflash_gguf.py`, `tools/lm_head_shard.py` | add the dropped DFlash2 drafter to a pack |
| `tools/fill_placeholders.py` | filled the 14 Dec release's numbers into the documents; not used since |
| `tools/package.sh` | the release tarball, its checksum and manifest |
