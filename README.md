# gguf-on-radiance

> **Work in progress. Not a release.** Tested on one machine (one card, one model file). It works
> there; expect rough edges, and expect to rebuild when Radiance changes. Steps below were written from
> the author's scripts and notes and have not been replayed from a clean machine.

Out-of-tree plugins that let stock **Radiance 2.9.0** serve llama.cpp **GGUF** files directly (their own
block types, no requantising) on an AMD **R9700** (gfx1201, 32 GB). No Radiance core patches.

The only model tried is ISTA-DASLab's **Qwen3.8-Flash-Next GSQ-RCO Coder** IQ1_M GGUF (their quant, used as released; every number here is for that quant). The architecture plugin and
tensor handling are specific to that model's layout. Another model would need its own architecture plugin
and may need more block types. With the Coder: text, tool calls and images work, and the server boots at
a context of 65,536, 131,072 and 262,144.

| plugin | does |
|---|---|
| `plugins/ggufimport` | reads the GGUF's blocks during conversion |
| `plugins/qwen4exp_gguf` | the architecture, serving a GGUF's own blocks; carries Radiance's DFlash2 drafter code for this architecture |
| `plugins/q4g_kernels` | GPU rows for q4_K, iq4_xs, iq2_s, iq3_s and Q2_0 (Radiance 2.9.0 has none); matrix-core (WMMA) prompt rows for them and for iq4_nl; **int8 expert decode** for iq2_s, iq4_nl, iq3_s, q2_0 and iq3_xxs (compile-time `-DQ4G_I8`, run-time `Q4G_I8=1`); plain `embed_lookup` rows per block type (a DFlash2 drafter reads the GGUF token embedding with them); **chained forms** of the decode launches (see Chained launches) |
| `plugins/q4g_ref` | CPU reference rows, for the checks only |

## Tested on

- One AMD R9700 (32 GB), a host with 40 GB of RAM (39 GiB visible), Linux, rootless `podman`, ROCm kernel
  driver on the host (`/dev/kfd`, `/dev/dri`). The box is a QEMU guest with a 256 MiB BAR (no resizable BAR).
- **Radiance 2.9.0, pinned** (`docker.io/stilldeadcode/radiance:2.9.0`, source tag `v2.9.0`, commit `acd90986`).
  The plugins use Radiance's plugin ABI and copy parts of its headers and kernels, so **they must be
  rebuilt, and may need changes, for every Radiance release.** Nothing here has been tried on another
  release, card or machine.

## From a clean machine

Disk: plan for about **170 GB free**: GGUF 59 GB, converted `.rad` 56 GB, container images about 25 GB
(the SDK image is 23.5 GB on top of a 22 GB ROCm image, which share layers), plus the compiler cache,
the extra builds and scratch. The `.rad` includes a 26.8 GB n-gram table that the server reads from disk,
so keep it on a fast drive and leave RAM for the page cache. (Estimates from the author's disk use.)

1. **Host.** Install `podman`, `git`, `python3`, `curl` and a ROCm-capable kernel driver for the card.
   Your user must be able to open `/dev/kfd` and `/dev/dri`. `numpy` is needed by `tests/kld.py` and the DFlash2 tools.
2. **Get this repository and the references.**
   - A Radiance v2.9.0 checkout (`RADIANCE_SRC`; used by `tests/run.sh` and `tests/kld.py`):
     `git clone --branch v2.9.0 https://codeberg.org/StillDeadcode/radiance`
   - A llama.cpp release whose directory contains `libggml-base.so` (`LLAMA_CPP_DIR`; the reference decoder
     for the checks; tested with build b12738).
3. **Download the model** (about 59 GB; check the licence notes in `THIRD_PARTY.md` first). From
   <https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF> take the two IQ1_M shards
   (`...IQ1_M-00001-of-00002.gguf`, `...-00002-of-00002.gguf`) and `mmproj-Qwen3.8-Flash-Next-BF16.gguf`
   into one folder, e.g. with `hf download ... --local-dir MODELDIR`.
4. **Build the SDK image** (pulls the runtime and ROCm images, about 25 GB):

       podman build -t localhost/radiance-sdk:2.9.0 -f sdk/Containerfile sdk

5. **Build the plugins** (long: the large kernel units take many minutes uncached; the tree is always
   mounted at `/p` so ccache hits survive):

       tests/build_variants.sh            # exact -> build/cmake, int8 -> build/cmake-i8 and build/serve-i8-5
       tests/build_variants.sh i8m4 i8x   # optional: int8 up to 4 token rows; iq3_xxs int8 at any count (KLD test)

   The exact build (`build/cmake`) is what conversion and the checks use. The int8 build (`build/serve-i8-5`)
   is the served one: its kernels are compiled in but only used when the server runs with `Q4G_I8=1`.
6. **Convert** (CPU only, about 40 minutes, 24 GB of RAM for the container, writes about 56 GB):

       tests/build_stubs.sh        # test-only stub rows: a CPU conversion needs them declared
       tools/convert.sh WORKDIR MODELDIR/...IQ1_M-00001-of-00002.gguf MODELDIR/mmproj-Qwen3.8-Flash-Next-BF16.gguf build/model/qwen3.8-flash-next-coder-iq1_m.rad

7. **Serve** (foreground; nothing else may use the card; listens on 127.0.0.1:5810 only):

       tests/serve_i8_five.sh                        # the current setup: int8 build, MTP depth 1 (serve/coder-mtp.yaml)
       tools/serve.sh build/model/qwen3.8-flash-next-coder-iq1_m.rad serve/coder.yaml   # exact build, no speculation

   Stop with `podman stop q4g-serve`. `tests/start_server.sh [CONFIG]` restarts the container and waits for
   `/health`; `Q4G_HOME` picks the plugin build and `Q4G_ENV` passes extra `podman -e` flags.
8. **Smoke test.**

       curl -s http://127.0.0.1:5810/health
       curl -s http://127.0.0.1:5810/v1/chat/completions -H 'Content-Type: application/json' \
         -d '{"model":"qwen3.8-flash-next-coder","messages":[{"role":"user","content":"Say hello."}],"max_tokens":40}'

   `python3 -I tests/mtp_bench.py out.json` times decode on a code, a prose and a tool-call prompt.

### Serving configurations

All use `max-model-len 262144`, one sequence, `kv-cache-dtype i8`, `placement expert_tiered`, the n-gram
table read from disk, a 4 GiB host pool and `gpu-headroom-mib: 96`.

| file | speculation | use |
|---|---|---|
| `serve/coder-mtp.yaml` | MTP head, 1 token a step | **the current setup** |
| `serve/coder.yaml` | none | the plain build, and the first smoke test |
| `serve/coder-d0.yaml` | none | same settings as `coder.yaml`; the name the speed, sweep and quality scripts use |
| `serve/coder-kld.yaml` | none, `log: trace` | `tests/kld_run.sh`: the logits probe |
| `serve/coder-dflash2-3.yaml`, `-7.yaml` | DFlash2 drafter, 3 or 7 tokens | only with a container that holds the drafter (below); slower than MTP |

### Build and run-time switches

| switch | where | effect |
|---|---|---|
| `-DQ4G_I8` | CMake `CMAKE_CXX_FLAGS` and `CMAKE_HIP_FLAGS` | compile the int8 expert decode kernels |
| `-DQ4G_I8_MAXM=N` | same | token rows the int8 kernels take (default 2; 4 helps MTP depth 2 and 3 verify steps) |
| `-DQ4G_I8_XXS_ALLM` | same | iq3_xxs int8 at every token count (KLD test build only) |
| `Q4G_I8=1` | server environment | use the int8 kernels (otherwise the exact decode kernels run) |
| `Q4G_I8_TYPES=a,b` | server environment | which types take the int8 kernel (default all five) |
| `Q4G_FORCE_DECODE=1` | server environment | **test only:** run the decode kernels on prompts too (KLD) |
| `Q4G_NO_WMMA=1` | server environment | turn the matrix-core prompt rows off |
| `Q4G_NO_CHAIN=1` | server environment | the plugin answers "no chaining" for every row (A/B runs) |
| `Q4G_IQ2S_SB2=1` | server environment | store iq2_s routed experts (K a multiple of 512) as two-block super-blocks in memory at load (`q4g_sb2.h`): same bytes and values, aligned loads; the file on disk is not touched |

### Drafting with the MTP head (optional; the head is not reproducible from these scripts yet)

`serve/coder-mtp.yaml` drafts one token a step with the MTP head from StillDeadcode's Flash-Next IQR-V4
quant (<https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4>, Qwen Community License 1.0; not
bundled). `tools/drafter.py` and `tools/skeleton.py --mtp-list/--mtp-donor` describe the head, but
`tools/convert.sh` does not add it. The author's served container got the head by `rad-convert --in-place`
from a donor container, followed by a hand patch of the head's nine norm gains (+1) to what
`tools/drafter.py` now writes. **No full reconversion with the head has been run since.**

### Drafting with the DFlash2 drafter (optional; measured, slower than MTP)

`tests/dflash_convert.sh WORKDIR SHARD1.gguf DRAFTER.gguf MODEL.rad` appends the drafter
`nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF` (Q4_0, Apache-2.0 per its card) to the `.rad` in place
(+0.9 GB). It runs `tools/dflash_gguf.py` (GGUF to a Hugging Face directory, bf16), `tools/lm_head_shard.py`
(the 2-bit draft head is quantised from the target's `lm_head.weight`, which the skeleton only stubs) and
`rad-convert --draft-model --max-spec 7 --in-place` with `tools/dflash_df2.rules`; the header of the script
gives the undo. While the drafter is in the file it **replaces the MTP head** for every config that reads
it, and the plugin build must carry the plain `embed_lookup` rows (this tree does). `DRY=1` prepares the
inputs without converting.

## Results

Single-request, no concurrency, `betterbench run --quick --no-concurrency` (`tests/speed_table.sh`),
five-format int8 build, 2026-12-12. Prompt processing in tok/s (median of 8 requests):

| prompt | 2K | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|
| MTP off | 3,347 | 3,338 | 3,282 | 3,264 | 3,208 |
| MTP depth 1 | 2,772 | 3,162 | 3,223 | 3,228 | 3,226 |

Decode in tok/s. The first three rows are greedy, 700 tokens (median of 3 runs, `tests/mtp_sweep.sh`); the
last is BetterBench's weighted decode (weights code 0.3, reasoning 0.2, prose 0.15, json 0.15, file_edit
0.1, summarization 0.1; median decode per category, then weighted):

| | MTP off | MTP depth 1 |
|---|---|---|
| code | 61 | 86 |
| prose | 59 | 77 |
| tool calls | 61 | 85 |
| BetterBench weighted decode | 59.9 | 75.7 |

Time to first token (median of the 40 short requests): 121 ms with MTP off, 127 ms with depth 1. A run
right after a boot reads lower for prompt processing (2,844 to 3,147 tok/s): let the card settle, or
repeat. The int8 expert kernels are decode only; prompt processing is the matrix-core rows.

**MTP depth** (same build, geomean of code/prose/tool, `tests/mtp_sweep_report.py`): depth 0 60.2, **depth
1 82.5**, depth 2 66.0, depth 3 65.2 tok/s. The int8 kernels take at most 2 token rows (`Q4G_I8_MAXM`), so
depth 2 and 3 verify steps run the exact kernels; with `-DQ4G_I8_MAXM=4` depth 2 is 81.7 and depth 3 80.8,
still no better than depth 1. Depth 1 stays. Acceptance at depth 1: 78 % code, 63 % prose, 81 % tool.
`num-speculative-tokens: auto` resolves to depth 3 on this container.

**DFlash2** (same build and prompts, median of 3, geomean of code/prose/tool):

| | geomean tok/s | code | prose | tool | ms/step |
|---|---|---|---|---|---|
| MTP depth 1 | 82.5 | 86 | 77 | 85 | |
| DFlash2, 3 tokens (block 4) | 55.9 | 66 | 45 | 59 | 35.4 |
| DFlash2, 7 tokens (block 8) | 33.1 | | | | 69.6 |

DFlash2 accepts 21-41 % of its drafts with 3 tokens. It loses to MTP depth 1 here, so the served build
stays on MTP. Reference steps (ms): no drafting 16.5, a 4-row verify with the int8 cap lifted to 4
28-33, DFlash2 3 tokens 35.4. A 7-token step verifies 8 rows, which exceeds the int8 token cap (4 in the
test build), so those rows run the exact kernels; that explains the 69.6 ms. The drafter itself is already int8 (all large linears, group 128 + fwht128) with a
2-bit draft head; its share of a 3-token step is estimated at 6-10 ms, not profiled. Acceptance is below
the published figures; see Known issues.

**Correctness.** The matrix-core rows were judged by KL divergence against the build before them, not by
identical output (a last-bit change in one layer shifts about 0.2 % of the next layer's top-10 expert
picks): mean KLD 0.055-0.07 over 100 fixed prompts, one next-token position each, against 0.055 for the
control (the older decode kernel forced onto prompts); the same build restarted gives 0. The int8 expert
kernels: kernel error 0.54-0.58 % rms (1 to 4 token rows) against the exact kernels; four formats (iq2_s, iq4_nl, iq3_s, q2_0)
KLD mean 0.063 over 90 positions against the build (mark 0.083 = 1.5x the control 0.055), p99 0.50. The
iq3_xxs decoder is bit-exact against llama.cpp (`tests/decoder_check.sh`); **the five-format KLD run was
not completed.**

**Quality.** GSM8K 5-shot, first 150 problems, greedy, the matrix-core build (`tests/quality.sh`): 96/150 =
64.0 % (stderr 3.9), and 44 of the 150 replies were blank (Known issues). No quality number exists for the
int8 build; `tests/overnight.sh` is the written, not yet run, pass for it.

## Chained launches

The decode launches have chained forms: the wait on the previous kernel is inside the kernel instead of
a barrier packet (Radiance's `r4dchain`). The plugin exports `rad_kernel_chain` (2 for every row; 0 with
`Q4G_NO_CHAIN=1`). `r4d_chain.h` is a modified copy: it flushes the scalar data cache (`s_dcache_inv`,
`s_wait_kmcnt 0`, gfx12) before it reads the chain record (matches upstream Radiance PR 1104). Chained
forms exist for the gemv rows, the embedding row, the int8 expert kernels (all five types) and the
regroup; 57 chained kernels in the gfx1201 assembly, in each the flush and wait come before the first
load of the record. Still plain: MoE rows of 5-16 tokens and every tiled/matrix-core launch.

**This cannot be tested on the author's machine.** The engine turns chaining off there ("kernel arguments
are in host memory": a 256 MiB BAR in a QEMU guest; it needs resizable BAR). So the chain code has no run-time effect
here: with and without `Q4G_NO_CHAIN=1` the greedy outputs are byte-identical (82.6 vs 81.6 tok/s, the
same code path). The expected gain, 0.5-0.9 ms a step, is an estimate. Forcing it with
`RADIANCE_AQL_HOST_CHAIN=1` was not run because it may hang the GPU. On a machine with resizable BAR,
compare `Q4G_NO_CHAIN=1` against the default with `tests/mtp_sweep.sh`.

## Where the time goes, and what was tried

A decode step without drafting is 16.5 ms. Profiled (`tests/prof_delta.py`; profile times run high per op):
the largest op is the hyper-connection read/write (`hc_write_read` bf16, 91 calls a step at about 43.8 us),
about 19 % of the step; the routed expert launches are the next largest group.

| idea | status | evidence |
|---|---|---|
| int8 expert decode (five types) | **in the served build** | faster expert kernels at 1-2 tokens (`tests/moe_bench.sh`); decode 71.6 to 82.5 tok/s at depth 1 (`Q4G_I8=0` against 1) |
| raise the int8 token cap to 4 (`Q4G_I8_MAXM=4`) | built, not served | makes MTP depth 2 and 3 tie depth 1, no better |
| expert decode kernel: more parallelism | no gain | block-count cap 256 to 1024 changed nothing; 30 of 56 us per launch is decode, not loads (`tests/moe_bench.sh`) |
| scalar-register spill fix (reload setup arguments from kernarg) | rejected | spills 33 to 13.5 per kernel, outputs bit-identical, but kernels 20 % slower (`tests/spill_count.py`, `tests/moe_bench_ab.sh`); a `__noinline__` setup helper is the untried fallback |
| LDS swizzle / regroup fusion | dropped | swizzle cannot raise resident rows for these shapes; regroup fusion saves 0.4-1.5 % of a step |
| hyper-connection fix 1 (preloaded bf16 prologue, swizzled LDS) | **not started** | about 3-5 us of 43.8 us a call, 91 calls a step: 0.3-0.5 ms (about 2 %), unmeasured; needs about 3,000 lines of libr4d copied |
| hyper-connection fix 2 (kernels A and B in one grid) | not started | 2-4 us a call, least certain |
| shared-expert launch fusion (step A) | not started | 4 launches a layer, about 0.2-0.75 ms a step |
| fused activations (step B) | not started | two separate launches of about 7.5 us, 46 times a step |
| chained launches | built, untestable here | see above |

**Static audit of the built kernels** (gfx1201 assembly audit, 517 kernels; research-session figures, not rerun here).

- Missing scalar-cache invalidate before reading the chain record: found in `r4d_chain.h`; **fixed** (the flush in our copy, after upstream PR 1104).
  Done check not yet rerun: `radisa check` on `q4g_kernels.o` should report 133 kernels, 0 errors.
- SGPR lane spills: 52 of 133 kernels, worst in the routed-expert gemv kernels. Our attempted fix was 20 % slower and is rejected (table above).
- Three iq3_s matrix-core kernels sit at the 256-VGPR cap; benign.
- `q4g_wmma.hip` has no chained forms, so prefill launches cannot chain.
- LDS swizzle and regroup fusion were judged not worth it (swizzle cannot raise resident rows; fusion saves 0.4-1.5 % of a step).

**Source audit of Radiance 2.9.0 (read, mostly unverified at run time).**

- The bf16 `hc_write_read` row exists upstream (it folds the write into kernel A at M <= 8, two dispatches);
  every *fast form* in `r4d_hc_bf16.hip` is still gated on E4M3 weights. The Coder's mixing weights are bf16.
- Rows resolve per M band in `server.kernels` order; a plugin row for M 1-8 should leave other bands to
  libr4d. Read from `docs/PLUGIN.md`, not tested. The engine log shows `q4g_kernels` ahead of `libr4d`.
- `--debug-selection` prints no table, so which row runs a given op is inferred from plugin order and the
  profile, not shown (including whether the `iq3_xxs` int8 row is the one selected).
- Conversion goes through a generated skeleton checkpoint (`tools/skeleton.py`) and the importer plugin
  rather than reading the GGUF directly. PR #1099 is not needed: stock 2.9.0 has the IQ4_NL plane gather.
- DFlash2 for `qwen4exp` is already in 2.9.0 core (`arch/common/rad_block_dflash2.h`,
  `abi/rad_spechub.h`); this repository only converts the drafter and supplies the embedding rows.

## Checks and tools

| script | needs | what it does |
|---|---|---|
| `tests/build_variants.sh` | SDK image | the builds the other scripts expect (exact, int8, int8 cap 4, iq3_xxs-all-M) |
| `tests/run.sh GGUF`, `tests/decoder_check.sh`, `tests/plan_check.sh`, `tests/tokenizer_check.sh` | CPU, `LLAMA_CPP_DIR`, `RADIANCE_SRC` | import, decoder (bit-exact against llama.cpp), conversion-plan and tokenizer checks |
| `tests/wmma_check.sh TYPE...` | the card, `LLAMA_CPP_DIR` | the matrix-core kernels against llama.cpp's dequantiser, plain and expert-routed |
| `tests/moe_bench.sh [i8]`, `tests/moe_bench_ab.sh` | the card | times the expert decode kernel outside the server (int8 against exact; before/after of a kernel change) |
| `tests/wmma_peak.cpp` | the card | sustained matrix-core rate for bf16, f16, fp8 and int8 (176 / 179 / 349 / 353 TFLOP/s or TOP/s). Compile with `hipcc --offload-arch=gfx1201 -O3 -x hip` in the SDK image |
| `tests/spill_count.py`, `tests/prof_delta.py` | a kernel assembly / a profile-ops log | spill counts per kernel; per-op device time per step |
| `tests/kld_run.sh`, `tests/kld_refs.sh`, `tests/kld.py` | a running server, numpy, `RADIANCE_SRC` | full next-token distributions from a build, the two reference sets, and the KL divergence between builds |
| `tests/mtp_bench.py`, `tests/mtp_sweep.sh`, `tests/mtp_sweep.py`, `tests/mtp_sweep_report.py` | the card | decode speed and acceptance; the MTP depth sweep (needs `build/sweep/long-context.txt`, a ~32K-token source file you supply) |
| `tests/speed_table.sh` | the card, `betterbench` (set `BETTERBENCH` if not on PATH) | the two BetterBench quick runs behind the speed table |
| `tests/quality.sh`, `tests/gsm8k_raw.py` | `LM_EVAL_DIR`, `NLTK_DATA`; `GSM8K_REFERENCE` for `gsm8k_raw.py prompts` | GSM8K 5-shot and IFEval through lm-eval; GSM8K one question at a time with every raw reply kept |
| `tests/overnight.sh` | all of the above, `build/gsm8k/prompts.jsonl`, `build/kld/ref2.multi.npy` and `ctl2.multi.npy` | one background pass: KLD (four then five formats), speed, GSM8K exact/four/five, then restores the server. Not yet run |
| `tests/serve_i8_five.sh`, `tests/serve_i8.sh` | the int8 build | serve five formats / four formats with MTP depth 1 |
| `tests/dflash_convert.sh`, `tools/dflash_gguf.py`, `tools/lm_head_shard.py` | numpy, SDK image | the DFlash2 append (above) |
| `tools/convert.sh`, `tools/skeleton.py`, `tools/tokenizer.py`, `tools/vision.py`, `tools/drafter.py`, `tools/gguflib.py` | | the conversion path: skeleton checkpoint, tokenizer and chat template from the GGUF's metadata, vision tower from the mmproj |

Raw BetterBench data for the final MTP depth 1 setup: [`benchmark/`](benchmark/).

## Roadmap

What stands between this build and finished, in dependency order, with what each item unlocks: [ROADMAP.md](ROADMAP.md).

## Known issues

- **Accuracy of the int8 build against the exact build is not established.** KLD covers four formats on 90
  positions only; the five-format KLD, the long-run GSM8K and IFEval of the int8 build have not run
  (`tests/overnight.sh` is the plan).
- **GSM8K (5-shot, first 150, greedy): 96/150 = 64.0 %, 44 of 150 replies blank, cause unknown.** On the
  106 non-blank items 96 are right. The saved records hold only the reply text, so blank-with-many-tokens
  cannot be told from blank-with-none. A theory that it is the model thinking is unchecked; the legacy
  completions endpoint streams raw text, so generated thinking would show in the text. Replaying a few
  blank ids at depth 0 and reading the finish reason would settle it.
- **Long-context output differs from depth 0 at every MTP depth, depth 1 included:** on a 44K-token prompt
  the greedy text diverges within the first ~300 characters (short prompts are byte-identical). Cause not
  investigated.
- **DFlash2 acceptance is low (10-41 % of drafts) and three conversion choices are unconfirmed.** The GGUF
  states none of: `enc.output_norm` to `hidden_norm` and `output_norm` to `norm` (consistent with the norm
  gain ranges Radiance documents), the tap ids `[5,15,25,35,45]` = the GGUF's `target_layers` minus one
  (agrees with the model card), and the conv base-kernel axis order (consistent: tap 0 is about 1.0, tap 1
  about 0). All three look right but nothing confirms them. Also open: whether the drafter was trained on
  the hyper-connection read or a stream mean (Radiance measured 56 % against 45 % first-position
  acceptance on Qwen4), the Q4_0 rounding of the GGUF, and the IQ1_M target's noisier hidden states. 7-token
  output differs from depth 0 on every prompt.
- **The MTP head cannot be added with these scripts** (above).
- **Chaining is untestable on the author's machine** (above).
- Largest prompt actually tested: about 64K tokens (44K for the MTP sweep). The server boots at 262,144
  context, but nothing near that length has been sent.
- Decode uses the plain gemv path, not libr4d's grouped or matrix-core ones; decode is about 44 % of the
  card's memory bandwidth.
- One machine, one card, one model file. `tests/quality.sh` and `tests/overnight.sh` assume an lm-eval
  install and reference data you supply.

## Licences

Apache-2.0 (`LICENSE`). Third-party code (Radiance, llama.cpp, one part ported from
`mikoskinen/r9700-exact-serving`) and the model licences are in `THIRD_PARTY.md`. You fetch the model
files yourself and convert them locally; check their licences before publishing any converted
container.
