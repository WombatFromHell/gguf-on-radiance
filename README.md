# gguf-on-radiance

> **Work in progress. Not a release.** Tested on one machine. It works there; expect rough edges, and
> expect to rebuild when Radiance changes. Accuracy against the previous build has **not** been
> compared (see Known issues).

Out-of-tree plugins that let stock **Radiance 2.9.0** serve llama.cpp **GGUF** files directly (their
own block types, no requantising) on an AMD **R9700** (gfx1201, 32 GB). No Radiance core patches.

The only model tried is the **Qwen3.8-Flash-Next GSQ-RCO Coder** IQ1_M GGUF. Its architecture plugin
and tensor handling are specific to that model's layout, and the GPU kernels cover five block types
(q4_K, iq4_xs, iq2_s, iq3_s, Q2_0; iq4_nl through stock rows). Another model would need its own
architecture plugin and may need more block types. With the Coder: text, tool calls and images work, and
the server boots at a context of 65,536, 131,072 and 262,144.

| plugin | does |
|---|---|
| `plugins/ggufimport` | reads the GGUF's blocks during conversion |
| `plugins/qwen4exp_gguf` | the architecture, serving a GGUF's own blocks |
| `plugins/q4g_kernels` | GPU rows for q4_K, iq4_xs, iq2_s, iq3_s and Q2_0 (Radiance 2.9.0 has none), and matrix-core (WMMA) prompt rows for them and for iq4_nl |

## Tested on

- One AMD R9700 (32 GB), a host with 40 GB of RAM (39 GiB visible), Linux, rootless
  `podman`, ROCm kernel driver on the host (`/dev/kfd`, `/dev/dri`).
- **Radiance 2.9.0, pinned** (`docker.io/stilldeadcode/radiance:2.9.0`, source tag `v2.9.0`, commit
  `acd90986`). The plugins use Radiance's plugin ABI and copy parts of its headers and kernels, so
  **they must be rebuilt, and may need changes, for every Radiance release.** Nothing here has been
  tried on another release, card or machine.

## From a clean machine

Disk: plan for about **170 GB free**: GGUF 59 GB, converted `.rad` 56 GB, container images about 25 GB
(the SDK image is 23.5 GB on top of a 22 GB ROCm image, which share layers), plus the compiler cache and
scratch. The `.rad` includes a 26.8 GB n-gram table that the server reads from disk, so keep it on a
fast drive and leave RAM for the page cache. (Estimates from the author's disk use.)

1. **Host.** Install `podman`, `git`, `python3`, `curl` and a ROCm-capable kernel driver for the card.
   Your user must be able to open `/dev/kfd` and `/dev/dri`.
2. **Get this repository and the references.**
   - A Radiance v2.9.0 checkout (used by `tests/run.sh` and `tests/kld.py`):
     `git clone --branch v2.9.0 https://codeberg.org/StillDeadcode/radiance`
   - A llama.cpp release whose directory contains `libggml-base.so` (the reference decoder for the
     checks; tested with build b12738). Set `LLAMA_CPP_DIR` to that directory.
3. **Download the model** (about 59 GB; check the licence notes in `THIRD_PARTY.md` first). From
   <https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF> take the two IQ1_M shards
   (`...IQ1_M-00001-of-00002.gguf`, `...-00002-of-00002.gguf`) and `mmproj-Qwen3.8-Flash-Next-BF16.gguf`
   into one folder, e.g. with `hf download ... --local-dir MODELDIR` (file selection patterns not
   checked here).
4. **Build the SDK image** (pulls the runtime and ROCm images, about 25 GB):

       podman build -t localhost/radiance-sdk:2.9.0 -f sdk/Containerfile sdk

5. **Build the plugins** (long: the large kernel units take many minutes uncached):

       mkdir -p build/ccache
       podman run --rm --network none -v "$PWD:/p" -e CCACHE_DIR=/p/build/ccache localhost/radiance-sdk:2.9.0 sh -c '
         cmake -G Ninja -S /p -B /p/build/cmake -Dradiance_DIR=/opt/radiance/lib/cmake/radiance \
               -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache &&
         cmake --build /p/build/cmake'

   Always mount the tree at `/p` so cache hits survive between runs.
6. **Convert** (CPU only, about 40 minutes, 24 GB of RAM for the container, writes about 56 GB):

       tests/build_stubs.sh        # test-only stub rows: a CPU conversion needs them declared
       tools/convert.sh WORKDIR MODELDIR/...IQ1_M-00001-of-00002.gguf MODELDIR/mmproj-Qwen3.8-Flash-Next-BF16.gguf build/model/qwen3.8-flash-next-coder-iq1_m.rad

7. **Serve** (foreground; nothing else may use the card; listens on 127.0.0.1:5810 only):

       tools/serve.sh build/model/qwen3.8-flash-next-coder-iq1_m.rad serve/coder.yaml

   `serve/coder.yaml` is the no-speculation config (context 262,144, one sequence, 4 GiB host pool).
   Stop with `podman stop q4g-serve`.
8. **Smoke test.**

       curl -s http://127.0.0.1:5810/health
       curl -s http://127.0.0.1:5810/v1/chat/completions -H 'Content-Type: application/json' \
         -d '{"model":"qwen3.8-flash-next-coder","messages":[{"role":"user","content":"Say hello."}],"max_tokens":40}'

   `python3 -I tests/mtp_bench.py out.json` times decode on a code, a prose and a tool-call prompt.

### Drafting with the MTP head (optional, not reproducible from these scripts yet)

`serve/coder-mtp.yaml` drafts one token a step with the MTP head from StillDeadcode's Flash-Next
IQR-V4 quant (<https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4>, Qwen Community
License 1.0; not bundled). `tools/drafter.py` and `tools/skeleton.py --mtp-list/--mtp-donor` describe
the head, but `tools/convert.sh` does not add it. The author's served container got the head by
`rad-convert --in-place`, followed by a hand patch of the head's nine norm gains (+1) to what
`tools/drafter.py` now writes. **No full reconversion with the head has been run since.** Treat this
part as unfinished.

## Checks

| check | needs | what it does |
|---|---|---|
| `tests/wmma_check.sh TYPE...` | the card, `LLAMA_CPP_DIR` | the matrix-core kernels against llama.cpp's dequantiser, plain and expert-routed |
| `tests/kld.py` | a running server, numpy, a Radiance checkout | full next-token distributions from two builds, and their KL divergence (see its header for the server settings) |
| `tests/moe_bench.sh` | the card | times the expert decode kernel outside the server |
| `tests/wmma_peak.cpp` | the card | sustained matrix-core rate for bf16, f16, fp8 and int8 (the author measured 176 / 179 / 349 / 353 TFLOP/s or TOP/s). No wrapper script: compile with `hipcc --offload-arch=gfx1201 -O3 -x hip` in the SDK image, as `tests/moe_bench.sh` does; not re-run from this export |
| `tests/run.sh GGUF`, `tests/decoder_check.sh`, `tests/plan_check.sh`, `tests/tokenizer_check.sh` | CPU, `LLAMA_CPP_DIR`, `RADIANCE_SRC` | import, decoder, conversion-plan and tokenizer checks |

`Q4G_NO_WMMA=1` turns the matrix-core rows off.

## Results

Same machine, single-request prompt sweep (no concurrency), prompt processing in tokens/s, MTP off unless stated:

| prompt | 2K | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|
| before the matrix-core rows | 1174 | 1103 | 1137 | 1138 | 1139 |
| after | 3381 | 3367 | 3309 | 3276 | 3223 |
| after, MTP depth 1 | 2789 | 3185 | 3211 | 3203 | 3209 |

Generation is about 57 tok/s without MTP. With MTP at depth 1 (greedy, 700 tokens): about 71 on code,
67 on prose and 73 on tool calls; output is identical to depth 0. Depth 2 and 3 were slower. MTP costs
about 18 % of prompt speed at 2K and about 3-5 % from 8K to 16K, under 3 % beyond.

Correctness of the matrix-core rows was judged by KL divergence against the build before them, not by
identical output (no kernel change can give that here: a last-bit change in one layer shifts about 0.2 %
of the next layer's top-10 expert picks). Mean KLD 0.055-0.07 over 100 fixed prompts, against 0.055 for
the control (the older decode kernel forced onto prompts); the same build restarted gives 0. That is one
next-token position per prompt, so the sample is small.

## Speed, 2026-12-12 (five-format int8 build; `tests/speed_table.sh`)

Prompt processing in tok/s (median of 8 requests, single request, `betterbench run --quick --no-concurrency`):

| prompt | 2K | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|
| MTP off | 3,347 | 3,338 | 3,282 | 3,264 | 3,208 |
| MTP depth 1 | 2,772 | 3,162 | 3,223 | 3,228 | 3,226 |

Decode in tok/s. The first three rows are greedy, 700 tokens (median of 3 runs, `tests/mtp_sweep.sh`); the last is BetterBench's weighted decode
(same quick run as above; weights code 0.3, reasoning 0.2, prose 0.15, json 0.15, file_edit 0.1, summarization 0.1; median decode per category, then weighted):

| | MTP off | MTP depth 1 |
|---|---|---|
| code | 61 | 86 |
| prose | 59 | 77 |
| tool calls | 61 | 85 |
| BetterBench weighted decode | 59.9 | 75.7 |

Time to first token, median over the 40 short requests of the run: 121 ms with MTP off, 127 ms with MTP depth 1.
The first pass of these runs, right after a boot, read lower for prompt processing with MTP off (2,844 to 3,147 tok/s); a prefill-only repeat
gave 3,414 / 3,365 / 3,298 / 3,260 / 3,212, so the card was not at full speed in that pass. Its weighted decode was 59.2 and 78.5.
Raw runs: `~/.betterbench/runs/*i8-d0`, `*i8-d1`, `*pf-*`. The three-prompt rows come from `tests/mtp_sweep.py` (a one-line nonce keeps the prefix cache out of it).

MTP depth (same build, geomean of code/prose/tool, `tests/mtp_sweep_report.py`): depth 0 60.2, depth 1 82.5, depth 2 66.0, depth 3 65.2
tok/s; with the int8 kernels taking up to 4 rows (`-DQ4G_I8_MAXM=4`) depth 2 is 81.7 and depth 3 80.8, still no better than depth 1. Depth 1 stays.

## DFlash2 drafter, 2026-12-12 (measured, not adopted)

`nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF` (Q4_0) converts with `tools/dflash_gguf.py` + `tools/lm_head_shard.py` and `rad-convert --draft-model --in-place`
(+944 MB). It replaces the MTP head. The drafter reads the target's token embeddings with the plain `embed_lookup` op, so q4g_kernels carries a row
per block type for it (`q4g_embed_plain_*`). Same build and prompts as the MTP sweep, greedy, median of 3, tok/s (geomean of code/prose/tool):

| | tok/s | code | prose | tool | accepted drafts |
|---|---|---|---|---|---|
| MTP off | 60.2 | 61 | 59 | 61 | - |
| MTP depth 1 | 82.5 | 86 | 77 | 85 | 63-81 % |
| DFlash2, 3 tokens (block 4) | 55.9 | 66 | 45 | 59 | 21-41 % |
| DFlash2, 7 tokens (block 8) | 33.1 | 39 | 24 | 38 | 10-24 % |

Radiance accepts 3 tokens. A step costs 35 ms at 3 tokens and 70 ms at 7 (MTP depth 1: 21 ms), and acceptance is low, so DFlash2 loses to MTP depth 1 here and the
served build stays on MTP. With 7 tokens the output differs from depth 0 on every prompt; with 3 it matches except the 44K-token prompt.

## Known issues

- **Accuracy against the old build was not compared.** The quality run was stopped.
- **GSM8K (5-shot, first 150 problems, greedy): 96/150 = 64.0 %, and 44 of the 150 replies were blank.**
  The cause is unknown. It may be related to the model thinking on its own, but that is a guess. On
  the 106 non-blank items, 96 are right. Nothing was re-run on the card to find out.
- **Largest prompt actually tested: about 64K tokens** (the 64K step above). The server boots at 262,144
  context, but nothing near that length has been sent.
- **One machine, one card, one model file.** Nothing here has been run elsewhere, and the steps above
  were written from the author's notes and scripts, not replayed from a clean machine.
- Decode uses the plain gemv path, not libr4d's grouped or matrix-core ones; decode speed is about
  44 % of the card's memory bandwidth.
- **Ongoing, not in this repository:** 8-bit (int8 dot-product) expert kernels. A prototype for the
  expert decode path runs 30-35 % faster at one or two tokens a step in a standalone benchmark, at about
  0.6 % rms error; it is not wired into the server or checked end to end, so it is left out until it is.
- The MTP head cannot yet be added with these scripts (above).

## Licences

Apache-2.0 (`LICENSE`). Third-party code (Radiance, llama.cpp, one part ported from
`mikoskinen/r9700-exact-serving`) and the model licences are in `THIRD_PARTY.md`. You fetch the model
files yourself and convert them locally; check their licences before publishing any converted
container.
