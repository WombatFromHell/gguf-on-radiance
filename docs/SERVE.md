# Serving

```
tools/serve_default.sh            # foreground; Ctrl-C or `podman stop q4g-serve` stops it
tools/serve_default.sh --bg       # background; returns once /health answers, log in build/serve-default.log
tools/serve_default.sh --check    # the engine checks the config and the pack, then exits
```

`tools/serve_default.sh flash-next` serves Flash-Next IQ3_S instead of Flash-Next Coder, with the same options; its config is
`serve/flash-next-iq3s.yaml` ([UNPRUNED.md](UNPRUNED.md)). `flash-next-q2_0`, `flash-next-iq2_xs` and `flash-next-iq3_xxs`
serve the other builds, each with its config in `serve/`.

The server listens on `127.0.0.1:5810` only and serves the model as `qwen3.8-flash-next-coder` (or `qwen3.8-flash-next`, for every Flash-Next build)
through Radiance's OpenAI-compatible API. Nothing else may use the card while it runs.

`MODEL=PATH` serves another pack, `Q4G_HOME=DIR` another plugin build (`tools/build.sh` makes
`build/release/radiance_home`). `Q4G_ENV` adds `podman` flags.

## Smoke test

```
curl -s http://127.0.0.1:5810/health
curl -s http://127.0.0.1:5810/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next-coder","messages":[{"role":"user","content":"Say hello."}],"max_tokens":40}'
```

## The default config

Two files. `serve/coder-default.yaml` is the engine's config; `serve/coder-default.env` holds the switches,
passed to the container with `podman --env-file`.

| setting | key | value |
|---|---|---|
| two requests at once | `max-num-seqs` | 2 |
| KV pool, elastic, shared by both | `flex: kv: min-tokens, max-tokens` | 131072, 524288 |
| context of each request | `max-model-len` | 262144 |
| MTP depth | `num-speculative-tokens` | 1 |
| draft coupling | `draft-coupling` | `on`: on sampled requests the draft is coupled to the request's own sample, so more drafts are accepted and the output keeps the same distribution; greedy requests are unaffected. Needs `Q4G_DRAFT_RERANK=1`: without it the plugin declares no coupled draft and the server stops at startup (`the architecture declared no coupled MTP planes`) |
| vision tower placement | `vision-tower-placement` | `ram` |
| KV cache | `kv-cache-dtype` | `i8` |
| weight placement | `placement` | `expert_tiered`: experts that don't fit in VRAM live in the host pool |
| host pool | `host-pool-mib` | 8192 |
| n-gram table | `ngram-placement` | `disk`: read through the page cache |
| prefix cache in host RAM | `prefix-cache-mib`, `prefix-cache-ttl` | 7168, 0: a finished conversation's KV moves to pinned host memory (527,524 tokens, two full sessions) and is kept until the memory is wanted |
| linear-state snapshots | `checkpoint-slots` | 30, at 111 MiB each |
| default reasoning effort | `reasoning-effort` | `medium`. The model's template takes `low`, `medium` and `xhigh`; `high` is read as `xhigh`, and unset means `xhigh`. A request's own `reasoning_effort` wins |
| prefill beside decode | `busy-prefill-chunk`, `prefill-interleave`, `prefill-room-gate`, `preempt-wait-ms` | not set: Radiance's defaults. v0.1.1's values halved the decode rate beside a long prompt |
| sampling defaults | `defaults:` | temp 1.0, top-p 0.95, top-k 20; request fields override |
| VRAM left free | `gpu-headroom-mib` | 96 |

| switch | effect |
|---|---|
| `Q4G_I8=1` | the int8 expert decode kernels (needs the `-DQ4G_I8` build) |
| `RADIANCE_AQL_HOST_CHAIN=1` | chained launches. With a 256 MiB BAR the engine keeps kernel arguments in host memory and leaves chaining off unless this forces it on |
| `Q4G_I8_TRI=1` | the int8 down kernels take three rows a wave (B1) |
| `Q4G_I8_WIDE=1` | the int8 gate_up kernels issue their row loads together (B2-W) |
| `Q4G_I8_HOLD=3` | the int8 gate_up kernels hold the activation scales and all three units' int8 activations in registers, instead of reading them from LDS for every weight row (B19.h3). Stacks on `Q4G_I8_WIDE`; ignored with the dropped `Q4G_I8_EARLY`, `Q4G_I8_PIPE` and `Q4G_NT_MOE` |
| `Q4G_HC=2` | the plugin declares its own `hc_read` and `hc_write_read` rows for bf16 mixes at up to 8 rows, and their kernel A loads a thread's h and gain values (and y, for the write) before the norm (HC1). Larger batches and prefill stay on Radiance's rows. The serve log says `Q4G_HC=2 (HC1 preload)` once at load |
| `Q4G_DRAFT_RERANK=1` | the MTP draft head's top 8 candidates are rescored against Flash-Next Coder's own q6_K output layer before the draft is taken (G7). Acceptance rose from 74.7 % to 85.4 % and tokens a step from 1.749 to 1.856 on the test host on 14 Dec, with identical output and no extra VRAM. Ignored, with a note in the serve log, if the output layer is not q6_K or q8_0. `Q4G_DRAFT_RERANK=0` drafts the raw top-1 again. The serve log says `Q4G_DRAFT_RERANK: the draft head's candidates are rescored against the q6_K head` once at load |

### Memory

- **VRAM (32 GB):** the rest of the weights, the KV cache, the experts that fit, and 96 MiB free. The KV cache grows
  with the requests, up to 524,352 tokens (7.39 GiB), and what it doesn't hold is lent to the experts. So a long
  context moves experts to the host pool, and decode slows. With the vision tower in host RAM its 857 MiB go to
  experts.
- **Host (31 GB container):** about 19.4 GiB pinned (the 8 GiB expert pool, the 7 GiB prefix cache, 3.25 GiB of
  snapshots, the 857 MiB vision tower and the 322 MiB token embedding), and the page cache that holds as much of the
  26.8 GiB n-gram table as fits. Pinning more leaves less page cache: with a 20 GiB expert pool, prompts ran 10-20 %
  slower. On a host with less RAM, lower `prefix-cache-mib` first (3563 holds one full session).

## How much system RAM

The README gives the system RAM for one and two contexts with the default `i8` KV cache. Here is the rest.

### What fits

Requests at once x context of each, by the machine's **system RAM** (not the card's memory: the card is one 32 GB R9700
throughout):

<!-- ram-fit: tools/results.py ram -->
| model | GGUF quant | KV cache | 16 GB system RAM | 24 GB | 32 GB | 40 GB | 48 GB | 64 GB |
|---|---|---|---|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | `i8` (default) | 1 x 256K | 2 x 256K | 3 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next Coder | IQ1_M | `i6r` | 1 x 256K | 2 x 256K | 4 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next Coder | IQ1_M | `i4r` | 1 x 256K | 3 x 256K | 4 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | Q2_0 | `i8` (default) | - | 1 x 256K | 2 x 256K | 3 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | Q2_0 | `i6r` | - | 1 x 256K | 2 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | Q2_0 | `i4r` | - | 1 x 256K | 3 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ2_XS | `i8` (default) | - | - | 2 x 256K | 3 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ2_XS | `i6r` | - | 1 x 256K | 2 x 256K | 3 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ2_XS | `i4r` | - | 1 x 256K | 2 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ3_XXS | `i8` (default) | - | - | - | 2 x 256K | 3 x 256K | 4 x 256K |
| Flash-Next | IQ3_XXS | `i6r` | - | - | 1 x 256K | 2 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ3_XXS | `i4r` | - | - | 1 x 256K | 3 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ3_S | `i8` (default) | - | - | - | 1 x 256K | 2 x 256K | 4 x 256K |
| Flash-Next | IQ3_S | `i6r` | - | - | - | 1 x 256K | 2 x 256K | 4 x 256K |
| Flash-Next | IQ3_S | `i4r` | - | - | - | 1 x 256K | 3 x 256K | 4 x 256K |
<!-- end ram-fit -->

Each context comes with its GDN state and 20 GDN snapshots, and 6 GiB is left for the rest of the system. The released
plugins' fast kernels cover two requests at once; three or four need another build to keep their speed. The 16 to 40 GB
columns were checked by starting Radiance with each config for Flash-Next Coder IQ1_M and Flash-Next IQ3_S; the rest is
worked out the same way. What to set for each machine is below.

### Other context sizes

System RAM for **one request with a 128K context**, by KV cache, with its 20 snapshots and 6 GiB for the rest of the system:

<!-- ram-base: tools/results.py ram -->
| model | GGUF quant | `i8` (default) | `i6r` | `i4r` |
|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | 14.1 GiB | 13.6 GiB | 13.2 GiB |
| Flash-Next | Q2_0 | 21.5 GiB | 21.1 GiB | 20.7 GiB |
| Flash-Next | IQ2_XS | 23.0 GiB | 22.6 GiB | 22.2 GiB |
| Flash-Next | IQ3_XXS | 30.3 GiB | 29.9 GiB | 29.5 GiB |
| Flash-Next | IQ3_S | 37.5 GiB | 37.1 GiB | 36.7 GiB |
<!-- end ram-base -->

Add or take away for more or fewer tokens, up to 256K a request. The card holds the KV cache, and every GiB of it pushes a GiB
of experts out to system RAM:

<!-- ram-cost: tools/results.py ram -->
| KV cache | 100,000 tokens | tokens a GiB | against `i8` |
|---|---|---|---|
| `i8` (default) | 1.33 GiB | 75,400 | - |
| `i6r` | 1.02 GiB | 98,000 | +30% tokens |
| `i4r` | 0.71 GiB | 141,700 | +88% tokens |
<!-- end ram-cost -->

Each further request adds 2.8 GiB for its state and snapshots, and then its tokens. For example, Flash-Next Q2_0 (`i8`) with
two requests of 128K: 21.5 + 2.8 + 1.31 x 1.33 = 26 GiB.
The formats' effect on quality hasn't been measured.

### What it counts


The table counts, for each context, its GDN state (219 MiB, in the KV pool) and 20 GDN snapshots in system RAM (111 MiB
each, 2.2 GiB), and a 1 GiB prefix cache for all of them. A bigger prefix cache comes on top. Fewer snapshots
(`checkpoint-slots`, the total for all contexts) fit more contexts, but more of a conversation is read again when it
is resumed.

**What is left over.** Radiance won't start unless 4 GiB stay free. Once loaded, the tested machines had 4 to 10 GiB
free beside the server and the system. The tightest cells are 1 x 256K on 16 GB and on 40 GB, with about 4-5 GiB free;
that also has to cache the n-gram table, so don't plan on running much else there.

The table stops at 4; more was never tried. The released plugins' fast kernels cover two requests at once. Three or four
need the 16-row build to keep their speed: on Flash-Next Coder, four gave 158-160 tok/s in total against 128-142 for two
([CONCURRENCY.md](CONCURRENCY.md#three-and-four-requests-19-dec-2026)).

Every cell up to 40 GB was checked by starting Radiance with that config: it accepted the number shown and, below 4,
refused one more (the machines under 40 GB were simulated by locking part of the test host's RAM). Flash-Next
wasn't tried on 16 or 24 GB, as 32 GB was already too little. The 48 and 64 GB columns use the same sum. Flash-Next Coder was also run with two long prompts at once on 16, 24 and 32 GB, with fewer
snapshots on the first two.

A shorter context saves Flash-Next little RAM: even at 32K it doesn't fit a machine with 32 GB.

What to set (in the model's YAML; everything not listed stays at the shipped config):

| system RAM | to run | settings |
|---|---|---|
| 32 GB or more | Flash-Next Coder, 2 x 256K | the shipped config (30 snapshots, a 7 GiB prefix cache) |
| 24 GB | Flash-Next Coder, 2 x 256K | `prefix-cache-mib: 1024` |
| 16 GB | Flash-Next Coder, 1 x 256K | `max-num-seqs: 1`, `max-tokens: 262144`, `host-pool-mib: 4096`, `prefix-cache-mib: 1024`, `checkpoint-slots: 20` |
| 16 GB | Flash-Next Coder, 2 x 256K, hardly any snapshots | `host-pool-mib: 8704`, `prefix-cache-mib: 256`, `checkpoint-slots: 2`, `vision-tower-placement: vram`; short requests run 15-25 % slower |
| 40 GB or more | Flash-Next, 1 x 256K | the shipped config (20 snapshots); on 40 GB little else can run beside it |
| 40 GB | Flash-Next, 2 x 256K, few snapshots | `kv-cache-dtype: i4r`, `max-num-seqs: 2`, `max-tokens: 524288`, `host-pool-mib: 29184`, `checkpoint-slots: 4` |

Each further 256K context needs `max-num-seqs` one higher, `max-tokens` 262144 higher, `checkpoint-slots` 20 higher and
`host-pool-mib` about 4200 higher (`i8`), 3300 (`i6r`) or 2400 (`i4r`).

**The KV formats.** A token takes 13.9 KiB as `i8`, 10.7 as `i6r` and 7.4 as `i4r`. All three found a code hidden in
prompts of 216K and 245K tokens on Flash-Next Coder, at about the same speed. Their effect on quality hasn't been
measured.

**If it doesn't start.** Radiance wants 4 GiB of system RAM left over and says so when there isn't
(`host-headroom-mib`, under `memory:`). Anything else running on the machine counts against it. Spare RAM isn't
wasted: it caches the n-gram table.

## Other switches

| switch | effect |
|---|---|
| `Q4G_I8_UNI=0` | the int8 expert kernels stop taking their wave-uniform values through scalar registers (on by default, G10) |
| `Q4G_I8_TYPES=a,b` | the expert types that take the int8 kernel (default all five) |
| `Q4G_NO_WMMA=1` | the matrix-core prompt rows off |
| `Q4G_NO_CHAIN=1` | the plugin answers "no chaining" for every row |
| `Q4G_FORCE_DECODE=1` | test only: the decode kernels on prompts too (KLD) |
| `Q4G_HC=1` | test only: the plugin's hc rows with Radiance's kernels copied as they are (HC0); proves the rows, no gain |
| `max-num-seqs: 2` (YAML) | two requests at once; needs the int8 cap at 4 rows (the default). Measured in [CONCURRENCY.md](CONCURRENCY.md#measured-two-slots-16-dec-2026) |
| `Q4G_I8_ROWS=N` | the most token rows a step may have and still take the int8 expert kernels (default: the build's `-DQ4G_I8_MAXM`, 4 unless set). For S requests at once set 2 S, on a build of at least that ([CONCURRENCY.md](CONCURRENCY.md)) |
| `Q4G_HC_ROWS=N` | the most rows the plugin's hc rows take (default 8; up to 16 on a `-DQ4G_HC_MAXM=16` build) |
| `Q4G_MOE_CHAIN_ROWS=N` | the most token rows of an expert step that launch chained (default 4); speed only |
| `Q4G_MOE_MIXED_SPLIT=1` | in a step that mixes one request's prompt with others' decode, give the decode rows (up to 16) a routed-expert pass of their own, so their experts take the decode kernels ([CONCURRENCY.md](CONCURRENCY.md)); off by default |
| `RAD_R4D_TRACE=1` | `tools/serve.sh` passes it through: a row that refuses its operands prints the exact check (`[r4d] FILE:LINE refused`) |

The switches of ideas that were tried and dropped stay in the code, off by default, and are listed in
[attempts/README.md](attempts/README.md). Among them are the drafter round's `Q4G_DRAFT_TOPK` (the draft pass on
fewer experts) and `Q4G_I8_QUAD` (int8 expert passes of 4 token rows, for MTP depth 2-3),
and the 18 Dec round's `Q4G_GV_K56` (the plugin serves the q5_K and q6_K dense decode rows) and `Q4G_GV_RPW`,
`Q4G_GV_RPW_M2`, `Q4G_GV_RPW_M3` (weight rows a wave on wide dense rows).

## Other configs

These are test configs from before the two-request default: one request at a time, a 4 GiB expert pool, a 1 GiB prefix
cache, the vision tower in VRAM and no draft coupling. `tools/serve.sh MODEL.rad CONFIG.yaml` serves one with the exact
build. `tools/serve.sh` passes no switches of its own: run it from the repository root with
`Q4G_HOME=build/release/radiance_home Q4G_ENV="--env-file serve/coder-default.env"` to give a config the default's
plugin build and switches, rescoring included.

| file | use |
|---|---|
| `serve/coder-mtp.yaml` | MTP depth 1 with the vision tower in VRAM: the reference the sitting tools compare against |
| `serve/coder.yaml`, `serve/coder-d0.yaml` | no speculation |
| `serve/coder-kld.yaml` | no speculation, `log: trace`, for `tests/kld_run.sh` |
| `serve/coder-dflash2-3.yaml`, `-7.yaml` | the DFlash2 drafter (dropped, see attempts) |

## Limitations

- One machine, one card, two models. Flash-Next has had less testing than Flash-Next Coder and no BetterBench run.
- The MTP head comes from another container (StillDeadcode's IQR-V4 quant); [docs/PACK.md](PACK.md)
  says how.
- Decode is about a third slower near the full 262,144-token context than on a short prompt ([RESULTS.md](RESULTS.md#flash-next-coder-in-detail)). The
  longest prompts sent were about 251,000 tokens.
- With two requests at once, or a prompt arriving beside a decode, a request's text can differ from what it gives alone.
- Images and tool calls have not been re-tested since draft coupling was turned on (v0.1.1).
- On long prompts (44K tokens) the greedy text at MTP depth 1 differs from depth 0 after a few hundred
  characters; short prompts match byte for byte.
