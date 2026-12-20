# Serving

```
tools/serve_default.sh            # foreground; Ctrl-C or `podman stop q4g-serve` stops it
tools/serve_default.sh --bg       # background; returns once /health answers, log in build/serve-default.log
tools/serve_default.sh --check    # the engine checks the config and the pack, then exits
```

`tools/serve_default.sh flash-next` serves Flash-Next instead of Flash-Next Coder, with the same options; its config is
`serve/flash-next-iq3s.yaml` ([UNPRUNED.md](UNPRUNED.md)).

The server listens on `127.0.0.1:5810` only and serves the model as `qwen3.8-flash-next-coder` (or `qwen3.8-flash-next`)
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

## How much RAM

Approximate figures for one 32 GB R9700. Each cell is the GiB of experts that have to sit in host RAM (`host-pool-mib`
must be at least that, times 1024), and in brackets the GiB of RAM the whole machine should have.

| model | `kv-cache-dtype` | 32K | 64K | 128K | 256K | two at 256K |
|---|---|---|---|---|---|---|
| Flash-Next Coder | `i8` | 0.5 (9) | 0.5 (9) | 1.0 (9) | 3.2 (11) | 7.3 (15) |
| Flash-Next Coder | `i6r` | 0.5 (9) | 0.5 (9) | 0.6 (9) | 2.4 (10) | 5.5 (14) |
| Flash-Next Coder | `i4r` | 0.5 (9) | 0.5 (9) | 0.5 (9) | 1.5 (10) | 3.7 (12) |
| Flash-Next | `i8` | 24.1 (32) | 24.7 (33) | 25.7 (34) | 27.9 (36) | 31.6* (40) |
| Flash-Next | `i6r` | 24.0 (32) | 24.5 (33) | 25.3 (33) | 27.0 (35) | 30.0* (38) |
| Flash-Next | `i4r` | 23.9 (32) | 24.2 (32) | 24.9 (33) | 26.2 (34) | 28.3 (36) |

- The expert figures are what Radiance itself worked out at startup for that config on the test host (20 Dec 2026). The
  machine figures add 2.7 GiB of other pinned memory (vision tower, token embedding, a 1 GiB prefix cache, 4
  snapshots), the 4 GiB Radiance wants left over (`host-headroom-mib`), and 1.4 GiB for the system. Bigger caches add
  their own size. The two marked * are extrapolated: they need more RAM than the test host has.
- A "32 GB" machine shows about 31 GiB, a "16 GB" one about 15.3, so Flash-Next doesn't fit a 32 GB machine with
  Radiance's usual margin, even at 32K. The smallest machine Flash-Next Coder was run on is 16 GB.
- More RAM than this isn't wasted: what is free caches the n-gram table.

**Context per token.** The KV cache takes 13.9 KiB a token as `i8`, 10.7 as `i6r` and 7.4 as `i4r`, for both models. A
smaller format leaves more of the card to the experts. On Flash-Next Coder, with two requests of 216K and 245K tokens,
all three formats found a code hidden in each prompt, and short requests ran at 76-89 tok/s with no clear order
between them. The effect on quality has not been measured; the configs ship with `i8`.

Configs that were run, the smaller machines simulated by locking part of the test host's RAM:

| machine | model and config | result |
|---|---|---|
| 32 GB | Flash-Next Coder, the default config | works; 9 GiB left over with both requests near full context |
| 24 GB | Flash-Next Coder, the default config | Radiance refuses to start and says why |
| 24 GB | Flash-Next Coder, `prefix-cache-mib: 1024`, `checkpoint-slots: 6` | works, same two long requests |
| 16 GB | Flash-Next Coder, `prefix-cache-mib: 256`, `checkpoint-slots: 2`, `host-pool-mib: 8704`, `vision-tower-placement: vram` | works, same two long requests; short requests 15-25 % slower |
| 40 GB | Flash-Next, two requests sharing about 390K tokens of `i8` KV | works; about 4 GiB left over |
| 32 GB | Flash-Next, one request at 256K, `i4r`, `host-pool-mib: 26880`, the two small caches above, `host-headroom-mib: 1024` under `memory:` | Radiance accepts the config; not run further, and it leaves almost nothing free |

With `i4r` and `host-pool-mib: 29184`, Flash-Next has room for two requests at 256K on a 40 GB machine (accepted by
Radiance, not run further).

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
