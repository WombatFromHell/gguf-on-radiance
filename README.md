# gguf-on-radiance

Out-of-tree plugins that let stock **Radiance 2.10.1** serve a llama.cpp **GGUF** model with its own block
types, without requantising, on one AMD **Radeon AI PRO R9700** (gfx1201, 32 GB). Radiance itself is not
patched.

The model is ISTA-DASLab's **Qwen3.8-Flash-Next GSQ-RCO Coder**, IQ1_M GGUF, used as released
(<https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF>). Text, tool calls and images
work. The architecture plugin is specific to this model's layout; another model needs its own.

Built and measured on one machine. Every number here is for this quant on that machine.

## What's in it

| plugin | does |
|---|---|
| `plugins/ggufimport` | reads the GGUF's blocks during conversion |
| `plugins/qwen4exp_gguf` | the architecture: serves the GGUF's own blocks, with the MTP draft head |
| `plugins/q4g_kernels` | GPU rows for q4_K, iq4_xs, iq2_s, iq3_s and Q2_0 (stock Radiance had none at 2.9.0, when they were written); matrix-core (WMMA) prompt rows for them and for iq4_nl; int8 expert decode for iq2_s, iq4_nl, iq3_s, q2_0 and iq3_xxs; chained forms of the decode launches; its own decode rows for the bf16 hc mixes (`hc_read`, `hc_write_read`, the four-stream mixing around each layer), copied from Radiance 2.9.0 and sped up; `logit_rerank` rows over the q6_K and q8_0 output layers, which rescore the MTP head's draft candidates |
| `plugins/q4g_ref` | CPU reference rows, used only by the checks |

## The default setup

| setting | value | where |
|---|---|---|
| concurrency | 2 requests at once | `max-num-seqs: 2` in `serve/coder-default.yaml` |
| KV pool | 128K to 512K tokens, elastic | `flex: {kv: {min-tokens: 131072, max-tokens: 524288}}` |
| host pool | 8192 MiB | `host-pool-mib: 8192` |
| context | 262,144 tokens (256K) | `max-model-len: 262144` |
| vision tower | host RAM (857 MiB, pinned) | `vision-tower-placement: ram` |
| speculative decoding | MTP head, depth 1 | `num-speculative-tokens: 1` |
| draft coupling | on: the draft is coupled to the request's own sample | `draft-coupling: on` (needs `Q4G_DRAFT_RERANK=1`) |
| KV cache | int8 | `kv-cache-dtype: i8` |
| expert decode | int8 kernels | `Q4G_I8=1` in `serve/coder-default.env`, with the `-DQ4G_I8` build |
| launches | chained, forced on | `RADIANCE_AQL_HOST_CHAIN=1` |
| down kernels | three rows a wave (B1) | `Q4G_I8_TRI=1` |
| gate_up kernels | row loads issued together (B2-W) | `Q4G_I8_WIDE=1` |
| gate_up kernels | activations and their scales held in registers (B19.h3) | `Q4G_I8_HOLD=3` |
| hc mixes | the plugin's rows, with the prologue loaded up front (HC1) | `Q4G_HC=2` |
| draft candidates | rescored against the q6_K output layer (G7) | `Q4G_DRAFT_RERANK=1` |

[docs/SERVE.md](docs/SERVE.md) explains each setting and the memory it takes.

## Install the prebuilt plugins

gfx1201 only, for stock Radiance 2.10.1. Download the tarball and its `.sha256` from
[Releases](https://github.com/zzpanic/gguf-on-radiance/releases), then:

```
sha256sum -c gguf-on-radiance-*.tar.gz.sha256
tar -xzf gguf-on-radiance-*.tar.gz
cd gguf-on-radiance-*-gfx1201
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
    --memory 31g -p 127.0.0.1:5810:5810 --env-file serve/coder-default.env \
    -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance \
    -v "$PWD/radiance_home:/plugins:ro" -v "$PWD/serve/coder-default.yaml:/config.yaml:ro" \
    -v /path/to/model-dir:/model:ro -v "$PWD/cache:/cache" \
    docker.io/stilldeadcode/radiance:2.10.1 --config /config.yaml
```

Make `cache/` first. `model-dir` holds `qwen3.8-flash-next-coder-iq1_m.rad`, which you convert yourself
([docs/PACK.md](docs/PACK.md)): clone this repository at the release tag, copy the tarball's `convert/build`
into it as `build`, and run `tools/pack.sh`.

To bake the plugins into an image instead, run this from the clone, pointing at the unpacked tarball:
`podman build -f Dockerfile.overlay -t gguf-on-radiance:2.10.1 path/to/gguf-on-radiance-*-gfx1201/`.

To build from source, see Quick start.

## Quick start

From the repository root, on a host with podman and the card's ROCm driver:

```
tools/build.sh                         # SDK image and plugins (long the first time)
tools/pack.sh MODELDIR DONOR.rad       # the model pack: build/model/qwen3.8-flash-next-coder-iq1_m.rad
tools/serve_default.sh --bg            # the default config on 127.0.0.1:5810
curl -s http://127.0.0.1:5810/health
tools/bench_default.sh release        # BetterBench, no concurrency phase, into benchmark/release/
```

| step | document |
|---|---|
| host, disk, the plugin builds | [docs/BUILD.md](docs/BUILD.md) |
| the model download and the pack | [docs/PACK.md](docs/PACK.md) |
| serving, settings and switches | [docs/SERVE.md](docs/SERVE.md) |
| the benchmark run and its folder | [benchmark/README.md](benchmark/README.md) |
| the checks and test tools | [docs/TESTS.md](docs/TESTS.md) |
| what this release changed, and how its numbers are made | [docs/RELEASE.md](docs/RELEASE.md) |
| the steps used to fill the 14 Dec release's numbers | [docs/FILL-G12.md](docs/FILL-G12.md) |
| the drafter rounds that led to rescoring | [tools/drafter/RUNBOOK.md](tools/drafter/RUNBOOK.md) |

## Results

The figures in this section were measured on Radiance 2.9.0. [The release notes](docs/releases/v0.1.0.md) give the
2.10.1 check.

BetterBench, no concurrency phase, the final config (`benchmark/release/`, 15 Dec 2026, build `6f32943` with the
default switches and rescoring, served through llama-swap, temp 0.7, 20 passes a category):

| | value |
|---|---|
| weighted decode, tok/s | 91.3 |
| time to first token, p50 | 125 ms |
| update gap, p99 | 28.0 ms |
| prefill 2K / 8K / 16K / 32K / 64K, tok/s | 3,137 / 3,182 / 3,181 / 3,167 / 3,216 |

118 of the 160 decode runs stopped at the token limit, most of them still in the thinking phase, so the
decode figure mostly measures thinking. The prefill targets are nominal: BetterBench's prompts come out shorter (on
13 Dec the medians were 1.6K, 6.0K, 11.9K, 23.6K and 47.1K tokens). These figures come from BetterBench's prompts and
sampling and are not comparable with the greedy figures below.

The 14 Dec release (no rescoring) measured 82.4 tok/s weighted decode, 137 ms TTFT p50 and 2,662 to 3,100 tok/s
prefill, in a quick run of 5 passes a category sent straight to the server (`benchmark/archive/2026-12-14-release-b19h3-hc1/`).
Not all of the 10.8 % decode difference is rescoring: weighted tokens an update rose 5.2 %, in line with rescoring's
measured gain of about 6 % (below), while the updates also came about 2.5 % faster and prefill rose, which rescoring
does not touch. So part of the difference is run to run, and the per-category differences (chat +40 %, code +25 %)
are not gains to quote. A greedy check on the same live server accepted 336 of 364 drafts with rescoring and 315 of
384 without.

### Two requests at once

BetterBench with its concurrency sweep on two slots (`max-num-seqs: 2`, `Q4G_I8_ROWS=4`), 16 Dec 2026, served
through llama-swap, 48 requests a level (`benchmark/two-slot/`):

| requests at once | aggregate tok/s | decode per request, tok/s (median) | TTFT p50 |
|---|---|---|---|
| 1 | 87.9 | 94.6 | 129 ms |
| 2 | 119.3 | 63.1 | 147 ms |

Two requests give 1.36 times the total of one, and each runs a third slower. A request's text can differ from what it
gives alone. This run used `host-pool-mib: 4096` and no `flex` keys, where two full-length requests could not run
together. The default config now sets the KV pool to 128K to 512K tokens with `host-pool-mib: 8192`: two 251K-token
requests run together, and short requests sent right after them are slower. More in
[docs/CONCURRENCY.md](docs/CONCURRENCY.md#the-elastic-kv-pool-two-full-length-requests).

Greedy decode at MTP depth 1 with forced chaining and the 14 Dec switches, before rescoring, 14 Dec 2026
(`tools/g9/g9_sitting.sh yolo`, 3 rounds, vision tower in VRAM). These are from the run on build `6dd89f4`, whose
kernels and switches are the 14 Dec release's (`fb9269e`); the three rounds were not repeated on that commit.

| prompt | tok/s | ms a step |
|---|---|---|
| code | 96.9 | 18.7 |
| prose | 87.8 | 18.7 |
| tool calls | 94.1 | 18.9 |
| a 44K-token prompt | 83.0 | 19.8 |
| geomean | 92.85 | |

The output was byte-identical to the depth-1 reference with every switch off (geomean 86.03 on 13 Dec). The same
run is +6.8 % on B1 and B2-W alone (86.91 tok/s). Prefill with B19.h3 and HC1 on was level with both off (about
3,080-3,250 tok/s from 2K to 64K). On the 14 Dec release build, one untimed round of the same prompts was also
byte-identical to the reference.

Drafter rescoring (`Q4G_DRAFT_RERANK=1`) on top of those switches, greedy, MTP depth 1, measured with
`tools/drafter/accept/accept_sweep.sh` against the same build with rescoring off (build `6f32943`, 14 Dec 2026, the
code, prose, tool-call and long prompts of that script). Its figures compare with each other, not with the table
above: its prompts and long file differ from the sitting's, and its plain runs read lower.

| | rescoring off | rescoring on |
|---|---|---|
| tokens a step | 1.749 | 1.856 (+6.1 %) |
| draft acceptance | 74.7 % | 85.4 % |
| geomean tok/s, 5 rounds alternating | 86.78 | 94.92 (faster in 4 of 5 rounds) |
| geomean tok/s, an earlier 3-round run | 90.49 | 94.41 |

In the 3-round run the time a step stayed within 0.2 ms of the plain runs', so the steadier measure of the gain is
the 6.1 % more tokens a step; the geomean gap moved with the plain runs' spread (+4.3 % and +9.4 %). All 30 outputs
of the 5 rounds, and all 18 of the earlier run, were byte-identical with rescoring off. In the 5-round run the card's
used VRAM was the same both ways (12 KB apart). The greedy sitting above was not re-run with rescoring on.

The 13 Dec release (B1 and B2-W) measured 79.6 tok/s weighted decode in BetterBench and 86.97 tok/s greedy; its run
is in `benchmark/archive/2026-12-13-release-b1-b2w/`.

## Tested on

- One R9700 (32 GB) in a QEMU guest with a 256 MiB BAR, 40 GB of RAM (39 GiB visible), Linux, rootless
  podman, the ROCm kernel driver on the host.
- Radiance 2.10.1, pinned: `docker.io/stilldeadcode/radiance:2.10.1`, source tag `v2.10.1`, commit `fb0b4a3c`.
  The plugins use Radiance's plugin ABI and copy parts of its headers and kernels, so each Radiance release
  needs a rebuild and may need changes.

## Limitations

- One machine, one card, one model file.
- The MTP head comes from another container (StillDeadcode's IQR-V4 quant); [docs/PACK.md](docs/PACK.md)
  says how.
- The server runs at a 262,144-token context; the longest prompt sent so far is about 64K tokens.
- On long prompts (44K tokens) the greedy text at MTP depth 1 differs from depth 0 after a few hundred
  characters; short prompts match byte for byte.

## Future work

The unpruned Flash-Next's IQ3_S build uses exactly the Coder's block types, with 512 experts a layer instead
of 256, so it may be an easy next model. It needs about 30 GiB of pinned host RAM beside one 32 GB card
(an estimate). [docs/UNPRUNED.md](docs/UNPRUNED.md) has the figures.

Rescoring raised the MTP head's acceptance to about 85 %. The drafter round's other ideas gave no gain or changed
the text ([docs/attempts/README.md](docs/attempts/README.md)). What is left: drafting still costs about 4 ms a step
(13.6 against 17.6 ms of kernel time at depth 0 and 1, 14 Dec), and
[tools/drafter/DRAFT-COST-PLAN.md](tools/drafter/DRAFT-COST-PLAN.md) lists the untried ways to cut it. The largest
kernel items are Radiance's own q6_K and q5_K dense rows and the logits head, as plugin copies.
[docs/RELEASE.md](docs/RELEASE.md) lists them.

## Repository layout

| path | holds |
|---|---|
| `plugins/` | the four plugins |
| `vendor/libquant/` | block-plane code adapted from Radiance |
| `sdk/Containerfile` | the build image |
| `serve/` | serve configs; `coder-default.yaml` and `coder-default.env` are the default |
| `tools/` | build, pack, serve and bench scripts, and the conversion helpers |
| `tests/` | the checks and benches ([docs/TESTS.md](docs/TESTS.md)) |
| `benchmark/` | BetterBench results |
| `docs/attempts/` | everything tried and dropped, with the numbers, and the earlier write-ups |

## Licences

Apache-2.0 (`LICENSE`). Third-party code (Radiance, llama.cpp, a part ported from
`mikoskinen/r9700-exact-serving`) and the model licences are in `THIRD_PARTY.md`. You download the model
files and convert them yourself; a pack that holds the weights must not be published from here.
