# gguf-on-radiance: Qwen3.8 Flash-Next and Flash-Next Coder (GGUF) on one AMD R9700

Plugins that let the **Radiance 2.10.1** inference server run ISTA-DASLab's **Qwen3.8-Flash-Next GSQ-RCO** models from
their llama.cpp **GGUF** files, on a single 32 GB **Radeon AI PRO R9700** (gfx1201), with up to 256K tokens of context:

| name here | model | GGUF quants |
|---|---|---|
| **Flash-Next Coder** | [Qwen3.8-Flash-Next GSQ-RCO Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) (256 experts a layer) | IQ1_M |
| **Flash-Next** | [Qwen3.8-Flash-Next GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (unpruned, 512 experts a layer) | Q2_0, IQ2_XS, IQ3_XXS, IQ3_S |

## What fits in your system RAM

System RAM the machine needs, by requests at once x context of each, with the default `i8` KV cache (the card is one 32 GB
R9700 throughout):

<!-- ram-top: tools/results.py ram -->
| model | GGUF quant | 1 x 128K | 1 x 256K | 2 x 256K |
|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | 14.1 GiB | 15.8 GiB | 22.1 GiB |
| Flash-Next | Q2_0 | 21.5 GiB | 23.2 GiB | 29.5 GiB |
| Flash-Next | IQ2_XS | 23.0 GiB | 24.7 GiB | 31.0 GiB |
| Flash-Next | IQ3_XXS | 30.3 GiB | 32.0 GiB | 38.3 GiB |
| Flash-Next | IQ3_S | 37.5 GiB | 39.3 GiB | 45.5 GiB |
<!-- end ram-top -->

Counted with 20 snapshots (per concurrent slot) and 6 GiB for the rest of the system. The other KV
formats, the machine sizes and what to set are in [docs/SERVE.md](docs/SERVE.md#how-much-system-ram).

## About the models

Flash-Next Coder is the main target: one request decodes at about 96 tok/s. Flash-Next is new and less tested
([docs/UNPRUNED.md](docs/UNPRUNED.md)). Both want their pack on an SSD.

Both files use the same quant type for every component: each tensor in Flash-Next Coder's IQ1_M file has the same type as
its counterpart in Flash-Next's IQ3_S file. Flash-Next Coder is smaller because its experts are pruned, from 512 to 256 a
layer, not because it is quantised harder. That halves the expert weights, from 46.8 to 23.4 GiB, and takes the GGUF from
84 to 59 GB.

The weights are the released GGUFs', not requantised, and Radiance itself is not patched. Text,
tool calls and images work. It is not a general GGUF loader: the architecture plugin is specific to this model's layout,
and another model needs its own.

Built and measured on one machine. The numbers on this page are Flash-Next Coder's unless they say otherwise.

## What's in it

| plugin | does |
|---|---|
| `plugins/ggufimport` | reads the GGUF's blocks during conversion |
| `plugins/qwen4exp_gguf` | the architecture: serves the GGUF's own blocks, with the MTP draft head |
| `plugins/q4g_kernels` | GPU rows for q4_K, iq4_xs, iq2_s, iq3_s and Q2_0 (stock Radiance had none at 2.9.0, when they were written); matrix-core (WMMA) prompt rows for them and for iq4_nl; int8 expert decode for iq2_s, iq4_nl, iq3_s, q2_0 and iq3_xxs; chained forms of the decode launches; its own decode rows for the bf16 hc mixes (`hc_read`, `hc_write_read`, the four-stream mixing around each layer), copied from Radiance 2.9.0 and sped up; `logit_rerank` rows over the q6_K and q8_0 output layers, which rescore the MTP head's draft candidates |
| `plugins/q4g_ref` | CPU reference rows, used only by the checks |

## The default setup (Flash-Next Coder)

| setting | value | where |
|---|---|---|
| concurrency | 2 requests at once | `max-num-seqs: 2` in `serve/coder-default.yaml` |
| KV pool | 128K to 512K tokens, elastic | `flex: {kv: {min-tokens: 131072, max-tokens: 524288}}` |
| host pool | 8192 MiB | `host-pool-mib: 8192` |
| context | 262,144 tokens (256K) | `max-model-len: 262144` |
| prefix cache | 7 GiB of host RAM, kept until the memory is wanted; 30 snapshots | `prefix-cache-mib: 7168`, `prefix-cache-ttl: 0`, `checkpoint-slots: 30` |
| reasoning effort | medium, for requests that name none | `reasoning-effort: medium` |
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
| int8 expert kernels | wave-uniform values in scalar registers (G10) | on in the build; `Q4G_I8_UNI=0` turns it off |

[docs/SERVE.md](docs/SERVE.md) explains each setting and the memory it takes.

## Install the prebuilt plugins

You need an R9700, the ROCm kernel driver, podman, and 32 GB of host RAM for Flash-Next Coder's default config or 40
GB for Flash-Next ([docs/SERVE.md](docs/SERVE.md#how-much-system-ram)). Making Flash-Next Coder's pack takes about 160 GB of
disk at its peak and serving it about 65 GB; Flash-Next takes about 210 and 90 ([docs/BUILD.md](docs/BUILD.md#host)).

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
([docs/PACK.md](docs/PACK.md)). For Flash-Next use `serve/flash-next-iq3s.yaml`, `--memory 36g` and its pack in the
command above. To convert: clone this repository at the release tag, copy the tarball's `convert/build`
into it as `build`, and run `tools/pack.sh`.

To bake the plugins into an image instead, run this from the clone, pointing at the unpacked tarball:
`podman build -f Dockerfile.overlay -t gguf-on-radiance:2.10.1 path/to/gguf-on-radiance-*-gfx1201/`. Run that image with
the command above, without `--env-file`, `-e RADIANCE_HOME` and the `/plugins` mount; it still needs the config, the
model and the cache mounted.

To build from source, see Quick start.

## Quick start

From the repository root, on a host with podman and the card's ROCm driver:

```
tools/build.sh                         # SDK image and plugins (long the first time)
tools/pack.sh MODELDIR DONOR.rad       # the model pack: build/model/qwen3.8-flash-next-coder-iq1_m.rad
tools/serve_default.sh --bg            # Flash-Next Coder on 127.0.0.1:5810; `flash-next --bg` for Flash-Next
curl -s http://127.0.0.1:5810/health
tools/bench_default.sh my-run          # optional: BetterBench, no concurrency phase, into benchmark/my-run/
```

| step | document |
|---|---|
| host, disk, the plugin builds | [docs/BUILD.md](docs/BUILD.md) |
| the model download and the pack | [docs/PACK.md](docs/PACK.md) |
| serving, settings and switches | [docs/SERVE.md](docs/SERVE.md) |
| the benchmark run and its folder | [benchmark/README.md](benchmark/README.md) |
| the checks and test tools | [docs/TESTS.md](docs/TESTS.md) |
| quality and speed of each pack | [docs/RESULTS.md](docs/RESULTS.md) |
| scoring a pack's KL yourself | [docs/KL.md](docs/KL.md) |
| every release, one entry each | [CHANGELOG.md](CHANGELOG.md) |
| this release: what is new, what was checked, the known limits | [docs/releases/v0.1.4.md](docs/releases/v0.1.4.md) |
| everything tried and dropped, with the numbers, and the earlier write-ups | [docs/attempts/README.md](docs/attempts/README.md) |

## Results

Flash-Next Coder IQ1_M on one R9700, Radiance 2.10.1, the default config (BetterBench, 18 Dec 2026, `reasoning-effort: low`,
temperature 0.7):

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

The method, draft coupling, greedy speeds, how decode slows with context, and every pack's KL are in
[docs/RESULTS.md](docs/RESULTS.md).

## Tested on

- One R9700 (32 GB) in a QEMU guest with a 256 MiB BAR, 40 GB of RAM (39 GiB visible), Linux, rootless
  podman, the ROCm kernel driver on the host.
- Radiance 2.10.1, pinned: `docker.io/stilldeadcode/radiance:2.10.1`, source tag `v2.10.1`, commit `fb0b4a3c`.
  The plugins use Radiance's plugin ABI and copy parts of its headers and kernels, so each Radiance release
  needs a rebuild and may need changes.

## Limitations

- One machine, one card, two model files. Flash-Next has had a day of testing and no benchmark run.
- The MTP head comes from another container (StillDeadcode's IQR-V4 quant); [docs/PACK.md](docs/PACK.md)
  says how.
- Decode is about a third slower near the full 262,144-token context than on a short prompt (Results, above). The
  longest prompts sent were about 251,000 tokens.
- With two requests at once, or a prompt arriving beside a decode, a request's text can differ from what it gives alone.
- Images and tool calls have not been re-tested since draft coupling was turned on (v0.1.1).
- On long prompts (44K tokens) the greedy text at MTP depth 1 differs from depth 0 after a few hundred
  characters; short prompts match byte for byte.

## What could come next

Decode runs at about 18.5 ms a step, which moves the step's bytes at about half of the card's 640 GB/s. The dense
decode rows are bound by their arithmetic, not by memory: with llama.cpp's rounding kept exact, each extra token row
costs a separate multiply and add per weight value, and the row-layout changes and the plugin copy of Radiance's q5_K
and q6_K rows tried so far were level or slower. Drafting costs about 4 ms a step (13.6 against 17.6 ms of kernel time
at depth 0 and 1, measured on Radiance 2.9.0), and
[tools/drafter/DRAFT-COST-PLAN.md](tools/drafter/DRAFT-COST-PLAN.md) lists the untried ways to cut it. Deeper drafts
(depth 2 and 3, coupled or adaptive) do not beat coupled depth 1 at one or two requests. The 19-20 Dec round tried the
launch path, the compiler's instruction pairing and the remaining kernel forms, and kept none of them. Two ideas are
left untested: keeping the busiest experts on the card at long context, and retraining the MTP head on Flash-Next
Coder. [docs/attempts/README.md](docs/attempts/README.md) has the figures for all of these.

## Repository layout

| path | holds |
|---|---|
| `plugins/` | the four plugins |
| `vendor/libquant/` | block-plane code adapted from Radiance |
| `sdk/Containerfile` | the build image |
| `serve/` | serve configs; `coder-default.yaml` and `coder-default.env` are the default, `flash-next-iq3s.yaml` Flash-Next's |
| `tools/` | build, pack, serve and bench scripts, and the conversion helpers |
| `tests/` | the checks and benches ([docs/TESTS.md](docs/TESTS.md)) |
| `benchmark/` | BetterBench results |
| `docs/attempts/` | everything tried and dropped, with the numbers, and the earlier write-ups |

## Licences

Apache-2.0 (`LICENSE`). Third-party code (Radiance, llama.cpp, a part ported from
`mikoskinen/r9700-exact-serving`) and the model licences are in `THIRD_PARTY.md`. You download the model
files and convert them yourself; a pack that holds the weights must not be published from here.
