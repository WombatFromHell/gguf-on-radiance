# gguf-on-radiance: Qwen3.8 Flash-Next and Flash-Next Coder (GGUF) on one AMD R9700

Plugins that let the **Radiance 2.10.1** inference server run ISTA-DASLab's **Qwen3.8-Flash-Next GSQ-RCO** models from
their llama.cpp **GGUF** files, on a single 32 GB **Radeon AI PRO R9700** (gfx1201), with up to 256K tokens of context:

| name here | model | GGUF quants |
|---|---|---|
| **Flash-Next Coder** | [Qwen3.8-Flash-Next GSQ-RCO Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) (256 experts a layer) | IQ1_M |
| **Flash-Next** | [Qwen3.8-Flash-Next GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (unpruned, 512 experts a layer) | Q2_0, IQ2_XS, IQ3_XXS, IQ3_S |

## What fits in your system RAM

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
worked out the same way. [docs/SERVE.md](docs/SERVE.md#how-much-system-ram) has what to set for each machine.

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

Measured on one R9700 with Radiance 2.10.1 and v0.1.1's default config. v0.1.2 and v0.1.3 have the same plugin code, v0.1.4's
kernels time the same,
and the config changes were measured separately ([docs/releases/v0.1.2.md](docs/releases/v0.1.2.md)). Earlier figures,
on Radiance 2.9.0, are in `benchmark/archive/` and [docs/attempts/history/](docs/attempts/history/).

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
([docs/CONCURRENCY.md](docs/CONCURRENCY.md#the-elastic-kv-pool-two-full-length-requests)).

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
([docs/attempts/README.md](docs/attempts/README.md#why-decode-slows-with-context)).

Drafter rescoring (`Q4G_DRAFT_RERANK=1`), measured greedy on Radiance 2.9.0 against the same build with it off,
raised acceptance from 74.7 % to 85.4 % and tokens a step from 1.749 to 1.856, with identical text.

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
