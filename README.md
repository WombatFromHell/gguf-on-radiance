# gguf-on-radiance

Out-of-tree plugins that let stock **Radiance 2.9.0** serve a llama.cpp **GGUF** model with its own block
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
| `plugins/q4g_kernels` | GPU rows for q4_K, iq4_xs, iq2_s, iq3_s and Q2_0 (Radiance 2.9.0 has none); matrix-core (WMMA) prompt rows for them and for iq4_nl; int8 expert decode for iq2_s, iq4_nl, iq3_s, q2_0 and iq3_xxs; chained forms of the decode launches |
| `plugins/q4g_ref` | CPU reference rows, used only by the checks |

## The default setup

| setting | value | where |
|---|---|---|
| concurrency | 1 request at a time | `max-num-seqs: 1` in `serve/coder-default.yaml` |
| context | 262,144 tokens (256K) | `max-model-len: 262144` |
| vision tower | host RAM (857 MiB, pinned) | `vision-tower-placement: ram` |
| speculative decoding | MTP head, depth 1 | `num-speculative-tokens: 1` |
| KV cache | int8 | `kv-cache-dtype: i8` |
| expert decode | int8 kernels | `Q4G_I8=1` in `serve/coder-default.env`, with the `-DQ4G_I8` build |
| launches | chained, forced on | `RADIANCE_AQL_HOST_CHAIN=1` |
| down kernels | three rows a wave (B1) | `Q4G_I8_TRI=1` |
| gate_up kernels | row loads issued together (B2-W) | `Q4G_I8_WIDE=1` |

[docs/SERVE.md](docs/SERVE.md) explains each setting and the memory it takes.

## Quick start

From the repository root, on a host with podman and the card's ROCm driver:

```
tools/build.sh                         # SDK image and plugins (long the first time)
tools/pack.sh MODELDIR DONOR.rad       # the model pack: build/model/qwen3.8-flash-next-coder-iq1_m.rad
tools/serve_default.sh --bg            # the default config on 127.0.0.1:5810
curl -s http://127.0.0.1:5810/health
tools/bench_default.sh final           # BetterBench, no concurrency phase, into benchmark/final/
```

| step | document |
|---|---|
| host, disk, the plugin builds | [docs/BUILD.md](docs/BUILD.md) |
| the model download and the pack | [docs/PACK.md](docs/PACK.md) |
| serving, settings and switches | [docs/SERVE.md](docs/SERVE.md) |
| the benchmark run and its folder | [benchmark/README.md](benchmark/README.md) |
| the checks and test tools | [docs/TESTS.md](docs/TESTS.md) |
| what's left before the release | [docs/RELEASE.md](docs/RELEASE.md) |

## Results

BetterBench, no concurrency phase, the default setup (`benchmark/final/`, 13 Dec 2026, build `38d2f73`, temp 0.7, 20 passes a category):

| | value |
|---|---|
| weighted decode, tok/s | 79.6 |
| time to first token, p50 | 125 ms |
| update gap, p99 | 29.3 ms |
| prefill 2K / 8K / 16K / 32K / 64K, tok/s | 2,883 / 3,060 / 3,069 / 3,109 / 3,126 |

120 of the 160 decode runs stopped at the token limit, most of them still in the thinking phase, so the decode figure mostly measures thinking. The prefill targets are nominal; the median prompts were 1.6K, 6.0K, 11.9K, 23.6K and 47.1K tokens. These figures come from BetterBench's prompts and sampling and are not comparable with the 86.97 below.

Greedy decode at MTP depth 1 with forced chaining and B1 with B2-W, 13 Dec 2026 (`tests/mtp_sweep.py`,
vision tower in VRAM): code 90.9, prose 82.1, tool calls 88.2, a 44K-token prompt 77.9 tok/s, geomean 86.97.
Without B1 and B2-W the geomean is 86.03; the output is byte-identical.

## Tested on

- One R9700 (32 GB) in a QEMU guest with a 256 MiB BAR, 40 GB of RAM (39 GiB visible), Linux, rootless
  podman, the ROCm kernel driver on the host.
- Radiance 2.9.0, pinned: `docker.io/stilldeadcode/radiance:2.9.0`, source tag `v2.9.0`, commit `acd90986`.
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

On the kernels, B19 is next: the int8 gate_up kernels would hold their activations, sums and scales in
registers instead of reading them from LDS for every weight row. It's byte-identical by design, and a guess
puts it at 0.2-0.6 ms a step. B18 (smaller blocks for the small dense rows, 0-0.05 ms) comes after it.
Beyond those, most of a step's time is in Radiance's own code.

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
