# Building the plugins

Everything compiles in a container, so the host needs no ROCm compiler.

## Host

- Linux with the ROCm kernel driver for the R9700. Your user must be able to open `/dev/kfd` and `/dev/dri`.
- `podman` (rootless works), `git`, `python3`, `curl`. `numpy` only for some checks.
- Disk: about 160 GB free while making Flash-Next Coder's pack, about 210 GB for Flash-Next (an 84 GB GGUF and an 87 GB
  pack). For Flash-Next Coder the GGUF is 59 GB, the MTP head 1.6 GB, the pack 61 GB, and the
  container images about 26 GB (the SDK image is 25 GB and shares its layers with the 22 GB ROCm image it is built
  on), plus the compiler cache and scratch. Once the pack is made you can delete the GGUF and the head: serving needs
  the pack and the 1.3 GB runtime image. `--no-mtp` packs without the head, but the default config then can't draft.
- System RAM: 4 GB for the container during the pack. What serving needs depends on the model and the context:
  [SERVE.md](SERVE.md#how-much-system-ram). The test host has 39 GiB.
- Keep the pack on an SSD. The n-gram table is read from it at random while the model runs; from a hard disk new text
  decodes at about 4-5 tok/s.

## Build

```
tools/build.sh
```

It builds the SDK image from `sdk/Containerfile` if podman doesn't have `localhost/radiance-sdk:2.10.1` yet,
then three things, each in that image with the tree mounted at `/p`:

| output | flags | used by |
|---|---|---|
| `build/release/radiance_home` | `-DQ4G_I8` | the server (`tools/serve_default.sh`) |
| `build/cmake/radiance_home` | none | the pack and the checks |
| `build/stub_home` | | the pack: stub rows that a CPU conversion needs declared |

`build/release/COMMIT` records the commit it was built from. `build/release/SOURCES` is a hash of the plugin sources
(`tools/source_id.sh`); `tools/package.sh` packages the build as long as they are unchanged. The first build takes many minutes (the large
kernel units); `build/ccache` keeps later builds short. `JOBS=N` sets the parallel jobs (default 2).

## Compile switches

| switch | effect |
|---|---|
| `-DQ4G_I8` | compiles the int8 expert decode kernels (switched on at run time with `Q4G_I8=1`) |
| `-DQ4G_I8_MAXM=N` | the most token rows the int8 expert kernels are built for, 1-16 (default 4: two requests at MTP depth 1); `Q4G_I8_ROWS` lowers it at run time |
| `-DQ4G_HC_MAXM=N` | the most rows the plugin's hc rows are built for, 1-16 (default 8); `Q4G_HC_ROWS` picks it at run time |
| `-DQ4G_I8_XXS_ALLM` | iq3_xxs int8 at every token count (KLD test build only) |

`tests/build_variants.sh` makes the other builds the checks expect ([TESTS.md](TESTS.md)); its `i8m16` build takes
steps of up to 16 rows, for several requests at once ([CONCURRENCY.md](CONCURRENCY.md)).

## A new Radiance release

The plugins are pinned to Radiance 2.10.1. For another release, change the image tags in `sdk/Containerfile`
and the scripts, rebuild, and rerun `tests/run.sh`, `tests/decoder_check.sh` and `tests/wmma_check.sh`.
`THIRD_PARTY.md` lists the files copied from Radiance, which may need the new release's changes.

## Repository layout

| path | holds |
|---|---|
| `plugins/` | the four plugins |
| `vendor/libquant/` | block-plane code adapted from Radiance |
| `sdk/Containerfile` | the build image |
| `serve/` | serve configs; `coder-default.yaml` and `coder-default.env` are the default, `flash-next-iq3s.yaml` Flash-Next's |
| `tools/` | build, pack, serve and bench scripts, and the conversion helpers |
| `tests/` | the checks and benches ([docs/TESTS.md](TESTS.md)) |
| `benchmark/` | BetterBench results |
| `docs/attempts/` | everything tried and dropped, with the numbers, and the earlier write-ups |
