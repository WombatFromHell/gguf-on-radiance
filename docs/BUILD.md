# Building the plugins

Everything compiles in a container, so the host needs no ROCm compiler.

## Host

- Linux with the ROCm kernel driver for the R9700. Your user must be able to open `/dev/kfd` and `/dev/dri`.
- `podman` (rootless works), `git`, `python3`, `curl`. `numpy` only for some checks.
- Disk: about 280 GB free while making the pack. The GGUF is 59 GB, the MTP head's donor file 122 GB, the pack 61 GB, and
  the container images about 26 GB (the SDK image is 25 GB and shares its layers with the 22 GB ROCm image it is built
  on), plus the compiler cache and scratch. Once the pack is made you can delete the GGUF and the donor: serving needs
  the pack and the 1.3 GB runtime image. `tools/pack.sh --no-mtp` needs no donor, but the default config can't draft
  without the head.
- RAM: 24 GB for the container during the pack. The server runs in a 31 GB container with about 19.4 GiB pinned; the test
  host has 39 GiB.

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

`build/release/COMMIT` records the commit it was built from. The first build takes many minutes (the large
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
