# Changelog

One entry per release. Each release's notes (what is in it, what was checked, the known limits) are in
`docs/releases/`; what was tried and dropped along the way is in [docs/attempts/README.md](docs/attempts/README.md).

## v0.1.1 (18 Dec 2026)

For Radiance 2.10.1 (plugin ABI 51), gfx1201. [Release notes](docs/releases/v0.1.1.md).

- Draft coupling on in the default config (`draft-coupling: on`): on sampled requests more drafts are accepted
  (66 % to 76-79 %, one request 91.6 to 97.3 tok/s), with the same output distribution; greedy text unchanged. A
  sampled request with a fixed seed no longer gives v0.1.0's tokens.
- The int8 expert kernels take wave-uniform values through scalar registers by default (`Q4G_I8_UNI=1`).
- Off by default, same bits: `Q4G_GV_K56`, `Q4G_GV_RPW`, `Q4G_GV_RPW_M2`, `Q4G_GV_RPW_M3`, `Q4G_I8_UNIP`,
  `Q4G_I8_WAVES`.
- Test tools: `tests/gemv_so_bench.cpp`, the `fma` build variant, `tests/moe_bench_w64.sh` and
  `tests/moe_bench_w64_ab.sh`, `tools/rows/`.
- Benchmark: `benchmark/release/` is v0.1.1's BetterBench run; earlier runs are in `benchmark/archive/`.

## v0.1.0 (16 Dec 2026)

The first release with prebuilt plugins, for Radiance 2.10.1 (plugin ABI 51), gfx1201.
[Release notes](docs/releases/v0.1.0.md).

- The Coder served from its own GGUF blocks on stock Radiance 2.10.1, two requests at once, MTP depth 1 with drafter
  rescoring, int8 expert decode and chained launches.
- Prebuilt plugin tarball, `plugin-manifest.json`, `Dockerfile.overlay` and `tools/package.sh`.
