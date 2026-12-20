# Changelog

One entry per release. Each release's notes (what is in it, what was checked, the known limits) are in
`docs/releases/`; what was tried and dropped along the way is in [docs/attempts/README.md](docs/attempts/README.md).

## v0.1.4 (21 Dec 2026)

For Radiance 2.10.1 (plugin ABI 51), gfx1201. [Release notes](docs/releases/v0.1.4.md). Adds ISTA-DASLab's other three Flash-Next
builds (Q2_0, IQ2_XS, IQ3_XXS). Flash-Next Coder and Flash-Next IQ3_S are unchanged.

- Kernels for every block type in ISTA-DASLab's other Flash-Next builds (Q2_0, IQ2_XS, IQ3_XXS): `iq2_xs` and `iq1_m`
  experts (int8 and exact decode, matrix-core prompt), int8 decode for `iq2_xxs` experts and for `q2_0` gate and up
  projections, `q3_K`, `q4_0` and `q5_0` dense layers, an `iq4_xs` output layer, and draft rescoring over `q5_K` and
  `iq4_xs` heads. Checked against
  llama.cpp on the CPU and on the card.
- `tools/pack.sh` packs those builds. Q2_0's n-gram key projection is stored as bf16, as in the other builds
  (`tools/fetch_ple_key.py`). `PACK_PLAN=1` stops after the plan, `PACK_MBPS` limits the write rate.
- `tools/serve_default.sh flash-next-q2_0`, `flash-next-iq2_xs` and `flash-next-iq3_xxs`.
- `tests/so_tests.sh`: the card tests run against a finished plugin, so they build in half a minute and test the build
  that ships (`tests/so_shim.cpp`).
- `tests/host_check.sh`: the int8 dots, prompt fragments, packers and rescoring formulas on the CPU.
- README: one system RAM table for all five builds (one request of 128K or 256K, two of 256K); the fit by machine size, the
  other KV formats and what tokens cost are in docs/SERVE.md (`tools/results.py ram` writes both). The README is shorter: the
  results detail, limitations and repository layout moved to docs/RESULTS.md, docs/SERVE.md and docs/BUILD.md.
- [docs/RESULTS.md](docs/RESULTS.md): one table row per pack, quality and speed measured the same way for each
  (`tools/measure.sh`, `tools/results.py`).
- `tools/package.sh` accepts a build made from the same plugin sources (`tools/source_id.sh`), so a commit that touches
  only docs, configs or tests needs no new build. `BUILT=DIR` packages one kept outside `build/`.

## v0.1.3 (20 Dec 2026)

For Radiance 2.10.1 (plugin ABI 51), gfx1201. [Release notes](docs/releases/v0.1.3.md). Fixes the pack script and adds a
second model. The plugin code is v0.1.1's.

- **`tools/pack.sh` built a broken pack from the donor `tools/fetch_mtp_head.py` makes.** The converter copied every
  matching weight from the donor, not only the draft head; outside the head that file is empty, so part of the
  trunk, the vision tower and the n-gram tables came out as zeros, and the model writes gibberish. The head's norm
  gains also lost their +1, with any donor but a pack of our own. A pack built with v0.1.2's steps has to be built again
  ([docs/PACK.md](docs/PACK.md#3-pack)).
- `tools/pack.sh` stops if the converter copies anything else from the donor, or if a weight of the finished pack is
  all zeros (`tools/check_pack.py`, which also checks an existing pack).
- Flash-Next, the unpruned model, as IQ3_S: `tools/pack.sh` packs it, `tools/serve_default.sh flash-next` serves it,
  one request at a time with up to 256K tokens on a 40 GB machine ([docs/UNPRUNED.md](docs/UNPRUNED.md)).
- [README](README.md#what-fits-in-your-system-ram): how many 256K contexts fit in your system RAM, for each model and KV
  format.
- `tools/pack.sh` runs the converter in 4 GB of RAM instead of 24, and without its error report.

## v0.1.2 (20 Dec 2026)

For Radiance 2.10.1 (plugin ABI 51), gfx1201. [Release notes](docs/releases/v0.1.2.md). A QA release: fixes to the
default config, the pack tools and the documentation. The plugin code is v0.1.1's, and a short request decodes at the
same speed.

- The four prefill scheduling keys are out of the default config: with them a stream decoded at about half the rate
  while another request's long prompt was read (16.8 against 31.9 chunks/s).
- The host-RAM prefix cache holds two full sessions (`prefix-cache-mib: 7168`, `prefix-cache-ttl: 0`,
  `checkpoint-slots: 30`): short requests keep their speed after long sessions, and a repeated 246K prompt takes
  5.5 s. Pinned host memory is about 19.4 GiB in total, about 7 GiB more than v0.1.1 on the test host.
- `reasoning-effort: medium` by default; it was unset, which the model reads as `xhigh`.
- `tools/fetch_mtp_head.py`: fetches the MTP head alone (1.6 GB) instead of its 122 GB container.
- `tools/pack.sh`: a pack used as the donor no longer gets 1 added to its head's norm gains twice.
- Documentation reviewed: corrected disk space, download and benchmark instructions, measured
  figures for long contexts and for three and four requests, and old run sheets marked as records.
- [docs/attempts/README.md](docs/attempts/README.md): the 19-20 Dec round of speed ideas, none kept.
- `tools/attn/` and the last unmerged experiments' code moved into the repository from their branches, which are
  retired.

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
