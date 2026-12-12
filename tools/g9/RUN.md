# G9: one test sitting on llama (run sheet)

One script runs host-runs.md section S end to end and writes one table: `g9_sitting.sh`.
Written 12 Dec 2026 (Brisbane 13 Dec) in the cloud. **Nothing here has run on the GPU.** It was checked with
shellcheck and a full dry run on a fake repo with a fake podman (`dryrun.sh`).

## Files

| File | What it is |
|---|---|
| `g9_sitting.sh` | The sitting: `check`, `plan`, `run`, `report OUTDIR` |
| `switches.conf` | One line a patch switch, in test order. G1's four are filled in; the rest say `TODO(...)` and are skipped until their READMEs name the switch |
| `g9_report.py` | Compare, tok/s parsing, kernel checksum tables, the results table (standard library only) |
| `dryrun.sh` | The cloud dry run; `bash dryrun.sh` rebuilds a fake repo under /tmp and runs four scenarios |

## Before the sitting (no GPU)

1. Get the test branch from GitHub. The cloud keeps every finished patch, and these scripts under `tools/g9/`, on
   `g9-stack` (from dev b4fdbf7; what each commit holds is in the cloud's `coder-builds/g9-stack/README.md`).
   From the repo root on llama:
   ```
   git fetch github
   git switch g9-stack 2>/dev/null || git switch -c g9-stack --track github/g9-stack
   git pull --ff-only github g9-stack      # picks up patches added since the last fetch
   ```
   `git switch` refuses if local edits would be overwritten; nothing is merged into main or dev.
2. Run the check step from the repo root:
   ```
   BRANCH=g9-stack bash tools/g9/g9_sitting.sh check
   ```
   It reads the whole model once for the sha256 and changes nothing. Read three things in its output:
   - **The sweep and bench usage lines.** I could not read `tests/mtp_sweep.py` or `tests/mtp_bench.py` from the cloud. The defaults are
     `python3 -I tests/mtp_sweep.py {label} 1 {out}` (from the DFlash2 sheet) and `python3 -I tests/mtp_bench.py {out}`.
     If they differ, set `SWEEP_CMD` / `BENCH_CMD`.
   - **The env line.** `BASE_ENV` is `-e Q4G_I8=1 -e RADIANCE_AQL_HOST_CHAIN=1`. If the 13 Dec sweep also set
     `Q4G_I8_TYPES` or anything else, add it, or the all-off build won't match the reference.
   - **The card is free.** It stops if any q4g or radiance container runs or port 5810 answers. It never stops them.

## The sitting (about 3 h of GPU)

```
BRANCH=g9-stack bash tools/g9/g9_sitting.sh run
```

| Step | What runs | Gate |
|---|---|---|
| 0 | Model sha256 against b3877a7d…3f3ba (again at the end, even after a stop) | Same hash |
| 1 | Build once: a git worktree of BRANCH at `build/g9/src-<commit>`, `tests/build_variants.sh i8` in it, plugin home copied to `build/g9/home-<commit>`, and `moe_bench` built there. Reused if present | Build succeeds |
| 2 | H0, only if `build/ref/g9-d1-ab-i8/` is missing: `build/ab-i8` (b4fdbf7, clean) at depth 1, 3 rounds of the sweep and of mtp_bench, each kept as its own reference | Rounds match each other |
| 3 | New build, every switch off | Same as H0, and no prompt more than 3 % below 90.0 / 81.0 / 87.1 / 77.4 |
| 4 | Kernel checks, no server: moe_bench int8, off and on, M=1 (10 experts) and M=2 (20), 3 rounds | `checksum` lines match |
| 5 | One switch at a time, 3 rounds each. B10 runs only if iq2_s gate_up stays under 450 GB/s | Same as H0 |
| 6 | Every switch that passed and was at least 0.5 % faster, together (the faster B7 form only) | Same as H0 |
| 7 | B11's drafter, if `DRAFTER_MODEL` is set | Same as H0, and faster |

Every served run uses `serve/coder-mtp.yaml` as it is (depth 1) and must log `chained launches: on`.

**It stops the sitting, with no retry,** on a timeout (hang), a GPU error (serve log, bench output or amdgpu
lines in the kernel log), a server that exits, a bench script that fails, chaining not on, H0 rounds that differ,
the all-off build differing from H0 or running slow, or the stacked run differing. **A single switch** whose output
or kernel checksum differs is dropped and the sitting goes on, as section S says; `STOP_ON_MISMATCH=1` stops
instead. On any exit it stops only its own containers (`q4g-serve`, `q4g-g9bench`), re-hashes the model and writes
the table.

## What it leaves

- `build/g9/run-<time>/results.md`: one row a config with code / prose / tool / long tok/s, geomean, change
  against all-off, sweep and bench compare, kernel result and pass or fail. Every log and output JSON sits beside it.
- `build/ref/g9-d1-ab-i8/`: the depth-1 reference (sweep.json, bench.json, source.txt), reused by later sittings.
- `build/g9/src-<commit>` (a git worktree) and `build/g9/home-<commit>`. Nothing in `serve/`, `build/ab-i8` or
  `build/serve-i8-5` is touched. Nothing is pushed or merged.

## What I couldn't check from the cloud

- **Output formats.** If the sweep's JSON holds timings, H0 stops with "rerun with COMPARE=text". If tok/s can't
  be read from the sweep's output, step 3 stops; set `TOKS_RE` (a regex with groups `name` and `tps`) and run
  `g9_sitting.sh report build/g9/run-<time>` to redo the table from the saved files.
- **`tools/serve.sh` taking a `Q4G_HOME` under `build/g9/`.** It took `build/...` paths before; the new home is
  copied under `build/` for that reason.
- **The worktree build.** If `tests/build_variants.sh` needs untracked files from the main checkout, step 1 stops.
- **The dense bench (B6).** G2 adds it; set `DENSE_BUILD` and `DENSE_BENCH` once its README says how. Until then B6
  is served without a kernel check, and `cmp` still guards its output.
- **Timeouts:** server start 25 min, sweep round 30 min, bench round 15 min, each kernel bench 10 min. Change them
  with `START_TIMEOUT`, `SWEEP_TIMEOUT`, `BENCH_TIMEOUT`, `KBENCH_TIMEOUT`.

## Last step

Run it on llama once Patrick says yes.
