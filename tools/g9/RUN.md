# G9: one test sitting on llama (run sheet)

> Kept as it was run in December 2026. `llama` is the test host; its paths, and branches since merged or dropped, won't
> exist elsewhere. Read it as a record. To build and serve, start from the [README](../../README.md).

One script runs host-runs.md section S end to end and writes one table: `g9_sitting.sh`.
Written 13 Dec 2026 (Brisbane) in the cloud. It has since run on llama (13 and 14 Dec sittings; results in `docs/attempts/README.md` and `docs/attempts/history/RELEASE-2026-12-15.md`). Before that it was checked with shellcheck
and a full dry run on a fake repo with a fake podman (`dryrun.sh`, every stop rule and every row kind).

On the `g9-stack` branch these files sit in `tools/g9/`. Every command below runs from the repo root,
`~/source/gguf-on-radiance`.

## 1. Get the branch and check (no GPU, a few minutes)

```
cd ~/source/gguf-on-radiance
git status --short          # must print nothing; if it lists files, stop here and say what it shows
git fetch github
git switch g9-stack          # first time: git switch -c g9-stack --track github/g9-stack
git merge --ff-only github/g9-stack   # brings the local branch up to the pushed head
git log --oneline b4fdbf7..HEAD
bash tools/g9/g9_sitting.sh check
```

Don't fetch-and-merge while a `g9_sitting.sh` run is going: bash reads the script as it runs, so changing it
under a running `ref` or `run` can break that run. Wait for it to stop first.

`check` changes nothing. It reads the whole model once for the sha256 and stops on its own. Read four things:

- **"preflight ok"** and **"no BRANCH: only ref can run"** at the end (BRANCH is set only for the sitting).
- **The card is free.** It stops if any q4g or radiance container runs or port 5810 answers. It never stops them.
- **The helper usage lines.** The sweep call is the expert group's: `python3 -I tests/mtp_sweep.py B {round} {out}`,
  and `python3 -I tests/mtp_bench.py {out}`. If the printed head of either script says otherwise, set
  `SWEEP_CMD` / `BENCH_CMD`.
- **The B12 config preview.** The two added lines must land under the Coder's model entry, 4 spaces in.

## 2. The reference (H0, about 30 min of GPU)

**The reference has to be recorded with the throwaway round.** The 01:05 one (fixed nonce, warm-up, no
throwaway round) is refused by its method stamp. Its rounds 2 and 3 look right, but with only two of them the
reference's round range, which the keep rule uses, rests on two points, so record it again. The first one was
measured with a new nonce every round and no warm-up. The script now measures with one fixed nonce and an untimed warm-up, so its speeds and texts
can't be compared with that run. The script stamps the method in `source.txt` and refuses a reference without
the same stamp (check mode says so too). Move the old one aside first:

```
mv build/ref/g9-d1-ab-i8 build/ref/g9-d1-ab-i8.no-prime
bash tools/g9/g9_sitting.sh ref
```

How every served run is measured now (the reference and the sitting alike):
- **Warm-up.** After each server start, one untimed pass of the sweep (nonce `w`, so it never primes the timed
  prompts) fills the page cache and lets the expert placement settle. Its output is `warm-rN.json`. A warm-up
  that fails, hangs or logs a GPU error stops the sitting like a timed round. `WARMUP=0` turns it off.
- **Fixed nonce.** Every timed round sends the same prompt text (nonce `1`), so rounds can be compared byte for
  byte with each other. Each round starts a fresh server, and the prefix cache lives in that server's memory, so
  a fixed nonce gets no cache hits. `NONCE=round` gives the old per-round nonce.
- **Throwaway round.** Before the first timed round of every run (ref, yolo or the sitting), one whole round is
  served and thrown away: server start, warm-up, sweep and mtp_bench, stop. It is kept as `prime-*.json`/`.txt`
  (copied into the reference folder too, for reading) and never counted. The 01:05 reference showed why: round 1
  was about 8 % slower than rounds 2 and 3 on every prompt (geomean 79.25 against 86.19 and 86.07) even after
  the warm-up. `PRIME=0` turns it off.
- **Model hash.** The sha256 now reads the model with O_DIRECT (`dd iflag=direct`), so it doesn't fill the page
  cache and push out the 26.8 GiB n-gram table (`ngram-placement: disk`) just before timing. If the file system
  refuses O_DIRECT it falls back to a plain read and says so in the log; the throwaway round then refills the cache.
- **Spread.** After each config the log prints the round-to-round spread of the tok/s geomean and how many
  rounds a 0.5 % tok/s difference would need (`SPREAD_PCT`). That is for reading only; it is not the keep rule.

**Keep rule (Patrick, 13 Dec): no minimum gain.** Many small proven wins add up, so a switch is kept, and
stacked, when its output matches H0 byte for byte and it is proven faster, however small:
- **With a kernel bench** (B1, B2, B6, B8, B10): the bench must show a time drop beyond the bench's own
  run-to-run spread on some row (spread = the larger of the off and on rounds' max minus min), with no row
  slower beyond it. This is the main proof, since the bench is far less noisy than tok/s. The end-to-end ms a
  decode step must also not be slower than all-off beyond the spread (the larger of all-off's and H0's round
  ranges, per prompt).
- **With no kernel bench** (B3, B4, B5, B13 folds, B7, B11, B12): the end-to-end ms a decode step must drop
  beyond that spread on some prompt, with none slower beyond it.

The table lists each config's kernel us saved (sum over its bench rows, with the largest row spread), its ms a
step and ms a step saved a prompt, and the keep verdict; the log has every bench row's off, on, saved and spread.
Every kept switch goes into the stacked run (the lowest mean ms a step of each family's forms).

Model sha256, then `build/ab-i8` (b4fdbf7, clean; never `serve-i8-5`) served at depth 1 with forced chaining,
3 rounds, a fresh server each round, as `coder-expert-i8/run_d1.sh` does. No build, no switches. Then the sha256
again, and it stops. It refuses if a reference already exists. It saves `build/ref/g9-d1-ab-i8/` with
`sweep-r1..3.json` and `bench-r1..3.json` (the layout `cmp_d1.py` reads) and prints its tok/s against
90.0 / 81.0 / 87.1 / 77.4 (for reading only) and its spread. The three mtp_bench runs must match each other, and
with the fixed nonce the three sweep rounds must too, or it stops.

## 2a. The one-go run with every switch on (yolo; about 30 min of GPU)

Patrick wants to see the whole lot together first. After the reference, before the sitting:

```
BRANCH=g9-stack bash tools/g9/g9_sitting.sh yolo
```

It runs the check, builds the branch once (reused by the sitting), then serves once with every switch in
`YOLO_IDS` on at the same time: B2-1 (`Q4G_I8_EARLY`), B1 (`Q4G_I8_TRI`), B10 (`Q4G_IQ2S_SB2`), B6 both
(`Q4G_GV_EARLY`, `Q4G_GV_NEXT`), B7 both (`Q4G_NGRAM=both`; its lock keeps `Q4G_NGRAM_LOCK_MARGIN_MIB` free and the
memory watch stops the run under 1 GiB left), and the folds and load flags: B5 (`Q4G_FOLD_REGROUP`), B3 (`Q4G_FOLD_SILU`),
B13 with B4 (`Q4G_FOLD_SHGU`, `Q4G_FOLD_SHACT`) and B8 both (`Q4G_NT_MOE`, `Q4G_NT_DENSE`). It also checks each
fold's build log line ("reads the delta net's order", "computes silu_mul in its staging", and so on) and names any
that did not take. A switch still marked TODO is left out and named. PIPE, WIDE and B12 stay off. The smaller
drafter is served in place of the model only if `build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad` exists;
otherwise it says so and goes on without it. Same warm-up, fixed nonce and rounds as the reference.

It compares every round byte for byte with the reference and reports tok/s, ms a step (and saved against H0) and
acceptance a prompt. **If the output differs, it says so and stops**: the sitting (`run`) then finds which switch.
It stops at the first hang, GPU error or mismatch, with no retry, and leaves nothing running. It needs the
reference recorded the new way (section 2) and refuses an old one.

## 2c. Kernel benches only (kbench; about 30 min of GPU, no server)

Checksums and timing for each switch's kernel against its off form, on the build that is already there, with no
served run, no reference and no model hash:

```
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh kbench
```

Keep `BRANCH` at the commit that was built (6d6a9b2 here): later g9-stack commits only change `tools/g9/`, and a
new `BRANCH` commit means a new worktree and a full rebuild. The scripts themselves run from the checkout, so pull
g9-stack first (`git merge --ff-only github/g9-stack`). It reuses `build/g9/home-<commit>` and the worktree, and
builds `build/moe_bench_DQ4GI8` and `build/gemv_bench_DQ4GI8` in the worktree only if they are missing (the bench
scripts drop the underscores of `-DQ4G_I8`). Then, for every switch with a kernel bench, `ROUNDS` rounds of off
then on at M=1 and M=2, the same as step 4 of the sitting. The card must be free: it refuses to start while a
`q4g`/`radiance` container runs.

It writes `build/g9/run-<time>/kbench.md`: one line a switch with the checksum result, whether the bench proves it
faster (a row drops beyond the bench's own spread, no row rises beyond it), the us saved over all rows and the
largest row spread, then each switch's rows. Switches with no kernel bench (B7, the folds B5, B3, B13, the
drafter) are listed as such; they need a served run. A GPU error or a hang stops it, as in the sitting; a checksum
that differs or a bench that fails is noted and it goes on. `g9_sitting.sh report build/g9/run-<time>` redoes
`kbench.md` from the saved bench output.

## 2d. A sequence of runs with one full model hash (SHA_QUICK=1)

Every run hashes the whole model at its start and end (about 6 minutes of a 16.5-minute single-switch yolo run).
For a sequence of runs on the same model, hash once before and once after, and let the runs in between compare
the model's size, modified time and inode with the last full hash:

```
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh check         # full hash; writes build/g9/model-sha.stamp
SHA_QUICK=1 YOLO_IDS=B1 BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo
SHA_QUICK=1 YOLO_IDS=... BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo   # one a switch, as before
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh check         # full hash after the last run
```

Every full hash that matches leaves the stamp, so a run without a stamp, or whose model's size, modified time or
inode no longer match it, just hashes in full as before. A hash that differs stops the run and removes the stamp.
Without `SHA_QUICK=1` nothing changes. `tools/g7/g7_convert.sh` (the drafter conversion) always hashes in full.

## 2e. Registers and occupancy (regs; minutes, no GPU)

```
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh regs
```

Reads the built `q4g_kernels` library in `build/g9/home-<commit>` (and `REGS_OLD_HOME`, default
`build/ab-i8/radiance_home`, for comparison): it takes the gfx1201 code objects out of the `.hip_fatbin` offload
bundles and reads each kernel's VGPRs, SGPRs, spills, LDS and scratch from its metadata note. It builds nothing,
serves nothing and opens no GPU device, and it skips the card check, so it can run while a served run holds the
card. Bundles compressed with zstd are opened by Python 3.14 or the `zstd` tool if either is on the host, and
otherwise by `clang-offload-bundler` in the SDK image, run as `q4g-g9regs` with no devices and no network.

It writes `build/g9/run-<time>/regs.md`: for each switch, its off and on kernel forms side by side (the forms are
the template arguments the launch code picks: `gg_i8_kernel`'s OPT bits, `gg_gemv_kernel`'s PF bits,
`gg_gemv_x_kernel`'s fold), with VGPRs, waves a SIMD, SGPRs, spills, LDS and scratch, and the off form's VGPRs in
the old build. Waves a SIMD is given for a 192 KB and a 128 KB register file, since the notes don't say which RDNA4
has. The planner's guesses (B6 q4_K 64 to 99 VGPRs, B3 and B5 20 to 25 more, B10 a quarter of the waves) sit beside
the numbers. Every kernel's counts are also in `regs/new.json` and `regs/old.json`.

## 2b. The smaller drafter for step 7 (B11; CPU only, before the sitting)

Patrick kept B11 in the sitting. `tools/g7/g7_convert.sh` makes a separate copy of the model with the smaller MTP
head; it never writes `build/model/`, and checks the model's sha256 before and after. It fetches about 5 GB from
huggingface.co (`HF_TOKEN` if gated). Details are in `tools/g7/README.md`.

```
GGUF=MODELDIR/...IQ1_M-00001-of-00002.gguf MMPROJ=MODELDIR/mmproj-Qwen3.8-Flash-Next-BF16.gguf bash tools/g7/g7_convert.sh all e3
```

If its plan step refuses e3, run `bash tools/g7/g7_convert.sh convert e3d4` and use `build/g7/e3d4/` below. The
output is `build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad` (same file name, so `serve/coder-mtp.yaml` works as is).

## 3. The sitting (about 4 to 5 h of GPU)

```
cat build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad > /dev/null     # the copy's page cache starts cold
DRAFTER_MODEL=build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad BRANCH=g9-stack bash tools/g9/g9_sitting.sh run
```

`DRAFTER_CONFIG` stays empty. Leave `DRAFTER_MODEL` out to skip step 7. B11's expected gain is small (about
0.2 %); under the keep rule that counts if it is proven, and its output must still match H0 byte for byte.

| Step | What runs | Gate |
|---|---|---|
| 0 | Model sha256 against b3877a7d…3f3ba (again at the end, even after a stop). Writes B12's config copy under `build/g9/` | Same hash |
| 1 | Build once: a git worktree of BRANCH at `build/g9/src-<commit>`, `tests/build_variants.sh i8` in it, plugin home copied to `build/g9/home-<commit>`, `tests/moe_bench.sh -DQ4G_I8` and `tests/gemv_bench.sh` there (`build/moe_bench_DQ4GI8`, `build/gemv_bench_DQ4GI8`). Reused if present; a missing bench is built even on a reused home | Build succeeds |
| 2 | H0: reused from step 2 above (recorded here only if missing) | |
| 3 | New build, every switch off | Every prompt's text same as H0, round for round; no prompt's median more than 3 % below H0's recorded median |
| 4 | Kernel checks, no server, off and on, 3 rounds: moe_bench for B2-1 (EARLY) and B1 (TRI) at M=1 (10 experts) and M=2 (10, 20); G5's four bench lines for B10 | `checksum` lines match |
| 5 | One switch at a time, 3 rounds each, in switches.conf order; B10 only if the best iq2_s gate_up stays under 450 GB/s | Same as H0; kept by the keep rule above |
| 6 | Every kept switch together, however small (one form a family, the lowest ms a step) | Same as H0 |
| 7 | B11's drafter, if `DRAFTER_MODEL` is set | Same as H0; kept if ms a step drops beyond the spread |
| 8 | B12, optional (`RUN_LATE=0` skips it): the adaptive window on a config copy, never stacked | Its two startup lines in the serve log; same as H0; kept by the keep rule |

Every served run must log `chained launches: on`. Lines still marked TODO in `switches.conf` are listed as "not
run" (none are left). PIPE and WIDE are commented out: the expert README keeps them off.

**The folds (B5, B4, B3, B13; coder-builds/g3-folds/README.md).** This is the first real compile of their
model-side code (`rad_block_gdn_q.h`, `rad_block_moe_q.h`): the cloud had no 2.9.0 SDK, so a build error in step 1
is most likely a name to fix there. Each fold is served with its own build log line as its `expect`; a fold whose
line is missing is "not run (settings not read)", not counted. B3 and B4 compute `silu_mul` and `act_mul` with the
public fork's formula; if 2.9.0 rounds differently, their output differs from H0. A fold whose output differs is
served once more with `-e Q4G_FOLD_TYPES=q4_K,iq4_xs,iq2_s,iq3_s,q2_0` (iq4_nl layers left unfolded, the README's
rule; `switches.conf` field 9) as `B3.fb` and so on, and kept by the same rule if it then matches. If a `.fb`
form is stacked, its `Q4G_FOLD_TYPES` applies to every fold in the stacked run.

**It stops the sitting, with no retry,** on a timeout (hang), a GPU error (serve log, bench output or amdgpu lines
in the kernel log), a server that exits, a bench script that fails, chaining not on, the container's memory
running short (under 1 GiB left, or an OOM kill; the lock form of B7 fills most of the 31 GB container), the
all-off build differing from H0 or running slow, or the stacked run differing. **A single switch** whose output or
kernel checksum differs, or whose kernel bench fails without a GPU error, is dropped and the sitting goes on, as
section S says. `STOP_ON_MISMATCH=1` stops instead. On any exit it stops only its own containers (`q4g-serve`,
`q4g-g9bench`), re-hashes the model and writes the table.

## What it leaves

- `build/g9/run-<time>/results.md`: one row a config with code / prose / tool / long tok/s, geomean, round
  spread, change against all-off, ms a decode step and draft acceptance for each prompt, sweep and bench compare, kernel result, peak container memory and pass or fail. Every serve
  log, output JSON, `cmp.txt` (first differing character) and `mem.log` sits beside it.
- `build/ref/g9-d1-ab-i8/`: the depth-1 reference, reused by later sittings.
- `build/g9/src-<commit>` (a git worktree), `build/g9/home-<commit>` and `build/g9/coder-mtp-g8-window.yaml`.
  Nothing in `serve/`, `build/ab-i8` or `build/serve-i8-5` is touched. Nothing is pushed or merged.

## What I couldn't check from the cloud

- **`tools/serve.sh` taking a `Q4G_HOME` under `build/g9/`.** It took `build/...` paths before; the new home is
  copied under `build/` for that reason.
- **The worktree build.** If `tests/build_variants.sh` needs untracked files from the main checkout, step 1 stops.
- **G5's bench lines** end in `table i8`, as its README writes them for `moe_bench.sh`. If the binary refuses that,
  B10 is dropped with "kernel bench failed", and the sitting goes on.
- **The dense bench (B6)** is `tests/gemv_bench.sh` (built in step 1) run in its `env` mode; B6's three forms
  (early, next, both) are dot forms of one switch, so only the fastest passing one is stacked.
- **Timeouts:** server start 25 min, sweep round 30 min, bench round 15 min, each kernel bench 10 min. Change them
  with `START_TIMEOUT`, `SWEEP_TIMEOUT`, `BENCH_TIMEOUT`, `KBENCH_TIMEOUT`.
- **tok/s** is read from `prompts.<name>.decode_tps` in the sweep JSON. If that fails, step 3 stops; set
  `TOKS_RE` and run `g9_sitting.sh report build/g9/run-<time>` to redo the table from the saved files.

## Last step

Run it on llama once Patrick says yes.
