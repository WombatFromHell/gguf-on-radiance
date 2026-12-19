# G9 rounds: G11 (the last build round, plan 0o) first, then the earlier round's sections 1 and 2

> Kept as it was run in December 2026. `llama` is the test host; its paths, and branches since merged or dropped, won't
> exist elsewhere. Read it as a record. To build and serve, start from the [README](../../README.md).

Section 0 is new (plan 0o). Sections 1 and 2 are RUN.md 2g and 2h, kept on the branch as they were. The 2f setup they
refer to is in `tools/g9/CACHE.md`.

## 0. G11: B19, B18, CU mode and the WMMA schedules (plan 0o), and the hc source copy (step hc-0)

Pull g9-stack first (`git fetch github && git merge --ff-only github/g9-stack`, head 3278047 or later). Every switch is
off by default. With all of them off every existing kernel has the same code as at d076284 (checked in the cloud, gfx1201,
-ffp-contract=off, -DQ4G_I8: 797 of 797 kernels in q4g_kernels.hip and 21 of 21 in q4g_wmma.hip). No new kernel uses
scratch or spills VGPRs. The new kernels and what each switch does are in
coder-builds/g11-last/README.md. One plugin build (`BRANCH=3278047`, about 28 min plus the two bench builds) covers all
of them; the B14.r2 all-off run can share the sitting.

**Kernel benches against the release kernel.** `KBENCH_ENV` puts B1 and B2-W in both columns, so "off" is the release
kernel and "on" adds the line's switch:

```
REL="-e Q4G_I8=1 -e Q4G_I8_TRI=1 -e Q4G_I8_WIDE=1"
KBENCH_ENV="$REL" KBENCH_IDS="B19.h1 B19.h2 B19.h3 B18 C1" BRANCH=3278047 bash tools/g9/g9_sitting.sh kbench
KBENCH_ENV="$REL" KBENCH_IDS="SGB.1 SGB.2" BRANCH=3278047 bash tools/g9/g9_sitting.sh kbench   # prompt rows, 512 tokens
BRANCH=3278047 REGS_OLD_HOME=<the 6d6a9b2 home> bash tools/g9/g9_sitting.sh regs                  # no GPU
```

Checksums must match off against on on every row (the same bits). Keep rule as before: a bench row faster beyond its
spread, then served.

**Served runs, on top of the release switches**, one form at a time, each byte-identical to H0, three rounds:

```
BASE_ENV="-e Q4G_I8=1 -e RADIANCE_AQL_HOST_CHAIN=1 -e Q4G_I8_TRI=1 -e Q4G_I8_WIDE=1"
BASE_ENV="$BASE_ENV" SHA_QUICK=1 YOLO_IDS=B19.h2 BRANCH=3278047 bash tools/g9/g9_sitting.sh yolo   # the B19 form kbench favours
BASE_ENV="$BASE_ENV" SHA_QUICK=1 YOLO_IDS=B18 BRANCH=3278047 bash tools/g9/g9_sitting.sh yolo
BASE_ENV="$BASE_ENV" SHA_QUICK=1 YOLO_IDS=C1 BRANCH=3278047 bash tools/g9/g9_sitting.sh yolo
BASE_ENV="$BASE_ENV" SHA_QUICK=1 YOLO_IDS=SGB.1 BRANCH=3278047 bash tools/g9/g9_sitting.sh yolo     # judge on prompt time (prefill)
```

Serve only the forms whose bench rows won, then stack the winners in one yolo run. Notes:
- B19 is ignored with B2-1 or B2-2 (EARLY, PIPE) and with B8.moe. It stacks on B2-W, which the release has.
- B18 does not take a type with B6 on, and not B4, B5, B13, B8.dense or B14's rows; with those on it changes nothing.
- C1 covers the served int8 forms only (OPT 0, WIDE, TRI and the silu fold); with B19, B2-1, B2-2 or B8.moe on, those
  launches stay in the normal mode.
- SGB changes the prompt rows only. Decode at depth 1 verifies on the int8 rows, so its ms a step should not move; the
  number that decides it is prompt time (the bench's 512-token rows, then the served prompt rate).

**Step hc-0, the 2.9.0 hc text (no GPU, read only, CPU a few seconds).** The cloud has no copy of 2.9.0: the public
GitHub forks are 2.2.0 and 2.6.0, and 2.6.0's bf16 path differs from 2.9.0's (it runs hc_write and hc_read_a on bf16;
2.9.0 runs hc_read_aw). HC0-HC2 wait for these files:

```
S=/home/pat/source/radiance
git -C $S rev-parse HEAD                            # expect acd90986...; stop and say if not
D=build/g9/hc-src; rm -rf $D; mkdir -p $D
cp $S/libr4d/r4d_hc_bf16.hip $D/
sed -n 4300,4470p $S/libr4d/r4d_rows.cpp > $D/r4d_rows-4300-4470.cpp      # the hc rows (bf16 4374-4396 and the E4M3 ones)
grep -n 'hc_read\|hc_write\|hc_up' $S/libr4d/r4d_rows.cpp > $D/rows-hc-lines.txt
grep -h '#include "' $D/r4d_hc_bf16.hip | sort -u > $D/includes.txt
for h in $(sed 's/#include "\(.*\)"/\1/' $D/includes.txt); do
  [ -f plugins/q4g_kernels/$h ] || cp $S/libr4d/$h $D/ 2>/dev/null || echo "not found: $h" >> $D/includes.txt
done
grep -E 'hc_(read|write|up)' build/g9/att-20261213-1844/own-time.txt > $D/hc-kernels-as-run.txt
grep -n 'hc_read_scratch\|r4d_rad_hc' $S/libr4d/*.cpp $S/libr4d/*.h > $D/hc-scratch-refs.txt
tar czf build/g9/hc-src.tar.gz -C build/g9 hc-src && ls -l build/g9/hc-src.tar.gz
```

Pass `build/g9/hc-src.tar.gz` to the coordinator by the route llama's other files take. Don't commit it to g9-stack:
the repo is public, and only the parts the plugin needs go into the repo (with `LICENSE.radiance` and a THIRD_PARTY.md
line), not the whole file.


## 0b. hc as plugin rows: HC.0, HC.1, HC.2 (plan 0o, step hc-1)

The hc forms are built from the hc-src branch's 2.9.0 text and are on the working branch, not on g9-stack yet (moving
g9-stack waits for Patrick's yes). Fetch the branch head; don't merge it into g9-stack:

```
git fetch github claude/project-thread-n0ttck && HCC=$(git rev-parse FETCH_HEAD) && echo $HCC   # expect 01c37e5 or later (the kernels are 3c1eae9)
```

What it adds (`plugins/q4g_kernels/q4g_hc.hip`, the rows in `q4g_plugin.cpp`): `hc_read` and `hc_write_read` rows for
bf16 mixing matrices at M <= 8, declared only when `Q4G_HC` is set. Unset, the plugin's tables and every existing kernel
are as they were (q4g_hc.hip is a file of its own; no shared header changed). Stock serves M >= 9 as before. No patch
to Radiance and no copy of its binaries: the kernels are copied from `libr4d/r4d_hc_bf16.hip` under its licence.
Compiled in the cloud for gfx1201 (-O3, -ffp-contract=off): 116 kernels, none with scratch or spills; kernel A 75-77
VGPRs, A with the preload 92-94, A with the write and the preload 107-109, the fused grid 92-150.

- `HC.0`, `Q4G_HC=1`: the copy, with Radiance's own launch decisions. It must give H0's bytes; it proves the rows.
- `HC.1`, `Q4G_HC=2`: kernel A loads all of a thread's h and gain values (and y for hc_write_read) before the norm, at
  hc 4, n 2560. Radiance does this only for E4M3; same values in the same order.
- `HC.2`, `Q4G_HC=3`: as HC.1, with kernel A and the up-mix as one grid at 1..7 rows (`Q4G_HC_FMAX`, default 7;
  `HC.2f8` sets 8), each up-mix wave loading its rows of the up matrix before it waits for kernel A.

**1. Build and the hc bench (about 30 min build, then a minute on the card).**

```
KBENCH_IDS=HC.0 BRANCH=$HCC bash tools/g9/g9_sitting.sh kbench    # builds, then runs build/hc_bench (n 2560, hc 4, lowrank 320)
```

The hc kernel check has no off and on: one run of the bench a round covers every form (HC.1 and HC.2 need no kbench run
of their own). Its output is in the run's `kernel/HC.0.md`. By hand, after the build: `tests/hc_bench.sh 2560 4 320 200`.

hc_bench runs libr4d's own `r4d_rad_hc_read` / `r4d_rad_hc_write_read` (found under /opt/radiance in the SDK image),
then HC0, HC1, HC2 and HC2 at 8 rows, at M 1, 2, 4, 7, 8, with no q, int8 q, int8 q with the rotated copy, and E4M3 q,
for both ops. It prints a time a launch for each and must end `all identical`. If it prints `reference: libr4d not
found`, the forms were compared with HC0 only: send the first lines of its output and `find /opt/radiance -name
'libr4d*'`. Any `differs` or `rc` cell: stop there and send the output.

**2. Registers (no GPU):** `BRANCH=$HCC bash tools/g9/g9_sitting.sh regs` (the HC.0, HC.1 and HC.2 rows).

**3. Served runs, on top of the release switches**, one form at a time, three rounds, each byte-identical to H0:

```
BASE_ENV="-e Q4G_I8=1 -e RADIANCE_AQL_HOST_CHAIN=1 -e Q4G_I8_TRI=1 -e Q4G_I8_WIDE=1"
for id in HC.0 HC.1 HC.2 HC.2f8; do
  BASE_ENV="$BASE_ENV" SHA_QUICK=1 YOLO_IDS=$id BRANCH=$HCC bash tools/g9/g9_sitting.sh yolo
done
```

HC.0 first: if it is not identical to H0 the other two are not run. Each run's serve log must hold its expect line
(`Q4G_HC=1 (HC0 copy)` and so on), which the plugin prints once at load with the rows it declared. Keep the fastest
form that wins on ms a step; HC.0 is not a speed form and is never kept on its own.

## 1. The next set (plan 0m: B6 on iq4 types only, B14, the quantise cost test)

Pull g9-stack first (`git fetch github && git merge --ff-only github/g9-stack`, head 1fd25d7 or later; B14 builds at aed6407, which holds it). Three parts, in this order:

**1. B6 on iq4_xs and iq4_nl only, on the existing build (no rebuild).** `Q4G_GV_TYPES` is read at run time, so the
6d6a9b2 build takes the new lines as is. Kernel benches first (about 20 min), then one served run a form:

```
KBENCH_IDS="B6.early.iq4 B6.next.iq4 B6.both.iq4 B2-1 B10 B2-2 B2-W" BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh kbench
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh check
SHA_QUICK=1 YOLO_IDS=B6.early.iq4 BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo
SHA_QUICK=1 YOLO_IDS=B6.next.iq4 BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo
SHA_QUICK=1 YOLO_IDS=B6.both.iq4 BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh check
```

B2-2 (`Q4G_I8_PIPE`) and B2-W (`Q4G_I8_WIDE`) are plan 0m item 5 (B15): the existing gate_up forms that keep more
rows in flight, byte-identical, already in the 6d6a9b2 build. They cost registers (about 123-154 VGPRs), so serve one
only if its bench rows win: `SHA_QUICK=1 YOLO_IDS=B2-2 BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo` (or B2-W).

`KBENCH_IDS` limits kbench to the switches named. Without it, kbench on 6d6a9b2 also runs B14's lines, which that
build does not have: their checksums match and nothing is faster.

**2. B14, dense iq4_nl rows at K <= 1024 two or three a wave (`Q4G_GV_ROWS`, one rebuild).** The switch is new
plugin code, so `BRANCH=aed6407` builds a new home and worktree once (about 28 min, plus the two bench builds), and
the later runs reuse it. With it off every existing kernel is the same code as 6d6a9b2's (checked in the cloud:
792 of 792 kernels unchanged for gfx1201). Its two new kernels use 219 VGPRs, no spills; the two-row form it
reuses has 157, the one-row form 95.

```
KBENCH_IDS="B14.r2 B14.r3" BRANCH=aed6407 bash tools/g9/g9_sitting.sh kbench
SHA_QUICK=1 YOLO_IDS=B14.r3 BRANCH=aed6407 bash tools/g9/g9_sitting.sh yolo     # or B14.r2, whichever kbench favours
SHA_QUICK=1 YOLO_IDS="B1 B14.r3" BRANCH=aed6407 bash tools/g9/g9_sitting.sh yolo   # the stack, if B14 wins
```

With B14 on, B6 no longer applies to those iq4_nl rows, so don't stack B14 with a B6 form for that type.

**3. What re-quantising costs in the int8 expert kernels (plan 0n T5; no plugin build).** It builds two kernel
benches (about 28 min each, no GPU: `BUILD_ONLY=1` builds them while the card is busy), then times the gate_up
kernels as they are against a bench-only copy that skips the quantise (wrong output, timing only):

```
BUILD_ONLY=1 bash tools/g9/quant_cost.sh    # optional, while the card serves something else
bash tools/g9/quant_cost.sh                 # the card must be free; about 10 min
```

It writes `build/quant-cost-<time>.txt` and prints, for iq2_s, iq3_s and iq3_xxs at 1280 x 2560 and M=1 and 2,
the median us as is and with the copy, the us saved, the as-is spread, and the depth-1 sum. A saving under the
spread drops the quantise-once idea (B16); one above it is the case for the real kernel (T6).

## 2. Own time a kernel, instruction counters and one thread trace (plan 0n; Patrick said yes 13 Dec ~18:11)

Four parts, after 2g or between its parts, with the card free for parts 2 and 3; parts 1 and 4 are CPU only. They build nothing, push nothing,
delete nothing and change no file in `serve/`. Everything they write goes under one new folder `$O2`. Use the setup of
2f (`C`, `WT`, `H9`, `R`, `SDK`; the plugin mount is `-v $R/$H9/radiance_home:/plugins:ro`, fixed on 13 Dec), and
pull g9-stack first so `tools/g9/trace_excl.py` is there.

```
cd ~/source/gguf-on-radiance
C=6d6a9b29c0f7; WT=build/g9/src-$C; H9=build/g9/home-$C; R=$PWD; SDK=localhost/radiance-sdk:2.10.1
O1=build/g9/cache-20261213-1744                   # T1's folder, from the 13 Dec run
O2=build/g9/att-$(date +%Y%m%d-%H%M); mkdir -p $O2
ls tools/g9/trace_excl.py $WT/build/moe_bench_DQ4GI8 $WT/build/gemv_bench_DQ4GI8   # all three must exist
```

**1. Each kernel's own time, from T1's trace (CPU only, a minute).** In a chained step a kernel starts before the one
ahead of it ends, so its duration includes that wait (T1's durations sum to 33.5 ms in a 20.3 ms step).
`trace_excl.py` gives each kernel only the time after the kernel ahead of it ended, and cuts steps at the lm_head
GEMM the same way `trace_steps.py` does (its first line names the kernel it chose).

```
K=$(find $O1/trace -name '*kernel_trace.csv' | head -1); echo $K
python3 -I tools/g9/trace_excl.py $K 60 | tee $O2/own-time.txt
```

If its first line names the wrong kernel, pass the part of the right name that `tools/g9/trace_steps.py $K list` shows as the
third argument, as in T1. Read: `idle` should be near T1's 1.0 ms, and `own time` plus `idle` near the 20.3 ms span.

**2. Instruction counters on three bench kernels (about 10 min).** The two sets added to T2 after the 13 Dec run.

```
B=(podman run --rm --network none --name q4g-g9bench --memory 8g --device /dev/kfd --device /dev/dri
  --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host -e Q4G_I8=1 -v $R/$WT:/p -v $R/$O2:/o $SDK)
for s in "SQ_INSTS_VALU SQ_INSTS_LDS" "SQ_INSTS_SALU SQ_WAVES" "SQ_BUSY_CYCLES GRBM_GUI_ACTIVE"; do n=${s// /_}
  for c in "moe_bench_DQ4GI8 iq2_s 1280 2560 2 10 table" "moe_bench_DQ4GI8 iq4_nl 2560 640 2 10 table" \
           "gemv_bench_DQ4GI8 q4_K 640 2560 2 env"; do t=${c// /_}
    timeout -k 30 600 "${B[@]}" /opt/rocm/bin/rocprofv3 --pmc $s --output-format csv -d /o/pmc/$n/$t -- /p/build/$c \
      > $O2/pmc-$n-$t.log 2>&1; echo "$n $t exit $?"
  done; done
```

Summarise with the Python block of T2 (2f), pointed at `$O2/pmc`, into `$O2/pmc-summary.txt`. A counter that isn't in
2f's `t2-names.txt` is swapped for the nearest listed one, or left out; say which.

**3. One thread trace of the iq2_s int8 gate_up kernel (about 20-30 min).** `rocprofv3 --att` records what each wave
issues and where it waits, instruction by instruction, on one compute unit. It says whether this kernel stalls on
memory or on its unpack instructions (plan B17). Check first that this profiler build has it and that the decoder
library it needs is in the SDK image:

```
"${B[@]}" /opt/rocm/bin/rocprofv3 --help 2>&1 | grep -iE 'att|thread.trace|kernel-include|iteration' | tee $O2/att-help.txt
"${B[@]}" sh -c 'ls /opt/rocm/lib | grep -i trace' | tee -a $O2/att-help.txt
```

If `--att` isn't listed, or no `rocprof-trace-decoder` library is in the image, stop part 3 and send `att-help.txt`.
Installing the decoder would be an install on Patrick's machine and is his call. If llama ran `--att` in October with
other flags, use those and say so. Otherwise:

```
timeout -k 30 900 "${B[@]}" /opt/rocm/bin/rocprofv3 --att --kernel-include-regex 'gg_i8_kernel' \
  --kernel-iteration-range '[5-6]' -d /o/att -- /p/build/moe_bench_DQ4GI8 iq2_s 1280 2560 2 10 table \
  > $O2/att.log 2>&1; echo "att exit $?"
find $O2/att -type f | head -40 > $O2/att-files.txt; du -sh $O2/att
```

If `--kernel-iteration-range` is refused, drop it and run once more. The options `--att-target-cu`,
`--att-shader-engine-mask` and `--att-buffer-size` can stay at their defaults. Read the decoded output's per-instruction
stats (a `stats` CSV or JSON beside the trace) for the stall share of: global loads waiting (`s_waitcnt vmcnt`), LDS
(`lgkmcnt`), the `v_dot4` lines, and the unpack lines between the load and the dot.

**4. Which tensors run iq2_s through the dense kernel (CPU only, a minute).** T1's trace has 128 calls a step of
`gg_gemv_kernel<2, …>` (type 2 is iq2_s), beside 20 of the int8 `gg_i8_kernel<2, …>` (the routed gate_up). The cloud
can't read the model's tensor list, so this lists the iq2_s tensors with their shapes and groups those trace calls by
their full template and grid. Point `GGUF` at the first shard, as in 2b.

```
GGUF=MODELDIR/...IQ1_M-00001-of-00002.gguf
python3 -I - "$GGUF" <<'PY' | tee $O2/iq2s-tensors.txt
import sys, re, collections; sys.path.insert(0, "tools"); import gguflib
g = gguflib.GGUF(sys.argv[1]); c = collections.Counter()
for t in g.tensors.values():
    if gguflib.TYPES.get(t.type, ("?",))[0] == "iq2_s":
        c[(re.sub(r"blk\.\d+\.", "blk.N.", t.name), tuple(t.shape))] += 1
for (n, s), k in sorted(c.items()): print(f"{k:4d} x {n} {s}")
PY
python3 -I - $K <<'PY' | tee $O2/iq2s-gemv-calls.txt
import csv, sys, collections
d = collections.Counter(); cols = None
for r in csv.DictReader(open(sys.argv[1])):
    n = r["Kernel_Name"].replace("(anonymous namespace)::", "")
    if "gg_gemv_kernel<2," not in n.replace(" ", ""): continue
    if cols is None: cols = [k for k in r if "Grid" in k or "Workgroup" in k]; print("columns:", cols)
    d[(n[n.find("gg_gemv_kernel"):n.rfind(">") + 1],) + tuple(r[k] for k in cols)] += 1
for k, v in d.most_common(12): print(v, k)
PY
```

**Send back:** `$O2/own-time.txt`; `iq2s-tensors.txt` and `iq2s-gemv-calls.txt`; `$O2/pmc-summary.txt` (or the failing log's last lines); `att-help.txt`,
`att-files.txt`, the last 20 lines of `att.log` and, if it decoded, the top 30 lines of its per-instruction stats by
stall cycles; any stop with its reason. Leave nothing running: `podman ps` shows no `q4g` container at the end.
