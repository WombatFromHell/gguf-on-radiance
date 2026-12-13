# G9 next round: B6 on iq4 types, B14, the quantise cost, own kernel times and counters

Sections 2g (part 1 below) and 2h (part 2) of RUN.md, kept on the branch so llama has them. Run part 1, then part 2.
The 2f setup they refer to is in `tools/g9/CACHE.md`.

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
C=6d6a9b29c0f7; WT=build/g9/src-$C; H9=build/g9/home-$C; R=$PWD; SDK=localhost/radiance-sdk:2.9.0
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
