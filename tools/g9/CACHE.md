# G9 cache and datapath tests (plan 0n T1-T3; about 1 h of GPU, no code)

> Kept as it was run in December 2026. `llama` is the test host; its paths, and branches since merged or dropped, won't
> exist elsewhere. Read it as a record. To build and serve, start from the [README](../../README.md).

This is section 2f of RUN.md (plan 0n T1 to T3), kept on the branch so llama has it.

Patrick said yes on 13 Dec. Run these after the kernel checks finish, with the card free. They build nothing, push
nothing, delete nothing and change no file in `serve/`: the serve config is mounted read-only, as `tools/serve.sh`
does. Everything they write goes under one new folder `$O`. T2's counter step may need a host setting; that part is
separate (T2b) and Patrick's to apply, so T1 and T3 don't wait on it.

**Setup (all three tests use it).** From the repo root, in one shell:

```
cd ~/source/gguf-on-radiance
C=6d6a9b29c0f7; WT=build/g9/src-$C; H9=build/g9/home-$C; R=$PWD
O=build/g9/cache-$(date +%Y%m%d-%H%M); mkdir -p $O
podman ps --format '{{.Names}}' | grep -E 'q4g|radiance' && echo "CARD BUSY: stop here"
ls -d $H9 $WT/build/moe_bench_DQ4GI8 $WT/build/gemv_bench_DQ4GI8    # all three must exist
SDK=localhost/radiance-sdk:2.10.1
SRV=(--rm --replace --name q4g-serve --memory 31g --device /dev/kfd --device /dev/dri --group-add keep-groups
  --ulimit memlock=-1:-1 --ipc=host -p 127.0.0.1:5810:5810
  -v $R/$H9/radiance_home:/plugins:ro -v $R/build/model:/model:ro -v $R/build/cache:/cache
  -v $R/build/tune:/opt/radiance/share/radiance/tune -v $R/serve/coder-mtp.yaml:/config.yaml:ro -v $R/$O:/o
  -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance -e Q4G_I8=1 -e RADIANCE_AQL_HOST_CHAIN=1)
up() { until curl -sf 127.0.0.1:5810/v1/models > /dev/null; do sleep 3; done; grep -m1 'chained launches' "$1"; }
```

`SRV` is `tools/serve.sh`'s own flag list with the all-off build (`$H9`, the same as H0) and forced chaining, plus
one mount for the output. If `up` prints anything but `chained launches: on`, stop that test.

### T3. Clocks and PCIe while serving (runs beside T1; reading only)

Find the R9700's sysfs folder (the one whose `pp_dpm_mclk` lists GDDR6 levels; ignore an iGPU), then start the
sampler. It only reads files.

```
for c in /sys/class/drm/card*/device; do [ -r $c/pp_dpm_mclk ] && echo "$c $(cat $c/device)" && cat $c/pp_dpm_mclk; done
D=/sys/class/drm/cardN/device        # put the R9700's cardN here
cat $D/max_link_speed $D/max_link_width > $O/t3-max-link.txt
( while :; do echo "== $(date +%T)"; for f in pp_dpm_mclk pp_dpm_sclk pp_dpm_fclk current_link_speed \
    current_link_width gpu_busy_percent mem_busy_percent; do [ -r $D/$f ] && echo "$f: $(tr '\n' ' ' < $D/$f)"; done
    sleep 1; done ) > $O/t3-clocks.log 2>&1 &
T3=$!
```

Leave it running through T1, then `kill $T3`. In `pp_dpm_*` the level in use has a `*`.

### T1. Kernel trace of served depth-1 steps (about 35 min)

The runtime image has no profiler, so the server runs in the SDK image, which has `/opt/rocm/bin/rocprofv3`. The
13 Dec try of this was slower in the SDK image, most likely because the copied serve script mounted an empty tune
folder (host-runs R1a). `SRV` mounts the real `build/tune`, so step 2 checks the speed first.

1. Find the server's start command (no GPU):
```
podman inspect --format '{{json .Config.Entrypoint}} {{json .Config.Cmd}}' docker.io/stilldeadcode/radiance:2.10.1 | tee $O/t1-entry.txt
podman run --rm --entrypoint sh $SDK -c 'ls -l /opt/rocm/bin/rocprofv3 /opt/radiance/bin' | tee -a $O/t1-entry.txt
E=/opt/radiance/bin/...     # the entrypoint's first word, which must also be listed in the SDK image
```
   If the entrypoint has more words after the first, put them in front of `--config` in steps 2 and 3.

2. The same server in the SDK image, untraced, as a speed check:
```
podman run "${SRV[@]}" --entrypoint "$E" $SDK --config /config.yaml > $O/t1-plain.log 2>&1 &
up $O/t1-plain.log
python3 -I tests/mtp_bench.py $O/t1-plain.json
podman stop -t 60 q4g-serve; wait
```
   Read: tok/s within 3 % of H0 (89.9 / 81.1 / 87.3 / 77.1) means the trace stands for the real server. If not,
   go on anyway and say so; kernel times still count, but whole-step times then read as estimates.

3. Traced:
```
podman run "${SRV[@]}" --entrypoint /opt/rocm/bin/rocprofv3 $SDK --kernel-trace --output-format csv \
  -d /o/trace -- "$E" --config /config.yaml > $O/t1-trace.log 2>&1 &
up $O/t1-trace.log
python3 -I tests/mtp_bench.py $O/t1-trace.json
podman stop -t 60 q4g-serve; wait        # rocprofv3 writes its files as the server exits
find $O/trace -name '*kernel_trace.csv' -exec ls -l {} +
```
   The trace's text should match `t1-plain.json`; its speed will read lower (the trace costs time).

4. Read it with `tools/g9/trace_steps.py` (from the repo root):
```
K=$(find $O/trace -name '*kernel_trace.csv' | head -1)
python3 -I tools/g9/trace_steps.py $K 60 | tee $O/t1-steps.txt
```
   It cuts steps at the lm_head GEMM, found by itself (the kernel whose long calls run once a step, about
   1.2 ms each), and its first line names the kernel it chose. If that's the wrong kernel, list the names with
   `python3 -I tools/g9/trace_steps.py $K list` and pass part of the right name as the third argument.

Then `kill $T3` (T3's sampler).

### T2. Cache counters on the expert and dense kernels (about 20 min, no server)

The benches from the kernel checks, run under `rocprofv3 --pmc` in the SDK image.

```
B=(podman run --rm --network none --name q4g-g9bench --memory 8g --device /dev/kfd --device /dev/dri
  --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host -e Q4G_I8=1 -v $R/$WT:/p -v $R/$O:/o $SDK)
"${B[@]}" /opt/rocm/bin/rocprofv3 --list-avail > $O/t2-list.txt 2>&1; echo "list exit $?"
grep -oE '\b(FETCH_SIZE|WRITE_SIZE|GL2C_[A-Z0-9_]+|TCC_[A-Z0-9_]+|TCP_[A-Z0-9_]+|MALL_[A-Z0-9_]+|SQ_INSTS_[A-Z0-9_]+|SQ_WAVES|SQ_BUSY_CYCLES|GRBM_GUI_ACTIVE)\b' \
  $O/t2-list.txt | sort -u | tee $O/t2-names.txt | head -80
```

If the list fails or says permission, not supported or no counters, stop T2 here and send the error line: that is
T2b. Otherwise run the sets below. A name not in `t2-names.txt` is swapped for the nearest listed one (for example
`TCC_HIT_sum` for `GL2C_HIT`); say which.

```
for s in "FETCH_SIZE" "WRITE_SIZE" "GL2C_HIT GL2C_MISS" "GRBM_GUI_ACTIVE" "SQ_INSTS_VALU SQ_INSTS_LDS" "SQ_INSTS_SALU SQ_WAVES"; do n=${s// /_}
  for c in "moe_bench_DQ4GI8 iq2_s 1280 2560 1 10 table" "moe_bench_DQ4GI8 iq2_s 1280 2560 2 10 table" \
           "moe_bench_DQ4GI8 iq4_nl 2560 640 2 10 table" "gemv_bench_DQ4GI8 q4_K 640 2560 2 env" \
           "gemv_bench_DQ4GI8 iq4_nl 2560 640 2 env"; do t=${c// /_}
    timeout -k 30 600 "${B[@]}" /opt/rocm/bin/rocprofv3 --pmc $s --output-format csv -d /o/t2/$n/$t -- /p/build/$c \
      > $O/t2-$n-$t.log 2>&1; echo "$n $t exit $?"
  done; done
python3 -I - $O/t2 <<'PY' | tee $O/t2-summary.txt
import csv, glob, sys, collections, statistics as st
for f in sorted(glob.glob(sys.argv[1] + "/**/*counter_collection.csv", recursive=True)):
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(f)):
        d[(r["Kernel_Name"][:60], r["Counter_Name"])].append(float(r["Counter_Value"]))
    tag = "/".join(f.split("/t2/")[1].split("/")[:2])
    for (k, c), v in sorted(d.items()): print(tag, "|", k, "|", c, "| n", len(v), "| median", st.median(v))
PY
```

If the summary stops with a missing column, send the CSV's first line instead.

What it answers: the weights are about 10.5 MB for ten iq2_s experts, about 9.2 MB for ten iq4_nl downs and about
0.9 MB for each dense matrix [e]. If FETCH_SIZE a launch is near those at M=2 as at M=1, the second token row comes
from cache and the kernels only stream weights. Much more than that points to activation or staging traffic. The `SQ_INSTS_*` counts against `GRBM_GUI_ACTIVE` say whether a kernel is busy issuing unpack and multiply
instructions rather than waiting on memory (plan B17).

### T2b. Counter access (Patrick's step, only if T2's list or a run is refused)

On most machines `rocprofv3 --pmc` needs nothing beyond the GPU devices the command already passes. If it is
refused, the fix is a host setting, such as more privilege for that one bench container or a kernel setting for
performance counters. That is Patrick's to choose and apply on his PC. Llama doesn't change it; send the exact error
line, and the planner says which setting it points to.

### Send back

`$O/t1-steps.txt`, the tok/s lines of `t1-plain.json` and `t1-trace.json`, `$O/t3-max-link.txt` and the
`t3-clocks.log` lines from the middle of a run, `$O/t2-names.txt` and `$O/t2-summary.txt` (or T2's error line), and
any stop with its reason. Leave nothing running: `podman ps` shows no `q4g` container at the end.
