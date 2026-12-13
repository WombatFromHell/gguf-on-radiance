#!/usr/bin/env bash
# dryrun.sh: run g9_sitting.sh end to end on a fake repo with a fake podman and fake benches (no GPU).
# Checks the flow only: drop on mismatch, stop on GPU error / hang / chaining off, nothing left resident.
#   bash dryrun.sh [WORKDIR]      (default /tmp/g9dry; deleted and rebuilt each time)
set -euo pipefail
G9=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=${1:-/tmp/g9dry}; [[ $W == /tmp/* ]] || { echo "WORKDIR must be under /tmp"; exit 64; }
rm -rf -- "$W"; mkdir -p "$W/repo" "$W/bin" "$W/state"
ST=$W/state; cd "$W/repo"
mkdir -p tools tests serve build/model build/ab-i8/radiance_home
head -c 65536 /dev/urandom > build/model/qwen3.8-flash-next-coder-iq1_m.rad
printf 'tp: 1\nnum-speculative-tokens: 1\n' > serve/coder-mtp.yaml
printf '#!/bin/sh\nQ4G_ENV="-e Q4G_I8=1" tools/serve.sh "$@"\n' > tests/serve_i8_five.sh
cat > tools/serve.sh <<EOF
#!/bin/bash
# like the real serve.sh, Q4G_HOME goes to podman -v as it is: podman takes a relative source for a volume name
case "\${Q4G_HOME:-/}" in /*) ;; *) echo "Error: creating named volume \"\$Q4G_HOME\": names must match [a-zA-Z0-9][a-zA-Z0-9_.-]* (fake)"; exit 125;; esac
echo "Q4G_ENV=\$Q4G_ENV" > $ST/env
case "\$Q4G_ENV" in *RADIANCE_AQL_HOST_CHAIN=1*) echo "chained launches: on -- (fake)";; *) echo "chained launches: off";; esac
case "\$Q4G_ENV" in *Q4G_GPUERR=1*) echo "gpu errors: 2";; esac
case "\$Q4G_ENV" in *Q4G_FOLDX=1*) echo "fold X: one launch (fake)";; esac
grep -q 'draft-window: adaptive' "\$2" && { echo "draft depth 0: a step drafts nothing (fake)"; echo "--draft-depth0 on: the adaptive window may choose depth 0 (fake)"; }
mkdir -p $W/cg/fake; echo 33285996544 > $W/cg/fake/memory.max; echo "oom_kill 0" > $W/cg/fake/memory.events
case "\$Q4G_ENV" in *Q4G_MEMHOG=1*) cur=33000000000;; *) cur=21474836480;; esac
echo \$cur > $W/cg/fake/memory.current; printf 'active_file 4294967296\ninactive_file 0\n' > $W/cg/fake/memory.stat
case "\$Q4G_ENV" in *Q4G_MEMHOG=1*) printf 'active_file 0\ninactive_file 0\n' > $W/cg/fake/memory.stat;; esac
exec python3 -c '
import http.server,os
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s): s.send_response(200); s.end_headers(); s.wfile.write(b"{}")
    def log_message(s,*a): pass
open("$ST/q4g-serve.pid","w").write(str(os.getpid()))
http.server.HTTPServer(("127.0.0.1",${PORT:-5810}),H).serve_forever()'
EOF
cat > tests/mtp_sweep.py <<EOF
"""fake sweep: mtp_sweep.py LABEL ROUND OUT.json, the format cmp_d1.py reads"""
import json,sys,re,time,random
env=open("$ST/env").read()
f=1.0+0.01*sum(int(x) for x in re.findall(r"Q4G_FAST=(\d)",env))
if "Q4G_HANG=1" in env: time.sleep(100)
time.sleep(1.5 if "Q4G_MEMHOG=1" in env else 0)
bad="Q4G_BAD=1" in env or ("Q4G_BADNL=1" in env and "Q4G_FOLD_TYPES=" not in env)
base=(("code",90.1),("prose",81.2),("tool",87.0),("long",77.5))
assert sys.argv[1]=="B", "label must be B"
r=sys.argv[2]
json.dump({"label":sys.argv[1],"prompts":{n:{"text":f"{n} nonce{r}"+(" X" if bad and n=="long" else ""),"decode_tps":round(b*f+random.random()*0.1,2),"ms":random.random(),"steps":200,"step_s":round(200/(b*f)/1.6,4),"drafted":200,"accepted":120} for n,b in base}},open(sys.argv[3],"w"))
print("done")
EOF
cat > tests/mtp_bench.py <<EOF
import json,sys
env=open("$ST/env").read()
json.dump({"code":"c","tool":"t"+("Y" if "Q4G_BAD=1" in env else "")},open(sys.argv[1],"w"))
EOF
cat > tests/moe_bench.sh <<'EOF'
#!/bin/sh
mkdir -p build; printf '#!/bin/sh\n[ "$Q4G_KFAIL" = 1 ] && exit 2\n[ "$Q4G_KGPU" = 1 ] && echo "hipErrorIllegalAddress (fake)"\n[ "$Q4G_KHANG" = 1 ] && sleep 20\nck=abc; [ "$Q4G_KBAD" = 1 ] && ck=def\nus=40; [ -n "$Q4G_FAST" ] && us=35\nif [ "$Q4G_KNOISE" = 1 ]; then f=$(dirname "$0")/.kn; n=$(cat "$f" 2>/dev/null || echo 0); echo $((n+1)) > "$f"; [ $((n %% 2)) = 0 ] && us=36 || us=43; fi\necho "checksum $ck"; echo "median $us us"\n' > build/moe_bench_DQ4GI8
chmod +x build/moe_bench_DQ4GI8
EOF
printf '#!/bin/sh\nmkdir -p build/serve-i8-5/radiance_home\n' > tests/build_variants.sh
cat > tests/gemv_bench.sh <<'EOF'
#!/bin/sh
mkdir -p build; printf '#!/bin/sh\nck=0123abcd; [ "$Q4G_GV_KBAD" = 1 ] && ck=feed0000\nus=20; [ -n "$Q4G_GV_EARLY" ] && us=18\necho "checksum $ck PF=${Q4G_GV_EARLY:-0}"; echo "$1 N=$2 K=$3 M=$4 PF=0  median $us us  min 1  max 2"\n' > build/gemv_bench_DQ4GI8
chmod +x build/gemv_bench_DQ4GI8
EOF
chmod +x tools/serve.sh tests/*.sh; printf 'build/\n' > .gitignore
git init -q; git add -A; git -c user.email=d@d -c user.name=d commit -qm base; git tag base0
echo p > p.txt; git add p.txt; git -c user.email=d@d -c user.name=d commit -qm patches; git branch g-stack
cat > "$W/bin/podman" <<EOF
#!/bin/bash
st=$ST
case \$1 in
ps) [ -f \$st/q4g-serve.pid ] && kill -0 "\$(cat \$st/q4g-serve.pid)" 2>/dev/null && { [ "\$3" = '{{.Names}}' ] && echo q4g-serve || echo "q4g-serve fake/radiance"; }; exit 0;;
image) exit 0;;
inspect) [ "\$3" = "{{.State.CgroupPath}}" ] && echo /fake; exit 0;;
stop|rm) [ -f \$st/q4g-serve.pid ] && kill "\$(cat \$st/q4g-serve.pid)" 2>/dev/null; rm -f \$st/q4g-serve.pid; exit 0;;
run) shift; envs=(); while ((\$#)); do case \$1 in -e) envs+=("\$2"); shift 2;; -v) case \$2 in /*) ;; *) echo "Error: creating named volume \"\${2%%:*}\": relative -v source (fake)"; exit 125;; esac; src=\${2%%:/p}; shift 2;; sh) cmd=\$3; break;; *) shift;; esac; done
     cmd=\${cmd//\/p\//\$src/}; exec env "\${envs[@]}" sh -c "\$cmd";;
esac
EOF
chmod +x "$W/bin/podman"
cat > "$W/sw.conf" <<'EOF'
B2-1        | -e Q4G_FAST=2  | moe:iq2_s,iq3_s | G1 | | faster, same output
B2-2        | -e Q4G_BAD=1   | moe:iq2_s       | G1 | | output differs: dropped
B1          | -e Q4G_KBAD=1  | moe:iq4_nl      | G1 | | kernel checksum differs: dropped
B6.early    | -e Q4G_GV_EARLY=1 | dense:q4_K:640:2560,iq4_nl:2560:640 | G2 | | dense bench, same checksum
B6.next     | -e Q4G_GV_KBAD=1 | dense:q4_K:640:2560 | G2 | | dense checksum differs: dropped
B5          | TODO(G3)       | none            | G3 | | not written: skipped
B7.place    | -e Q4G_FAST=1  | none            | G4 | | form a
B7.prefetch | -e Q4G_FAST=3  | none            | G4 | | form b, faster: the one stacked
B9          | -e Q4G_NOOP=1  | none            | G5 | | same speed, no kernel bench: not kept
B4          | -e Q4G_KNOISE=1 | moe:iq2_s      | G3 | | kernel median lower but inside its spread: not kept
B3          | -e Q4G_BADNL=1 -e Q4G_FAST=1 | none | G3 | | differs, then matches with its fallback | | | -e Q4G_FOLD_TYPES=q4_K,iq4_xs
B14         | -e Q4G_FOLDZ=1 | none            | G3 | | its build log line is missing: not run | | fold Z: one launch
B15         | -e Q4G_FOLDX=1 | none            | G3 | | its build log line is there | | fold X: one launch
B8          | -e Q4G_KFAIL=1 | moe:iq2_s       | G6 | | kernel bench fails: dropped
B10         | -e Q4G_FAST=1  | args:iq2_s 1280 2560 1 10 table i8;iq2_s 1280 2560 64 640 table | G5 | | args lines
B12         | -e G8_WINDOW=1 | none            | G8 | build/g9/b12.yaml | late item | draft-window: adaptive; draft-depth0: on | draft depth 0: a step drafts nothing; --draft-depth0 on: the adaptive window
B13         | -e G8_X=1      | none            | G8 | build/g9/b13.yaml | settings not read | draft-foo: on | draft depth 0: a step drafts nothing
EOF
export PATH=$W/bin:$PATH BASE_COMMIT=base0 BRANCH=g-stack ROUNDS=2 START_TIMEOUT=30 CGROUP_ROOT=$W/cg MEM_EVERY=1
MODEL_SHA=$(sha256sum build/model/*.rad | cut -d' ' -f1); export MODEL_SHA
echo "== full sitting"; SWITCHES=$W/sw.conf STAMP=full bash "$G9/g9_sitting.sh" run > "$W/full.out" 2>&1 || { tail -20 "$W/full.out"; exit 1; }
sed -n '/^| Config/,/^$/p' build/g9/run-full/results.md
echo "== B12 config copy"; tail -3 build/g9/b12.yaml; git status --short serve/ | grep . && { echo "FAIL: serve/ changed"; exit 1; }
grep -q 'B12 | .*pass' build/g9/run-full/results.md && grep -q 'B13 | .*settings not read' build/g9/run-full/results.md || { echo "FAIL: B12/B13 rows"; exit 1; }
grep -q 'Q4G_FAST=3' build/g9/run-full/stacked/../sitting.log && ! grep -q 'G8_WINDOW' <(grep 'stacked: serve' build/g9/run-full/sitting.log) || { echo "FAIL: stack"; exit 1; }
grep -q 'q4_K | 1 | 0 | same' build/g9/run-full/kernel/B6.early.md && grep -q 'DIFFERS' build/g9/run-full/kernel/B6.next.md || { echo "FAIL: dense bench rows"; exit 1; }
grep -q '^| B2-1 | .*| pass, kept | kernel faster, ms a step faster |' build/g9/run-full/results.md \
  && grep -q '^| B6.early | .*| pass, kept | kernel faster, ms a step no change |' build/g9/run-full/results.md \
  && grep -q '^| B9 | .*| pass, not kept | no kernel bench; ms a step no change |' build/g9/run-full/results.md \
  && grep -q '^| B4 | .*| pass, not kept | kernel no change, ms a step no change |' build/g9/run-full/results.md \
  && grep -q '^| B2-1 | .* | +30.00 of 240.0 (0.00) |' build/g9/run-full/results.md \
  && grep -q 'B4: .*iq2_s M=1 E=10: 40.00 -> 39.50 us (+0.50, spread 7.00) no change' build/g9/run-full/sitting.log \
  && grep 'stacked: serve' build/g9/run-full/sitting.log | grep -q 'Q4G_GV_EARLY=1' || { echo "FAIL: keep rule rows"; exit 1; }
grep -q '^| B3 | .*| dropped | output differs |' build/g9/run-full/results.md && grep -q '^| B3.fb | .*| yes | yes | .*| pass, kept |' build/g9/run-full/results.md \
  && grep -q '^| B14 | .*| not run | settings not read (no: fold Z: one launch) |' build/g9/run-full/results.md \
  && grep -q '^| B15 | .*| yes | yes | .*| pass, not kept |' build/g9/run-full/results.md \
  && grep 'stacked: serve' build/g9/run-full/sitting.log | grep -q 'Q4G_BADNL=1 -e Q4G_FAST=1 -e Q4G_FOLD_TYPES=q4_K,iq4_xs' || { echo "FAIL: fallback or expect rows"; exit 1; }
grep -q 'B8 | .*FAILED | .*dropped' build/g9/run-full/results.md && grep -q 'iq2_s+i8' build/g9/run-full/kernel/B10.md || { echo "FAIL: kernel args/fail"; exit 1; }
ls build/ref/g9-d1-ab-i8/
grep -q '^method=nonce=1 warmup=1 prime=1$' build/ref/g9-d1-ab-i8/source.txt && ls build/ref/g9-d1-ab-i8/prime-sweep.json build/g9/run-full/h0-ref/prime-bench.json >/dev/null && ! ls build/g9/run-full/all-off/prime-sweep.json 2>/dev/null && grep -q 'throwaway round done' build/g9/run-full/sitting.log && python3 -c 'import json,sys; sys.exit(len(json.load(open("build/g9/run-full/h0-ref/toks.json"))["geo_runs"]) != 2)' && ls build/g9/run-full/all-off/warm-r1.json >/dev/null \
  && grep -q 'sweep rounds match' build/g9/run-full/sitting.log && grep -q 'gain needs about' build/g9/run-full/sitting.log || { echo "FAIL: method stamp, warm-up, selfsweep or spread"; exit 1; }
grep -q '"text": "code nonce1"' build/g9/run-full/all-off/sweep-r2.json && grep -q '"text": "code noncew"' build/g9/run-full/all-off/warm-r2.json \
  && grep -q '^| all-off | .* | [0-9.]*/[0-9.]*/[0-9.]*/[0-9.]* |  | 60/60/60/60 |' build/g9/run-full/results.md || { echo "FAIL: fixed nonce, warm-up nonce or ms/step and accept columns"; exit 1; }
rm -rf build/ref/old && cp -r build/ref/g9-d1-ab-i8 build/ref/old && sed -i '/^method=/d' build/ref/old/source.txt
echo "== a reference recorded the old way is refused"; { REF_DIR=build/ref/old SWITCHES=$W/sw.conf STAMP=old bash "$G9/g9_sitting.sh" run || true; } 2>&1 | grep -E 'STOP: .*this sitting measures with' || { echo "FAIL: old reference reused"; exit 1; }
echo "== check names the method mismatch"; { REF_DIR=build/ref/old bash "$G9/g9_sitting.sh" check || true; } 2>&1 | grep 'run ref first' || { echo "FAIL: check is silent about the old reference"; exit 1; }
printf 'B2-1 | -e Q4G_GPUERR=1 | none | G1 | | x\n' > "$W/gpu.conf"
echo "== check without BRANCH"; { BRANCH='' bash "$G9/g9_sitting.sh" check || true; } 2>&1 | grep -E 'no BRANCH|preflight' || exit 1
echo "== ref mode, REF_HOME given absolute (as llama reran it)"; { REF_HOME=$PWD/build/ab-i8/radiance_home STAMP=refabs bash "$G9/g9_sitting.sh" check || true; } 2>&1 | grep -E 'saved under build/ref/g9-d1-ab-i8$' || { echo "FAIL: absolute REF_HOME does not map to build/ref/g9-d1-ab-i8"; exit 1; }
echo "== ref mode"; { REF_DIR=build/ref/fresh STAMP=ref bash "$G9/g9_sitting.sh" ref || true; } 2>&1 | grep -E 'STOP|reference done|code:' || exit 1
echo "== ref mode refuses an existing reference"; { REF_DIR=build/ref/fresh STAMP=ref2 bash "$G9/g9_sitting.sh" ref || true; } 2>&1 | grep STOP
echo "== GPU error stops"; { SWITCHES=$W/gpu.conf STAMP=gpu bash "$G9/g9_sitting.sh" run || true; } 2>&1 | grep STOP
printf 'B2-1 | -e Q4G_HANG=1 | none | G1 | | x\n' > "$W/hang.conf"
echo "== hang stops"; { SWEEP_TIMEOUT=5 SWITCHES=$W/hang.conf STAMP=hang bash "$G9/g9_sitting.sh" run || true; } 2>&1 | grep STOP
printf 'B7.lock | -e Q4G_MEMHOG=1 | none | G4 | | x\n' > "$W/mem.conf"
echo "== memory short stops"; { SWITCHES=$W/mem.conf STAMP=mem bash "$G9/g9_sitting.sh" run || true; } 2>&1 | grep STOP
echo "== chaining off stops"; { BASE_ENV="-e Q4G_I8=1" SWITCHES=$W/hang.conf STAMP=nochain bash "$G9/g9_sitting.sh" run || true; } 2>&1 | grep STOP
cat > "$W/yolo.conf" <<'EOF'
B2-1   | -e Q4G_FAST=2               | moe:iq2_s | G1 | | x
B10    | -e Q4G_FOLDX=1              | none      | G5 | | x | | fold X: one launch
B13.b4 | -e Q4G_FOLDX=1 -e Q4G_FOLDY=1 | none    | G3 | | x | | fold Y: one launch
B5     | TODO(G3 README)             | none      | G3 | | x
B12    | -e G8_WINDOW=1              | none      | G8 | build/g9/b12.yaml | x | draft-window: adaptive | draft depth 0
B9     | -e Q4G_BAD=1                | none      | G9 | | x
EOF
mkdir -p build/g7/e3 && cp build/model/*.rad build/g7/e3/
echo "== yolo"; YOLO_IDS="B2-1 B10 B13.b4 B5 B12" YOLO_DRAFTER=build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad SWITCHES=$W/yolo.conf STAMP=yolo bash "$G9/g9_sitting.sh" yolo > "$W/yolo.out" 2>&1 || { tail -20 "$W/yolo.out"; exit 1; }
sed -n '/^| Config/,/^$/p' build/g9/run-yolo/results.md
grep -q '^| yolo | .* | +2.0 % | .* | yes | yes | .* | pass | B2-1+B10+B13.b4; not taken: fold Y: one launch; drafter |' build/g9/run-yolo/results.md \
  && grep -q 'vs H0' build/g9/run-yolo/results.md && grep -q 'left out: B5 B12(own config)' build/g9/run-yolo/sitting.log \
  && grep -q 'Q4G_FAST=2 -e Q4G_FOLDX=1 -e Q4G_FOLDY=1' build/g9/run-yolo/sitting.log && ! ls build/g9/run-yolo/all-off >/dev/null 2>&1 \
  && ls build/g9/run-yolo/yolo/warm-r1.json build/g9/run-yolo/yolo/prime-sweep.json > /dev/null || { echo "FAIL: yolo row, env, left-out list or drafter"; exit 1; }
rm -rf build/g7
echo "== yolo mismatch stops"; { YOLO_IDS="B2-1 B9" SWITCHES=$W/yolo.conf STAMP=yolobad bash "$G9/g9_sitting.sh" yolo || true; } 2>&1 | grep -E 'drafter skipped|STOP: with every switch on, the output DIFFERS' || { echo "FAIL: yolo mismatch"; exit 1; }
grep -c 'STOP' build/g9/run-yolobad/sitting.log | grep -qx 1 && grep -q 'yolo | .* | FAIL' build/g9/run-yolobad/results.md || { echo "FAIL: yolo mismatch row"; exit 1; }
echo "== yolo needs the reference"; { REF_DIR=build/ref/none YOLO_IDS=B2-1 SWITCHES=$W/yolo.conf STAMP=yolonoref bash "$G9/g9_sitting.sh" yolo || true; } 2>&1 | grep 'record it first' || { echo "FAIL: yolo without a reference"; exit 1; }
echo "== yolo refuses an old reference"; { REF_DIR=build/ref/old YOLO_IDS=B2-1 SWITCHES=$W/yolo.conf STAMP=yoloold bash "$G9/g9_sitting.sh" yolo || true; } 2>&1 | grep 'record it again with ref' || { echo "FAIL: yolo with an old reference"; exit 1; }
echo "== yolo hang stops"; { SWEEP_TIMEOUT=5 YOLO_IDS="B2-1" SWITCHES=$W/hang.conf STAMP=yolohang bash "$G9/g9_sitting.sh" yolo || true; } 2>&1 | grep -E 'STOP.*(hang|timed out)' || { echo "FAIL: yolo hang"; exit 1; }
grep -q '^model sha256 at start: ok' build/g9/run-yolo/summary.txt && grep -q '^model sha256 at end: ok' build/g9/run-yolo/summary.txt || { echo "FAIL: default run does not hash fully"; exit 1; }
echo "== check writes the stamp"; rm -f build/g9/model-sha.stamp; bash "$G9/g9_sitting.sh" check > "$W/chk.out" 2>&1; grep -q 'stamp for SHA_QUICK=1 written' "$W/chk.out" && [[ -s build/g9/model-sha.stamp ]] || { echo "FAIL: check left no stamp"; exit 1; }
echo "== SHA_QUICK=1 run: no hash at either end"; SHA_QUICK=1 YOLO_IDS=B2-1 SWITCHES=$W/yolo.conf STAMP=quick bash "$G9/g9_sitting.sh" yolo > "$W/quick.out" 2>&1 || { tail -20 "$W/quick.out"; exit 1; }
grep -q 'no hash at start or end' "$W/quick.out" && grep -q '^model at start: unchanged since the full hash' build/g9/run-quick/summary.txt \
  && grep -q '^model at end: unchanged since the full hash' build/g9/run-quick/summary.txt && ! grep -qE 'model sha256 at the end|model sha256: same|  ok \(O_DIRECT' build/g9/run-quick/sitting.log || { echo "FAIL: SHA_QUICK still hashed"; exit 1; }
echo "== SHA_QUICK=1 after the model file is touched: full hash again"; touch build/model/*.rad
SHA_QUICK=1 YOLO_IDS=B2-1 SWITCHES=$W/yolo.conf STAMP=quick2 bash "$G9/g9_sitting.sh" yolo > "$W/quick2.out" 2>&1 || { tail -20 "$W/quick2.out"; exit 1; }
grep -q 'no stamp in .* matches the model: full hash' build/g9/run-quick2/sitting.log && grep -q '^model sha256 at start: ok' build/g9/run-quick2/summary.txt \
  && grep -q '^model at end: unchanged since the full hash' build/g9/run-quick2/summary.txt || { echo "FAIL: SHA_QUICK fallback"; exit 1; }
C=$(git rev-parse g-stack); C=${C:0:12}
echo "== kbench on a reused build whose benches are missing (llama's 6d6a9b2 build: home there, dense bench not)"
rm -f build/g9/src-$C/build/moe_bench_DQ4GI8 build/g9/src-$C/build/gemv_bench_DQ4GI8 build/g9/src-$C/build/.kn
REF_DIR=build/ref/none SWITCHES=$W/sw.conf STAMP=kb bash "$G9/g9_sitting.sh" kbench > "$W/kb.out" 2>&1 || { tail -20 "$W/kb.out"; exit 1; }
sed -n '/^| Switch/,/^$/p' build/g9/run-kb/kbench.md
L=build/g9/run-kb/sitting.log; K=build/g9/run-kb/kbench.md
grep -q "build: reusing build/g9/home-$C" $L && ! grep -q 'build: tests/build_variants.sh' $L && grep -q 'build: moe bench' $L && grep -q 'build: dense bench' $L \
  && ! grep -qi 'sha256' $L && ! ls build/g9/run-kb/*/serve-r*.log build/g9/run-kb/all-off build/g9/run-kb/h0-ref >/dev/null 2>&1 || { echo "FAIL: kbench build reuse, or it served or hashed"; exit 1; }
grep -q '^| B2-1 | -e Q4G_FAST=2 | same | faster | +30.00 of 240.0 | 0.00 | 6/0/0 |' $K && grep -q '^| B6.early | .* | same | faster | ' $K \
  && grep -q '^| B1 | .* | DIFFERS | ' $K && grep -q '^| B6.next | .* | DIFFERS | ' $K && grep -q '^| B4 | .* | same | no change | ' $K \
  && grep -q '^| B8 | .* | bench failed | ' $K && grep -q '^| B5 | - | not written | ' $K && grep -q '^| B7.place | .* | no kernel bench | ' $K \
  && grep -q '^| B10 | .* | same | ' $K && grep -q '^## B2-1' $K && grep -q 'left resident: nothing' $K || { echo "FAIL: kbench rows"; exit 1; }
echo "== kbench again: everything reused"; STAMP=kb2 SWITCHES=$W/sw.conf bash "$G9/g9_sitting.sh" kbench > "$W/kb2.out" 2>&1 || { tail -20 "$W/kb2.out"; exit 1; }
grep -q 'build: reusing build/g9/src-.*/build/gemv_bench_DQ4GI8' build/g9/run-kb2/sitting.log || { echo "FAIL: kbench rebuilt the benches"; exit 1; }
printf 'B2-1 | -e Q4G_KGPU=1 | moe:iq2_s | G1 | | x\n' > "$W/kgpu.conf"; printf 'B2-1 | -e Q4G_KHANG=1 | moe:iq2_s | G1 | | x\n' > "$W/khang.conf"
echo "== kbench GPU error stops"; { SWITCHES=$W/kgpu.conf STAMP=kbgpu bash "$G9/g9_sitting.sh" kbench || true; } 2>&1 | grep -E 'STOP: B2-1: GPU error in the kernel bench' || { echo "FAIL: kbench GPU error"; exit 1; }
grep -q '^| B2-1 | .*STOPPED during this bench' build/g9/run-kbgpu/kbench.md && grep -q '^stopped: B2-1: GPU error' build/g9/run-kbgpu/summary.txt && ! ls build/g9/run-kbgpu/results.md >/dev/null 2>&1 || { echo "FAIL: kbench stop row"; exit 1; }
echo "== kbench hang stops"; { KBENCH_TIMEOUT=3 SWITCHES=$W/khang.conf STAMP=kbhang bash "$G9/g9_sitting.sh" kbench || true; } 2>&1 | grep -E 'STOP: .*timed out \(hang\)' || { echo "FAIL: kbench hang"; exit 1; }
echo "== kbench needs BRANCH"; { BRANCH='' bash "$G9/g9_sitting.sh" kbench || true; } 2>&1 | grep 'set BRANCH' || { echo "FAIL: kbench without BRANCH"; exit 1; }
echo "== report re-renders kbench.md"; bash "$G9/g9_sitting.sh" report build/g9/run-kb | grep -q '^# G9 kernel benches only' || { echo "FAIL: report kbench"; exit 1; }
echo "== kbench KBENCH_IDS: only the ids named"; KBENCH_IDS=B10 STAMP=kbids SWITCHES=$W/sw.conf bash "$G9/g9_sitting.sh" kbench > "$W/kbids.out" 2>&1 || { tail -20 "$W/kbids.out"; exit 1; }
grep -q '^B10'$'\t' build/g9/run-kbids/kbench.tsv && [[ $(wc -l < build/g9/run-kbids/kbench.tsv) == 1 ]] || { echo "FAIL: KBENCH_IDS"; cat build/g9/run-kbids/kbench.tsv; exit 1; }
echo "== regs: read-only, beside a run that holds the card"
mkdir -p build/g9/home-$C/radiance_home/kernels build/ab-i8/radiance_home/kernels
python3 -I "$G9/fake_co.py" build/g9/home-$C/radiance_home/kernels/libq4g_kernels.so new
python3 -I "$G9/fake_co.py" build/ab-i8/radiance_home/kernels/libq4g_kernels.so old
sleep 60 & echo $! > "$ST/q4g-serve.pid"; HOLD=$!   # the fake podman now lists q4g-serve as running
STAMP=regs bash "$G9/g9_sitting.sh" regs > "$W/regs.out" 2>&1 || { tail -20 "$W/regs.out"; kill $HOLD; exit 1; }
kill -0 $HOLD 2>/dev/null || { echo "FAIL: regs stopped the running server"; exit 1; }
kill $HOLD; wait $HOLD 2>/dev/null || true; rm -f "$ST/q4g-serve.pid"
G=build/g9/run-regs/regs.md; sed -n '/^| Switch/,/^$/p' $G
grep -q '^| B6.early | 1 | 64 → 99 | 16 → 12 / 16 → 9 | 0 | q4_K from 64 to 99 VGPRs |' $G && grep -q '^| B10 | 1 | 93 → 120 | 16 → 12 / 10 → 8 |' $G \
  && grep -q '^| B6.both | 1 | 64 → 112 | .* | 4 |' $G && grep -q '^| B4 | none (off forms with no on form: 1) |' $G \
  && grep -q '^| gg_i8_kernel<iq2_s, R4dUnchained, 0> | gg_i8_kernel<iq2_s, R4dUnchained, 1> | 93 → 99 | .* | 93 |$' $G \
  && grep -q '| not in the old build |$' $G && grep -q '15 kernels from' build/g9/run-regs/sitting.log && ! grep -q 'build:' build/g9/run-regs/sitting.log || { echo "FAIL: regs table"; exit 1; }
echo "== regs needs a build"; { BRANCH=base0 STAMP=regs2 bash "$G9/g9_sitting.sh" regs || true; } > "$W/regs2.out" 2>&1; grep -q 'STOP: regs: no build at' "$W/regs2.out" || { echo "FAIL: regs without a build"; exit 1; }
echo "== SHA_QUICK=1 with changed model bytes: stops, stamp removed"; printf 'X' | dd of="$(ls build/model/*.rad)" bs=1 seek=5 conv=notrunc status=none
{ SHA_QUICK=1 YOLO_IDS=B2-1 SWITCHES=$W/yolo.conf STAMP=quick3 bash "$G9/g9_sitting.sh" yolo || true; } > "$W/quick3.out" 2>&1; grep -q 'STOP: model sha256 differs' "$W/quick3.out" && [[ ! -e build/g9/model-sha.stamp ]] || { echo "FAIL: changed model not caught"; exit 1; }
"$W/bin/podman" ps | grep -q . && { echo "FAIL: something left resident"; exit 1; }
echo "dry run ok; nothing left resident"
