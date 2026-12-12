#!/bin/bash
# tests/overnight.sh: the overnight quality pass, one background script, a time limit per item, results saved after each.
#   setsid -f tests/overnight.sh > /dev/null 2>&1        (results: build/overnight-DATE/, log: overnight.log, status.txt)
# Items: 1 KLD (520 positions) four then five formats, scored against ref2 (current exact build) and ctl2 (forced exact);
#        2 speed four vs five, depth 0 and 1, 3 repeats; 3 GSM8K exact vs four (token-limit pre-check first); 4 GSM8K five.
# A failed or timed-out item is recorded and the next one starts. At the end, or on any exit, the server is restored:
# five formats (tests/serve_i8_five.sh), or four (tests/serve_i8.sh) if five went over the KLD limit (OVER=0.083).
# Stops only what it started (the q4g-serve container, by name). Nothing is fetched, installed, pushed or changed outside this repo.
SELF=$(readlink -f "$0"); here=$(cd "$(dirname "$SELF")/.." && pwd); cd "$here"
OUT=${OVERNIGHT_OUT:-$here/build/overnight-$(date +%Y%m%d)}
OVER=0.083
CUTS=0.3,0.4,0.5,0.6,0.7,0.8,0.9
EXACT=$here/build/cmake/radiance_home        # exact build (what ref2 came from)
KLDB=$here/build/cmake-i8x/radiance_home      # KLD build: int8 at every token count, with Q4G_FORCE_DECODE
FOUR=$here/build/serve-i8-5/radiance_home; FOUR_TYPES=iq2_s,iq4_nl,iq3_s,q2_0   # "four formats": the five-format build, int8 kernel limited to these types
FIVE=$here/build/serve-i8-5/radiance_home
D0=$here/serve/coder-d0.yaml; D1=$here/serve/coder-mtp.yaml
log() { echo "$(date '+%F %T') $*" >> "$OUT/overnight.log"; }
srv() {  # srv HOME DEPTH_CONFIG [podman -e flags]: restart the server on a build, wait for it
  local h=$1 c=$2; shift 2
  Q4G_HOME=$h Q4G_ENV="$*" SERVE_LOG=$OUT/serve-last.log "$here/tests/start_server.sh" "$c" >> "$OUT/overnight.log" 2>&1
}
stopsrv() { podman stop -t 10 q4g-serve >/dev/null 2>&1; }

step_kld() {  # step_kld LABEL TYPES
  local label=$1 types=$2 extra=""
  [ -n "$types" ] && extra="-e Q4G_I8_TYPES=$types"
  export KLD_CUTS=$CUTS; unset KLD_LIMIT
  "$here/tests/kld_run.sh" "$label" "$KLDB" serve/coder-kld.yaml "-e Q4G_FORCE_DECODE=1 -e Q4G_I8=1 $extra" > "$here/build/kld/$label.out" 2>&1 || return 1
  for r in ref2 ctl2; do
    python3 tests/kld.py compare "build/kld/$r.multi.npy" "build/kld/$label.multi.npy" > "$OUT/kld-$label-vs-$r.txt" 2>&1
  done
  cp "build/kld/$label.multi.npy" "$OUT/"
  python3 tests/kld.py compare build/kld/ref2.multi.npy build/kld/ctl2.multi.npy > "$OUT/kld-control-ctl2-vs-ref2.txt" 2>&1
  m=$(grep -o 'KLD mean [0-9.]*' "$OUT/kld-$label-vs-ref2.txt" | head -1 | awk '{print $3}')
  echo "$label vs ref2 mean $m (limit $OVER)" >> "$OUT/kld-summary.txt"
  [ -n "$m" ] && awk -v m="$m" -v l=$OVER 'BEGIN{exit !(m>l)}' && echo "$label OVER LIMIT" >> "$OUT/kld-summary.txt" && [ "$label" = n5 ] && touch "$OUT/five_over_limit"
  return 0
}

step_speed() {
  for rep in 1 2 3; do
    for cfg in four-d0 five-d0 four-d1 five-d1; do
      b=${cfg%%-*}; d=${cfg##*-}
      h=$FOUR; [ $b = five ] && h=$FIVE; c=$D0; [ $d = d1 ] && c=$D1
      e="-e Q4G_I8=1"; [ $b = four ] && e="$e -e Q4G_I8_TYPES=$FOUR_TYPES"
      srv "$h" "$c" "$e" || { echo "$cfg r$rep: server failed" >> "$OUT/speed.txt"; continue; }
      timeout -k 30 600 python3 -I tests/mtp_bench.py "$OUT/speed-$cfg-r$rep.json" > "$OUT/speed-$cfg-r$rep.txt" 2>&1
    done
  done
  python3 -I - "$OUT" > "$OUT/speed-summary.txt" <<'P'
import re,sys,glob,statistics as st
out={}
for f in sorted(glob.glob(sys.argv[1]+"/speed-*-r*.txt")):
    cfg=re.search(r"speed-(\w+-d\d)-r",f)[1]
    for l in open(f):
        m=re.match(r"(\w+)\s+out=\s*\d+\s+decode\s+([\d.]+) tok/s",l)
        if m: out.setdefault(cfg,{}).setdefault(m[1],[]).append(float(m[2]))
for cfg,d in sorted(out.items()):
    print(cfg,"  ".join(f"{k} {st.mean(v):.1f} ({min(v):.1f}-{max(v):.1f}, n={len(v)})" for k,v in d.items()),
          f" all {st.mean([x for v in d.values() for x in v]):.1f}")
P
}

step_gsm() {  # step_gsm ARM HOME [precheck]
  local arm=$1 h=$2 env=""; [ "$arm" != exact ] && env="-e Q4G_I8=1"; [ "$arm" = four ] && env="$env -e Q4G_I8_TYPES=$FOUR_TYPES"
  srv "$h" "$D0" "$env" || return 1
  P=$here/build/gsm8k/prompts.jsonl
  if [ "$3" = precheck ]; then
    timeout -k 30 1800 python3 -I tests/gsm8k_raw.py precheck $P "$OUT/gsm8k-precheck.json" > "$OUT/gsm8k-precheck.txt" 2>&1
    python3 -I -c "import json;print(json.load(open('$OUT/gsm8k-precheck.json'))['use'])" > "$OUT/gsm8k-limit" 2>/dev/null || echo 2048 > "$OUT/gsm8k-limit"
  fi
  python3 -I tests/gsm8k_raw.py run $P "$OUT/gsm8k-$arm.jsonl" "$(cat "$OUT/gsm8k-limit")" > "$OUT/gsm8k-$arm.log" 2>&1
}
step_cmp() {
  local f=(); for a in exact four five; do [ -s "$OUT/gsm8k-$a.jsonl" ] && f+=("$OUT/gsm8k-$a.jsonl"); done
  [ ${#f[@]} -ge 2 ] && python3 -I tests/gsm8k_raw.py compare "$OUT/gsm8k-compare.txt" "${f[@]}" > /dev/null 2>&1
}

if [ "${1:-}" = --step ]; then shift; OUT=${OUT_DIR:?}; "$@"; exit $?; fi

mkdir -p "$OUT"; export OUT_DIR=$OUT
START=$(date +%s)
restore() {
  stopsrv
  if [ -e "$OUT/five_over_limit" ]; then which=tests/serve_i8.sh; else which=tests/serve_i8_five.sh; fi
  log "restoring: $which"
  (unset Q4G_HOME Q4G_ENV; SERVE_LOG=$here/build/serve-restored.log timeout 600 "$here/$which" >> "$OUT/overnight.log" 2>&1) && log "restored, serving" || log "RESTORE FAILED"
}
trap restore EXIT
trap 'log "signal, exiting"; exit 130' INT TERM HUP
item() {  # item NAME SECONDS FUNCTION ARGS...
  local n=$1 s=$2; shift 2
  log "START $n (limit ${s}s)"; local t=$(date +%s)
  timeout -k 60 "$s" bash "$SELF" --step "$@"; local rc=$?
  stopsrv; echo "$n rc=$rc secs=$(( $(date +%s) - t ))" >> "$OUT/status.txt"; log "END $n rc=$rc"
}
log "overnight start; out $OUT"
if fuser /dev/kfd >/dev/null 2>&1; then log "GPU BUSY at start; continuing only after the server is stopped"; stopsrv; sleep 5; fi
[ -s build/kld/ref2.multi.npy ] && [ -s build/kld/ctl2.multi.npy ] || log "WARNING: ref2/ctl2 missing, KLD scores will be absent"
item kld-four 6600 step_kld n4 iq2_s,iq4_nl,iq3_s,q2_0
item kld-five 6600 step_kld n5 ""
item speed 3600 step_speed
item gsm8k-exact 6000 step_gsm exact "$EXACT" precheck
item gsm8k-four 5400 step_gsm four "$FOUR"
step_cmp
# five-format GSM8K only if the pass is still under 11 h
if [ $(( $(date +%s) - START )) -lt $(( 11*3600 )) ]; then item gsm8k-five 5400 step_gsm five "$FIVE"; else log "skip gsm8k-five: time"; fi
step_cmp
log "all items done"
