#!/usr/bin/env bash
# g9_sitting.sh: the whole G9 test sitting on llama (Coder speedup plan 0g, host-runs.md section S).
#
#   g9_sitting.sh check    no GPU: files, model sha256, card free, switch list, helper usage lines
#   g9_sitting.sh plan     no GPU, no hashing: print what `run` would do
#   g9_sitting.sh ref      no new build, no switches: model sha256, the depth-1 reference (H0) from REF_HOME,
#                          sha256 again, then stop. BRANCH is not needed. Stops if the reference already exists
#   g9_sitting.sh run      the sitting: build once, H0 reference if none, all off, kernel checks,
#                          one switch at a time, stacked, drafter, then the optional B12; writes OUT/results.md
#   g9_sitting.sh yolo     check, build once, then one served run with every switch in YOLO_IDS on together,
#                          against the recorded reference (it must exist, recorded the same way). Byte compare,
#                          tok/s, ms a step and acceptance a prompt. Stops at the first hang, GPU error or mismatch
#   g9_sitting.sh kbench   kernel benches only, no server: build once (or reuse it), then for every switch with a
#                          kernel bench, checksums and timing off against on, ROUNDS rounds, M=1 and M=2. No reference
#                          and no model hash needed. Writes OUT/kbench.md (saved us a row, beyond the bench's spread?).
#                          KBENCH_IDS="B14.r2 B14.r3" benches only those ids
#   g9_sitting.sh regs     no GPU, no build, no server: registers, spills, LDS and waves a SIMD of every switch's off
#                          and on kernel forms, read from the built library's code-object notes (BRANCH's build, and
#                          REGS_OLD_HOME for comparison). Safe while another run holds the card. Writes OUT/regs.md
#   g9_sitting.sh report OUTDIR   re-render OUTDIR/results.md (after fixing TOKS_RE, say), or OUTDIR/kbench.md
#
# Run from the gguf-on-radiance repo root. Required for run, yolo and kbench: BRANCH (check reads it if set; ref ignores it).
#   BRANCH=<commit or branch with the G-patches, from b4fdbf7>
#   REF_HOME defaults to build/ab-i8/radiance_home (b4fdbf7, clean); never build/serve-i8-5 (fused MoE work)
# Everything else has a default; see the block below. Nothing here edits serve/, pushes, merges or deletes.
#
# Stops the sitting (no retry) on: a timeout (hang), a GPU error in the serve log or kernel log, a server
# that exits, a bench script that fails, a reference that does not repeat, or the all-off build not
# matching the reference. A single switch whose output or kernel checksum differs is dropped and the
# sitting goes on (host-runs.md S); set STOP_ON_MISMATCH=1 to stop at the first one instead.
set -euo pipefail

G9_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPORT="python3 -I $G9_DIR/g9_report.py"

# ---- settings (override by env) ------------------------------------------------------------------
REPO=$(cd "${REPO:-$PWD}" && pwd)           # absolute: podman takes a relative -v source for a volume name
BRANCH=${BRANCH:-}
# yolo: the switches.conf ids turned on together (one form a family, every within-budget switch). PIPE, WIDE and
# B12 stay off. An id still marked TODO, or not in switches.conf, is left out and named in the log.
YOLO_IDS=${YOLO_IDS:-"B2-1 B1 B10 B6.both B7.both B5 B3 B13.b4 B8.both"}
YOLO_DRAFTER=${YOLO_DRAFTER:-build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad}  # served if present, else skipped
REF_HOME=${REF_HOME:-build/ab-i8/radiance_home}   # built 13 Dec 07:03 from b4fdbf7, no local edits; the sweep's source
BASE_COMMIT=${BASE_COMMIT:-b4fdbf7}
MODEL=${MODEL:-build/model/qwen3.8-flash-next-coder-iq1_m.rad}
MODEL_SHA=${MODEL_SHA:-b3877a7d8ad90f2294556e9cb9fceb4e429a64a08216de8965a6cf8ce813f3ba}
CONFIG=${CONFIG:-serve/coder-mtp.yaml}
BASE_ENV=${BASE_ENV:--e Q4G_I8=1 -e RADIANCE_AQL_HOST_CHAIN=1}
KBENCH_ENV=${KBENCH_ENV:--e Q4G_I8=1}
KBENCH_IDS=${KBENCH_IDS:-}   # kbench: the switches.conf ids to bench (space list); empty = every switch with a kernel bench
SWITCHES=${SWITCHES:-$G9_DIR/switches.conf}
ROUNDS=${ROUNDS:-3}
STAMP=${STAMP:-$(date +%Y%m%d-%H%M)}
OUT=${OUT:-build/g9/run-$STAMP}
REF_DIR=${REF_DIR:-}                      # default: build/ref/g9-d1-<name of REF_HOME's build folder>
WT=${WT:-}                                 # default: build/g9/src-<commit>
# Command templates: {model} {config} {label} {round} {out} are filled with shell-quoted values.
# The sweep call is coder-expert-i8/run_d1.sh's: label B for every run (the 13 Dec sweep's), the round number second
# (the prompt nonce holds it), so round N of any run compares with round N of the reference.
def_serve='tools/serve.sh {model} {config}'
def_sweep='python3 -I tests/mtp_sweep.py B {round} {out}'
def_bench='python3 -I tests/mtp_bench.py {out}'
SERVE_CMD=${SERVE_CMD:-$def_serve}
SWEEP_CMD=${SWEEP_CMD:-$def_sweep}
BENCH_CMD=${BENCH_CMD:-$def_bench}
NONCE=${NONCE:-1}      # the sweep's {round}: the same nonce every round, so rounds repeat exactly; "round" = the round number (before 13 Dec)
WARMUP=${WARMUP:-1}    # 1: one untimed sweep pass (nonce w) after every server start, before the timed round
PRIME=${PRIME:-1}      # 1: one whole throwaway round (warm-up, sweep, mtp_bench; served, then stopped) before the first
                       # timed round of this run, kept as prime-*.json/txt and never timed. The 13 Dec 01:05 reference's
                       # round 1 was 8 % slower than rounds 2 and 3 on every prompt, after the model hash and a warm-up.
METHOD="nonce=$NONCE warmup=$WARMUP prime=$PRIME"   # written to the reference's source.txt; a reference with another method isn't reused
BUILD_CMD=${BUILD_CMD:-tests/build_variants.sh i8}
BUILT_HOME=${BUILT_HOME:-build/serve-i8-5/radiance_home}   # where BUILD_CMD leaves the plugin home, in the worktree
MOE_BUILD=${MOE_BUILD:-tests/moe_bench.sh -DQ4G_I8}    # as coder-expert-i8/expert_ab.sh builds it
MOE_BIN=${MOE_BIN:-build/moe_bench_DQ4GI8}       # moe_bench.sh keeps letters, digits and = of the -D flags
DENSE_BUILD=${DENSE_BUILD:-tests/gemv_bench.sh}               # builds build/gemv_bench_DQ4GI8 in the worktree (underscores dropped)
DENSE_BENCH=${DENSE_BENCH:-"/p/build/gemv_bench_DQ4GI8 {type} {n} {k} {m} env"}   # env: the Q4G_GV_* setting given, one checksum line
DENSE_BIN=${DENSE_BIN:-build/gemv_bench_DQ4GI8}
HC_BUILD=${HC_BUILD:-tests/hc_bench.sh}                     # builds build/hc_bench in the worktree (no card needed for the build)
HC_BIN=${HC_BIN:-build/hc_bench}  # what DENSE_BUILD leaves in the worktree; built when missing, even on a reused build
SDK_IMAGE=${SDK_IMAGE:-localhost/radiance-sdk:2.10.0}
SERVE_NAME=${SERVE_NAME:-q4g-serve}
BENCH_NAME=${BENCH_NAME:-q4g-g9bench}
PORT=${PORT:-5810}
COMPARE=${COMPARE:-bytes}                  # bytes, or text (JSON strings only, timings left out)
NOISE_PCT=${NOISE_PCT:-3}                  # all-off gate: no prompt more than this far below 90.0/81.0/87.1/77.4
SPREAD_PCT=${SPREAD_PCT:-0.5}              # for reading only: the rounds a tok/s difference this size would need
# Keep rule (Patrick, 13 Dec): no minimum gain. A switch whose output matches H0 is kept if its kernel bench drops
# beyond the bench's own run-to-run spread and its ms a step is not slower than all-off beyond the spread; with no
# kernel bench, its ms a step must drop beyond the spread (g9_report.py keep). Kept switches stack.
RUN_B10=${RUN_B10:-auto}                   # auto: only if the best iq2_s gate_up stays under B10_GBS GB/s
B10_GBS=${B10_GBS:-450}
DRAFTER_MODEL=${DRAFTER_MODEL:-}           # B11's converted file; empty skips step 7
DRAFTER_CONFIG=${DRAFTER_CONFIG:-}         # a copy of the serve config for it, under build/g9/; empty = CONFIG
STOP_ON_MISMATCH=${STOP_ON_MISMATCH:-0}
RESTART_EACH_ROUND=${RESTART_EACH_ROUND:-1} # 1: a fresh server for each round, as run_d1.sh does (the reference too)
RUN_LATE=${RUN_LATE:-1}                    # 0 skips the last, optional items (switches with their own config, e.g. B12)
START_TIMEOUT=${START_TIMEOUT:-1500}       # seconds for the server to answer /v1/models
SWEEP_TIMEOUT=${SWEEP_TIMEOUT:-1800}
BENCH_TIMEOUT=${BENCH_TIMEOUT:-900}
KBENCH_TIMEOUT=${KBENCH_TIMEOUT:-600}
BUILD_TIMEOUT=${BUILD_TIMEOUT:-7200}
CGROUP_ROOT=${CGROUP_ROOT:-/sys/fs/cgroup}
MEM_EVERY=${MEM_EVERY:-5}                  # seconds between memory samples of the serving container
MEM_MIN_FREE_MIB=${MEM_MIN_FREE_MIB:-1024} # stop if limit - (current - file LRU) falls under this (Q4G_NGRAM=lock fills the cgroup)
REGS_OLD_HOME=${REGS_OLD_HOME:-$REF_HOME}   # regs: the build to compare the off forms with (b4fdbf7's); empty skips it
REGS_NAME=${REGS_NAME:-q4g-g9regs}         # regs: the container that opens compressed bundles (no GPU devices)
SKIP_SHA=${SKIP_SHA:-0}                    # 1 skips both hashes (only for dry runs)
# SHA_QUICK=1 (Patrick, 13 Dec): for a sequence of runs. Every full hash that matches MODEL_SHA leaves a stamp (the
# model's path, size, modified time to the nanosecond and inode). With SHA_QUICK=1 a run's start and end compare the
# model with that stamp instead of reading the whole file (about 6 minutes a run); when there is no stamp or it no
# longer matches, it hashes the whole file as usual. Hash the whole file before the first run and after the last
# with `g9_sitting.sh check`. Default 0: a full hash at the start and end of every run. tools/g7 always hashes fully.
SHA_QUICK=${SHA_QUICK:-0}
MODEL_STAMP=${MODEL_STAMP:-build/g9/model-sha.stamp}

MOE_DIMS=("iq2_s 1280 2560" "iq3_s 1280 2560" "iq3_xxs 1280 2560" "iq4_nl 2560 640" "q2_0 2560 640")
MOE_MS=("1 10" "2 10" "2 20")            # tokens and experts used, as expert_ab.sh runs them

# ---- small helpers -------------------------------------------------------------------------------
STARTED=$(date +%s)
LOG=/dev/null
STOPPED=""
ts() { date +%H:%M:%S; }
say() { echo "[$(ts)] $*" | tee -a "$LOG"; }
die() {
    say "STOP: $*"; STOPPED="$*"
    if [[ -n ${CUR_LABEL:-} && -n ${OUT_ABS:-} && $MODE != kbench ]]; then
        local l=$CUR_LABEL; CUR_LABEL=""; row "$l" stop "-" "-" "-" "STOPPED" "$*"
    fi
    exit 3
}
is_todo() { [[ -z $1 || $1 == TODO* ]]; }
trim() { local s=$1; s=${s#"${s%%[![:space:]]*}"}; s=${s%"${s##*[![:space:]]}"}; printf '%s' "$s"; }
fill() {  # fill TEMPLATE key value ...: put shell-quoted values in {key} slots
    local t=$1; shift
    while (($#)); do t=${t//\{$1\}/$(printf '%q' "$2")}; shift 2; done
    printf '%s' "$t"
}
running() { local names; names=$(podman ps --format '{{.Names}}' 2>/dev/null || true); grep -qx "$1" <<< "$names"; }

gpu_errors() {  # gpu_errors FILE...: GPU error lines in our logs, and amdgpu lines in the kernel log
    local hit
    hit=$(grep -hiE 'gpu errors: *[1-9]|memory access fault|page fault|gpu hang|ring [a-z0-9_.]+ timeout|hsa_status_error|hipError[A-Za-z]+|amdgpu.*(fault|timeout|reset|hang)' "$@" 2>/dev/null | head -5 || true)
    if [[ -z $hit ]] && command -v journalctl > /dev/null; then
        hit=$(journalctl -k -q --no-pager --since "@$STARTED" 2>/dev/null \
            | grep -iE 'amdgpu.*(fault|timeout|reset|hang|error)|gpu hang' | head -5 || true)
    fi
    printf '%s' "$hit"
}

cleanup() {
    local rc=$?
    if [[ $MODE == regs ]]; then   # touches nothing but its own container: another run may hold the card
        if running "$REGS_NAME"; then podman rm -f "$REGS_NAME" > /dev/null 2>&1 || true; fi
        [[ -n $STOPPED && -d ${OUT_ABS:-/nonexistent} ]] && echo "stopped: $STOPPED" >> "$OUT_ABS/summary.txt"
        exit "$rc"
    fi
    for n in "$SERVE_NAME" "$BENCH_NAME"; do
        if [[ ${OWN_SERVE:-0} == 1 || $n == "$BENCH_NAME" ]] && running "$n"; then
            say "stopping $n"; podman stop -t 60 "$n" > /dev/null 2>&1 || podman rm -f "$n" > /dev/null 2>&1 || true
        fi
    done
    if [[ -n ${MON_PID:-} ]]; then kill "$MON_PID" 2>/dev/null || true; fi
    if [[ -n ${SERVE_PID:-} ]] && kill -0 "$SERVE_PID" 2>/dev/null; then kill -TERM -- "-$SERVE_PID" 2>/dev/null || true; fi
    if [[ $MODE == run || $MODE == ref || $MODE == yolo || $MODE == kbench ]] && [[ -d ${OUT_ABS:-/nonexistent} ]]; then
        if [[ $SKIP_SHA != 1 && ${SHA_START_OK:-0} == 1 ]]; then
            if [[ $SHA_QUICK == 1 ]] && stamp_ok; then
                say "model at the end: size, modified time and inode as the full hash of $(stamp_when) left them (SHA_QUICK=1, no hash)"
                echo "model at end: unchanged since the full hash of $(stamp_when) (SHA_QUICK=1: size, mtime, inode)" >> "$OUT_ABS/summary.txt"
            else
                [[ $SHA_QUICK == 1 ]] && say "SHA_QUICK=1, but the model's size, modified time or inode changed during the run: full hash"
                say "model sha256 at the end (no GPU work runs during it)"
                local s; s=$(model_sha)
                if [[ $s == "$MODEL_SHA" ]]; then say "model sha256: same as at the start"; echo "model sha256 at end: ok" >> "$OUT_ABS/summary.txt"; stamp_write
                else say "model sha256: CHANGED ($s)"; echo "model sha256 at end: CHANGED $s" >> "$OUT_ABS/summary.txt"; rm -f "$(abs "$MODEL_STAMP")"; fi
            fi
        fi
        [[ -n $STOPPED ]] && echo "stopped: $STOPPED" >> "$OUT_ABS/summary.txt"
        if running "$SERVE_NAME" || running "$BENCH_NAME"; then echo "left resident: yes, check podman ps" >> "$OUT_ABS/summary.txt"
        else echo "left resident: nothing (no $SERVE_NAME or $BENCH_NAME container)" >> "$OUT_ABS/summary.txt"; fi
        if [[ $MODE == kbench ]]; then $REPORT kbench "$OUT_ABS" > /dev/null || true; say "results: $OUT/kbench.md"
        else $REPORT table "$OUT_ABS" > /dev/null || true; say "results: $OUT/results.md"; fi
    fi
    exit "$rc"
}

# ---- preflight (check and run) -------------------------------------------------------------------
read_switches() {  # fills SW_ID SW_ENV SW_KERN SW_GROUP SW_CONF SW_NOTE SW_ADD SW_EXPECT SW_FB
    SW_ID=(); SW_ENV=(); SW_KERN=(); SW_GROUP=(); SW_CONF=(); SW_NOTE=(); SW_ADD=(); SW_EXPECT=(); SW_FB=()
    local ln id env kern grp conf note add expect fb
    while IFS= read -r ln || [[ -n $ln ]]; do
        [[ $ln =~ ^[[:space:]]*(#|$) ]] && continue
        IFS='|' read -r id env kern grp conf note add expect fb <<< "$ln"
        SW_ID+=("$(trim "$id")"); SW_ENV+=("$(trim "$env")"); SW_KERN+=("$(trim "${kern:-none}")")
        SW_GROUP+=("$(trim "${grp:-}")"); SW_CONF+=("$(trim "${conf:-}")"); SW_NOTE+=("$(trim "${note:-}")")
        SW_ADD+=("$(trim "${add:-}")"); SW_EXPECT+=("$(trim "${expect:-}")"); SW_FB+=("$(trim "${fb:-}")")
    done < "$SWITCHES"
    local i
    for i in "${!SW_ID[@]}"; do
        if ! is_todo "${SW_ENV[$i]}" && [[ ! ${SW_ENV[$i]} =~ ^(-e[[:space:]]+[A-Za-z_][A-Za-z0-9_]*=[^[:space:]]*[[:space:]]*)+$ ]]; then
            echo "switches.conf: ${SW_ID[$i]}: env must be -e NAME=VALUE flags, got: ${SW_ENV[$i]}" >&2; exit 64
        fi
        if [[ -n ${SW_FB[$i]} && ! ${SW_FB[$i]} =~ ^(-e[[:space:]]+[A-Za-z_][A-Za-z0-9_]*=[^[:space:]]*[[:space:]]*)+$ ]]; then
            echo "switches.conf: ${SW_ID[$i]}: fallback must be -e NAME=VALUE flags, got: ${SW_FB[$i]}" >&2; exit 64
        fi
        if [[ -n ${SW_CONF[$i]} && ( ${SW_CONF[$i]} != build/g9/* || ${SW_CONF[$i]} == *..* ) ]]; then
            echo "switches.conf: ${SW_ID[$i]}: a config copy must sit under build/g9/, got ${SW_CONF[$i]}" >&2; exit 64
        fi
        if [[ -n ${SW_ADD[$i]} && -z ${SW_CONF[$i]} ]]; then
            echo "switches.conf: ${SW_ID[$i]}: lines to add need a config copy path in field 5" >&2; exit 64
        fi
    done
}

# config_copy I: the yaml lines field 7 adds (';' between them, each written 4 spaces in, under the model entry)
add_lines() { local a=$1 x; IFS=';' read -r -a x <<< "$a"; for a in "${x[@]}"; do a=$(trim "$a"); [[ -n $a ]] && printf '    %s\n' "$a"; done; return 0; }
make_config_copies() {  # run/ref only: write each missing config copy as CONFIG plus field 7's lines; never edits serve/
    local i c
    for i in "${!SW_ID[@]}"; do
        c=${SW_CONF[$i]}; [[ -n $c && -n ${SW_ADD[$i]} ]] || continue
        is_todo "${SW_ENV[$i]}" && continue
        if [[ -e $c ]]; then say "config copy $c exists; used as it is"; continue; fi
        mkdir -p "$(dirname "$c")"
        { cat "$CONFIG"; [[ -z $(tail -c1 "$CONFIG") ]] || echo; add_lines "${SW_ADD[$i]}"; } > "$c"
        say "config copy $c: $CONFIG plus: $(add_lines "${SW_ADD[$i]}" | tr '\n' ' ')"
    done
}

# abs PATH: PATH made absolute from the repo root (every path handed to serve.sh or podman goes through this,
# because podman reads a relative -v source as a named volume and refuses it)
# model_sha: the model's sha256, read with O_DIRECT so the read doesn't fill the page cache and push out the n-gram
# table (ngram-placement: disk) right before timing; a plain read if the file system refuses O_DIRECT. Sets SHA_HOW.
model_stat() { stat -Lc '%s %y %i' "$MODEL"; }
stamp_line() { printf '%s %s %s' "$MODEL_SHA" "$(abs "$MODEL")" "$(model_stat)"; }
stamp_write() { mkdir -p "$(dirname "$(abs "$MODEL_STAMP")")"; stamp_line > "$(abs "$MODEL_STAMP")"; }
stamp_ok() { [[ -e $(abs "$MODEL_STAMP") && $(cat "$(abs "$MODEL_STAMP")") == "$(stamp_line)" ]]; }
stamp_when() { stat -c %y "$(abs "$MODEL_STAMP")" | cut -d. -f1; }
model_sha() {
    local h
    if h=$(dd if="$MODEL" iflag=direct bs=16M status=none 2>/dev/null | sha256sum); then SHA_HOW="O_DIRECT, page cache untouched"
    else h=$(sha256sum "$MODEL"); SHA_HOW="plain read (O_DIRECT refused; this read fills the page cache)"; fi
    printf '%s' "${h%% *}"
}
abs() { case $1 in /*) printf '%s' "$1";; *) printf '%s' "$REPO/$1";; esac; }

settle_paths() {
    if [[ -z $REF_DIR && -n $REF_HOME ]]; then
        # repo-relative form first, so REF_HOME=$PWD/build/ab-i8/radiance_home names the same build/ref/g9-d1-ab-i8
        local b=${REF_HOME#"$REPO"/}; b=${b%/radiance_home}; b=${b#build/}; REF_DIR=build/ref/g9-d1-${b//\//-}
    fi
    if [[ -n $BRANCH ]] && git -C "$REPO" rev-parse -q --verify "$BRANCH^{commit}" > /dev/null; then
        COMMIT=$(git -C "$REPO" rev-parse "$BRANCH^{commit}")
    else COMMIT=""; fi
    [[ -z $WT && -n $COMMIT ]] && WT=build/g9/src-${COMMIT:0:12}
    [[ -z $WT || $WT != /* ]] || { echo "WT must be relative to the repo (it is mounted as REPO/WT)"; exit 64; }
    NEW_HOME=build/g9/home-${COMMIT:0:12}/radiance_home
}

preflight() {  # $1 = check|ref|run
    local bad=0 f i
    cd "$REPO"
    [[ -d .git || -f .git ]] || { echo "not a git repo root: $REPO"; exit 64; }
    [[ $1 == ref ]] && BRANCH=""
    [[ -n $BRANCH || ( $1 != run && $1 != yolo && $1 != kbench ) ]] || { echo "set BRANCH (the branch or commit with the G-patches)"; bad=1; }
    [[ -n $REF_HOME ]] || { echo "set REF_HOME (Q4G_HOME of the reference build, build/ab-i8/radiance_home)"; bad=1; }
    if [[ $REF_HOME == *serve-i8-5* && ${ALLOW_SERVE_I8_5:-0} != 1 ]]; then
        echo "REF_HOME is build/serve-i8-5, which holds the unmerged fused MoE work (not b4fdbf7); use build/ab-i8"; bad=1
    fi
    ((bad)) && exit 64
    if [[ -n $BRANCH ]]; then
        [[ -n $COMMIT ]] || { echo "BRANCH $BRANCH is not a commit here"; exit 64; }
        git merge-base --is-ancestor "$BASE_COMMIT" "$COMMIT" || { echo "$BRANCH does not contain $BASE_COMMIT"; exit 64; }
        echo "branch $BRANCH = ${COMMIT:0:12}; commits since $BASE_COMMIT:"
        git log --oneline "$BASE_COMMIT..$COMMIT" | sed 's/^/  /'
    else
        echo "no BRANCH: only ref can run (the depth-1 reference from $REF_HOME)"
    fi
    for f in "$MODEL" "$CONFIG" "${SERVE_CMD%% *}" tests/mtp_bench.py tests/mtp_sweep.py tests/moe_bench.sh "${BUILD_CMD%% *}"; do
        [[ -e $f ]] || { echo "missing: $f"; bad=1; }
    done
    [[ -d $REF_HOME ]] || { echo "missing REF_HOME: $REF_HOME"; bad=1; }
    grep -qE '^[[:space:]]*num-speculative-tokens:[[:space:]]*1[[:space:]]*$' "$CONFIG" \
        || { echo "$CONFIG does not say num-speculative-tokens: 1 (depth 1)"; bad=1; }
    for i in "${!SW_ID[@]}"; do
        f=${SW_CONF[$i]}; [[ -z $f || -e $f ]] && continue
        if [[ -n ${SW_ADD[$i]} ]]; then
            echo "-- ${SW_ID[$i]}: run will write $f as $CONFIG plus two lines; its last lines will read:"
            { tail -n 3 "$CONFIG"; add_lines "${SW_ADD[$i]}"; } | sed 's/^/     | /'
            echo "   (the added keys must land under the Coder's model entry; the run checks the serve log for: ${SW_EXPECT[$i]:-nothing})"
        else echo "missing config copy: $f"; bad=1; fi
    done
    [[ -z $DRAFTER_CONFIG || -e $DRAFTER_CONFIG ]] || { echo "missing DRAFTER_CONFIG: $DRAFTER_CONFIG"; bad=1; }
    [[ -z $DRAFTER_MODEL || -e $DRAFTER_MODEL ]] || { echo "missing DRAFTER_MODEL: $DRAFTER_MODEL"; bad=1; }
    command -v podman > /dev/null || { echo "podman not found"; bad=1; }
    command -v curl > /dev/null || { echo "curl not found"; bad=1; }
    if ! podman image exists "$SDK_IMAGE" 2>/dev/null; then
        if [[ $1 == run || $1 == yolo || $1 == kbench ]]; then echo "image missing: $SDK_IMAGE"; bad=1; else echo "note: image missing: $SDK_IMAGE (run needs it for the kernel checks)"; fi
    fi
    # shellcheck disable=SC2001
    local busy; busy=$(podman ps --format '{{.Names}} {{.Image}}' 2>/dev/null | grep -iE 'q4g|radiance' || true)
    [[ -z $busy ]] || { echo "the card is in use, stop these first (this script won't):"; echo "$busy" | sed 's/^/  /'; bad=1; }
    if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then echo "something answers on port $PORT: stop it first"; bad=1; fi
    git diff --quiet -- serve/ || echo "note: serve/ has local edits; the sitting serves $CONFIG as it is on disk"
    [[ -f .gitmodules ]] && echo "note: .gitmodules present; the worktree runs git submodule update --init"
    echo "-- BASE_ENV: $BASE_ENV"
    echo "   For reading only (not used; it points at serve-i8-5, the fused MoE build): env in tests/serve_i8_five.sh:"
    grep -oE -- '-e [A-Z0-9_]+=[^ "]*' tests/serve_i8_five.sh 2>/dev/null | sort -u | sed 's/^/     /' || echo "     (none found)"
    grep -qE -- '-e Q4G_I8_TYPES=' tests/serve_i8_five.sh 2>/dev/null && [[ $BASE_ENV != *Q4G_I8_TYPES=* ]] \
        && echo "   WARNING: serve_i8_five.sh sets Q4G_I8_TYPES and BASE_ENV does not; check what the sweep ran with"
    echo "-- helper usage (check the templates match):"
    echo "  SWEEP_CMD=$SWEEP_CMD"; sed -n '1,12p' tests/mtp_sweep.py | sed 's/^/    | /'
    echo "  BENCH_CMD=$BENCH_CMD"; sed -n '1,8p' tests/mtp_bench.py | sed 's/^/    | /'
    echo "  SERVE_CMD=$SERVE_CMD"; grep -nE 'Q4G_HOME|Q4G_ENV|--name|5810' "${SERVE_CMD%% *}" | head -8 | sed 's/^/    | /' || true
    echo "-- reference: REF_HOME=$REF_HOME, saved under $REF_DIR"
    if ref_exists && ! ref_method_ok; then echo "  exists, but recorded with $(ref_method); this script measures with $METHOD: move it aside and run ref first"
    elif ref_exists; then echo "  exists: H0 is reused ($(cat "$REF_DIR/source.txt" 2>/dev/null | tr '\n' ' '))"
    else echo "  none yet: H0 is recorded first ($ROUNDS rounds of sweep and mtp_bench, a fresh server each round: $RESTART_EACH_ROUND)"; fi
    echo "-- switches:"
    local i n=0
    for i in "${!SW_ID[@]}"; do
        if is_todo "${SW_ENV[$i]}"; then printf '  %-12s not written yet (%s)\n' "${SW_ID[$i]}" "${SW_ENV[$i]}"
        else n=$((n + 1)); printf '  %-12s %-40s kernel %s%s\n' "${SW_ID[$i]}" "${SW_ENV[$i]}" "${SW_KERN[$i]}" \
            "${SW_CONF[$i]:+, last and optional, config ${SW_CONF[$i]}}"; fi
    done
    echo "  $n of ${#SW_ID[@]} ready"
    if [[ $1 == yolo || $1 == check ]]; then
        yolo_env
        echo "-- yolo: every one of these on together: ${YOLO_ON:-none}"
        echo "   env: ${YOLO_ENV:-none}"
        [[ -z $YOLO_OFF ]] || echo "   left out (not written yet, or not in switches.conf): $YOLO_OFF"
        if [[ -e $YOLO_DRAFTER ]]; then echo "   drafter: $YOLO_DRAFTER (served in place of $MODEL)"
        else echo "   drafter: skipped, $YOLO_DRAFTER not there (run tools/g7/g7_convert.sh first to include it)"; fi
        if [[ $1 == yolo ]]; then
            ref_exists || { echo "yolo needs the reference: none in $REF_DIR; record it first with: g9_sitting.sh ref"; bad=1; }
            ref_exists && ! ref_method_ok && { echo "yolo: $REF_DIR was recorded with $(ref_method), not $METHOD; record it again with ref"; bad=1; }
        fi
    fi
    ((bad)) && { echo "preflight failed"; exit 64; }
    if [[ $1 == check && $SKIP_SHA != 1 ]]; then
        echo "-- model sha256 (reads the whole file)"
        local s; s=$(model_sha)
        if [[ $s == "$MODEL_SHA" ]]; then echo "  ok (stamp for SHA_QUICK=1 written to $MODEL_STAMP)"; stamp_write
        else rm -f "$(abs "$MODEL_STAMP")"; echo "  DIFFERENT"; exit 65; fi
    elif [[ $1 != check && $SHA_QUICK == 1 && $SKIP_SHA != 1 ]]; then
        if stamp_ok; then echo "-- SHA_QUICK=1: the model matches the full hash of $(stamp_when) by size, modified time and inode; no hash at start or end"
        else echo "-- SHA_QUICK=1, but no matching stamp in $MODEL_STAMP: this run hashes the whole file at the start (and writes the stamp)"; fi
    fi
    echo "preflight ok"
}

# ---- build once ----------------------------------------------------------------------------------
build_once() {
    if [[ -d $NEW_HOME && -e $WT ]]; then
        say "build: reusing $NEW_HOME"
    else
        if [[ ! -e $WT ]]; then
            say "build: worktree $WT at ${COMMIT:0:12}"
            git worktree add --detach "$WT" "$COMMIT" >> "$LOG" 2>&1 || die "git worktree add failed"
            if [[ -f $WT/.gitmodules ]]; then git -C "$WT" submodule update --init --recursive >> "$LOG" 2>&1 || die "submodule update failed"; fi
        fi
        [[ $(git -C "$WT" rev-parse HEAD) == "$COMMIT" ]] || die "$WT is not at ${COMMIT:0:12}; move it aside or set WT"
        if [[ ! -d $NEW_HOME ]]; then
            say "build: $BUILD_CMD (in $WT)"
            (cd "$WT" && timeout -k 60 "$BUILD_TIMEOUT" bash -c "$BUILD_CMD") > "$OUT/build.log" 2>&1 || die "build failed or timed out, see $OUT/build.log"
            [[ -d $WT/$BUILT_HOME ]] || die "build left no $WT/$BUILT_HOME"
            mkdir -p "$(dirname "$NEW_HOME")"
            cp -aL "$WT/$BUILT_HOME" "$NEW_HOME"
            say "build: plugin home copied to $NEW_HOME"
        fi
    fi
    [[ $(git -C "$WT" rev-parse HEAD) == "$COMMIT" ]] || die "$WT is not at ${COMMIT:0:12}; move it aside or set WT"
    # The benches are built in the worktree when missing, also when the plugin home is reused (a reused build may
    # predate the bench names this script looks for).
    if [[ -x $WT/$MOE_BIN ]]; then say "build: reusing $WT/$MOE_BIN"; else
        say "build: moe bench ($MOE_BUILD)"
        (cd "$WT" && timeout -k 30 "$BUILD_TIMEOUT" bash -c "$MOE_BUILD") > "$OUT/moe_build.log" 2>&1 || die "moe bench build failed, see $OUT/moe_build.log"
        [[ -x $WT/$MOE_BIN ]] || die "no $WT/$MOE_BIN after the moe bench build (see $OUT/moe_build.log; ls $WT/build)"
    fi
    if [[ ! -f $WT/${HC_BUILD%% *} ]]; then say "build: no ${HC_BUILD%% *} at this commit: hc kernel checks are skipped"
    elif [[ -x $WT/$HC_BIN ]]; then say "build: reusing $WT/$HC_BIN"; else
        say "build: hc bench ($HC_BUILD)"
        (cd "$WT" && timeout -k 30 "$BUILD_TIMEOUT" bash -c "$HC_BUILD") > "$OUT/hc_build.log" 2>&1 || die "hc bench build failed, see $OUT/hc_build.log"
        [[ -x $WT/$HC_BIN ]] || die "no $WT/$HC_BIN after the hc bench build (see $OUT/hc_build.log; ls $WT/build)"
    fi
    if ! is_todo "$DENSE_BUILD"; then
        if [[ -x $WT/$DENSE_BIN ]]; then say "build: reusing $WT/$DENSE_BIN"; else
            say "build: dense bench ($DENSE_BUILD)"
            (cd "$WT" && timeout -k 30 "$BUILD_TIMEOUT" bash -c "$DENSE_BUILD") > "$OUT/dense_build.log" 2>&1 || die "dense bench build failed, see $OUT/dense_build.log"
            [[ -x $WT/$DENSE_BIN ]] || die "no $WT/$DENSE_BIN after the dense bench build (see $OUT/dense_build.log; ls $WT/build)"
        fi
    fi
}

# ---- memory of the serving container ---------------------------------------------------------------
# Every MEM_EVERY s: the container cgroup's memory.current, memory.max, file LRU and oom_kill count, to $1/mem.log.
# Non-reclaimable = current - active_file - inactive_file (mlocked pages sit on the unevictable list, so they count).
# If limit - non-reclaimable < MEM_MIN_FREE_MIB, or oom_kill rises, it writes $1/mem.stop and stops the server, so the
# sitting stops with that reason. Without a readable cgroup it logs `podman stats` and watches only for an OOM kill.
mem_monitor() {
    local d=$1 cg="" base peak=0 cur max af inf oom nr free line
    set +e
    for _ in $(seq 1 30); do
        cg=$(podman inspect --format '{{.State.CgroupPath}}' "$SERVE_NAME" 2>/dev/null) && [[ -n $cg ]] && break; sleep 2
    done
    base=$CGROUP_ROOT$cg
    if [[ -n $cg && -r $base/memory.current ]]; then
        echo "# time current_mib max_mib nonreclaim_mib free_mib oom_kill (cgroup $cg)" >> "$d/mem.log"
        [[ -e $d/mem.peak ]] && peak=$(cut -d' ' -f1 "$d/mem.peak")
        local oom0; oom0=$(awk '$1=="oom_kill"{print $2}' "$base/memory.events" 2>/dev/null); oom0=${oom0:-0}
        while kill -0 "$SERVE_PID" 2>/dev/null && [[ -r $base/memory.current ]]; do
            cur=$(cat "$base/memory.current" 2>/dev/null); max=$(cat "$base/memory.max" 2>/dev/null)
            [[ $max == max ]] && max=$(( $(awk '/MemTotal/{print $2}' /proc/meminfo) << 10 ))
            # a sample that can't be read (the cgroup going away at a stop) is skipped, never taken as 0
            if [[ ! $cur =~ ^[0-9]+$ || ! $max =~ ^[1-9][0-9]*$ ]]; then sleep "$MEM_EVERY"; continue; fi
            cur=$(( cur >> 20 )); max=$(( max >> 20 ))
            af=$(awk '$1=="active_file"{print $2}' "$base/memory.stat"); inf=$(awk '$1=="inactive_file"{print $2}' "$base/memory.stat")
            nr=$(( cur - ((${af:-0} + ${inf:-0}) >> 20) )); free=$(( max - nr ))
            oom=$(awk '$1=="oom_kill"{print $2}' "$base/memory.events" 2>/dev/null); oom=${oom:-0}
            echo "$(date +%H:%M:%S) $cur $max $nr $free $oom" >> "$d/mem.log"
            (( nr > peak )) && { peak=$nr; echo "$nr of $max MiB" > "$d/mem.peak"; }
            if (( free < MEM_MIN_FREE_MIB || oom > oom0 )); then
                echo "memory short: ${free} MiB left under the ${max} MiB limit (non-reclaimable ${nr} MiB, oom_kill $oom)" > "$d/mem.stop"
                podman stop -t 30 "$SERVE_NAME" > /dev/null 2>&1; break
            fi
            sleep "$MEM_EVERY"
        done
    else
        echo "# podman stats (cgroup not readable here)" >> "$d/mem.log"
        while kill -0 "$SERVE_PID" 2>/dev/null; do
            line=$(podman stats --no-stream --format '{{.MemUsage}} {{.MemPerc}}' "$SERVE_NAME" 2>/dev/null) && echo "$(date +%H:%M:%S) $line" >> "$d/mem.log"
            [[ $(podman inspect --format '{{.State.OOMKilled}}' "$SERVE_NAME" 2>/dev/null) == true ]] \
                && { echo "memory short: the container was OOM-killed" > "$d/mem.stop"; break; }
            sleep "$MEM_EVERY"
        done
    fi
}
mem_check() { [[ -e $OUT/$1/mem.stop ]] && die "$1: $(cat "$OUT/$1/mem.stop")"; return 0; }

# ---- one served configuration --------------------------------------------------------------------
# serve_up LABEL ROUND HOME ENV CONFIG MODEL: start the server, log to OUT/LABEL/serve-rROUND.log; dies on a failed start.
serve_up() {
    local label=$1 r=$2 home env=$4 conf model d="$OUT/$1" cmd sl
    home=$(abs "$3"); conf=$(abs "$5"); model=$(abs "$6")
    sl="$d/serve-r$r.log"
    running "$SERVE_NAME" && die "$SERVE_NAME is already running before $label"
    cmd=$(fill "$SERVE_CMD" model "$model" config "$conf")
    OWN_SERVE=1
    Q4G_HOME=$home Q4G_ENV="$BASE_ENV $env" setsid bash -c "$cmd" > "$sl" 2>&1 &
    SERVE_PID=$!
    mem_monitor "$d" > /dev/null 2>&1 &
    MON_PID=$!
    local t0; t0=$(date +%s)
    until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; do
        kill -0 "$SERVE_PID" 2>/dev/null || { mem_check "$label"; die "$label: server exited during start; see $sl ($(gpu_errors "$sl"))"; }
        (( $(date +%s) - t0 > START_TIMEOUT )) && die "$label: server did not answer in ${START_TIMEOUT}s (hang?)"
        sleep 3
    done
    local g0; g0=$(gpu_errors "$sl"); [[ -z $g0 ]] || die "$label: GPU error at start: $g0"
    say "$label: up in $(( $(date +%s) - t0 ))s; $(grep -m1 'chained launches' "$sl" || echo 'no chained launches line')"
    grep -m1 'chained launches' "$sl" | grep -q 'chained launches: on' \
        || die "$label: the serve log does not say 'chained launches: on'; forced chaining is the base for every run"
}

serve_down() {  # serve_down LABEL ROUND: stop the server and the memory watch; dies on a GPU error in the log
    local label=$1 sl="$OUT/$1/serve-r$2.log"
    podman stop -t 60 "$SERVE_NAME" > /dev/null 2>&1 || true
    local w=0; while kill -0 "$SERVE_PID" 2>/dev/null && ((w < 90)); do sleep 1; w=$((w + 1)); done
    kill -0 "$SERVE_PID" 2>/dev/null && { kill -TERM -- "-$SERVE_PID" 2>/dev/null || true; }
    running "$SERVE_NAME" && { podman rm -f "$SERVE_NAME" > /dev/null 2>&1 || true; }
    SERVE_PID=""; OWN_SERVE=0
    wait "$MON_PID" 2>/dev/null || true; MON_PID=""
    mem_check "$label"
    local g; g=$(gpu_errors "$sl")
    [[ -z $g ]] || die "$label: GPU error in the serve log at stop: $g"
}

# serve_run LABEL HOME ENV CONFIG MODEL [EXPECT]: ROUNDS x (sweep, mtp_bench), a fresh server each round unless
# RESTART_EACH_ROUND=0. EXPECT: ';'-separated lines the first serve log must hold, or the run is skipped (SKIPPED=1).
serve_run() {
    local label=$1 home=$2 env=$3 conf=$4 model=$5 expect=${6:-} d="$OUT/$1" r cmd rc up=0 x g
    mkdir -p "$d"; rm -f "$d/mem.stop"
    CUR_LABEL=$label; SKIPPED=0
    say "$label: serve (Q4G_HOME=$home, env: $BASE_ENV $env, config $conf)"
    if [[ $PRIME == 1 && ${PRIMED:-0} == 0 ]]; then   # once a run, before its first timed round
        PRIMED=1
        say "$label: throwaway round first (not timed, kept as prime-*): fills the page cache after the hash and the build"
        serve_up "$label" 0 "$home" "$env" "$conf" "$model"
        if [[ $WARMUP == 1 ]]; then
            cmd=$(fill "$SWEEP_CMD" label "g9-$label-warm" round w out "$d/prime-warm.json")
            rc=0; timeout -k 30 "$SWEEP_TIMEOUT" bash -c "$cmd" > "$d/prime-warm.txt" 2>&1 || rc=$?
            ((rc == 124 || rc == 137)) && die "$label: throwaway round's warm-up timed out (hang)"
            ((rc)) && { mem_check "$label"; die "$label: throwaway round's warm-up failed ($rc), see $d/prime-warm.txt"; }
        fi
        local nonce0=$NONCE; [[ $NONCE == round ]] && nonce0=0
        cmd=$(fill "$SWEEP_CMD" label "g9-$label-prime" round "$nonce0" out "$d/prime-sweep.json")
        rc=0; timeout -k 30 "$SWEEP_TIMEOUT" bash -c "$cmd" > "$d/prime-sweep.txt" 2>&1 || rc=$?
        ((rc == 124 || rc == 137)) && die "$label: throwaway sweep timed out (hang)"
        ((rc)) && { mem_check "$label"; die "$label: throwaway sweep failed ($rc), see $d/prime-sweep.txt"; }
        cmd=$(fill "$BENCH_CMD" round 0 out "$d/prime-bench.json")
        rc=0; timeout -k 30 "$BENCH_TIMEOUT" bash -c "$cmd" > "$d/prime-bench.txt" 2>&1 || rc=$?
        ((rc == 124 || rc == 137)) && die "$label: throwaway mtp_bench timed out (hang)"
        ((rc)) && { mem_check "$label"; die "$label: throwaway mtp_bench failed ($rc), see $d/prime-bench.txt"; }
        g=$(gpu_errors "$d/serve-r0.log" "$d/prime-warm.txt" "$d/prime-sweep.txt" "$d/prime-bench.txt")
        [[ -z $g ]] || die "$label: GPU error in the throwaway round: $g"
        serve_down "$label" 0
        say "$label: throwaway round done: tok/s code prose tool long geo = $($REPORT toks "$d/prime-toks.json" "$d/prime-sweep.json") (not counted)"
    fi
    for r in $(seq 1 "$ROUNDS"); do
        if ((!up)); then
            serve_up "$label" "$r" "$home" "$env" "$conf" "$model"; up=$r
            if [[ $WARMUP == 1 ]]; then   # untimed: fills the page cache and lets the expert placement settle
                cmd=$(fill "$SWEEP_CMD" label "g9-$label-warm" round w out "$d/warm-r$r.json")
                rc=0; timeout -k 30 "$SWEEP_TIMEOUT" bash -c "$cmd" > "$d/warm-r$r.txt" 2>&1 || rc=$?
                ((rc == 124 || rc == 137)) && die "$label: warm-up before round $r timed out (hang)"
                ((rc)) && { mem_check "$label"; die "$label: warm-up before round $r failed ($rc), see $d/warm-r$r.txt"; }
                g=$(gpu_errors "$d/warm-r$r.txt"); [[ -z $g ]] || die "$label: GPU error in the warm-up: $g"
            fi
        fi
        if [[ $r == 1 && -n $expect ]]; then
            local miss="" e; IFS=';' read -r -a x <<< "$expect"
            for e in "${x[@]}"; do e=$(trim "$e"); [[ -z $e ]] || grep -qF -- "$e" "$d/serve-r1.log" || miss+="${miss:+; }$e"; done
            if [[ -n $miss ]]; then
                say "$label: the serve log lacks: $miss; the settings were not read, so it is not run"
                serve_down "$label" 1; CUR_LABEL=""; SKIPPED=1; SKIP_WHY="settings not read (no: $miss)"; return 0
            fi
        fi
        local nonce=$NONCE; [[ $NONCE == round ]] && nonce=$r
        cmd=$(fill "$SWEEP_CMD" label "g9-$label" round "$nonce" out "$d/sweep-r$r.json")
        rc=0; timeout -k 30 "$SWEEP_TIMEOUT" bash -c "$cmd" > "$d/sweep-r$r.txt" 2>&1 || rc=$?
        ((rc == 124 || rc == 137)) && die "$label: sweep round $r timed out (hang)"
        ((rc)) && { mem_check "$label"; die "$label: sweep round $r failed ($rc), see $d/sweep-r$r.txt"; }
        cmd=$(fill "$BENCH_CMD" round "$r" out "$d/bench-r$r.json")
        rc=0; timeout -k 30 "$BENCH_TIMEOUT" bash -c "$cmd" > "$d/bench-r$r.txt" 2>&1 || rc=$?
        ((rc == 124 || rc == 137)) && die "$label: mtp_bench round $r timed out (hang)"
        ((rc)) && { mem_check "$label"; die "$label: mtp_bench round $r failed ($rc), see $d/bench-r$r.txt"; }
        g=$(gpu_errors "$d/serve-r$up.log" "$d/sweep-r$r.txt" "$d/bench-r$r.txt")
        [[ -z $g ]] || die "$label: GPU error after round $r: $g"
        mem_check "$label"
        if [[ $RESTART_EACH_ROUND == 1 || $r == "$ROUNDS" ]]; then serve_down "$label" "$up"; up=0; fi
        local pk=""; [[ -e $d/mem.peak ]] && pk=", peak non-reclaimable memory $(cat "$d/mem.peak")"
        say "$label: round $r done$pk"
    done
    grep -hE '^q4g: ngram|Q4G_NGRAM' "$d"/serve-r*.log 2>/dev/null | sort -u | sed "s/^/$label: /" >> "$OUT/summary.txt" || true
    CUR_LABEL=""
    local files=() f
    for f in "$d"/sweep-r*.json "$d"/sweep-r*.txt; do [[ -e $f ]] && files+=("$f"); done
    say "$label: tok/s code prose tool long geo = $($REPORT toks "$d/toks.json" "${files[@]}")"
    say "$label: $($REPORT spread "$d/toks.json" "$SPREAD_PCT")"
}

# same_as_ref LABEL: compare every round's outputs with the reference (cmp_d1.py's gate); sets SWEEP_OK BENCH_OK
same_as_ref() {
    local d="$OUT/$1" out
    SWEEP_OK=yes; BENCH_OK=yes
    out=$($REPORT same "$REF_DIR" "$d" "$ROUNDS" --mode "$COMPARE" 2>&1) || true
    printf '%s\n' "$out" > "$d/cmp.txt"
    grep -qx 'sweep same' <<< "$out" || { SWEEP_OK=no; say "$1: sweep differs: $(grep -m1 -v '^\(sweep\|bench\) \(same\|DIFFERS\)$' <<< "$out")"; }
    grep -qx 'bench same' <<< "$out" || { BENCH_OK=no; say "$1: mtp_bench differs: $(grep -m1 '^bench' <<< "$out")"; }
    return 0
}

ref_method() { local m; m=$(sed -n 's/^method=//p' "$REF_DIR/source.txt" 2>/dev/null); printf '%s' "${m:-nonce=round warmup=0 (before 13 Dec)}"; }
ref_method_ok() { [[ $(ref_method) == "$METHOD" ]]; }
ref_exists() { local r; for r in $(seq 1 "$ROUNDS"); do [[ -e $REF_DIR/sweep-r$r.json ]] || return 1; done; [[ -e $REF_DIR/bench-r1.json ]]; }

row() { printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >> "$OUT/rows.tsv"; $REPORT table "$OUT" > /dev/null || true; }

# keep_check ID [KERNELFILE|none]: the keep rule against all-off; prints the proof, sets KEEP_WHY, writes ID/keep.json
keep_check() {
    local id=$1 kf=${2:-$OUT/kernel/$1.txt} out rc=0 base=$OUT/all-off/toks.json
    [[ -e $kf ]] || kf=none
    [[ -e $base ]] || base=$OUT/h0-ref/toks.json
    out=$($REPORT keep "$kf" "$OUT/$id/toks.json" "$base" "$OUT/h0-ref/toks.json" "$OUT/$id/keep.json" 2>&1) || rc=$?
    printf '%s\n' "$out" | sed "s/^/  $id: /" | tee -a "$LOG" > /dev/null
    KEEP_WHY=$(printf '%s\n' "$out" | tail -1); KEEP_WHY=${KEEP_WHY#*: }
    say "$id: $(printf '%s\n' "$out" | tail -1)"
    return $rc
}

mismatch() {  # mismatch LABEL WHAT: drop or stop
    if [[ $STOP_ON_MISMATCH == 1 ]]; then die "$1: $2 (STOP_ON_MISMATCH=1)"; fi
    say "$1: $2: dropped, not retried"
}

# ---- kernel checks -------------------------------------------------------------------------------
# kline HEAD CMD: one sh line for the bench container: run CMD, stop the container if it fails, else print HEAD and
# CMD's output on one line (the form g9_report.py kernel reads).
kline() { printf 'o=$(%s) || { echo "bench failed (exit $?): %s"; exit 9; }; echo "%s $(echo "$o" | tr "\\n" " ")"; ' "$2" "${2//[\"\$\`]/}" "$1"; }

# kbench_run ID STATE ROUND FILE ENVFLAGS... -- CMDS: one bench container. A hang or a GPU error stops the sitting;
# any other failure (a usage error, say) drops the switch: KRES=FAILED, return 1.
kbench_run() {
    local id=$1 st=$2 r=$3 f=$4 rc=0 envs=() g; shift 4
    while [[ $1 != -- ]]; do envs+=("$1"); shift; done; shift
    timeout -k 30 "$KBENCH_TIMEOUT" podman run --rm --network none --name "$BENCH_NAME" --memory 8g \
        --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
        "${envs[@]}" -v "$REPO/$WT:/p" "$SDK_IMAGE" sh -c "$1" >> "$f" 2>&1 || rc=$?
    ((rc == 124 || rc == 137)) && die "$id: kernel bench ($st, round $r) timed out (hang)"
    g=$(gpu_errors "$f"); [[ -z $g ]] || die "$id: GPU error in the kernel bench: $g"
    if ((rc)); then KRES=FAILED; CUR_LABEL=""; say "$id: kernel bench ($st, round $r) failed ($rc), see $f: dropped"; return 1; fi
    return 0
}
kernel_check() {  # kernel_check ID ENV SPEC -> sets KRES (same | DIFFERS | skipped ... | none)
    local id=$1 env=$2 spec=$3 f="$OUT/kernel/$1.txt" r st cfg mu ty want=()
    KRES=none
    [[ $spec == none ]] && return
    if is_todo "$spec"; then KRES="skipped ($spec)"; return; fi
    mkdir -p "$OUT/kernel"; : > "$f"
    CUR_LABEL="$id (kernel)"
    if [[ $spec == moe:* ]]; then
        IFS=, read -r -a want <<< "${spec#moe:}"
        for r in $(seq 1 "$ROUNDS"); do for st in off on; do
            local onenv=""; [[ $st == on ]] && onenv=$env
            local cmds=""
            for cfg in "${MOE_DIMS[@]}"; do
                ty=${cfg%% *}
                [[ " ${want[*]} " == *" $ty "* ]] || continue
                for mu in "${MOE_MS[@]}"; do
                    cmds+=$(kline "$r $st $ty ${mu% *} ${mu#* }" "/p/$MOE_BIN $cfg $mu table")
                done
            done
            # shellcheck disable=SC2086
            kbench_run "$id" "$st" "$r" "$f" $KBENCH_ENV $onenv -- "$cmds" || return 0
        done; done
    elif [[ $spec == args:* ]]; then   # args:A;B;...: the bench binary's own argument lists (G5's B10 lines)
        local lines a x
        IFS=';' read -r -a lines <<< "${spec#args:}"
        for r in $(seq 1 "$ROUNDS"); do for st in off on; do
            local onenv=""; [[ $st == on ]] && onenv=$env
            local cmds=""
            for a in "${lines[@]}"; do
                a=$(trim "$a"); [[ $a =~ ^[a-z0-9_]+( [0-9]+){4}( [a-z0-9]+)*$ ]] || die "$id: bad args line in switches.conf: $a"
                read -r -a x <<< "$a"
                local tag=${x[0]}; ((${#x[@]} > 6)) && tag+="+${x[*]:6}"; tag=${tag// /+}
                cmds+=$(kline "$r $st $tag ${x[3]} ${x[4]}" "/p/$MOE_BIN $a")
            done
            # shellcheck disable=SC2086
            kbench_run "$id" "$st" "$r" "$f" $KBENCH_ENV $onenv -- "$cmds" || return 0
        done; done
    elif [[ $spec == dense:* ]]; then
        if is_todo "$DENSE_BENCH"; then KRES="skipped (no dense bench yet)"; return; fi
        IFS=, read -r -a want <<< "${spec#dense:}"
        for r in $(seq 1 "$ROUNDS"); do for st in off on; do
            local onenv=""; [[ $st == on ]] && onenv=$env
            local cmds="" w n k m line
            for w in "${want[@]}"; do
                IFS=: read -r ty n k <<< "$w"
                for m in 1 2; do
                    line=$(fill "$DENSE_BENCH" type "$ty" n "$n" k "$k" m "$m")
                    cmds+=$(kline "$r $st $ty $m 0" "$line")
                done
            done
            # shellcheck disable=SC2086
            kbench_run "$id" "$st" "$r" "$f" $KBENCH_ENV $onenv -- "$cmds" || return 0
        done; done
    elif [[ $spec == hc ]]; then
        if [[ ! -x $WT/$HC_BIN ]]; then KRES="skipped (no hc bench at this commit)"; CUR_LABEL=""; return; fi
        # hc: tests/hc_bench runs every form itself (libr4d, HC0, HC1, HC2) and compares every output byte, so there is
        # no off and on here: one run a round, `same` when it ends "all identical". The times are in the file.
        local cmds='/p/'"$HC_BIN"'; echo "hc_bench exit $?"'
        for r in $(seq 1 "$ROUNDS"); do
            echo "round $r" >> "$f"
            # shellcheck disable=SC2086
            kbench_run "$id" on "$r" "$f" $KBENCH_ENV -- \
                "r=\$(find /opt/radiance -name 'libr4d*.so*' | head -1); [ -n \"\$r\" ] && export LD_LIBRARY_PATH=\$(dirname \$r); $cmds" || return 0
        done
        local g; g=$(gpu_errors "$f"); [[ -z $g ]] || die "$id: GPU error in the kernel bench: $g"
        CUR_LABEL=""
        if (( $(grep -c '^all identical' "$f") == ROUNDS )); then KRES=same; else KRES=DIFFERS; fi
        cp "$f" "$OUT/kernel/$id.md"
        say "$id: hc_bench bytes $KRES (times in $OUT/kernel/$id.md)"
        return
    else
        KRES="skipped (unknown spec $spec)"; return
    fi
    local g; g=$(gpu_errors "$f"); [[ -z $g ]] || die "$id: GPU error in the kernel bench: $g"
    CUR_LABEL=""
    if $REPORT kernel "$f" "$OUT/kernel/$id.md" >> "$LOG" 2>&1; then KRES=same; else KRES=DIFFERS; fi
    say "$id: kernel checksums $KRES (table in $OUT/kernel/$id.md)"
}

sha_start() {
    say "step 0: model sha256 at the start"
    if [[ $SKIP_SHA == 1 ]]; then say "  skipped (SKIP_SHA=1)"
    elif [[ $SHA_QUICK == 1 ]] && stamp_ok; then
        SHA_START_OK=1
        echo "model at start: unchanged since the full hash of $(stamp_when) (SHA_QUICK=1: size, mtime, inode)" >> "$OUT/summary.txt"
        say "  SHA_QUICK=1: size, modified time and inode as the full hash of $(stamp_when) left them; no hash"
    else
        [[ $SHA_QUICK == 1 ]] && say "  SHA_QUICK=1, but no stamp in $MODEL_STAMP matches the model: full hash"
        local s; s=$(model_sha)
        [[ $s == "$MODEL_SHA" ]] || { rm -f "$(abs "$MODEL_STAMP")"; die "model sha256 differs from $MODEL_SHA"; }
        stamp_write
        # the subshell's SHA_HOW is lost, so test O_DIRECT again (reads one block)
        local how="O_DIRECT, page cache untouched"
        dd if="$MODEL" iflag=direct bs=16M count=1 status=none of=/dev/null 2>/dev/null || how="plain read (O_DIRECT refused; it fills the page cache, and the throwaway round refills it)"
        SHA_START_OK=1; echo "model sha256 at start: ok ($how)" >> "$OUT/summary.txt"; say "  ok ($how)"
    fi
}

h0_step() {
    local r out
    say "step 2: depth-1 reference (H0) from $REF_HOME"
    if ref_exists; then
        ref_method_ok || die "$REF_DIR was recorded with $(ref_method) and this sitting measures with $METHOD; move it aside and run: g9_sitting.sh ref"
        say "  reusing $REF_DIR (recorded $(stat -c %y "$REF_DIR/sweep-r1.json" | cut -d. -f1), $METHOD)"
        mkdir -p "$OUT/h0-ref"
        say "  H0 tok/s code prose tool long geo = $($REPORT toks "$OUT/h0-ref/toks.json" "$REF_DIR"/sweep-r*.json)"
        row h0-ref ref ref ref "-" "reused" "$REF_DIR"
        echo "reference: reused $REF_DIR" >> "$OUT/summary.txt"
    else
        serve_run h0-ref "$REF_HOME" "" "$CONFIG" "$MODEL"
        # The sweep's prompts carry the round in a nonce, so its rounds can't be checked against each other;
        # mtp_bench's runs must match each other (cmp_d1.py --self).
        out=$($REPORT selfbench "$OUT/h0-ref" "$ROUNDS" 2>&1) || {
            row h0-ref ref "-" no "-" "STOPPED" "mtp_bench runs differ"; die "H0: $out: the reference does not repeat"; }
        say "  $out"
        if [[ $NONCE != round ]]; then   # one nonce every round: the sweep's rounds must repeat too
            out=$($REPORT selfsweep "$OUT/h0-ref" "$ROUNDS" 2>&1) || {
                row h0-ref ref no "-" "-" "STOPPED" "sweep rounds differ"; die "H0: $out: the reference does not repeat"; }
            say "  $out"
        fi
        mkdir -p "$REF_DIR"
        for r in $(seq 1 "$ROUNDS"); do cp "$OUT/h0-ref/sweep-r$r.json" "$OUT/h0-ref/bench-r$r.json" "$REF_DIR/"; done
        for r in prime-sweep.json prime-bench.json; do [[ -e $OUT/h0-ref/$r ]] && cp "$OUT/h0-ref/$r" "$REF_DIR/"; done   # the throwaway round, for reading
        printf 'REF_HOME=%s\nCONFIG=%s\nBASE_ENV=%s\nROUNDS=%s\nRESTART_EACH_ROUND=%s\nSWEEP_CMD=%s\nmethod=%s\nrecorded=%s\n' "$REF_HOME" "$CONFIG" "$BASE_ENV" \
            "$ROUNDS" "$RESTART_EACH_ROUND" "$SWEEP_CMD" "$METHOD" "$(date -Is)" > "$REF_DIR/source.txt"
        echo "reference: recorded in $REF_DIR from $REF_HOME" >> "$OUT/summary.txt"
        row h0-ref ref "ref" "ref" "-" "reference" "$REF_HOME"
        say "  reference saved in $REF_DIR (sweep-r1..$ROUNDS.json, bench-r1..$ROUNDS.json; cmp_d1.py reads the same layout)"
    fi
}

# ---- the sitting ---------------------------------------------------------------------------------
sitting() {
    local i id env conf

    sha_start
    make_config_copies

    say "step 1: build ${COMMIT:0:12} once"
    build_once

    h0_step

    say "step 3: new build, every switch off"
    serve_run all-off "$NEW_HOME" "" "$CONFIG" "$MODEL"
    same_as_ref all-off
    if [[ $SWEEP_OK$BENCH_OK != yesyes ]]; then
        row all-off off "$SWEEP_OK" "$BENCH_OK" "-" "FAIL" "output differs with every switch off"
        die "all-off output differs from the reference; nothing else can be judged"
    fi
    local sg; sg=$($REPORT speedgate "$OUT/all-off/toks.json" "$OUT/h0-ref/toks.json" "$NOISE_PCT" 2>&1) || {
        row all-off off yes yes "-" "FAIL" "speed out of noise"
        say "$sg"; die "all-off is more than $NOISE_PCT % below H0's medians on a prompt (or not measured)"; }
    grep -qE '^(code|prose|tool): not measured' <<< "$sg" && { row all-off off yes yes "-" "?" "tok/s not parsed"; die "tok/s not parsed from the sweep; set TOKS_RE, then: g9_sitting.sh report $OUT"; }
    say "$sg"
    row all-off off yes yes "-" "pass" ""

    say "step 4: kernel checks, no server"
    declare -gA KERN=()
    for i in "${!SW_ID[@]}"; do
        id=${SW_ID[$i]}; env=${SW_ENV[$i]}
        if is_todo "$env"; then KERN[$id]="not written"; continue; fi
        kernel_check "$id" "$env" "${SW_KERN[$i]}"; KERN[$id]=$KRES
        [[ $KRES == DIFFERS ]] && mismatch "$id" "kernel checksum differs"
        [[ $KRES == FAILED ]] && row "$id" single "-" "-" FAILED "dropped" "kernel bench failed, see kernel/$id.txt"
    done
    local gbs; gbs=$( [[ -e $OUT/kernel/B2-1.txt ]] && $REPORT gbs "$OUT/kernel/B2-1.txt" iq2_s || echo "?")
    say "  best iq2_s gate_up at M=1: $gbs GB/s (B10 rule: under $B10_GBS)"
    echo "iq2_s gate_up best at M=1: $gbs GB/s" >> "$OUT/summary.txt"

    say "step 5: one switch at a time"
    declare -gA PASSED=()
    for i in "${!SW_ID[@]}"; do
        id=${SW_ID[$i]}; env=${SW_ENV[$i]}; conf=${SW_CONF[$i]:-$CONFIG}
        if is_todo "$env"; then row "$id" single "-" "-" "-" "not run" "switch not written yet"; continue; fi
        [[ -n ${SW_CONF[$i]} ]] && continue   # own config copy: the last, optional step
        if [[ $id == B10 ]]; then
            local b10=$RUN_B10
            if [[ $b10 == auto ]]; then
                if [[ $gbs == "?" ]]; then b10=1; else b10=$(( gbs < B10_GBS ? 1 : 0 )); fi
            fi
            if [[ $b10 != 1 ]]; then row B10 single "-" "-" "-" "not run" "experts at $gbs GB/s"; continue; fi
        fi
        if [[ ${KERN[$id]} == DIFFERS ]]; then row "$id" single "-" "-" DIFFERS "dropped" "kernel checksum"; continue; fi
        [[ ${KERN[$id]} == FAILED ]] && continue
        serve_run "$id" "$NEW_HOME" "$env" "$conf" "$MODEL" "${SW_EXPECT[$i]}"
        if ((SKIPPED)); then row "$id" single "-" "-" "${KERN[$id]}" "not run" "$SKIP_WHY"; continue; fi
        same_as_ref "$id"
        if [[ $SWEEP_OK$BENCH_OK != yesyes ]]; then
            row "$id" single "$SWEEP_OK" "$BENCH_OK" "${KERN[$id]}" "dropped" "output differs"
            if [[ -z ${SW_FB[$i]} || $STOP_ON_MISMATCH == 1 ]]; then mismatch "$id" "output differs from the reference"; continue; fi
            say "$id: output differs; serving it once more with its fallback (${SW_FB[$i]}) as $id.fb"
            id="$id.fb"; env="$env ${SW_FB[$i]}"; KERN[$id]=${KERN[${SW_ID[$i]}]}
            serve_run "$id" "$NEW_HOME" "$env" "$conf" "$MODEL" "${SW_EXPECT[$i]}"
            if ((SKIPPED)); then row "$id" single "-" "-" "${KERN[$id]}" "not run" "$SKIP_WHY"; continue; fi
            same_as_ref "$id"
            if [[ $SWEEP_OK$BENCH_OK != yesyes ]]; then
                row "$id" single "$SWEEP_OK" "$BENCH_OK" "${KERN[$id]}" "dropped" "output differs with the fallback too"
                mismatch "$id" "output differs from the reference with the fallback too"; continue
            fi
        fi
        if keep_check "$id"; then
            PASSED[$id]=$env; row "$id" single yes yes "${KERN[$id]}" "pass, kept" "$KEEP_WHY"
        else
            row "$id" single yes yes "${KERN[$id]}" "pass, not kept" "$KEEP_WHY"
        fi
    done

    say "step 6: every passing, faster switch together"
    local stack="" ids="" fam best k
    declare -A FAMBEST=()
    for k in "${!PASSED[@]}"; do
        fam=${k%%.*}
        best=${FAMBEST[$fam]:-}
        if [[ -z $best ]] || $REPORT better "$OUT/$k/toks.json" "$OUT/$best/toks.json" > /dev/null 2>&1; then FAMBEST[$fam]=$k; fi
    done
    for i in "${!SW_ID[@]}"; do   # keep the switches.conf order; ID.fb is ID served with its fallback
        for id in "${SW_ID[$i]}" "${SW_ID[$i]}.fb"; do
            fam=${id%%.*}
            [[ ${FAMBEST[$fam]:-} == "$id" ]] || continue
            stack+=" ${PASSED[$id]}"; ids+="${ids:++}$id"
        done
    done
    if [[ -z $ids ]]; then
        say "  no switch passed and was faster"; row stacked stack "-" "-" "-" "not run" "nothing to stack"
    else
        serve_run stacked "$NEW_HOME" "$stack" "$CONFIG" "$MODEL"
        same_as_ref stacked
        if [[ $SWEEP_OK$BENCH_OK == yesyes ]]; then
            keep_check stacked none || true
            row stacked stack yes yes "-" "pass" "$ids; $KEEP_WHY"
        else row stacked stack "$SWEEP_OK" "$BENCH_OK" "-" "FAIL" "$ids"; die "stacked output differs from the reference ($ids)"; fi
    fi

    say "step 7: converted drafter (B11)"
    if [[ -z $DRAFTER_MODEL ]]; then
        row B11 drafter "-" "-" "-" "not run" "no converted drafter file yet"
    else
        serve_run B11 "$NEW_HOME" "" "${DRAFTER_CONFIG:-$CONFIG}" "$DRAFTER_MODEL"
        same_as_ref B11
        if [[ $SWEEP_OK$BENCH_OK != yesyes ]]; then row B11 drafter "$SWEEP_OK" "$BENCH_OK" "-" "dropped" "output differs"
        elif keep_check B11 none; then row B11 drafter yes yes "-" "pass, kept" "$KEEP_WHY"
        else row B11 drafter yes yes "-" "pass, not kept" "$KEEP_WHY"; fi
    fi
    say "step 8: last, optional items with their own config copy (never stacked; RUN_LATE=0 skips them)"
    for i in "${!SW_ID[@]}"; do
        id=${SW_ID[$i]}; env=${SW_ENV[$i]}; conf=${SW_CONF[$i]}
        [[ -n $conf ]] && ! is_todo "$env" || continue
        if [[ $RUN_LATE != 1 ]]; then row "$id" late "-" "-" "-" "not run" "RUN_LATE=0"; continue; fi
        if [[ ${KERN[$id]} == DIFFERS ]]; then row "$id" late "-" "-" DIFFERS "dropped" "kernel checksum"; continue; fi
        [[ ${KERN[$id]} == FAILED ]] && continue
        serve_run "$id" "$NEW_HOME" "$env" "$conf" "$MODEL" "${SW_EXPECT[$i]}"
        if ((SKIPPED)); then row "$id" late "-" "-" "${KERN[$id]}" "not run" "$SKIP_WHY"; continue; fi
        same_as_ref "$id"
        if [[ $SWEEP_OK$BENCH_OK != yesyes ]]; then
            row "$id" late "$SWEEP_OK" "$BENCH_OK" "${KERN[$id]}" "dropped" "output differs ($conf)"
            mismatch "$id" "output differs from the reference"; continue
        fi
        if keep_check "$id"; then row "$id" late yes yes "${KERN[$id]}" "pass, kept" "$conf; $KEEP_WHY"
        else row "$id" late yes yes "${KERN[$id]}" "pass, not kept" "$conf; $KEEP_WHY"; fi
    done
    say "sitting done"
}

# yolo_env: YOLO_ON (ids), YOLO_ENV (their -e flags, each NAME once), YOLO_OFF (ids left out), YOLO_EXPECT
yolo_env() {
    local id i e found name
    declare -A seen=()
    YOLO_ON=""; YOLO_ENV=""; YOLO_OFF=""; YOLO_EXPECT=""
    for id in $YOLO_IDS; do
        found=""
        for i in "${!SW_ID[@]}"; do [[ ${SW_ID[$i]} == "$id" ]] && found=$i && break; done
        if [[ -z $found ]] || is_todo "${SW_ENV[$found]}"; then YOLO_OFF+="${YOLO_OFF:+ }$id"; continue; fi
        [[ -n ${SW_CONF[$found]} ]] && { YOLO_OFF+="${YOLO_OFF:+ }$id(own config)"; continue; }
        YOLO_ON+="${YOLO_ON:++}$id"
        for e in ${SW_ENV[$found]}; do
            [[ $e == -e ]] && continue
            name=${e%%=*}
            if [[ -n ${seen[$name]:-} ]]; then
                [[ ${seen[$name]} == "$e" ]] || { echo "yolo: $id sets $e but an earlier id set ${seen[$name]}" >&2; exit 64; }
                continue
            fi
            seen[$name]=$e; YOLO_ENV+="${YOLO_ENV:+ }-e $e"
        done
        [[ -n ${SW_EXPECT[$found]} ]] && YOLO_EXPECT+="${YOLO_EXPECT:+;}${SW_EXPECT[$found]}"
    done
    return 0
}

yolo() {
    local model=$MODEL miss="" e x sg
    yolo_env
    sha_start
    say "step 1: build ${COMMIT:0:12} once"
    build_once
    h0_step   # the reference exists (preflight); this checks its method and reads its medians
    say "step 2: every switch on at once: $YOLO_ON"
    [[ -z $YOLO_OFF ]] || say "  left out: $YOLO_OFF"
    if [[ -e $YOLO_DRAFTER ]]; then model=$YOLO_DRAFTER; say "  drafter: $YOLO_DRAFTER"
    else say "  drafter skipped: $YOLO_DRAFTER is not there"; echo "yolo: drafter skipped ($YOLO_DRAFTER not there)" >> "$OUT/summary.txt"; fi
    serve_run yolo "$NEW_HOME" "$YOLO_ENV" "$CONFIG" "$model"
    IFS=';' read -r -a x <<< "$YOLO_EXPECT"
    for e in "${x[@]}"; do e=$(trim "$e"); [[ -z $e ]] || grep -qF -- "$e" "$OUT/yolo/serve-r1.log" || miss+="${miss:+; }$e"; done
    [[ -z $miss ]] || say "yolo: the serve log lacks: $miss (that switch did not take in this build)"
    same_as_ref yolo
    local note="$YOLO_ON${miss:+; not taken: $miss}"
    [[ $model == "$MODEL" ]] || note+="; drafter"
    if [[ $SWEEP_OK$BENCH_OK != yesyes ]]; then
        row yolo yolo "$SWEEP_OK" "$BENCH_OK" "-" "FAIL" "$note"
        die "with every switch on, the output DIFFERS from the reference (sweep $SWEEP_OK, mtp_bench $BENCH_OK; see yolo/cmp.txt); the one-switch-at-a-time sitting (run) finds which one"
    fi
    keep_check yolo none || true   # against H0 (yolo has no all-off run): ms a step a prompt, saved and spread
    sg=$($REPORT speedgate "$OUT/yolo/toks.json" "$OUT/h0-ref/toks.json" 100 2>&1 || true)
    say "yolo against H0 (for reading):"; say "$sg"; echo "$sg" >> "$OUT/summary.txt"
    row yolo yolo yes yes "-" "pass" "$note"
    say "yolo done: output matches the reference byte for byte; see $OUT/results.md"
}

# kbench: the kernel benches alone, on the built (or reused) worktree; nothing is served, no reference is read.
kbench() {
    local i id env spec
    say "step 1: build ${COMMIT:0:12} once (reused if present)"
    build_once
    say "step 2: kernel benches, off then on, $ROUNDS rounds, no server"
    : > "$OUT/kbench.tsv"
    for i in "${!SW_ID[@]}"; do
        id=${SW_ID[$i]}; env=${SW_ENV[$i]}; spec=${SW_KERN[$i]}
        [[ -z $KBENCH_IDS || " $KBENCH_IDS " == *" $id "* ]] || continue
        if is_todo "$env"; then printf '%s\t%s\t%s\t%s\n' "$id" "-" "$spec" "not written" >> "$OUT/kbench.tsv"; continue; fi
        if [[ $spec == none ]]; then printf '%s\t%s\t%s\t%s\n' "$id" "$env" "$spec" "no kernel bench" >> "$OUT/kbench.tsv"; continue; fi
        say "$id: $env ($spec)"
        kernel_check "$id" "$env" "$spec"
        printf '%s\t%s\t%s\t%s\n' "$id" "$env" "$spec" "$KRES" >> "$OUT/kbench.tsv"
        [[ $KRES == DIFFERS && $STOP_ON_MISMATCH == 1 ]] && die "$id: kernel checksum differs (STOP_ON_MISMATCH=1)"
        $REPORT kbench "$OUT" > /dev/null 2>&1 || true
    done
    $REPORT kbench "$OUT" >> "$LOG" 2>&1 || true
    say "kbench done: see $OUT/kbench.md"
}

# regs: read-only. Finds q4g_kernels' library in a plugin home, takes the gfx1201 code objects out of its offload
# bundles (in Python; a zstd bundle this machine can't open goes to the SDK image's clang-offload-bundler, run with
# no devices and no network), and reads each kernel's resource counts from its metadata note.
regs_lib() { find "$1" \( -name 'libq4g_kernels*.so*' -o -name 'q4g_kernels*.so*' \) -type f 2>/dev/null | sort | head -1; }
regs_side() {  # regs_side NAME HOME: OUT/regs/NAME.json
    local nm=$1 home=$2 so d rc=0
    so=$(regs_lib "$home"); [[ -n $so ]] || die "regs: no q4g_kernels library under $home"
    d=$OUT/regs/$nm; mkdir -p "$d"
    say "regs: $nm: $so"
    $REPORT regs-extract "$so" "$d" >> "$LOG" 2>&1 || rc=$?
    if ((rc == 3)); then
        podman image exists "$SDK_IMAGE" 2>/dev/null || die "regs: $so has zstd bundles and neither python3's compression.zstd, zstd nor $SDK_IMAGE is here"
        say "regs: $nm: opening compressed bundles in $SDK_IMAGE (no devices, no network)"
        timeout -k 10 300 podman run --rm --network none --name "$REGS_NAME" --memory 2g -v "$(abs "$d"):/w" "$SDK_IMAGE" sh -ec '
            B=/opt/rocm/llvm/bin/clang-offload-bundler; [ -x $B ] || B=$(command -v clang-offload-bundler)
            for f in /w/need-*.bin; do n=${f##*/need-}; n=${n%.bin}
                for id in $($B --list --type=o --input=$f); do case $id in *gfx1201*)
                    $B --unbundle --type=o --input=$f --targets=$id --output=/w/co-$n.elf;; esac; done
            done' >> "$LOG" 2>&1 || die "regs: the SDK image could not open the bundles of $so (see $LOG)"
        rc=0
    fi
    ((rc == 0)) || die "regs: no gfx1201 code object in $so (see $LOG)"
    $REPORT regs-read "$d" "$OUT/regs/$nm.json" >> "$LOG" 2>&1 || die "regs: no kernel metadata in $d (see $LOG)"
    say "regs: $nm: $(tail -1 "$LOG")"
}
regs() {
    local old=none
    [[ -d $NEW_HOME ]] || die "regs: no build at $NEW_HOME; it reads a build, it never makes one (run kbench or yolo first)"
    regs_side new "$NEW_HOME"
    if [[ -n $REGS_OLD_HOME && -d $REGS_OLD_HOME ]]; then regs_side old "$REGS_OLD_HOME"; old=$OUT/regs/old.json
    else say "regs: no old build at '${REGS_OLD_HOME}', the comparison column stays empty"; fi
    $REPORT regs-table "$OUT/regs/new.json" "$old" "$OUT/regs.md" >> "$LOG" 2>&1 || die "regs: table failed (see $LOG)"
    say "regs done: see $OUT/regs.md"
}

plan_out() {
    echo "The sitting, in order (host-runs.md S), from $REPO:"
    echo " 0. model sha256 (also again at the end, even after a stop)"
    echo " 1. build ${COMMIT:-$BRANCH} once: worktree ${WT:-build/g9/src-COMMIT}, $BUILD_CMD, home copied to ${NEW_HOME}"
    echo " -. before the first timed round: one throwaway round (PRIME=$PRIME), and the model hash reads with O_DIRECT"
    echo " 2. H0 at depth 1 from REF_HOME=${REF_HOME:-?} unless ${REF_DIR:-build/ref/g9-d1-...} exists: $ROUNDS rounds of sweep + mtp_bench, rounds must match"
    echo " 3. all switches off: must match H0, no prompt more than $NOISE_PCT % below 90.0/81.0/87.1/77.4"
    echo " 4. kernel checks, off then on, $ROUNDS rounds, M=1 and M=2: checksums must match"
    echo " 5. one switch at a time ($ROUNDS rounds each, a fresh server each round: $RESTART_EACH_ROUND), cmp against H0"
    echo " 6. stacked: every switch that matched and was proven faster, however small (kernel bench beyond its spread, ms a step not slower; best form a family)"
    echo " 7. drafter: ${DRAFTER_MODEL:-skipped, DRAFTER_MODEL not set}"
    echo " 8. last and optional (RUN_LATE=$RUN_LATE): each switch with its own config copy, e.g. B12; never stacked"
    echo "Switches:"
    local i
    for i in "${!SW_ID[@]}"; do printf '  %-12s %-24s %s\n' "${SW_ID[$i]}" "${SW_ENV[$i]}" "${SW_KERN[$i]}"; done
}

# ---- main ----------------------------------------------------------------------------------------
MODE=${1:-}
case $MODE in
    check|plan|run|ref|yolo|kbench|regs) ;;
    report) [[ -n ${2:-} ]] || { echo "usage: $0 report OUTDIR"; exit 64; }
            if [[ -e $2/kbench.tsv ]]; then $REPORT kbench "$2"; else $REPORT table "$2"; fi; exit ;;
    *) sed -n '2,29p' "${BASH_SOURCE[0]}"; exit 64 ;;
esac
read_switches
cd "$REPO"
settle_paths
[[ $MODE == plan ]] && { plan_out; exit 0; }
if [[ $MODE == regs ]]; then   # read-only: no card, image or port checks, so it can run beside a served run
    [[ -n $COMMIT ]] || { echo "regs: set BRANCH to the built commit (BRANCH=6d6a9b2 reads build/g9/home-6d6a9b29c0f7)"; exit 64; }
else
    preflight "$MODE"
fi
[[ $MODE == check ]] && exit 0

mkdir -p "$OUT"
OUT_ABS=$(cd "$OUT" && pwd)
LOG=$OUT/sitting.log
: > "$OUT/summary.txt"
printf 'branch %s = %s\nref %s\nconfig %s\nbase env %s\nrounds %s\ncompare %s\n' \
    "$BRANCH" "$COMMIT" "$REF_HOME" "$CONFIG" "$BASE_ENV" "$ROUNDS" "$COMPARE" >> "$OUT/summary.txt"
trap cleanup EXIT
trap 'die "interrupted"' INT TERM
if [[ $MODE == ref ]]; then
    say "G9 reference only: $REF_HOME at depth 1, output in $OUT"
    ref_exists && die "a reference already exists in $REF_DIR; move it aside to record again"
    sha_start
    h0_step
    if [[ -e $OUT/h0-ref/toks.json ]]; then
        sg=$($REPORT speedgate "$OUT/h0-ref/toks.json" /dev/null "$NOISE_PCT" 2>&1 || true)
        say "reference speed against 90.0 / 81.0 / 87.1 / 77.4 (for reading; no gate in ref mode):"; say "$sg"
        say "$($REPORT spread "$OUT/h0-ref/toks.json" "$SPREAD_PCT")"
        echo "$sg" >> "$OUT/summary.txt"
        grep -qE '^(code|prose|tool): not measured' <<< "$sg" \
            && say "WARNING: tok/s not parsed from the sweep output; set TOKS_RE before run (see RUN.md)"
    fi
    say "reference done"
    exit 0
fi
if [[ $MODE == regs ]]; then
    say "G9 registers and occupancy: build ${COMMIT:0:12} ($NEW_HOME), output in $OUT"
    regs; exit 0
fi
if [[ $MODE == kbench ]]; then
    say "G9 kernel benches only: branch ${COMMIT:0:12}, output in $OUT"
    kbench; exit 0
fi
if [[ $MODE == yolo ]]; then
    say "G9 yolo: branch ${COMMIT:0:12}, every switch on at once, output in $OUT"
    yolo; exit 0
fi
say "G9 sitting: branch ${COMMIT:0:12}, output in $OUT"
sitting
