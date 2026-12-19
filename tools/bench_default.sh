#!/bin/bash
# tools/bench_default.sh [RUN_NAME]: one BetterBench run, no concurrency phase, against the default served
# config (tools/serve_default.sh), with the raw results and the charted report saved in benchmark/RUN_NAME/.
#
#   RUN_NAME   folder under benchmark/ (default: default-YYYYMMDD); refused if it already holds results
#   QUICK=1    betterbench --quick (5 passes) instead of the full 20; a quick run is too thin to publish
#   KEEP=1     leave the server running afterwards (default: stopped)
#   BETTERBENCH=PATH   if betterbench isn't on PATH
#
# Takes the card for the whole run (about an hour for a full run). Starts and stops only q4g-serve.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
bb=${BETTERBENCH:-betterbench}
name=${1:-default-$(date +%Y%m%d)}
dir=$here/benchmark/$name
die() { echo "bench: $*" >&2; exit 1; }
command -v "$bb" >/dev/null || die "no betterbench on PATH (set BETTERBENCH)"
[ ! -e "$dir/results.json" ] || die "$dir already holds a run; pick another RUN_NAME"
if podman ps --format '{{.Names}}' | grep -q .; then
  podman ps --format '{{.Names}}' | sed 's/^/running container: /'
  die "a container is running (stop it first); the card must be free for the whole run"
fi
pgrep -f g9_sitting.sh >/dev/null && die "a g9_sitting.sh run is going; wait for it to stop"
mkdir -p "$dir"
commit=$(git rev-parse --short HEAD); dirty=""
git status --short --untracked-files=no | grep -q . && dirty="-dirty"
build=$(head -1 build/release/COMMIT 2>/dev/null | cut -c1-7 || echo unknown)
switches=$(grep -E '^[A-Z0-9_]+=' serve/coder-default.env | tr '\n' ' ' | sed 's/ $//')

echo "== server (default config)"
log=$here/build/serve-$name.log
SERVE_LOG=$log tools/serve_default.sh --bg || die "server did not start; see $log"
# Settle: the first prompts after a boot read low. Three short requests, untimed.
for i in 1 2 3; do
  curl -s -m 120 http://127.0.0.1:5810/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.8-flash-next-coder","messages":[{"role":"user","content":"Say hello."}],"max_tokens":32}' > /dev/null || true
done

help=$("$bb" run --help 2>&1 || true)
opts=(--no-concurrency)   # a BetterBench without the flag takes the same phases as --decode --prefill
if ! grep -q -- '--no-concurrency' <<< "$help" && grep -q -- '--decode' <<< "$help"; then opts=(--decode --prefill); fi
[ "${QUICK:-0}" = 1 ] && opts+=(--quick)
phase=full-no-concurrency; [ "${QUICK:-0}" = 1 ] && phase=quick-no-concurrency
has_out=0; grep -q -- '--out' <<< "$help" && has_out=1
[ $has_out = 1 ] && opts+=(--out "$dir/results.json")
echo "== betterbench run ${opts[*]}"
BETTERBENCH_NO_UPDATE_CHECK=1 "$bb" run --endpoint http://127.0.0.1:5810/v1 --model qwen3.8-flash-next-coder \
  --name "flashnext-coder-$name" "${opts[@]}" \
  --note engine=radiance --note engine_version=2.10.1 --note quant=iq1_m --note kv=i8 --note spec=mtp1-coupled --note draft_coupling=on \
  --note tp=1 --note seqs=2 --note ctx=262144 --note vision=ram --note chain=forced --note phase=$phase \
  --note "switches=$(echo "$switches" | sed 's/=1//g; s/ /,/g')" \
  --note patch=qwen4exp_gguf,q4g_kernels,ggufimport,wmma,i8,iq3xxs-i8,chain \
  --note plugins_commit=$commit$dirty --note build_commit=$build \
  2>&1 | tee "$dir/betterbench.log"
st=${PIPESTATUS[0]}
if [ $has_out = 0 ]; then   # older betterbench: copy the newest run folder of this name
  src=$(ls -td "${BETTERBENCH_HOME:-$HOME/.betterbench}"/runs/*-"flashnext-coder-$name"* 2>/dev/null | head -1)
  [ -n "$src" ] && cp "$src"/results.json "$src"/results.html "$dir"/
fi

{ echo "run: $name"; echo "date: $(date -Iseconds)"; echo "repo commit: $commit$dirty"; echo "build commit: $build"
  echo "config: serve/coder-default.yaml"; echo "switches: $switches"; echo "betterbench: $("$bb" --version 2>/dev/null || echo ?)"
  echo "options: ${opts[*]}"; echo "exit: $st"; } > "$dir/run.txt"
cp serve/coder-default.yaml serve/coder-default.env "$dir"/
grep -i -E "vision|placement|chain|host.pool|error|warn" "$log" > "$dir/serve-notes.txt" || true
[ -f "$dir/results.json" ] && "$bb" report "$dir/results.json" > "$dir/summary.md" 2>/dev/null || true
[ "${KEEP:-0}" = 1 ] || podman stop -t 10 q4g-serve > /dev/null 2>&1 || true
[ -f "$dir/results.json" ] || die "no results.json in $dir (exit $st); see $dir/betterbench.log"
echo "saved in benchmark/$name: results.json, results.html, summary.md, run.txt, serve-notes.txt (full serve log: $log)"
