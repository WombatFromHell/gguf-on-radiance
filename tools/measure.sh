#!/bin/bash
# tools/measure.sh NAME speed | kl REFDIR: the standard measurements of one pack, saved as benchmark/results/PACK.json; then
# tools/results.py redraws docs/RESULTS.md. NAME is tools/serve_default.sh's (coder, flash-next, flash-next-q2_0, ...).
# MODEL=PACK.rad and Q4G_HOME=BUILD/radiance_home as there. Every pack is measured the same way:
#   speed  the served config with two requests of 128K each (one 256K-token int8 KV pool). BetterBench with
#          benchmark/release/config.json: 20 passes a category, 1 and 2 requests at once, prefill 2K-64K. A quick pass runs
#          first and is thrown away: it brings the n-gram rows of the prompts into RAM, as a pack on an SSD would have them.
#   kl     Radiance's kld-ref against a bf16 recording (REFDIR: kld.json, tokens.i32, top.bin, rows.f32, gen.u8), with a bf16
#          KV cache, deterministic, no drafts. It reads documents as prompts, so it doesn't see the int8 decode kernels.
# Nothing else may be using the card. BETTERBENCH names the program.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
name=${1:?usage: tools/measure.sh NAME speed | kl REFDIR}; what=${2:?speed or kl}
read -r model config pack < <(tools/serve_default.sh "$name" --print)
[ -f "$model" ] || { echo "no pack at $model"; exit 1; }
out=$here/build/measure/$pack; mkdir -p "$out" benchmark/results build/cache/kld
python3 -I tools/results.py config "$what" "$config" > "$out/$what.yaml"
export MODEL=$model CONFIG=$out/$what.yaml
if [ "$what" = kl ]; then
  ref=$(realpath "${3:?REFDIR}")
  Q4G_ENV="-v $ref:/kldref:ro" tools/serve_default.sh "$name" > "$out/kl.log" 2>&1 || { grep -E "^E" "$out/kl.log"; exit 1; }
  mv build/cache/kld/out.json build/cache/kld/out.json.rows "$out/"
  python3 tools/results.py kl "$pack" "$out" "$ref"
else
  BB=${BETTERBENCH:-betterbench}; model_id=$(awk '/^models:/{getline; sub(/:.*/,""); gsub(/ /,""); print; exit}' "$CONFIG")
  trap 'podman stop -t 10 q4g-serve >/dev/null 2>&1 || true' EXIT
  SERVE_LOG=$out/serve.log tools/serve_default.sh "$name" --bg
  bb() { BETTERBENCH_NO_UPDATE_CHECK=1 "$BB" run --endpoint http://127.0.0.1:5810/v1 --model "$model_id" --config benchmark/release/config.json \
    --note engine=radiance --note engine_version=2.10.1 --note quant="${pack##*-}" --note kv=i8 --note spec=mtp1-coupled --note tp=1 \
    --note seqs=2 --note maxlen=131072 --note patch="$(tools/source_id.sh | cut -c1-12)" "$@"; }
  bb --quick --name "$pack-warm" --note phase=warm --no-html --out "$out/warm.json" > "$out/warm.log" 2>&1
  bb --name "$pack" --note phase=full --out "$out/results.json" > "$out/bench.log" 2>&1
  podman exec q4g-serve sh -c 'cat /sys/fs/cgroup/memory.stat; echo peak $(cat /sys/fs/cgroup/memory.peak)' > "$out/memory.txt"
  "$BB" report "$out/results.json" > "$out/report.md" 2>/dev/null || true
  python3 tools/results.py speed "$pack" "$out" "$model"
fi
python3 tools/results.py table
