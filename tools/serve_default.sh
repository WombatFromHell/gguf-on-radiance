#!/bin/bash
# tools/serve_default.sh [--bg | --check]: serve the default config (serve/coder-default.yaml: concurrency 2,
# 262,144-token context each, vision tower in host RAM, MTP depth 1) on the served build with the switches in
# serve/coder-default.env. Listens on 127.0.0.1:5810; nothing else may use the card.
#
#   (no option)  foreground; stop with Ctrl-C or `podman stop q4g-serve`
#   --bg         background: log in build/serve-default.log, returns once /health answers (up to 6 minutes)
#   --check      the engine's own check of the config and model, then exits
#
# MODEL (default build/model/qwen3.8-flash-next-coder-iq1_m.rad) and Q4G_HOME (default
# build/release/radiance_home, made by tools/build.sh) pick another pack or build.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
model=${MODEL:-$here/build/model/qwen3.8-flash-next-coder-iq1_m.rad}
export Q4G_HOME=$(realpath "${Q4G_HOME:-$here/build/release/radiance_home}")
export Q4G_ENV="--env-file $here/serve/coder-default.env ${Q4G_ENV:-}"
config=$here/serve/coder-default.yaml
[ -f "$model" ] || { echo "no pack at $model (tools/pack.sh)"; exit 1; }
[ -d "$Q4G_HOME" ] || { echo "no build at $Q4G_HOME (tools/build.sh)"; exit 1; }
case ${1:-} in
  --check) exec "$here/tools/serve.sh" "$model" "$config" --check ;;
  --bg)
    podman stop -t 10 q4g-serve >/dev/null 2>&1 || true
    if fuser /dev/kfd >/dev/null 2>&1; then echo "GPU BUSY: something else holds /dev/kfd"; exit 1; fi
    log=${SERVE_LOG:-$here/build/serve-default.log}
    setsid -f "$here/tools/serve.sh" "$model" "$config" > "$log" 2>&1
    for i in $(seq 1 180); do
      curl -sf -m 2 http://127.0.0.1:5810/health >/dev/null && { echo "ready after $((i*2)) s (log: $log)"; exit 0; }
      sleep 2
    done
    echo "NOT READY after 6 minutes; see $log"; exit 1 ;;
  "") exec "$here/tools/serve.sh" "$model" "$config" ;;
  *) echo "usage: tools/serve_default.sh [--bg | --check]"; exit 1 ;;
esac
