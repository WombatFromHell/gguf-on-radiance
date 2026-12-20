#!/bin/bash
# tools/serve_default.sh [coder | flash-next[-BUILD]] [--bg | --check]: serve a model's default config on the served build, with
# the switches in serve/coder-default.env. Listens on 127.0.0.1:5810; nothing else may use the card.
#
#   coder        (default) Flash-Next Coder, serve/coder-default.yaml: two requests at once, 262,144 tokens of context each
#   flash-next   Flash-Next, serve/flash-next-iq3s.yaml: one request at a time, 262,144 tokens, a 40 GB machine
#   flash-next-q2_0, flash-next-iq2_xs, flash-next-iq3_xxs
#                Flash-Next's smaller builds, serve/flash-next-BUILD.yaml: the same with a smaller host pool
#
#   (no option)  foreground; stop with Ctrl-C or `podman stop q4g-serve`
#   --bg         background: log in build/serve-default.log, returns once /health answers (up to 6 minutes)
#   --check      the engine's own check of the config and model, then exits
#
# MODEL (default: tools/pack.sh's output for that model, in build/model/) and Q4G_HOME (default
# build/release/radiance_home, made by tools/build.sh) pick another pack or build.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
case ${1:-} in
  flash-next) shift; pack=qwen3.8-flash-next-iq3_s; config=$here/serve/flash-next-iq3s.yaml
              export Q4G_MEMORY=${Q4G_MEMORY:-36g} ;;
  flash-next-q2_0|flash-next-iq2_xs|flash-next-iq3_xxs)
              b=${1#flash-next-}; shift; pack=qwen3.8-flash-next-$b; config=$here/serve/flash-next-$b.yaml
              case $b in q2_0) m=22g ;; iq2_xs) m=24g ;; *) m=31g ;; esac; export Q4G_MEMORY=${Q4G_MEMORY:-$m} ;;
  *) [ "${1:-}" != coder ] || shift; pack=qwen3.8-flash-next-coder-iq1_m; config=$here/serve/coder-default.yaml ;;
esac
model=${MODEL:-$here/build/model/$pack.rad}
config=${CONFIG:-$config}
export Q4G_HOME=$(realpath "${Q4G_HOME:-$here/build/release/radiance_home}")
export Q4G_ENV="--env-file $here/serve/coder-default.env ${Q4G_ENV:-}"
[ -f "$model" ] || { echo "no pack at $model (tools/pack.sh)"; exit 1; }
[ -d "$Q4G_HOME" ] || { echo "no build at $Q4G_HOME (tools/build.sh)"; exit 1; }
case ${1:-} in
  --print) echo "$(realpath "$model") $config $pack"; exit 0 ;;     # what would be served, for tools/measure.sh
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
  *) echo "usage: tools/serve_default.sh [coder | flash-next[-q2_0 | -iq2_xs | -iq3_xxs]] [--bg | --check]"; exit 1 ;;
esac
