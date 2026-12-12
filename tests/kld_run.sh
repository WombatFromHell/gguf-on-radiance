#!/bin/bash
# tests/kld_run.sh LABEL BUILD_HOME CONFIG [PODMAN -e FLAGS...]: serve BUILD_HOME with the logits probe on, collect the
# 100-prompt distributions into build/kld/LABEL.npy. Compare with: python3 tests/kld.py compare REF.npy OTHER.npy
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
label=$1; home=$2; cfg=$3; shift 3; mkdir -p "$here/build/kld"
export Q4G_HOME=$home
export Q4G_ENV="-e RADIANCE_DUMP_BUF=logits -e RADIANCE_DUMP_BYTES=2000000 -e RADIANCE_DUMP_DIR=/cache/dump $*"
SERVE_LOG=$here/build/kld/$label.serve.log "$here/tests/start_server.sh" "$cfg" || exit 1
python3 "$here/tests/kld.py" collect "$here/build/cache/dump" "$here/build/kld/$label.npy" "${RADIANCE_SRC:?set RADIANCE_SRC to a Radiance v2.9.0 checkout}"
