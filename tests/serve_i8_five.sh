#!/bin/bash
# tests/serve_i8_five.sh: serve the five-format int8 build (iq2_s, iq4_nl, iq3_s, q2_0, iq3_xxs experts; 1-2 token steps) with MTP depth 1.
# build/serve-i8-5 is a copy of build/cmake-i8 (commit 8f27c37, -DQ4G_I8, no ALLM cap lift). Back to four formats: tests/serve_i8.sh
here=$(cd "$(dirname "$0")/.." && pwd)
export Q4G_HOME=$here/build/serve-i8-5/radiance_home Q4G_ENV="-e Q4G_I8=1 ${Q4G_ENV_EXTRA:-}"
exec "$here/tests/start_server.sh" "${1:-$here/serve/coder-mtp.yaml}"
