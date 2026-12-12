#!/bin/bash
# tests/serve_i8.sh: serve the int8 decode build (iq2_s, iq4_nl, iq3_s, q2_0 experts) with MTP depth 1.
# Switch back to the exact build: tests/start_server.sh serve/coder-mtp.yaml   (no Q4G_HOME / Q4G_ENV set)
# build/serve-i8 is a copy of build/cmake-i8 (compiled with -DQ4G_I8 at 3b92f7a); build/fallback/radiance_home-exact-12e0846 is the exact build.
here=$(cd "$(dirname "$0")/.." && pwd)
export Q4G_HOME=$here/build/serve-i8/radiance_home Q4G_ENV="-e Q4G_I8=1 ${Q4G_ENV_EXTRA:-}"
exec "$here/tests/start_server.sh" "${1:-$here/serve/coder-mtp.yaml}"
