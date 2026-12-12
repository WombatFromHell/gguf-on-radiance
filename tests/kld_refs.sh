#!/bin/bash
# tests/kld_refs.sh: the two KLD references the overnight pass scores against, 520 positions each (100 prompts plus cut points).
#   ref2  the exact build (build/cmake)                                   -- "what the model said before the int8 kernels"
#   ctl2  the five-format build with the exact decode kernel forced onto every prompt (Q4G_FORCE_DECODE=1, Q4G_I8=0)
#                                                                          -- the control: routing near-ties cost about 0.05 on their own
# Then: python3 tests/kld.py compare build/kld/ref2.multi.npy build/kld/LABEL.multi.npy. Needs RADIANCE_SRC (a Radiance v2.9.0 checkout),
# the builds of tests/build_variants.sh, and numpy. Stops only the q4g-serve container.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
export KLD_CUTS=0.3,0.4,0.5,0.6,0.7,0.8,0.9
H=$here/build/cmake-i8/radiance_home
tests/kld_run.sh ref2 "$here/build/cmake/radiance_home" serve/coder-kld.yaml > build/kld/ref2.out 2>&1
tests/kld_run.sh ctl2 "$H" serve/coder-kld.yaml "-e Q4G_FORCE_DECODE=1 -e Q4G_I8=0" > build/kld/ctl2.out 2>&1
podman stop -t 10 q4g-serve >/dev/null 2>&1 || true
