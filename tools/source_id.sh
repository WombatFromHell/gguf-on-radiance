#!/bin/bash
# tools/source_id.sh: one hash over every file the built plugins come from, so a build can be matched to a checkout by its
# sources. Docs, configs and tests don't change it. tools/build.sh records it, tools/package.sh compares it.
set -eu
cd "$(dirname "$0")/.."
find CMakeLists.txt exports.map plugins vendor tests/stub_kernels.cpp -type f ! -name '*.md' -print0 | LC_ALL=C sort -z |
  xargs -0 sha256sum | sha256sum | cut -d' ' -f1
