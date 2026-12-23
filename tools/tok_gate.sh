#!/bin/sh
# tools/tok_gate.sh SKELEDIR [-- corpus ...]
#
# skeleton.py rebuilds tokenizer.json from the GGUF's own tokenizer.ggml.* (tools/tokenizer.py),
# and nothing downstream reads it back: rad-convert turns it into the vocab section and never
# compares. rad-tokcheck does, against the reference encoder built into it, so a wrong vocab or a
# wrong pre-tokeniser fails here instead of mis-tokenising every request.
#
# The source GGUF cannot be the reference: rad-tokcheck reads a .gguf through the whole-file reader,
# which refuses the tqk6/tqk7 expert dtype (146) this fork packs. The built-in reference encoder is
# what is left, and it is the one Radiance's own tokenizer.json files are checked against.
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
skel=$1; shift
[ -f "$skel/tokenizer.json" ] || { echo "tok: no $skel/tokenizer.json" >&2; exit 1; }

sdk=$(ls -d /nix/store/*-radiance-sdk-2.12.0 2>/dev/null | head -1)
tok=${RAD_TOKCHECK:-${sdk:+$sdk/bin/rad-tokcheck}}
[ -n "$tok" ] && [ -x "$tok" ] || { echo "tok: no rad-tokcheck (set RAD_TOKCHECK); skipped" >&2; exit 0; }

# A corpus of the shapes that break a vocab: code, prose, and characters outside latin-1.
corpus=${*:-$here/tests/fixtures/tokcorpus.txt}
[ -f "$corpus" ] || { echo "tok: no corpus at $corpus" >&2; exit 1; }

echo "== tokenizer"
"$tok" --turns 0 --roundtrip "$skel/tokenizer.json" "$corpus"