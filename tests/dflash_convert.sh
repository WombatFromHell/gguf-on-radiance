#!/bin/bash
# tests/dflash_convert.sh: add a DFlash2 drafter to the Coder's .rad, IN PLACE (the file grows by about 0.9 GB).
#
#   tests/dflash_convert.sh WORKDIR SHARD1.gguf DRAFTER.gguf MODEL.rad
#
# WORKDIR must hold skel/ (tests/../tools/convert.sh makes it). Needs a built tree (build/cmake), the stub rows
# (tests/build_stubs.sh) and numpy in the user site. What it does, in order:
#   1 drafter GGUF -> Hugging Face layout (tools/dflash_gguf.py): config.json + bf16 model.safetensors;
#   2 the target's output.weight as a bf16 lm_head.weight shard (tools/lm_head_shard.py) -- the 2-bit draft head is
#     quantised from it, and the skeleton only has a stub;
#   3 skel-df/: symlinks to skel/* plus that shard and a model.safetensors.index.json that names both files (without
#     the index the second shard is not seen);
#   4 recipe = tools/dflash_df2.rules (the stock df2 quantiser rules: int8 fwht128 linears, 2-bit head) + skel/recipe.txt;
#   5 rad-convert --reuse MODEL.rad --in-place --max-spec 7 --draft-model: the weights stay, the drafter is appended and
#     the header at the start of the file is rewritten. --max-spec 7 is required: the block must be a power of two.
# DRY=1 stops before the conversion. BEFORE: keep `head -c 256 MODEL.rad > before.first256` and `stat -c %s MODEL.rad`. UNDO: truncate -s <old length> MODEL.rad
# and dd the saved 256 bytes back (conv=notrunc). While the drafter is in the file it REPLACES the MTP head for every
# config that reads it, and the server needs `Q4G_GGML_ROWS=1`, which publishes the plain embed_lookup
# rows (q4g_embed_plain_*); without it the plugin publishes no row on that op and an older build stops
# at startup with "embed_lookup ... does not read 'token_embd.weight'".
# Serve with serve/coder-dflash2-3.yaml or -7.yaml. Measured: slower than MTP depth 1 (README, "DFlash2 drafter").
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(realpath "$1"); gguf=$(realpath "$2"); dr=$(realpath "$3"); rad=$(realpath "$4")
[ -d "$work/skel" ] || { echo "no $work/skel: run tools/convert.sh first"; exit 1; }
sp=$(python3 -c 'import site;print(site.getusersitepackages())')
py() { python3 -I -c "import sys,runpy; sys.path.append('$sp'); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" "$@"; }
mkdir -p "$here/build/dflash-hf" "$work/skel-df"
py "$here/tools/dflash_gguf.py" "$dr" "$here/build/dflash-hf"
py "$here/tools/lm_head_shard.py" "$gguf" "$work/skel-df/lm_head.safetensors"
for f in "$work"/skel/*; do ln -sf "$f" "$work/skel-df/$(basename "$f")"; done
python3 -I - "$work" <<'PY'
import json, sys
w = sys.argv[1]; idx = json.load(open(w + "/skel/model.safetensors.index.json")) if __import__("os").path.exists(w + "/skel/model.safetensors.index.json") else None
import struct
if idx is None:
    f = open(w + "/skel/model.safetensors", "rb"); n = struct.unpack("<Q", f.read(8))[0]
    names = [k for k in json.loads(f.read(n)) if k != "__metadata__"]
    idx = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in names}}
idx["weight_map"]["lm_head.weight"] = "lm_head.safetensors"
json.dump(idx, open(w + "/skel-df/model.safetensors.index.json", "w"))
PY
cat "$here/tools/dflash_df2.rules" "$work/skel/recipe.txt" > "$work/dflash-recipe.txt"
[ -n "${DRY:-}" ] && { echo "DRY: inputs ready in $work (recipe $work/dflash-recipe.txt); not converting"; exit 0; }
podman run --rm --network none --memory 24g --name q4g-dfconv --entrypoint /opt/radiance/bin/rad-convert \
    -v "$work:/w" -v "$here/build:/b:ro" -v "$here/build/dflash-hf:/d:ro" -v "$(dirname "$gguf"):/m:ro" -v "$(dirname "$rad"):/o" \
    -e RADIANCE_HOME=/b/cmake/radiance_home:/b/stub_home:/opt/radiance/share/radiance \
    docker.io/stilldeadcode/radiance:2.10.1 /w/skel-df --recipe /w/dflash-recipe.txt --cpu --max-spec 7 --draft-model /d \
    --reuse "/o/$(basename "$rad")" --in-place -o "/o/$(basename "$rad")" > "$work/dflash-convert.log" 2>&1
echo "rc=$? (log: $work/dflash-convert.log)"
