#!/bin/sh
# Compare Radiance's tokenizer, on the rebuilt tokenizer.json, with llama.cpp's on the same vocabulary.
#   tests/tokenizer_check.sh WORKDIR [LLAMA_CPP_DIR]
# WORKDIR holds vocab.gguf: the model's general.* and tokenizer.* keys, no tensors, with
# general.architecture set to "llama" so an older llama.cpp opens it for the vocabulary alone.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(readlink -f "$1")
llama=${2:-${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR or pass the directory holding libggml-base.so}}
mkdir -p "$work/tok" "$work/corpus" "$work/ids"
python3 -I "$here/tools/tokenizer.py" "$work/vocab.gguf" "$work/tok"
python3 -I "$here/tests/tok_corpus.py" "$work/corpus"
cp "$here/tools/skeleton.py" "$work/corpus/large_py.txt"
cp "$work/tok/chat_template.jinja" "$work/corpus/template.txt"
podman run --rm --network none -v "$llama:/llama:ro" -v "$work:/data" -e LD_LIBRARY_PATH=/llama \
  localhost/radiance-sdk:2.10.1 sh -ec 'for f in /data/corpus/*; do
    /llama/llama-tokenize -m /data/vocab.gguf -f "$f" --ids --no-bos --no-escape --log-disable 2>/dev/null |
      tail -1 > "/data/ids/${f##*/}.list"; done'
python3 -I - "$work/ids" <<'PY'
import json, os, struct, sys
for name in os.listdir(sys.argv[1]):
    if name.endswith(".list"):
        path = os.path.join(sys.argv[1], name)
        ids = json.load(open(path))
        open(path[:-5] + ".ids", "wb").write(struct.pack(f"<{len(ids)}i", *ids))
PY
# rad-tokcheck calls its external reference "huggingface"; here those ids are llama.cpp's.
podman run --rm --network none -v "$work:/data:ro" localhost/radiance-sdk:2.10.1 sh -c \
  '/opt/radiance/bin/rad-tokcheck --hf-dir /data/ids --turns 0 --repeat 1 /data/tok/tokenizer.json /data/corpus/*'
