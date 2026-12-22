#!/usr/bin/env python3
"""Sample real TQK6/TQK7 blocks from a Gyro-S GGUF for tests/tqk_check.cpp.

Usage: tqk_sample.py <model.gguf> <out.bin> [--blocks N]
Layout: u64 n6, u64 n7, n6*26 bytes, n7*30 bytes. Blocks come from the first
two tensors of each type found in the header (16 blocks each, 32 per type).
"""
import struct
import sys

import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from gguflib import GGUF  # noqa: E402


def main():
    path, out = sys.argv[1], sys.argv[2]
    nblocks = 32
    if "--blocks" in sys.argv:
        nblocks = int(sys.argv[sys.argv.index("--blocks") + 1])
    gguf = GGUF(path)
    picks = {145: [], 146: []}
    for name, t in gguf.tensors.items():
        if t.type in picks and len(picks[t.type]) < 2:
            picks[t.type].append(t)
    data = []
    for ttype, size in ((145, 26), (146, 30)):
        blob = b""
        for t in picks[ttype]:
            with open(t.path, "rb") as f:
                f.seek(t.offset)
                blob += f.read(nblocks // 2 * size)
        assert len(blob) == nblocks * size, (ttype, len(blob))
        data.append((ttype, blob))
    with open(out, "wb") as f:
        f.write(struct.pack("<QQ", nblocks, nblocks))
        for _, blob in data:
            f.write(blob)
    print(f"sampled {nblocks} tqk6 + {nblocks} tqk7 blocks -> {out}")


if __name__ == "__main__":
    main()