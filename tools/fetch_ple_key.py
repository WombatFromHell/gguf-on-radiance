#!/usr/bin/env python3
"""Fetch the n-gram key projection (ple_key) as bf16, 52 MB, for Flash-Next's Q2_0 build.

  python3 tools/fetch_ple_key.py MODELDIR

`blk.1.ple_key.weight` turns the n-gram table's rows into keys. Q2_0 is the only build whose GGUF has it quantised (q2_0,
7 MB); the IQ2_XS, IQ3_XXS and IQ3_S ones hold the same bf16 bytes. This takes them out of the IQ2_XS GGUF and writes
MODELDIR/ple_key-bf16.bin, which tools/pack.sh puts in the pack instead of the quantised one. The revision, the byte range and
its checksum are fixed below."""
import hashlib
import os
import sys
import urllib.request

URL = ("https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/"
       "IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf")
START, LENGTH = 2255664288, 52428800
SHA256 = "f431e2b51311b4bbea97ea0e02b6c35944033490dd5dc76bb5cc5b594f7af7de"


def main():
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    out = os.path.join(sys.argv[1], "ple_key-bf16.bin")
    if os.path.exists(out):
        sys.exit(f"{out} exists; move it aside first")
    request = urllib.request.Request(URL, headers={"Range": f"bytes={START}-{START + LENGTH - 1}",
                                                   "User-Agent": "gguf-on-radiance"})
    with urllib.request.urlopen(request, timeout=120) as reply:
        if reply.status != 206:
            sys.exit(f"fetch: not a byte range (HTTP {reply.status})")
        data = reply.read(LENGTH + 1)
    got = hashlib.sha256(data).hexdigest()
    if got != SHA256:
        sys.exit(f"fetch: {len(data)} bytes with sha256 {got}, expected {SHA256}")
    with open(out + ".part", "wb") as f:
        f.write(data)
    os.rename(out + ".part", out)
    print(f"{out}: checksum ok")


if __name__ == "__main__":
    main()
