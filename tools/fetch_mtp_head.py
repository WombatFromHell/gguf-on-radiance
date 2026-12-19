#!/usr/bin/env python3
"""Fetch only the MTP draft head of StillDeadcode's Flash-Next IQR-V4 container, about 1.6 GB of its 122.

  python3 tools/fetch_mtp_head.py DONOR.rad [--url URL]

The result is a sparse file: the container's header and tables, the head's weights, and holes where everything else
was. It has the container's full length (122 GB in `ls -l`, about 1.6 GB in `du`), so every offset in its tables still
holds, and `tools/pack.sh MODELDIR DONOR.rad` takes it as the donor. It is of no other use: the model itself is not in
it. Copy it with `cp --sparse=always` or `rsync -S`, or the holes become real zeros.

The revision, the byte ranges and their checksums are fixed below. --url reads a mirror of the same file."""
import argparse
import hashlib
import os
import sys
import urllib.request

URL = ("https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4/resolve/"
       "679c943216e5a33da5f458b5da378586219e874b/qwen3.8-next-flash-iqr-v4.rad")
SIZE = 121678372864
RANGES = [  # (first byte, length, sha256)
    (0, 20971520, "df1f02327a4d331f95b05defb2a65665a26d62d5b1b8ceb93e97d563613c4288"),                  # header, strings, directory, planes, encodings, vocabulary
    (51917094912, 29360128, "3b1ed1f985347e855046295fb4ffac7bdc29b3c25f6c579620449ecc46d5e68e"),        # part of the head lies among the trunk's weights
    (119336337408, 1526726656, "64c98b211586d139ca50a65b1125dddc554ce3dfd838afa018249b5fba1d6050"),     # the rest: the block, its experts, the 2-bit draft head
]
CHUNK = 8 << 20


def fetch(url, out, start, length):
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}",
                                                   "User-Agent": "gguf-on-radiance"})
    digest, done = hashlib.sha256(), 0
    with urllib.request.urlopen(request, timeout=120) as reply:
        total = reply.headers.get("Content-Range", "").rpartition("/")[2]
        if reply.status != 206 or total != str(SIZE):
            raise SystemExit(f"fetch: {url}: not a byte range of the expected file (HTTP {reply.status}, {total})")
        out.seek(start)
        while done < length:
            data = reply.read(min(CHUNK, length - done))
            if not data:
                raise SystemExit(f"fetch: the connection closed after {done} of {length} bytes; run it again")
            out.write(data)
            digest.update(data)
            done += len(data)
            print(f"\r  {start}: {done / 1e6:.0f} of {length / 1e6:.0f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", metavar="DONOR.rad")
    ap.add_argument("--url", default=URL, help="another copy of the same file")
    args = ap.parse_args()
    if os.path.exists(args.out):
        ap.error(f"{args.out} exists; move it aside first")
    part = args.out + ".part"
    with open(part, "wb") as out:
        out.truncate(SIZE)
        for start, length, want in RANGES:
            got = fetch(args.url, out, start, length)
            if got != want:
                raise SystemExit(f"fetch: bytes {start}+{length}: sha256 {got}, expected {want}")
    os.rename(part, args.out)
    print(f"{args.out}: {os.stat(args.out).st_blocks * 512 / 1e9:.2f} GB on disk")


if __name__ == "__main__":
    main()
