#!/usr/bin/env python3
"""Fetch only the MTP head's tensors (names starting `mtp.`) of a safetensors checkpoint, by HTTP
range reads, into one local safetensors file. Standard library only.

    python3 -I mtp_fetch.py --repo Qwen/Qwen3.8-Flash-Next OUT.safetensors
    python3 -I mtp_fetch.py --repo Qwen/Qwen3.8-Flash-Next --list          # names, dtypes, sizes; no download
    python3 -I mtp_fetch.py --dir /path/to/checkpoint OUT.safetensors      # shards already on disk

The checkpoint's index (model.safetensors.index.json) names the shard of every tensor; each shard's
header is read with two small range requests, then each wanted tensor's bytes with one more. Nothing
else of the 100+ GB checkpoint is downloaded. HF_TOKEN in the environment is sent if set (a gated
repository). Bytes are copied as stored: no dtype change, no renaming.

--prefix PFX (repeatable) selects other tensors; --base-url points at another server (the cloud test
uses a local one). The output is written to OUT.part and renamed when every tensor's length checks."""
import argparse
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request

DT = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8,
      "F8_E4M3": 1, "F8_E5M2": 1, "BOOL": 1}


class Source:
    """A checkpoint read by range: a Hub repository over HTTPS, or a local directory."""

    def __init__(self, repo=None, rev="main", base="https://huggingface.co", folder=None):
        self.repo, self.rev, self.base, self.folder = repo, rev, base.rstrip("/"), folder
        self.token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    def url(self, name):
        return f"{self.base}/{self.repo}/resolve/{self.rev}/{name}"

    def read(self, name, start=None, length=None):
        if self.folder:
            with open(os.path.join(self.folder, name), "rb") as f:
                if start is None:
                    return f.read()
                f.seek(start)
                data = f.read(length)
            if len(data) != length:
                raise IOError(f"{name}: short read at {start}")
            return data
        headers = {"User-Agent": "mtp-fetch/1"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if start is not None:
            headers["Range"] = f"bytes={start}-{start + length - 1}"
        last = None
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url(name), headers=headers)
                with urllib.request.urlopen(req, timeout=120) as r:
                    if start is not None and r.status != 206:
                        raise IOError(f"{name}: the server ignored the range (HTTP {r.status})")
                    data = r.read()
                if start is not None and len(data) != length:
                    raise IOError(f"{name}: {len(data)} bytes at {start}, wanted {length}")
                return data
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404):
                    raise SystemExit(f"{self.url(name)}: HTTP {e.code}"
                                     + (" (gated or private: set HF_TOKEN)" if e.code in (401, 403) else ""))
                last = e
            except (urllib.error.URLError, IOError, TimeoutError) as e:
                last = e
            time.sleep(2 ** attempt)
        raise SystemExit(f"{self.url(name)}: {last}")

    def read_to(self, name, start, length, out, chunk=64 << 20):
        """Stream one byte range into an open file, in chunks (the experts run to GBs)."""
        done = 0
        while done < length:
            n = min(chunk, length - done)
            out.write(self.read(name, start + done, n))
            done += n


def shard_map(src):
    """{tensor: shard file}: from the index, or the single model.safetensors."""
    try:
        idx = json.loads(src.read("model.safetensors.index.json"))
        return idx["weight_map"]
    except (SystemExit, FileNotFoundError) as e:
        if "404" not in str(e) and not isinstance(e, FileNotFoundError):
            raise
    return None


def header(src, shard):
    n = struct.unpack("<Q", src.read(shard, 0, 8))[0]
    if n > 100 << 20:
        raise SystemExit(f"{shard}: header of {n} bytes, not a safetensors file")
    return 8 + n, json.loads(src.read(shard, 8, n))


def wanted(src, prefixes):
    """[(name, shard, dtype, shape, absolute start, length)] in name order."""
    wm = shard_map(src)
    shards = sorted({s for k, s in wm.items() if k.startswith(prefixes)}) if wm else ["model.safetensors"]
    out = []
    for shard in shards:
        base, hdr = header(src, shard)
        for name, t in hdr.items():
            if name == "__metadata__" or not name.startswith(prefixes):
                continue
            a, b = t["data_offsets"]
            n = DT.get(t["dtype"], 0)
            for d in t["shape"]:
                n *= d
            if n != b - a:
                raise SystemExit(f"{shard}: {name} is {b - a} bytes, {t['dtype']} {t['shape']} needs {n}")
            out.append((name, shard, t["dtype"], t["shape"], base + a, b - a))
    if not out:
        raise SystemExit(f"no tensor starts with {' or '.join(prefixes)}")
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--repo", help="Hub repository, e.g. Qwen/Qwen3.8-Flash-Next")
    g.add_argument("--dir", help="a local checkpoint directory instead")
    ap.add_argument("--rev", default="main")
    ap.add_argument("--base-url", default="https://huggingface.co")
    ap.add_argument("--prefix", action="append", help="tensor name prefix (default mtp.)")
    ap.add_argument("--list", action="store_true", help="print what would be fetched and stop")
    ap.add_argument("out", nargs="?")
    a = ap.parse_args()
    prefixes = tuple(a.prefix or ["mtp."])
    src = Source(a.repo, a.rev, a.base_url, a.dir)
    items = wanted(src, prefixes)
    total = sum(t[5] for t in items)
    if a.list or not a.out:
        for name, shard, dt, shape, _, n in items:
            print(f"{name}\t{dt}\t{'x'.join(map(str, shape))}\t{n}\t{shard}")
        print(f"# {len(items)} tensors, {total / 2**30:.2f} GiB", file=sys.stderr)
        return
    hdr, off = {}, 0
    for name, _, dt, shape, _, n in items:
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    hdr["__metadata__"] = {"format": "pt", "source": a.repo or os.path.abspath(a.dir),
                           "revision": a.rev}
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    part = a.out + ".part"
    t0, done = time.time(), 0
    with open(part, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for name, shard, _, _, start, n in items:
            src.read_to(shard, start, n, f)
            done += n
            print(f"\r{done / 2**30:7.2f} / {total / 2**30:.2f} GiB  {name[:60]:60s}", end="", flush=True)
    print(f"\n{len(items)} tensors, {total / 2**30:.2f} GiB in {time.time() - t0:.0f}s")
    if os.path.getsize(part) != 8 + len(h) + total:
        raise SystemExit(f"{part}: wrong length")
    os.replace(part, a.out)


if __name__ == "__main__":
    main()
