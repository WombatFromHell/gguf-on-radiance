#!/usr/bin/env python3
"""Build a small GGUF of real tensors from a large remote one, with HTTP range requests.

Takes the header, then for every (tensor family, type) pair the first layer that has it. Routed
expert stacks are cut to their first few experts and the vocabulary tables to their first rows;
everything else is whole. Only tensors in the given file are used."""
import argparse
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import gguflib  # noqa: E402


def fetch(url, start, length):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}",
                                               "User-Agent": "gguf-range-client"})
    with urllib.request.urlopen(req, timeout=300) as r:
        if r.status != 206:
            raise RuntimeError(f"server ignored the range request (HTTP {r.status})")
        data = r.read(length + 1)
    if len(data) != length:
        raise RuntimeError(f"asked for {length} bytes, got {len(data)}")
    return data


def header(url):
    size = 8 << 20
    while size <= 256 << 20:
        try:
            return gguflib.Header(fetch(url, 0, size))
        except gguflib.Truncated:
            size *= 2
    raise RuntimeError("header larger than 256 MiB")


def select(h):
    """name -> leading entries of the slowest dimension to keep (None: all)."""
    picked, seen = {}, set()
    layered = {}
    for t in h.tensors.values():
        m = re.match(r"^blk\.(\d+)\.(.+)$", t.name)
        if m:
            layered.setdefault(int(m.group(1)), {})[m.group(2)] = t
        else:
            rows = 256 if t.name in ("token_embd.weight", "output.weight") else None
            picked[t.name] = rows
    for layer in sorted(layered):
        for leaf, t in layered[layer].items():
            if (leaf, t.type) not in seen:
                seen.add((leaf, t.type))
                picked[t.name] = 8 if leaf.endswith("_exps.weight") else None
    # an expert stack comes with its partner (gate/up), and layer 0 comes whole
    for name in list(picked):
        for a, b in (("gate_exps", "up_exps"), ("up_exps", "gate_exps")):
            other = name.replace(a, b)
            if other != name and other in h.tensors:
                picked[other] = picked[name]
    for t in layered.get(0, {}).values():
        picked.setdefault(t.name, 8 if t.name.endswith("_exps.weight") else None)
    return picked


def shell(urls, out, max_bytes):
    """Every tensor of every shard in one file: float data fetched, block tensors left as holes.
    It has the full model's names, shapes, types and metadata, for planning a conversion."""
    plan, total, kv, align = [], 0, None, 32
    for url in urls:
        h = header(url)
        if kv is None:
            kv, align = [r for k, r in zip(h.kv, h.kv_raw) if not k.startswith("split.")], h.alignment
        for t in h.tensors.values():
            data = None
            if t.type in gguflib.FLOAT_TYPES:
                data = (lambda u=url, o=h.data_start + t.offset, s=t.nbytes: fetch(u, o, s))
                total += t.nbytes
            plan.append((t.name, t.ne, t.type, data))
    print(f"{len(plan)} tensors, {total / 1e6:.0f} MB of float data to fetch", flush=True)
    if total > max_bytes:
        sys.exit("selection exceeds --max-bytes")
    gguflib.write(out, kv, plan, align)
    print("written", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url", nargs="+", help="shard URL (several only with --shell)")
    ap.add_argument("out")
    ap.add_argument("--shell", action="store_true", help="all tensors, block data as holes")
    ap.add_argument("--max-bytes", type=int, default=3 * 10**9)
    args = ap.parse_args()

    if args.shell:
        return shell(args.url, args.out, args.max_bytes)
    if len(args.url) != 1:
        sys.exit("a subset takes one URL")
    url = args.url[0]
    h = header(url)
    plan, total = [], 0
    for name, keep in select(h).items():
        t = h.tensors[name]
        ne = list(t.ne)
        if keep is not None and len(ne) > 1:
            ne[-1] = min(ne[-1], keep)
        size = gguflib.Tensor(name, ne, t.type, 0).nbytes
        plan.append((name, ne, t.type, h.data_start + t.offset, size))
        total += size
    print(f"{len(plan)} of {len(h.tensors)} tensors, {total / 1e6:.0f} MB", flush=True)
    if total > args.max_bytes:
        sys.exit("selection exceeds --max-bytes")
    gguflib.write(args.out, h.kv_raw,
                  [(n, ne, ty, (lambda o=off, s=size: fetch(url, o, s)))
                   for n, ne, ty, off, size in plan],
                  h.alignment)
    print("written", args.out)


if __name__ == "__main__":
    main()
