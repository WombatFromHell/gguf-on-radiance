#!/usr/bin/env python3
"""Check that a re-encoded copy keeps every plane it did not re-encode, byte for byte.

    python3 -I verify_planes.py OLD.rad OLD.planes NEW.rad NEW.planes --replaced GLOB [--replaced GLOB ...] [--quick]

OLD.planes and NEW.planes are `rad-info --planes '*'` of the two files (`offset bytes name` lines).
Every plane of a weight that no --replaced glob matches must be listed in NEW at the same offset with
the same length, and its bytes must be the same in both files (--quick: the first and last MiB of
each plane and 16 MiB-spaced samples, instead of all of it). Every plane of a replaced weight must
have moved (rad-convert --in-place --replace writes it past the old end). Prints PASS or FAIL."""
import argparse
import fnmatch
import sys

CHUNK = 64 << 20


def planes(path):
    out = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            parts = line.split(None, 2)
            if len(parts) != 3 or not parts[0].isdigit() or not parts[1].isdigit():
                continue
            off, size, name = int(parts[0]), int(parts[1]), parts[2].strip()
            out.setdefault(name, []).append((off, size))
    if not out:
        sys.exit(f"{path}: no `offset bytes name` lines")
    return out


def weight(plane_name):
    """A plane's weight: the name up to and including `.weight`, else the whole name."""
    i = plane_name.find(".weight")
    return plane_name[:i + 7] if i >= 0 else plane_name


def same(fa, fb, off, size, quick):
    spans = []
    if quick and size > 2 << 20:
        spans = [(off, 1 << 20), (off + size - (1 << 20), 1 << 20)]
        spans += [(p, 4096) for p in range(off + (16 << 20), off + size - (1 << 20), 16 << 20)]
    else:
        spans = [(off, size)]
    for start, n in spans:
        fa.seek(start)
        fb.seek(start)
        while n:
            k = min(n, CHUNK)
            if fa.read(k) != fb.read(k):
                return False
            n -= k
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("old_planes")
    ap.add_argument("new")
    ap.add_argument("new_planes")
    ap.add_argument("--replaced", action="append", default=[])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if not a.replaced:
        ap.error("give the --replace globs")
    old, new = planes(a.old_planes), planes(a.new_planes)
    hit = lambda n: any(fnmatch.fnmatchcase(weight(n), g) or fnmatch.fnmatchcase(n, g) for g in a.replaced)
    bad, kept, moved, nbytes = [], 0, 0, 0
    with open(a.old, "rb") as fa, open(a.new, "rb") as fb:
        for name, spans in old.items():
            if hit(name):
                if name not in new:
                    bad.append(f"{name}: replaced weight's plane missing from the copy")
                elif set(new[name]) & set(spans):
                    bad.append(f"{name}: still at its old offset (not re-written)")
                else:
                    moved += 1
                continue
            if new.get(name) != spans:
                bad.append(f"{name}: {spans} -> {new.get(name)}")
                continue
            for off, size in spans:
                if not same(fa, fb, off, size, a.quick):
                    bad.append(f"{name}: bytes differ at {off}")
                    break
                nbytes += size
            kept += 1
    for name in new:
        if name not in old:
            bad.append(f"{name}: a plane the original does not have")
    if bad:
        print("\n".join(bad[:20]) + (f"\n... {len(bad) - 20} more" if len(bad) > 20 else ""))
        sys.exit(f"FAIL: {len(bad)} problems")
    if not moved:
        sys.exit("FAIL: no plane matched the --replaced globs")
    print(f"PASS: {kept} planes unchanged ({nbytes / 2**30:.2f} GiB compared{', sampled' if a.quick else ''}), "
          f"{moved} re-written")


if __name__ == "__main__":
    main()
