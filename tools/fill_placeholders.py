#!/usr/bin/env python3
"""fill_placeholders.py VALUES [--check]

Writes the numbers of the release runs into the documents. VALUES is a text file of KEY=value lines (blank lines
and lines starting with # are skipped), one for each placeholder listed in docs/attempts/history/FILL-G12-2026-12-14.md, for example

    G12_CODE_TOKS=95.1

Every {{KEY}} in README.md, docs/*.md and benchmark/README.md is replaced by its value. The script refuses a key
that no document uses, and lists every placeholder still left afterwards (exit 1 if any). --check changes nothing
and only lists what would be replaced and what would be left.

Run from the repository root.
"""
import os
import re
import sys

FILES = ["README.md", "benchmark/README.md"] + sorted(
    os.path.join("docs", f) for f in os.listdir("docs") if f.endswith(".md"))
PH = re.compile(r"\{\{(G12_[A-Z0-9_]+)\}\}")


def main():
    args = [a for a in sys.argv[1:] if a != "--check"]
    check = "--check" in sys.argv[1:]
    if len(args) != 1:
        sys.exit(__doc__)
    values = {}
    for n, line in enumerate(open(args[0]), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            sys.exit(f"{args[0]}:{n}: not KEY=value: {line}")
        k, v = (x.strip() for x in line.split("=", 1))
        if not re.fullmatch(r"G12_[A-Z0-9_]+", k):
            sys.exit(f"{args[0]}:{n}: not a G12_ key: {k}")
        if not v or "{{" in v:
            sys.exit(f"{args[0]}:{n}: empty or bad value for {k}")
        values[k] = v
    texts = {f: open(f).read() for f in FILES if os.path.exists(f)}
    used = {k for t in texts.values() for k in PH.findall(t)}
    unknown = sorted(set(values) - used)
    if unknown:
        sys.exit("no document uses: " + ", ".join(unknown))
    left = {}
    for f, t in texts.items():
        new = PH.sub(lambda m: values.get(m.group(1), m.group(0)), t)
        n = len(PH.findall(t)) - len(PH.findall(new))
        if n:
            print(f"{f}: {n} replaced")
            if not check:
                open(f, "w").write(new)
        for k in PH.findall(new):
            left.setdefault(k, set()).add(f)
    if left:
        print("still to fill:")
        for k in sorted(left):
            print(f"  {k}  ({', '.join(sorted(left[k]))})")
        sys.exit(1)
    print("no placeholders left")


if __name__ == "__main__":
    main()
