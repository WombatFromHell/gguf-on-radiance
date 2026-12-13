#!/usr/bin/env python3
"""Stands in for podman in the g7_convert.sh dry run. Understands `image exists`, and `run` with
--entrypoint rad-info or rad-convert, mapping container paths through the -v mounts. It checks what
the real run depends on (mounts, read-only original, skeleton links that resolve inside /w, the
variant's rules first in the recipe) and, for a conversion, appends re-encoded expert bytes to the
copy and writes its listing and planes, as rad-convert --in-place --replace would leave them.
Every call is logged to $FAKE_LOG."""
import fnmatch
import json
import os
import random
import re
import sys

log = open(os.environ["FAKE_LOG"], "a")
argv = sys.argv[1:]
log.write(" ".join(argv) + "\n")


def die(msg):
    log.write("FAKE FAIL: " + msg + "\n")
    print("fake podman: " + msg, file=sys.stderr)
    sys.exit(3)


if argv[:2] == ["image", "exists"]:
    sys.exit(0)
if argv[0] != "run":
    die("unexpected " + " ".join(argv))
mounts, ep, i = [], None, 1
VAL = {"--network", "--memory", "--name", "--entrypoint", "-v", "-e"}
while i < len(argv) and argv[i].startswith("-"):
    if argv[i] in VAL:
        if argv[i] == "-v":
            parts = argv[i + 1].split(":")
            mounts.append((parts[0], parts[1], len(parts) > 2 and parts[2] == "ro"))
        if argv[i] == "--entrypoint":
            ep = argv[i + 1]
        i += 2
    else:
        i += 1
image, args = argv[i], argv[i + 1:]


def host(p, write=False):
    for h, c, ro in sorted(mounts, key=lambda m: -len(m[1])):
        if p == c or p.startswith(c + "/"):
            if write and ro:
                die(f"{p}: written through a read-only mount")
            return h + p[len(c):]
    die(f"{p}: not under any mount")


orig = os.path.realpath(os.environ["FAKE_ORIG"])
for h, c, ro in mounts:
    if os.path.realpath(h) == os.path.dirname(orig) and not ro:
        die(f"the original's folder {h} is mounted read-write")

if ep.endswith("rad-info"):
    f = host(args[-1])
    if "-v" in args:
        sys.stdout.write(open(f + ".list").read())
    elif "--planes" in args:
        sys.stdout.write(open(f + ".planes").read())
    elif "--recipe" in args:
        print("# recipe")
    elif "--unreferenced" in args:
        sys.stdout.write(open(f + ".unref").read() if os.path.exists(f + ".unref") else "")
    sys.exit(0)

if not ep.endswith("rad-convert"):
    die("entrypoint " + ep)


def opt(name, many=False):
    vals = [args[k + 1] for k, a in enumerate(args) if a == name]
    return vals if many else (vals[0] if vals else None)


skel = host(args[0])
w = next(h for h, c, _ in mounts if c == "/w")
for n in os.listdir(skel):
    p = os.path.join(skel, n)
    real = os.path.realpath(p)
    if not real.startswith(os.path.realpath(w) + "/"):
        die(f"{p} resolves to {real}, outside /w: the container cannot read it")
    if not os.path.exists(real):
        die(f"{p}: dangling link")
idx = json.load(open(os.path.join(skel, "model.safetensors.index.json")))
recipe = open(host(opt("--recipe"))).read().splitlines()
repl = opt("--replace", True)
if "--in-place" not in args or not repl:
    die("expected --in-place --replace")
if opt("--reuse") != opt("-o"):
    die("--reuse and -o differ")
copy = host(opt("-o"), write=True)
if os.path.realpath(copy) == orig:
    die("the conversion writes the original")
if not all(any(fnmatch.fnmatchcase(r.split()[0].replace(".weight", ""), g) or
               fnmatch.fnmatchcase(r.split()[0], g + ".weight") for g in repl) for r in recipe[:len(repl)]):
    die("the variant's rules are not first in the recipe")
if "--plan-only" in args:
    open(host(opt("--sources"), write=True), "w").write("{}\n")
    print("I plan: ok")
    sys.exit(0)

# The conversion: re-encoded experts appended, the rest left where it was.
lines = open(orig + ".list").read().splitlines()
rule = {r.split()[0]: " ".join(r.split()[1:]) for r in recipe}
ent = re.compile(r"^(\s+)(\S+)(\s+)(\S+)(\s+)(\S+)(\s+)(\S+ \S+)(\s+)@(\d+)(\s+)(.+)$")
rng = random.Random(4)
end = os.path.getsize(copy)
out, planes = [], []
with open(copy, "r+b") as f:
    for ln in lines:
        m = ent.match(ln)
        if m and any(fnmatch.fnmatchcase(m.group(2), g) for g in repl):
            pat = re.sub(r"_exps\.\d+\.", "_exps.*.", m.group(2))
            nb = 300
            f.seek(end)
            f.write(rng.randbytes(nb))
            q, *o = rule[pat].split()
            ln = f"  {m.group(2)} trellis {m.group(6)} {nb} B  @{end} {q} {','.join(o)}"
            planes.append(f"{end} {nb} {m.group(2)}:codes")
            end += nb
        elif m:
            planes.append(None)
        out.append(ln)
open(copy + ".list", "w").write("\n".join(out) + "\n")
old = [p for p in open(orig + ".planes").read().splitlines()]
moved = {p.split()[2] for p in planes if p}
kept = [p for p in old if p.split()[2] not in moved]
open(copy + ".planes", "w").write("\n".join(kept + [p for p in planes if p]) + "\n")
print("I converted")
