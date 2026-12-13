#!/usr/bin/env python3
"""B11: the MTP head's routed experts re-encoded smaller, as recipe rules for rad-convert --in-place.

    python3 -I mtp_recipe.py variants                         what each variant re-encodes
    python3 -I mtp_recipe.py rules VARIANT                    rule lines, to go ahead of the skeleton's recipe
    python3 -I mtp_recipe.py replace VARIANT                  the --replace globs, one a line
    python3 -I mtp_recipe.py sizes LISTING [VARIANT]          the head's bytes from `rad-info -v`, and the estimate after
    python3 -I mtp_recipe.py index VARIANT SKEL MTP.safetensors
                                                              SKEL/model.safetensors.index.json: the re-encoded experts
                                                              read the fetched bf16 values, everything else the skeleton
    python3 -I mtp_recipe.py check VARIANT OLD_LISTING NEW_LISTING
                                                              every weight but the re-encoded ones listed exactly as before

Only the head's routed experts change (blk.48.ffn_{gate_up,down}_exps.*). Everything else that bounds
the drafter is fixed by the engine: the 2-bit draft head (U2, groups of 128, the only form the MTP head
reads), fc_hidden / fc_embedding (bf16 or E4M3 rows only, E4M3 already), the three connections'
mixing matrices (E4M3 already), the attention (3- and 4-bit trellis already) and the shared down
projection (K = 640, which the trellis GEMMs do not take).

The rules are libquant's computed trellis under one f32 scale a row, rotated 128 wide (an IQR weight
an expert, MoeQ format 11), as the IQR-V4 trunk stores its gate_up experts; with no calibration
directory gptq rounds to nearest, as the donor's head experts were. A trellis gate_up reads rotated
int8 activations, which the head already reads in this architecture (the GGUF trunk's head runs at
int8 codes). The plan step (rad-convert --plan-only) is where an encoding the kernels cannot serve
is refused, before any file is written."""
import json
import os
import re
import struct
import sys

LAYER = "blk.48."
TRELLIS = "gptq codes=u{b} tcq={L} tcq_code=mad tcq_rows={rows} block=1x* scale=f32 transform=fwht128 tcq_gain={gain} damp=0.01"
GAIN = {2: ("15", "1.04"), 3: ("16", "1.08"), 4: ("16", "1.12")}   # tcq and tcq_gain, as Radiance's iq2r/iq3r/iq4r recipes


def trellis(bits, rows):
    L, gain = GAIN[bits]
    return TRELLIS.format(b=bits, L=L, rows=rows, gain=gain)


# name: (description, {projection: bits}). A projection left out keeps the container's encoding.
VARIANTS = {
    "e3":   ("gate_up and down as 3-bit trellis", {"gate_up": 3, "down": 3}),
    "e3d4": ("gate_up as 3-bit trellis, down as stored (w4nl64)", {"gate_up": 3}),
    "e2":   ("gate_up as 2-bit trellis, down as 3-bit trellis", {"gate_up": 2, "down": 3}),
}
ROWS = {"gate_up": 128, "down": 256}          # the trellis's run: divides N = 1280 and 2560
CHECKPOINT = {"gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}

# `rad-info -v` entry lines, as tools/drafter.py reads them, for any weight.
ENTRY = re.compile(r"^\s+(\S+)\s+(\S+)\s+(\d+(?:x\d+)*)\s+([\d.]+) (\w+)\s+@(\d+)\s+(.+?)\s*$")
UNIT = {"B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "KB": 1e3, "MB": 1e6, "GB": 1e9}


def variant(v):
    if v not in VARIANTS:
        sys.exit(f"unknown variant {v!r}; one of {', '.join(VARIANTS)}")
    return VARIANTS[v][1]


def rules(v):
    return [f"{LAYER}ffn_{p}_exps.*.weight  {trellis(b, ROWS[p])}" for p, b in variant(v).items()]


def globs(v):
    return [f"{LAYER}ffn_{p}_exps.*" for p in variant(v)]


def listing(path):
    """{name: (enc, shape, bytes, offset, rule)}"""
    out = {}
    with open(path) as f:
        for line in f:
            m = ENTRY.match(line)
            if m:
                name, enc, shape, size, unit, off, rule = m.groups()
                out[name] = (enc, shape, float(size) * UNIT.get(unit, 1), int(off), rule)
    if not out:
        sys.exit(f"{path}: no `rad-info -v` entry lines")
    return out


def group(name):
    if not name.startswith((LAYER, "mtp.")):
        return None
    m = re.match(r"blk\.48\.ffn_(gate_up|down)_exps\.", name)
    if m:
        return f"routed experts, {m.group(1)}"
    if name == "mtp.draft_head.weight" or name.startswith("mtp.draft_head"):
        return "2-bit draft head"
    if "_hc_" in name:
        return "connections (hc)"
    if name.startswith("mtp.fc_"):
        return "fc_hidden, fc_embedding"
    if "shexp" in name:
        return "shared expert"
    if re.search(r"attn_|qsa_", name):
        return "attention and indexer"
    return "router, norms, other"


def est_bytes(proj, bits, shape):
    """A trellis expert's bytes: bits a value plus one f32 a row."""
    dims = [int(d) for d in shape.split("x")]
    rows, k = (dims[0], dims[1]) if len(dims) == 2 else (dims[0], 1)
    return rows * k * bits / 8 + rows * 4


def sizes(path, v=None):
    ents = listing(path)
    change = variant(v) if v else {}
    tot, new = {}, {}
    for name, (enc, shape, nb, _, _) in ents.items():
        g = group(name)
        if not g:
            continue
        tot[g] = tot.get(g, 0) + nb
        m = re.match(r"blk\.48\.ffn_(gate_up|down)_exps\.", name)
        nb2 = est_bytes(m.group(1), change[m.group(1)], shape) if m and m.group(1) in change else nb
        new[g] = new.get(g, 0) + nb2
    print(f"{'part of the MTP head':28s} {'now MiB':>10s}" + (f" {v + ' MiB (est.)':>18s}" if v else ""))
    for g in sorted(tot, key=lambda k: -tot[k]):
        print(f"{g:28s} {tot[g] / 2**20:10.1f}" + (f" {new[g] / 2**20:18.1f}" if v else ""))
    a, b = sum(tot.values()), sum(new.values())
    print(f"{'total':28s} {a / 2**20:10.1f}" + (f" {b / 2**20:18.1f}   ({(b - a) / 2**20:+.1f} MiB, {100 * (b - a) / a:+.1f} %)" if v else ""))


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def index(v, skel, mtp):
    """The re-encoded experts' checkpoint tensors from MTP, the rest from the skeleton's own file."""
    change = variant(v)
    sk = st_header(os.path.join(skel, "model.safetensors"))
    real = st_header(mtp)
    wm = {k: "model.safetensors" for k in sk}
    link = os.path.join(skel, os.path.basename(mtp))
    if not os.path.exists(link):
        os.symlink(os.path.relpath(os.path.realpath(mtp), os.path.realpath(skel)), link)
    pat = re.compile(r"mtp\.layers\.0\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    took, bad = 0, []
    for name, t in sk.items():
        m = pat.match(name)
        if not m:
            continue
        proj = "down" if m.group(2) == "down_proj" else "gate_up"
        if proj not in change:
            continue
        r = real.get(name)
        if not r:
            bad.append(f"{name}: not in {mtp}")
        elif r["shape"] != t["shape"] or r["dtype"] != "BF16":
            bad.append(f"{name}: {r['dtype']} {r['shape']} in {mtp}, the skeleton's hole is BF16 {t['shape']}")
        else:
            wm[name] = os.path.basename(mtp)
            took += 1
    if bad or not took:
        sys.exit("\n".join(bad[:10] + ([f"... {len(bad) - 10} more"] if len(bad) > 10 else []))
                 or f"{skel}: no head expert holes to fill (made without --mtp-list?)")
    with open(os.path.join(skel, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    print(f"{skel}/model.safetensors.index.json: {took} expert tensors from {os.path.basename(mtp)}, "
          f"{len(wm) - took} from the skeleton")


def check(v, old, new):
    """The new container lists every weight the variant does not re-encode exactly as the old one
    (encoding, shape, offset, rule): --in-place leaves their planes where they were."""
    change = variant(v)
    a, b = listing(old), listing(new)
    moved = re.compile(r"blk\.48\.ffn_(%s)_exps\." % "|".join(change))
    bad, re_enc = [], 0
    for name, e in a.items():
        if moved.match(name):
            if name not in b:
                bad.append(f"{name}: gone")
            elif "tcq=" not in b[name][4].replace(",", " ") and "trellis" not in b[name][0]:
                bad.append(f"{name}: still {b[name][0]} ({b[name][4]})")
            else:
                re_enc += 1
            continue
        if b.get(name) != e:
            bad.append(f"{name}: {e} -> {b.get(name)}")
    for name in b:
        if name not in a:
            bad.append(f"{name}: new")
    keep = len(a) - re_enc
    if bad:
        print("\n".join(bad[:20]))
        sys.exit(f"FAIL: {len(bad)} entries differ")
    print(f"PASS: {keep} weights listed exactly as before, {re_enc} head experts re-encoded")


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    cmd = a[0]
    if cmd == "variants":
        for k, (d, c) in VARIANTS.items():
            print(f"{k:5s} {d}")
    elif cmd == "rules" and len(a) == 2:
        print("\n".join(rules(a[1])))
    elif cmd == "replace" and len(a) == 2:
        print("\n".join(globs(a[1])))
    elif cmd == "sizes" and len(a) in (2, 3):
        sizes(a[1], a[2] if len(a) == 3 else None)
    elif cmd == "index" and len(a) == 4:
        index(a[1], a[2], a[3])
    elif cmd == "check" and len(a) == 4:
        check(a[1], a[2], a[3])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
