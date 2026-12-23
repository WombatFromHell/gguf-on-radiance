#!/usr/bin/env python3
"""tools/ple_dequant.py's dequantisers against ggml's own.

Feeds the first blocks of one real tensor of each type (q6_K, q8_0, iq4_nl) through a harness
built from a ggml tree (ggmlref.c here, Strata's engine/third_party/strata-ggml) and compares
every value to what ple_dequant produces, after the same bf16 rounding. Exact comparison: the
harness prints floats, we round both to bf16 and compare bits.

  hc_dequant_check.py --gguf MODEL.gguf [--ref PATH] [--blocks 64]

--ref defaults to $GGMLREF, then the usual workspace build. Skipping is not silent: no harness,
no check, loud exit 2."""
import argparse
import os
import struct
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import gguflib  # noqa: E402
import ple_dequant as P  # noqa: E402

TYPES = {14: "blk.0.hc_attn_down.weight", 8: "blk.0.hc_attn_up.weight", 20: "output_hc_down.weight",
         13: "blk.0.ssm_alpha.weight",   # the ssm_ab concat's operands are bf16 (rad_block_gdn_q.h:364)
         23: "output.weight"}            # a GSQ-RCO head, which skeleton.py dequantises for rtn


def bf16_bits(x: float) -> int:
    return struct.unpack("<H", P.bf16(x))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--ref", default=os.environ.get("GGMLREF",
                    "/var/mnt/data0/temp/radiance/workspace/ggmlref"))
    ap.add_argument("--blocks", type=int, default=64)
    a = ap.parse_args()
    if not os.path.exists(a.ref):
        print(f"no ggml harness at {a.ref} (build ggmlref.c against a ggml tree); nothing checked",
              file=sys.stderr)
        return 2

    g = gguflib.GGUF(a.gguf)
    bad = 0
    for ttype, name in TYPES.items():
        if name not in g.tensors:
            print(f"type {ttype}: no {name} in this GGUF, not checked", file=sys.stderr)
            continue
        qk, bb = P.BLOCKS[ttype]
        raw = g.data(name)[:a.blocks * bb]
        with open(os.path.join(os.path.dirname(a.ref) or ".", "probe.bin"), "wb") as f:
            f.write(raw)
        out = subprocess.run([a.ref, str(ttype), os.path.join(os.path.dirname(a.ref) or ".", "probe.bin")],
                             capture_output=True, text=True, check=True).stdout.split()
        if len(out) != a.blocks * qk:
            print(f"{name}: harness gave {len(out)} values, expected {a.blocks * qk}", file=sys.stderr)
            bad += 1
            continue
        ref = [bf16_bits(float(v)) for v in out]
        mine = []
        for b in range(a.blocks):
            for v in P.DEQUANT[ttype](raw[b * bb:(b + 1) * bb]):
                mine.append(bf16_bits(v))
        first = next((i for i, (x, y) in enumerate(zip(ref, mine)) if x != y), None)
        print(f"{name} type {ttype}: {a.blocks} blocks x {qk} -> "
              + ("all equal" if first is None else f"MISMATCH at {first}: ggml {ref[first]:#06x} ours {mine[first]:#06x}"))
        bad += first is not None
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())