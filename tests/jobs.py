#!/usr/bin/env python3
"""List the engine weights a GGUF can supply, with the source rows each must be made of.

Written apart from the plugin's own name map, so the checker compares two derivations.
Line: NAME ROWS COLS KIND PIECE...   KIND is `import` or `decline`;
PIECE is tensor,first_row,rows,value_rows.
With a second argument (a plan's --sources file) it lists core's weight names instead."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import gguflib  # noqa: E402

JOINS = {"ffn_gate_shexp": ("ffn_up_shexp", "ffn_gate_up_shexp"),
         "attn_qkv": ("attn_gate", "ssm_inz")}


def main(path):
    g = gguflib.GGUF(path)
    inner = g.get("qwen4exp.ssm.inner_size", 0)
    regroup = g.get("qwen4exp.ssm.time_step_rank", 0) > g.get("qwen4exp.ssm.group_count", 0) > 0
    done = set()

    def piece(name, first=0, rows=None):
        t = g.tensors[name]
        rows = t.shape[0] if rows is None else rows
        value = inner if regroup and re.search(r"\.attn_(qkv|gate)\.weight$", name) else 0
        return f"{name},{first},{rows},{value}"

    def line(name, rows, cols, kind, pieces):
        print(name, rows, cols, kind, *pieces)

    for name, t in g.tensors.items():
        if name in done:
            continue
        m = re.match(r"^(blk\.\d+\.)ffn_(gate|down)_exps\.weight$", name)
        if m:
            pre, part = m.groups()
            experts, ff, cols = t.shape
            for e in range(experts):
                if part == "down":
                    line(f"{pre}ffn_down_exps.{e}.weight", ff, cols, "import",
                         [piece(name, e * ff, ff)])
                else:
                    up = f"{pre}ffn_up_exps.weight"
                    line(f"{pre}ffn_gate_up_exps.{e}.weight", 2 * ff, cols, "import",
                         [piece(name, e * ff, ff), piece(up, e * ff, ff)])
            continue
        if re.match(r"^blk\.\d+\.ffn_up_exps\.weight$", name):
            continue
        kind = "decline" if t.type in gguflib.FLOAT_TYPES else "import"
        m = re.match(r"^(blk\.\d+\.)(ffn_gate_shexp|attn_qkv)\.weight$", name)
        if m and kind == "import":
            pre, first = m.groups()
            second, joined = JOINS[first]
            other = g.tensors.get(f"{pre}{second}.weight")
            if other is not None and other.type == t.type:
                done.add(other.name)
                line(f"{pre}{joined}.weight", t.shape[0] + other.shape[0], t.shape[1], kind,
                     [piece(name), piece(other.name)])
                continue
        rows = t.shape[0] if len(t.shape) > 1 else 1
        engine = re.sub(r"\.attn_q\.weight$", ".attn_qg.weight", name)     # Radiance's names
        if name == "per_layer_token_embd.weight":
            engine = "blk.1.ple_ngram.weight"
        line(engine, rows, t.shape[-1], kind, [piece(name, 0, rows)])


def planned(path, sources):
    """`name` lines for every weight of a `rad-convert --plan-only --sources` file that reads a
    block-quantised tensor: core's own name map, to check the plugin's against."""
    g = gguflib.GGUF(path)
    with open(sources) as f:
        for text in f:
            w = json.loads(text)
            if any(g.tensors[p["tensor"]].type not in gguflib.FLOAT_TYPES
                   for p in w["pieces"] if p["tensor"] in g.tensors):
                print(w["name"], w["rows"], w["cols"], "name")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        planned(sys.argv[1], sys.argv[2])
    else:
        main(sys.argv[1])
