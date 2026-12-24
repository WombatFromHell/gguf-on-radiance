#!/usr/bin/env python3
"""mtp_gguf's contract, against a real head GGUF: every tensor is classified, floats carry data,
blocks are holes, and the config/recipe match what the MTP head path reads.

    python3 tests/mtp_gguf_check.py [HEAD.gguf]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import gguflib  # noqa: E402
import mtp_gguf  # noqa: E402

HEAD = sys.argv[1] if len(sys.argv) > 1 else \
    "/var/mnt/data0/strata/models/gyro-Gyro-S/mtp-Qwen3.8-Flash-Next-draft.gguf"

g = gguflib.GGUF(HEAD)
assert not mtp_gguf._unmapped(g), f"unmapped head tensors: {mtp_gguf._unmapped(g)}"

parts = list(mtp_gguf.tensors(g))
names = [p[0] for p in parts]
assert len(names) == len(set(names)), "two tensors claim one name"
assert all(n.startswith("mtp.") for n in names), [n for n in names if not n.startswith("mtp.")]

floats = {n for n in g.tensors if gguflib.TYPES[g.tensors[n].type][0] in mtp_gguf.FLOATS}
by_name = {p[0]: p for p in parts}
float_ckpt = {mtp_gguf.CKPT[n[len(mtp_gguf.layer_of(g)):]] for n in floats}
for p in parts:
    if p[0] in float_ckpt:
        assert p[4] is not None and len(p[4]) == p[3], f"{p[0]}: a float tensor without its data"
for p in parts:
    n = 1
    for d in p[2]:
        n *= d
    assert p[1] == "BF16" and p[3] == 2 * n, f"{p[0]}: not a bf16 plane of its shape {p[2]}"

experts = [n for n in names if ".mlp.experts." in n]
assert len(experts) == 3 * g.tensors[mtp_gguf.layer_of(g) + "ffn_gate_exps.weight"].ne[2], experts[:3]
holes = [p for p in parts if p[4] is None]
assert float_ckpt.isdisjoint({p[0] for p in holes}), "a float was left a hole"

# The head reads the fc pair as bf16 (or E4M3) rows, so these carry real data, not stubs.
fc = {p[0]: p for p in parts if p[0] in ("mtp.fc_hidden.weight", "mtp.fc_embedding.weight")}
assert len(fc) == 2, sorted(fc)
eh = g.tensors[mtp_gguf.layer_of(g) + "nextn.eh_proj.weight"]
assert fc["mtp.fc_hidden.weight"][2] == fc["mtp.fc_embedding.weight"][2] == [eh.ne[1], eh.ne[0] // 2], fc
assert all(p[4] and len(p[4]) == p[3] for p in fc.values()), "an fc half has no data"
assert fc["mtp.fc_hidden.weight"][4][:16] != fc["mtp.fc_embedding.weight"][4][:16], "the halves are one slice"

cfg = mtp_gguf.config(g)
assert cfg["mtp_num_hidden_layers"] == 1 and cfg["mtp_num_experts"] == 512, cfg

rules = mtp_gguf.recipe(g, "head.gguf", 48, "head.gguf")
assert all(r.endswith("src=head.gguf head=head.gguf") for r in rules), rules[:2]
q, k = (g.tensors[mtp_gguf.layer_of(g) + s] for s in mtp_gguf.INDEXER)
idx = by_name[mtp_gguf.INDEXER_TARGET]
assert idx[4] is None and idx[2] == [q.ne[1] + k.ne[1], q.ne[0]], f"fused indexer {idx[2]} != {q.ne[1]}+{k.ne[1]}"
assert "blk.48.qsa_qk.weight" in [r.split()[0] for r in rules], "no rule for the fused indexer"
assert len(rules) == len(set(r.split()[0] for r in rules)), "a rule pattern repeats"

# The mixing matrices must arrive as bf16 data as well: a q8_0 import hands over i8 planes, which
# rad_block_mtp_hc.h refuses at declare.
hc = {mtp_gguf.CKPT[n] for n in mtp_gguf.BF16}
assert all(by_name[n][4] and len(by_name[n][4]) == by_name[n][3] for n in hc), sorted(hc)
assert not [r for r in rules if "hc_" in r], "a mixing matrix is being imported"

data = sum(p[3] for p in parts if p[4]) / 2**30
print(f"ok: {len(parts)} tensors ({len(holes)} holes, {data:.3f} GiB of bf16 data), "
      f"{len(rules)} rules, {cfg}")