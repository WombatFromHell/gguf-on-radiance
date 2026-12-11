#!/usr/bin/env python3
"""Write a small GGUF of random blocks: every handled type, as stacked experts and as plain
matrices, plus a delta-net layer whose value heads need regrouping.

Random bytes exercise every code value; only each block's f16 scales are made finite."""
import os
import random
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import gguflib  # noqa: E402

BLOCK_TYPES = (2, 8, 12, 13, 14, 18, 20, 21, 22, 23, 42)
HK, HV, INNER = 2, 8, 1024


def f16(x):
    return struct.pack("<e", x)


def blocks(rng, ttype, nvals):
    _, block, size = gguflib.TYPES[ttype]
    n = nvals // block
    buf = bytearray(rng.randbytes(n * size))
    for i in range(n):
        at = i * size
        if ttype in (12, 13):                      # K-quants: d, dmin
            buf[at:at + 4] = f16(rng.uniform(0.001, 0.1)) + f16(rng.uniform(0.001, 0.1))
        elif ttype == 14:                          # q6_K: d is the last two bytes
            buf[at + 208:at + 210] = f16(rng.uniform(-0.05, 0.05))
        else:                                      # d first
            buf[at:at + 2] = f16(rng.uniform(0.001, 0.2))
    return bytes(buf)


def main(path):
    rng = random.Random(20261211)
    kv = [gguflib.kv_record("general.architecture", gguflib.STRING, "qwen4exp")]
    for key, value in (("ssm.group_count", HK), ("ssm.time_step_rank", HV), ("ssm.inner_size", INNER)):
        kv.append(gguflib.kv_record(f"qwen4exp.{key}", 4, value))
    tensors = []

    def add(name, ne, ttype):
        n = 1
        for d in ne:
            n *= d
        tensors.append((name, ne, ttype, blocks(rng, ttype, n)))

    for layer, ttype in enumerate(BLOCK_TYPES):
        p = f"blk.{layer}."
        for part in ("gate", "up"):
            add(f"{p}ffn_{part}_exps.weight", [512, 24, 3], ttype)
        add(f"{p}ffn_down_exps.weight", [256, 40, 3], ttype)
        add(f"{p}ffn_gate_shexp.weight", [512, 20], ttype)
        add(f"{p}ffn_up_shexp.weight", [512, 20], ttype)
        add(f"{p}attn_qkv.weight", [512, 512 + INNER], ttype)   # 512 key rows, then value rows
        add(f"{p}attn_gate.weight", [512, INNER], ttype)
        add(f"{p}attn_output.weight", [768, 33], ttype)
    add("blk.0.attn_q.weight", [512, 24], 14)
    add("per_layer_token_embd.weight", [32, 64], 20)
    # mixed gate/up types cannot be joined: kept under their own names
    add("blk.11.ffn_gate_shexp.weight", [512, 16], 13)
    add("blk.11.ffn_up_shexp.weight", [512, 16], 14)
    tensors.append(("blk.11.ffn_gate_inp.weight", [512, 4], 30, rng.randbytes(512 * 4 * 2)))
    gguflib.write(path, kv, tensors)


if __name__ == "__main__":
    main(sys.argv[1])
