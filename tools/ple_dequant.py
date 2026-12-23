#!/usr/bin/env python3
"""Dequantise a Flash-Next ple_key/ple_value (q6_K) from a GGUF to raw bf16.

radiance's skeleton.py refuses a ple_key that is not F32/F16/BF16; llama.cpp runs q6_K natively
as a MUL_MAT weight. This reproduces ggml's dequantize_row_q6_K (ggml-quants.c) exactly, so the
bf16 blob carries the same values llama.cpp would compute from -- no donor download, no network.

  ple_dequant.py MODEL.gguf OUT.bin [--tensor NAME]

Default tensor: blk.1.ple_key.weight. --ple-key on skeleton.py/pack-gguf.sh consumes the output.
"""
import os
import struct
import sys

QK_K = 256
BLOCK = 210  # ql[128] + qh[64] + scales[16] + fp16 d
OFF_QL, OFF_QH, OFF_SC, OFF_D = 0, 128, 192, 208


def usage():
    sys.exit(__doc__)


def bf16(x: float) -> bytes:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return struct.pack("<H", ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF)


def dequant_block(blk: bytes) -> list:
    """One 256-weight q6_K block -> 256 floats, per ggml dequantize_row_q6_K."""
    d = struct.unpack("<e", blk[OFF_D:OFF_D + 2])[0]
    ql, qh, sc = blk[OFF_QL:OFF_QL + 128], blk[OFF_QH:OFF_QH + 64], blk[OFF_SC:OFF_SC + 16]
    out = [0.0] * QK_K
    for half in range(2):
        ybase = half * 128
        qlo, qhi, sco = ql[half * 64:], qh[half * 32:], sc[half * 8:]
        for l in range(32):
            is_ = l // 16
            out[ybase + l] = d * sco[is_ + 0] * (((qlo[l] & 0xF) | (((qhi[l] >> 0) & 3) << 4)) - 32)
            out[ybase + l + 32] = d * sco[is_ + 2] * (((qlo[l + 32] & 0xF) | (((qhi[l] >> 2) & 3) << 4)) - 32)
            out[ybase + l + 64] = d * sco[is_ + 4] * (((qlo[l] >> 4) | (((qhi[l] >> 4) & 3) << 4)) - 32)
            out[ybase + l + 96] = d * sco[is_ + 6] * (((qlo[l + 32] >> 4) | (((qhi[l] >> 6) & 3) << 4)) - 32)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = "blk.1.ple_key.weight"
    if "--tensor" in sys.argv:
        i = sys.argv.index("--tensor")
        if i + 1 >= len(sys.argv):
            usage()
        name = sys.argv[i + 1]
        args = [a for a in args if a != sys.argv[i + 1] and a != name]
    if len(args) != 2:
        usage()
    gguf, out_path = args

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gguflib as G
    g = G.GGUF(gguf)
    t = next((x for x in g.tensors.values() if x.name == name), None)
    assert t is not None, f"{name} not in {gguf}"
    assert t.type == 14, f"{name} is ggml type {t.type}, expected 14 (q6_K)"
    rows, cols = t.ne[0], t.ne[1]
    assert cols % QK_K == 0, f"{cols} columns are not a multiple of the {QK_K}-weight q6_K block"

    nblocks = rows * (cols // QK_K)
    with open(gguf, "rb") as f:
        f.seek(t.offset)
        raw = f.read(nblocks * BLOCK)
    assert len(raw) == nblocks * BLOCK, "truncated q6_K data"

    out = bytearray()
    for b in range(nblocks):
        for v in dequant_block(raw[b * BLOCK:(b + 1) * BLOCK]):
            out += bf16(v)
    assert len(out) == rows * cols * 2, f"wrote {len(out)}, expected {rows * cols * 2}"
    with open(out_path, "wb") as f:
        f.write(out)
    print(f"{out_path}: {name} {rows}x{cols} q6_K -> bf16, {len(out)} bytes")


if __name__ == "__main__":
    main()