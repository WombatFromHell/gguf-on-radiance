#!/usr/bin/env python3
"""Dequantise a Flash-Next ple_key/ple_value (q6_K) from a GGUF to raw bf16, and the same for the
quantised HC mixing matrices (q6_K, q8_0, iq4_nl) that tensor_bf16() serves.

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
    ql, qh = blk[OFF_QL:OFF_QL + 128], blk[OFF_QH:OFF_QH + 64]
    sc = struct.unpack("<16b", blk[OFF_SC:OFF_SC + 16])   # ggml's scales are signed int8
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


# The HC mixing matrices arrive quantised and rad_block_hc.h declares them bf16 (NOTES-strata-gyro
# §2): the same ggml dequantisers serve them, so they live here beside the ple_key one.
IQ4_NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)  # kvalues_iq4nl
BLOCKS = {14: (256, 210), 8: (32, 34), 20: (32, 18), 13: (256, 176), 23: (256, 136)}   # ggml type -> (weights, bytes) per block


def dequant_q8_0_block(blk: bytes) -> list:
    """One 32-weight q8_0 block -> 32 floats, per ggml dequantize_row_q8_0."""
    d = struct.unpack("<e", blk[:2])[0]
    return [d * q for q in struct.unpack("<32b", blk[2:34])]


def dequant_iq4_nl_block(blk: bytes) -> list:
    """One 32-weight iq4_nl block -> 32 floats, per ggml dequantize_row_iq4_nl."""
    d = struct.unpack("<e", blk[:2])[0]
    qs = blk[2:18]
    return [d * IQ4_NL[qs[j] & 0xF] for j in range(16)] + [d * IQ4_NL[qs[j] >> 4] for j in range(16)]


def dequant_q5_K_block(blk: bytes) -> list:
    """One 256-weight q5_K block -> 256 floats, per ggml dequantize_row_q5_K.

    Layout: d, dmin (two fp16), scales[12] (6-bit scale/min pairs), qh[32], qs[128]."""
    d = struct.unpack("<e", blk[:2])[0]
    dmin = struct.unpack("<e", blk[2:4])[0]
    sc_bytes, qh, qs = blk[4:16], blk[16:48], blk[48:176]

    def scale_min(j):
        if j < 4:
            return sc_bytes[j] & 63, sc_bytes[j + 4] & 63
        return ((sc_bytes[j + 4] & 0xF) | ((sc_bytes[j - 4] >> 6) << 4),
                (sc_bytes[j + 4] >> 4) | ((sc_bytes[j] >> 6) << 4))

    out = []
    is_, u1, u2 = 0, 1, 2
    for j in range(0, 256, 64):
        s1, m1 = scale_min(is_ + 0)
        s2, m2 = scale_min(is_ + 1)
        d1, mm1 = d * s1, dmin * m1
        d2, mm2 = d * s2, dmin * m2
        for l in range(32):
            out.append(d1 * ((qs[l] & 0xF) + (16 if qh[l] & u1 else 0)) - mm1)
        for l in range(32):
            out.append(d2 * ((qs[l] >> 4) + (16 if qh[l] & u2 else 0)) - mm2)
        qs = qs[32:]
        is_ += 2
        u1 <<= 2
        u2 <<= 2
    return out


def dequant_iq4_xs_block(blk: bytes) -> list:
    """One 256-weight iq4_xs block -> 256 floats, per ggml dequantize_row_iq4_xs.

    Layout (ggml-common.h block_iq4_xs): d fp16, scales_h u16, scales_l[4], qs[128] = 136 B. It
    serves the head of a GSQ-RCO build (IQ4_XS in IQ2_XS..IQ3_S), which skeleton.py stubs because
    it is not a float type; rtn has no source operand, so the head reaches int8 through here."""
    d = struct.unpack("<e", blk[0:2])[0]
    scales_h = struct.unpack("<H", blk[2:4])[0]
    scales_l, qs = blk[4:8], blk[8:136]
    out = []
    for ib in range(8):
        ls = ((scales_l[ib // 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4)
        dl = d * (ls - 32)
        q = qs[ib * 16:(ib + 1) * 16]
        vals = [0.0] * 32
        for j in range(16):
            vals[j] = dl * IQ4_NL[q[j] & 0xF]
            vals[j + 16] = dl * IQ4_NL[q[j] >> 4]
        out += vals
    return out


DEQUANT = {14: dequant_block, 8: dequant_q8_0_block, 20: dequant_iq4_nl_block, 13: dequant_q5_K_block,
           23: dequant_iq4_xs_block}


def tensor_bf16(g, name: str) -> bytes:
    """A quantised tensor as raw bf16, block by block. ~2.4 Mweights/s; 633 M of HC takes ~5 min."""
    t = g.tensors[name]
    if t.type not in BLOCKS:
        raise ValueError(f"{name}: ggml type {t.type} has no dequantiser here")
    qk, bb = BLOCKS[t.type]
    raw = g.data(name)
    if len(raw) % bb:
        raise ValueError(f"{name}: {len(raw)} bytes is not a whole number of {bb}-byte {t.type} blocks")
    fn = DEQUANT[t.type]
    out = bytearray()
    for b in range(len(raw) // bb):
        for v in fn(raw[b * bb:(b + 1) * bb]):
            out += bf16(v)
    if len(out) != t.count * 2 or (t.count % qk):
        raise ValueError(f"{name}: wrote {len(out)} bf16 for {t.count} weights")
    return bytes(out)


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