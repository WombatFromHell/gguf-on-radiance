"""Dequantisers shared by tools/dflash_gguf.py and tools/lm_head_shard.py (numpy; q4_0, q8_0, q6_K, f16, f32)."""
import numpy
import gguflib


def dequant_base(t, raw):
    kind = gguflib.TYPES[t.type][0]
    if kind == "f32":
        return numpy.frombuffer(raw, "<f4").copy()
    if kind == "f16":
        return numpy.frombuffer(raw, "<f2").astype("f4")
    if kind in ("q4_0", "q8_0"):
        blocks = numpy.frombuffer(raw, numpy.uint8).reshape(-1, 18 if kind == "q4_0" else 34)
        d = blocks[:, :2].copy().view("<f2").astype("f4")            # [n,1]
        if kind == "q8_0":
            return (blocks[:, 2:].view(numpy.int8).astype("f4") * d).reshape(-1)
        qs = blocks[:, 2:]
        lo, hi = (qs & 15).astype("f4") - 8, (qs >> 4).astype("f4") - 8   # elements j and j+16 of the block
        return (numpy.concatenate([lo, hi], axis=1) * d).reshape(-1)
    raise ValueError(f"{t.name}: GGUF type {kind} is not handled")


def bf16(a):
    u = a.astype("<f4").view("<u4")
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16                          # round to nearest even
    return u.astype("<u2").tobytes()



def dequant_q6k(raw):
    b = numpy.frombuffer(raw, numpy.uint8).reshape(-1, 210)
    ql, qh, sc = b[:, :128], b[:, 128:192], b[:, 192:208].view(numpy.int8)
    d = b[:, 208:210].copy().view("<f2").astype("f4")                      # [n,1]
    out = numpy.empty((b.shape[0], 256), "f4")
    for h in range(2):                                                    # two halves of 128 values
        l, hh, s = ql[:, 64*h:64*h+64], qh[:, 32*h:32*h+32], sc[:, 8*h:8*h+8]
        parts = [(l[:, :32] & 15) | (((hh >> 0) & 3) << 4), (l[:, 32:] & 15) | (((hh >> 2) & 3) << 4),
                 (l[:, :32] >> 4) | (((hh >> 4) & 3) << 4), (l[:, 32:] >> 4) | (((hh >> 6) & 3) << 4)]
        for k, q in enumerate(parts):                                     # 32 values each, scales per 16
            q = q.astype("i4") - 32
            for half in range(2):
                sl = slice(16 * half, 16 * half + 16)
                out[:, 128*h + 32*k + 16*half: 128*h + 32*k + 16*half + 16] = q[:, sl] * s[:, 2*k + half, None] * d
    return out.reshape(-1)


def dequant_any(t, raw):
    if gguflib.TYPES[t.type][0] == "q6_K":
        return dequant_q6k(raw)
    return dequant_base(t, raw)
