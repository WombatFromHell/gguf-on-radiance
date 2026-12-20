#!/usr/bin/env python3
"""The logit_rerank rows over GGUF heads (plugins/q4g_kernels/q4g_rerank.h), checked on the host.

    python3 tests/rerank_ref_test.py            (builds tests/rerank_ref_test.cpp with c++, needs numpy)
    python3 tests/rerank_ref_test.py --gpu tests/rerank_gpu_check.sh     (on the R9700 box: every case
        also run on the GPU, which must match the host's run of the same order bit for bit)

Random q6_K, q8_0, q5_K and iq4_xs heads, decoded by tools/dflash_gguf_common.py (the numpy dequantisers
tools/lm_head_shard.py uses), against the kernel's own order run on the host: every rescored value
within 5e-5 (relative, f32 accumulation) of the float64 dot product, the order descending, a tie broken on the lower id, an id
outside this rank's rows (or negative) a pad at the end, and the same answer when idx_in is the
output buffer (the MTP block reranks in place)."""
import os
import struct
import subprocess
import sys
import tempfile

import numpy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import dflash_gguf_common as dq  # noqa: E402

GPU = sys.argv[sys.argv.index("--gpu") + 1] if "--gpu" in sys.argv else None
if GPU:                                       # the case files must be under the checkout the container mounts
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    subprocess.run([GPU], check=True)         # compile once, before the first case
T = tempfile.mkdtemp(prefix="rerank-", dir=os.path.join(ROOT, "build") if GPU else None)
EXE = os.path.join(T, "rerank_ref_test")
subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-I", os.path.join(ROOT, "plugins", "q4g_kernels"),
                os.path.join(HERE, "rerank_ref_test.cpp"), "-o", EXE], check=True)
rng = numpy.random.default_rng(7)
fails = 0


def check(name, ok, detail=""):
    global fails
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
    fails += not ok


def q6k_rows(V, K):
    nb = V * K // 256
    b = rng.integers(0, 256, size=(nb, 210), dtype=numpy.uint8)
    b[:, 192:208] = rng.integers(-60, 60, size=(nb, 16)).astype(numpy.int8).view(numpy.uint8)
    b[:, 208:210] = (rng.uniform(0.0005, 0.004, size=(nb, 1)).astype("<f2")).view(numpy.uint8)
    return b.tobytes(), dq.dequant_q6k(b.tobytes()).reshape(V, K)


def q80_rows(V, K):
    nb = V * K // 32
    b = rng.integers(0, 256, size=(nb, 34), dtype=numpy.uint8)
    b[:, 0:2] = (rng.uniform(0.001, 0.01, size=(nb, 1)).astype("<f2")).view(numpy.uint8)
    raw = b.tobytes()
    blocks = numpy.frombuffer(raw, numpy.uint8).reshape(-1, 34)
    d = blocks[:, :2].copy().view("<f2").astype("f4")
    return raw, (blocks[:, 2:].view(numpy.int8).astype("f4") * d).reshape(V, K)


def q5k_rows(V, K):
    """dequantize_row_q5_K in numpy: y = (d sc) q - dmin m, eight sub-blocks of 32."""
    nb = V * K // 256
    b = rng.integers(0, 256, size=(nb, 176), dtype=numpy.uint8)
    b[:, 0:4] = (rng.uniform(0.0005, 0.004, size=(nb, 2)).astype("<f2")).view(numpy.uint8)
    f = b[:, 0:4].copy().view("<f2").astype("f4")
    s, ql, hi = b[:, 4:16], b[:, 48:176].reshape(nb, 4, 32), b[:, 16:48]
    sc = numpy.concatenate([s[:, 0:4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], 1).astype("f4")
    mn = numpy.concatenate([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1).astype("f4")
    out = numpy.empty((nb, 8, 32), "f4")
    for j in range(8):
        q = ((ql[:, j // 2] >> (4 * (j & 1))) & 15) | (((hi >> j) & 1) << 4)
        out[:, j] = (f[:, 0] * sc[:, j])[:, None] * q.astype("f4") - (f[:, 1] * mn[:, j])[:, None]
    return b.tobytes(), out.reshape(V, K)


def iq4xs_rows(V, K):
    """dequantize_row_iq4_xs in numpy: d (ls - 32) kvalues[nibble], one six-bit ls a sub-block of 32."""
    nb = V * K // 256
    b = rng.integers(0, 256, size=(nb, 136), dtype=numpy.uint8)
    b[:, 0:2] = (rng.uniform(0.00002, 0.0002, size=(nb, 1)).astype("<f2")).view(numpy.uint8)
    d = b[:, 0:2].copy().view("<f2").astype("f4")[:, 0]
    sh = b[:, 2:4].copy().view("<u2")[:, 0]
    lv = numpy.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], "f4")
    out = numpy.empty((nb, 8, 32), "f4")
    for j in range(8):
        q = b[:, 8 + 16 * j:24 + 16 * j]
        ls = (((b[:, 4 + j // 2] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4).astype("u1")).astype("i4") - 32
        out[:, j] = (d * ls.astype("f4"))[:, None] * lv[numpy.concatenate([q & 15, q >> 4], 1)]
    return b.tobytes(), out.reshape(V, K)


def bf16_round(a):
    u = numpy.frombuffer(dq.bf16(a), "<u2")
    return u, (u.astype("<u4") << 16).view("<f4").reshape(a.shape)


def run(ty, K, V, R, M, voff, raw, ids):
    xf = rng.normal(size=(M, K)).astype("f4")
    xu, xr = bf16_round(xf)
    case = os.path.join(T, "case.bin")
    with open(case, "wb") as f:
        f.write(struct.pack("<6q", ty, K, V, R, M, voff) + xu.tobytes() + raw + ids.astype("<i4").tobytes())
    out = os.path.join(T, "out.bin")
    subprocess.run([EXE, case, out], check=True)
    o = open(out, "rb").read()
    if GPU:
        gout = os.path.join(T, "gpu.bin")
        r = subprocess.run([GPU, case, gout])
        check(f"GPU run of type {ty} K={K} R={R} M={M} voff={voff} matches the host bit for bit",
              r.returncode == 0 and open(gout, "rb").read() == o, f"exit {r.returncode}")
    return xr, numpy.frombuffer(o[:4 * M * R], "<i4").reshape(M, R), numpy.frombuffer(o[4 * M * R:], "<f4").reshape(M, R)


def expect(xr, wf, ids, voff, V):
    rows = []
    for m in range(ids.shape[0]):
        r = []
        for i in ids[m]:
            if i < 0 or not (voff <= i < voff + V):
                continue
            r.append((float(numpy.dot(xr[m].astype("f8"), wf[i - voff].astype("f8"))), int(i)))
        rows.append(r)
    return rows


for ty, name, K, gen in ((0, "q6_K", 2560, q6k_rows), (1, "q8_0", 2560, q80_rows), (0, "q6_K", 512, q6k_rows),
                         (2, "q5_K", 2560, q5k_rows), (3, "iq4_xs", 2560, iq4xs_rows)):
    V = 300
    raw, wf = gen(V, K)
    for R, M in ((8, 1), (8, 3), (5, 2), (1, 1), (32, 1)):
        ids = numpy.stack([rng.choice(V, size=R, replace=False) for _ in range(M)])
        xr, gi, gv = run(ty, K, V, R, M, 0, raw, ids)
        ok, worst = True, 0.0
        for m, r in enumerate(expect(xr, wf, ids, 0, V)):
            want = sorted(r, key=lambda t: (-t[0], t[1]))
            got = list(zip(gv[m].tolist(), gi[m].tolist()))
            for (wv, wi), (v, i) in zip(want, got):
                worst = max(worst, abs(v - wv) / max(1.0, abs(wv)))
            ok &= sorted(i for _, i in want) == sorted(gi[m].tolist())
            ok &= all(gv[m][c] >= gv[m][c + 1] for c in range(R - 1))
            ok &= [i for _, i in want] == gi[m].tolist() or all(
                abs(want[c][0] - want[c + 1][0]) < 1e-4 for c in range(R - 1) if want[c][1] != gi[m][c])
        check(f"{name} K={K} R={R} M={M}: ids kept, descending, values match numpy", ok and worst < 5e-5, f"worst rel {worst:.2e}")

# ties, pads and a rank's slice
raw, wf = q6k_rows(64, 512)
blocks = bytearray(raw)
rb = 512 // 256 * 210
blocks[10 * rb:11 * rb] = blocks[3 * rb:4 * rb]                    # rows 3 and 10 the same bytes
ids = numpy.array([[10, 3, -1, 70, 5, 3 + 1000, 7, 2]])
xr, gi, gv = run(0, 512, 64, 8, 1, 0, bytes(blocks), ids)
pos3, pos10 = gi[0].tolist().index(3), gi[0].tolist().index(10)
check("a tie breaks on the lower id (rows 3 and 10 the same)", gv[0][pos3] == gv[0][pos10] and pos3 < pos10)
check("ids outside the rows and negative ids are pads at the end: id -1, value -inf",
      gi[0].tolist()[-3:] == [-1, -1, -1] and all(numpy.isneginf(gv[0][-3:])) and numpy.isfinite(gv[0][:5]).all())
xr, gi, gv = run(0, 512, 32, 4, 1, 32, raw[32 * rb:], numpy.array([[40, 5, 63, 64]]))
check("vocab_off: global ids, this rank's rows only",
      gi[0].tolist()[-2:] == [-1, -1] and sorted(gi[0].tolist()[:2]) == [40, 63]
      and abs(gv[0][gi[0].tolist().index(40)] - float(numpy.dot(xr[0].astype("f8"), wf[40].astype("f8")))) < 1e-4)

print(f"\n{fails} failed" if fails else "\nall passed")
sys.exit(fails)
