#!/usr/bin/env python3
"""The device decoders of q4g_kernels.hip, compiled for the CPU, against llama.cpp's own
dequantisers (libggml-base's type traits), bit for bit. No GPU.

    tests/decoder_check.py build   -- writes build/dec/dec.cpp from the kernel source
    (compile it, see decoder_check.sh)
    tests/decoder_check.py run DIR_WITH_libggml-base.so [SHARD.gguf ...]
"""
import ctypes as C, os, re, struct, sys, random

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = {  # name: (our enum, ggml type, values a block, bytes a block)
    "q4_K": (0, 12, 256, 144), "iq4_xs": (1, 23, 256, 136), "iq2_s": (2, 22, 256, 82),
    "iq3_s": (3, 21, 256, 110), "q2_0": (4, 42, 64, 18), "iq3_xxs": (5, 18, 256, 98),
    "iq2_xxs": (6, 16, 256, 66), "iq2_xs": (7, 17, 256, 74), "iq1_m": (8, 29, 256, 56), "q3_K": (9, 11, 256, 110),
    "q4_0": (10, 2, 32, 18), "q5_0": (11, 6, 32, 22), "iq4_nl": (12, 20, 32, 18), "q5_K": (13, 13, 256, 176),
    "q6_K": (14, 14, 256, 210),
}

def build():
    src = open(f"{root}/plugins/q4g_kernels/q4g_dev.h").read().replace('#include "q4g_grids.h"', open(f"{root}/plugins/q4g_kernels/q4g_grids.h").read().replace("#pragma once", "")) + open(f"{root}/plugins/q4g_kernels/q4g_kernels.hip").read()
    def cut(a, b):
        i = src.index(a)
        return src[i:src.index(b, i)]
    tables = cut("/* ================================================================== tables", "/* ================================================================== loads")
    h2f = cut("/* IEEE half -> float exactly", "/* Rounded once")
    types = cut("/* Q4_K: d, dmin", "/* The float logical form: 32 values")
    out = """#include <cstdint>
#include <cstring>
#include <type_traits>
#define __device__
#define __forceinline__ inline
#define __constant__ static const
static inline uint32_t gg_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
static inline uint32_t gg_u8(const uint8_t* p) { return *p; }
static inline uint32_t gg_d32a2(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static inline uint32_t gg_byte(uint32_t w, int i) { return (w >> (8 * i)) & 0xffu; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
template <bool NT> static inline uint32_t gg_u16(const uint8_t* p) { return gg_u16(p); }
template <bool NT> static inline uint32_t gg_u8(const uint8_t* p) { return gg_u8(p); }
template <bool NT> static inline uint32_t gg_d32a2(const uint8_t* p) { return gg_d32a2(p); }
template <bool NT> static inline uint32_t gg_d32(const uint8_t* p) { return gg_d32a2(p); }
static inline int gg_sbyte(uint32_t w, int i) { return (int)(int8_t)(w >> (8 * i)); }
enum : int { GG_Q4_K = 0, GG_IQ4_XS, GG_IQ2_S, GG_IQ3_S, GG_Q2_0, GG_IQ4_NL, GG_IQ3_XXS, GG_IQ2_S2, GG_Q5_K, GG_Q6_K,
             GG_IQ2_XXS, GG_IQ2_XS, GG_IQ1_M, GG_Q3_K, GG_Q4_0, GG_Q5_0, GG_Q2_0U };
""" + tables + h2f + "template <int T> struct Gg;\n" + types + """
template <int T, int G> static void group(const uint32_t* r, int u, const void* tab, float* y) {
    float w[8];
    Gg<T>::template dec<G>(r, u, tab, w);
    std::memcpy(y + Gg<T>::goff(u, G), w, sizeof w);
}
template <int T> static void blocks(const uint8_t* b, long n, float* y) {
    const void* tab = T == GG_IQ2_S ? (const void*)kGgIq2sGrid : T == GG_IQ3_S ? (const void*)kGgIq3sGrid
                                                                              : T == GG_IQ3_XXS ? (const void*)kQgIq3xxsGrid
        : T == GG_IQ2_XXS ? (const void*)kQgIq2xxsGrid : T == GG_IQ2_XS ? (const void*)kQgIq2xsGrid : T == GG_IQ1_M ? (const void*)kQgIq1GridP1
        : (const void*)kGgIq4nlValues;
    for (long i = 0; i < n; ++i, b += Gg<T>::BB, y += Gg<T>::QK)
        for (int u = 0; u < Gg<T>::UPB; ++u) {
            uint32_t r[Gg<T>::NR];
            Gg<T>::load(b, u, r);
            group<T, 0>(r, u, tab, y); group<T, 1>(r, u, tab, y);
            group<T, 2>(r, u, tab, y); group<T, 3>(r, u, tab, y);
        }
}
extern "C" void q4g_decode(int t, const uint8_t* b, long n, float* y) {
    switch (t) {
    case 0: blocks<GG_Q4_K>(b, n, y); break;
    case 1: blocks<GG_IQ4_XS>(b, n, y); break;
    case 2: blocks<GG_IQ2_S>(b, n, y); break;
    case 3: blocks<GG_IQ3_S>(b, n, y); break;
    case 4: blocks<GG_Q2_0>(b, n, y); break;
    case 5: blocks<GG_IQ3_XXS>(b, n, y); break;
    case 6: blocks<GG_IQ2_XXS>(b, n, y); break;
    case 7: blocks<GG_IQ2_XS>(b, n, y); break;
    case 8: blocks<GG_IQ1_M>(b, n, y); break;
    case 9: blocks<GG_Q3_K>(b, n, y); break;
    case 10: blocks<GG_Q4_0>(b, n, y); break;
    case 11: blocks<GG_Q5_0>(b, n, y); break;
    case 12: blocks<GG_IQ4_NL>(b, n, y); break;
    case 13: blocks<GG_Q5_K>(b, n, y); break;
    case 14: blocks<GG_Q6_K>(b, n, y); break;
    }
}
"""
    os.makedirs(f"{root}/build/dec", exist_ok=True)
    open(f"{root}/build/dec/dec.cpp", "w").write(out)

class Traits(C.Structure):
    _fields_ = [("name", C.c_char_p), ("blck", C.c_int64), ("inter", C.c_int64), ("size", C.c_size_t),
                ("quantized", C.c_bool), ("to_float", C.c_void_p), ("from_ref", C.c_void_p)]

def gguf_blocks(path, want, per_type=4096):
    """Some of the real block data of each wanted type in a GGUF shard."""
    sys.path.insert(0, f"{root}/tools")
    f = open(path, "rb")
    def rd(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    def rstr():
        return f.read(rd("Q")).decode("utf-8", "replace")
    def skip_value(t):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t == 8:
            f.seek(rd("Q"), 1)
        elif t == 9:
            et, n = rd("I"), rd("Q")
            if et in sizes:
                f.seek(sizes[et] * n, 1)
            else:
                for _ in range(n):
                    skip_value(et)
        else:
            f.seek(sizes[t], 1)
    assert f.read(4) == b"GGUF"
    rd("I")
    nt, nkv = rd("Q"), rd("Q")
    align = 32
    for _ in range(nkv):
        k, t = rstr(), rd("I")
        if k == "general.alignment":
            align = rd("I")
        else:
            skip_value(t)
    infos = []
    for _ in range(nt):
        name = rstr()
        dims = [rd("Q") for _ in range(rd("I"))]
        infos.append((name, dims, rd("I"), rd("Q")))
    base = (f.tell() + align - 1) // align * align
    got = {}
    for name, dims, t, off in infos:
        for tn, (_, gt, qk, bb) in want.items():
            if t == gt and len(got.get(tn, b"")) < per_type * bb:
                n = 1
                for d in dims:
                    n *= d
                f.seek(base + off)
                got[tn] = got.get(tn, b"") + f.read(min(n // qk, per_type // 4) * bb)
    return got

# dequantize_row_q2_0 of llama.cpp b12973 (59b716523), run on another machine: four blocks and
# their 256 outputs (a negative d gives -0.0 for code 1).
Q2_0_BLOCKS = bytes.fromhex(
    "003c390c8c7d7247342cd8100f2f6f770d6500a8d670e58e0351d8ae8e4f6eac342fc231"
    "0020b7b08716eb3fc12896b962231774942800437733c28ee8ba53bdb56b8824577d53ec")
Q2_0_VALUES = """
0 1 2 -1 -1 2 -1 -1 -1 2 -1 1 0 2 2 0 1 -1 2 0 2 0 -1 0 -1 0 2 -1 -1 2 1 -1 -1 1 0 2 -1 -1 0 -1 2 2 -1 -1 2 2 1 -1 2 2 1 0 2 0 2 0 0 2 -1 -1 0 0 1 0
-0.03125 -0.0 -0.0 -0.0625 0.03125 0.03125 -0.0625 -0.0 -0.0 -0.0 -0.03125 -0.0625 -0.03125 -0.0625 0.03125 -0.03125 -0.0625 0.03125 0.03125 0.03125 -0.0 0.03125 -0.0 -0.0 0.03125 -0.03125 -0.0 -0.0625 -0.03125 -0.0625 -0.03125 -0.03125 -0.03125 -0.0625 0.03125 -0.03125 -0.0625 -0.0625 0.03125 -0.0 -0.03125 -0.0625 -0.03125 -0.0 0.03125 -0.0625 -0.03125 -0.03125 0.03125 -0.0 -0.0625 0.03125 -0.0625 -0.0625 -0.03125 0.03125 -0.03125 0.03125 0.03125 -0.0625 -0.0 0.03125 -0.0625 0.03125
0.015625 0.0 0.015625 0.0078125 -0.0078125 -0.0078125 0.015625 0.0078125 0.015625 0.0 -0.0078125 0.0078125 0.0078125 0.0 0.0 -0.0078125 0.015625 0.0078125 0.0078125 0.015625 0.015625 0.015625 0.015625 -0.0078125 0.0 -0.0078125 -0.0078125 0.015625 -0.0078125 0.0078125 0.0078125 -0.0078125 0.0078125 0.0 0.0 0.0078125 0.0 0.0078125 0.015625 0.0078125 0.0078125 -0.0078125 0.0078125 0.0 0.015625 -0.0078125 0.0078125 -0.0078125 0.015625 0.0 0.0 -0.0078125 -0.0078125 0.0 0.015625 0.0 -0.0078125 0.0 0.0 0.0078125 -0.0078125 0.0078125 0.0078125 -0.0078125
7 0 7 0 7 -3.5 7 -3.5 3.5 -3.5 -3.5 7 3.5 7 -3.5 3.5 -3.5 3.5 3.5 7 3.5 3.5 7 3.5 7 -3.5 0 0 0 7 7 3.5 0 0 7 3.5 7 3.5 3.5 0 -3.5 3.5 -3.5 3.5 -3.5 0 3.5 -3.5 7 0 0 0 0 7 7 0 7 -3.5 0 0 -3.5 7 3.5 7
"""

def run(libdir, shards):
    dec = C.CDLL(f"{root}/build/dec/dec.so")
    dec.q4g_decode.argtypes = [C.c_int, C.c_char_p, C.c_long, C.c_void_p]
    gg = C.CDLL(f"{libdir}/libggml-base.so", mode=C.RTLD_GLOBAL)
    gg.ggml_get_type_traits.restype = C.POINTER(Traits)
    gg.ggml_get_type_traits.argtypes = [C.c_int]
    gg.ggml_quantize_init.argtypes = [C.c_int]
    random.seed(1)
    failed = 0
    data = [("random", {t: random.randbytes(4096 * v[3]) for t, v in TYPES.items()})]
    for s in shards:
        data.append((os.path.basename(s), gguf_blocks(s, TYPES)))
    for what, byt in data:
        for name, raw in byt.items():
            ours, gt, qk, bb = TYPES[name]
            n = len(raw) // bb
            tr = gg.ggml_get_type_traits(gt).contents if gt < 42 else None
            if tr is None or not tr.to_float:
                print(f"{what:12.12} {name:7} {n:6} blocks: no llama.cpp dequantiser here, NOT CHECKED")
                continue
            assert tr.blck == qk and tr.size == bb, (name, tr.blck, tr.size)
            # Random halves include NaN and infinity: give every block a finite scale.
            if what == "random":
                b = bytearray(raw)
                for i in range(n):
                    d = struct.pack("<e", random.uniform(0.001, 2.0))
                    if name == "iq1_m":          # d is the top nibbles of the four scale words
                        v = struct.unpack("<H", d)[0]
                        for k in range(4):
                            o = i * bb + 48 + 2 * k + 1
                            b[o] = (b[o] & 15) | (((v >> (4 * k)) & 15) << 4)
                        continue
                    at = i * bb + {"q3_K": 108, "q6_K": 208}.get(name, 0)
                    b[at:at + 2] = d
                    if name in ("q4_K", "q5_K"):
                        b[i * bb + 2:i * bb + 4] = struct.pack("<e", random.uniform(0.001, 2.0))
                raw = bytes(b)
            gg.ggml_quantize_init(gt)
            a, e = (C.c_float * (n * qk))(), (C.c_float * (n * qk))()
            dec.q4g_decode(ours, raw, n, a)
            C.CFUNCTYPE(None, C.c_char_p, C.c_void_p, C.c_int64)(tr.to_float)(raw, e, n * qk)
            same = bytes(a) == bytes(e)
            failed += not same
            print(f"{what:12.12} {name:7} {n:6} blocks: {'bit-exact' if same else 'MISMATCH'}")
    want = [float(v) for v in Q2_0_VALUES.split()]
    got = (C.c_float * 256)()
    dec.q4g_decode(4, Q2_0_BLOCKS, 4, got)
    same = len(want) == 256 and bytes(got) == bytes((C.c_float * 256)(*want))
    failed += not same
    print(f"vectors      q2_0         4 blocks: {'bit-exact' if same else 'MISMATCH'}")
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    build() if sys.argv[1] == "build" else run(sys.argv[2], sys.argv[3:])
