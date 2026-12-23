/* q4g_gg.h -- the per-type Gg<T> machinery: block geometry (QK/BB/UPB/NR/TB), raw-word
 * loading, table staging, and the 8-value decode per unit group. Split out of
 * q4g_kernels.hip so test TUs device-compile only this, not every kernel.
 */
#pragma once
#include <cstdint>
#include "r4d.h"
#include "r4d_common.h"
#include "q4g_dev.h"
#include "tq_lut.h"

/* ================================================================== the types
 *
 * Per type: QK values and BB bytes a block, UPB 32-value units a block, NR raw dwords a unit,
 * TB bytes of LDS table. load() reads unit u of the block at `b` into raw dwords; goff(u, G) is
 * where group G (8 consecutive values) of the unit starts in the block; dec<G>() turns the raw
 * dwords into the group's eight f32 values, each by llama.cpp's formula. */
template <int T> struct Gg;

template <bool NT = false>
__device__ __forceinline__ uint32_t gg_u8(const uint8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load((const __attribute__((address_space(1))) uint8_t*)(const void*)p);
    else return *(const __attribute__((address_space(1))) uint8_t*)(const void*)p;
}

/* Q4_K: d, dmin, scales[12], qs[128]. Chunk j of 64: values 0..31 are the low nibbles with scale
 * 2j, values 32..63 the high nibbles with scale 2j + 1; y = d * sc * nibble - dmin * m. A unit is
 * one l-range of 8 (l0 = 8 (u & 3)) over the chunk pair jp = u >> 2, as stock Q5_K's. */
template <> struct Gg<GG_Q4_K> {
    static constexpr int QK = 256, BB = 144, UPB = 8, NR = 8, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int jp = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b);
        r[1] = gg_d32a2<NT>(b + 4);
        r[2] = gg_d32a2<NT>(b + 8);
        r[3] = gg_d32a2<NT>(b + 12);
        r[4] = gg_d32a2<NT>(b + 16 + 64 * jp + l0);
        r[5] = gg_d32a2<NT>(b + 20 + 64 * jp + l0);
        r[6] = gg_d32a2<NT>(b + 48 + 64 * jp + l0);
        r[7] = gg_d32a2<NT>(b + 52 + 64 * jp + l0);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 64 * (g >> 1) + 32 * (g & 1) + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        constexpr int JL = G >> 1, HI = G & 1;
        const int jp = u >> 2;
        const float d = gg_h2f(r[0] & 0xffffu), dmin = gg_h2f(r[0] >> 16);
        const uint32_t qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint32_t sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint32_t mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[4 + 2 * JL + t / 4], t % 4);
            w[t] = d1 * (float)(int)(HI ? (qlb >> 4) : (qlb & 0xFu)) - m1;
        }
    }
};

/* IQ4_XS: d, scales_h (u16), scales_l[4], qs[128]. Sub-block ib of 32: ls = its nibble of scales_l
 * | its two bits of scales_h << 4; y[j] = d (ls - 32) kv[qs[j] & 15], y[j + 16] with qs[j] >> 4. */
template <> struct Gg<GG_IQ4_XS> {
    static constexpr int QK = 256, BB = 136, UPB = 8, NR = 6, TB = 64;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_d32a2<NT>(b);
        r[1] = gg_d32a2<NT>(b + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[2 + i] = gg_d32a2<NT>(b + 8 + 16 * u + 4 * i);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void* tab, float* w) {
        const float* kv = (const float*)tab;
        const uint32_t lo = (gg_byte(r[1], u >> 1) >> (4 * (u & 1))) & 0xFu;
        const uint32_t hi = ((r[0] >> 16) >> (2 * u)) & 3u;
        const float dl = gg_h2f(r[0] & 0xffffu) * (float)((int)(lo | (hi << 4)) - 32);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[2 + 2 * (G & 1) + t / 4], t % 4);
            w[t] = dl * kv[G >= 2 ? (by >> 4) : (by & 0xFu)];
        }
    }
};

/* IQ2_S: d, qs[64] (32 index bytes, then 32 sign bytes), qh[8], scales[8]. Sub-block ib, group l:
 * grid index qs[4 ib + l] | bits 2l..2l+1 of qh[ib] << 8; signs qs[32 + 4 ib + l], bit t for value
 * t; db = d (0.5 + n) 0.25 with n the low nibble of scales[ib] for l 0..1, the high for 2..3. */
template <> struct Gg<GG_IQ2_S> {
    static constexpr int QK = 256, BB = 82, UPB = 8, NR = 4, TB = 8192;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<false>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 4 * u);
        r[2] = gg_d32a2<NT>(b + 34 + 4 * u);
        r[3] = gg_u8<NT>(b + 66 + u) | (gg_u8<NT>(b + 74 + u) << 8);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t qh = r[3] & 0xffu, sc = r[3] >> 8;
        const float db = gg_h2f(r[0]) * (0.5f + (float)(G < 2 ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
        const uint32_t gi = gg_byte(r[1], G) | (((qh >> (2 * G)) & 3u) << 8);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
        const uint32_t sg = gg_byte(r[2], G);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? lo : hi, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* IQ2_S in two-block super-blocks (q4g_sb2.h, Q4G_IQ2S_SB2=1): 16 units a 164-byte super-block, each unit's four
 * words naturally aligned. load fills r[] with exactly the bits Gg<GG_IQ2_S>::load reads from the 82-byte blocks
 * (r[0] the block's d, r[1] the unit's qs word, r[2] its sign word, r[3] qh[u] | scales[u] << 8), so dec, goff and
 * the table are Gg<GG_IQ2_S>'s and every value is the same. */
template <> struct Gg<GG_IQ2_S2> : Gg<GG_IQ2_S> {
    static constexpr int QK = 512, BB = 164, UPB = 16;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b + 160 + 2 * (u >> 3));
        r[1] = gg_d32<NT>(b + 4 * u);
        r[2] = gg_d32<NT>(b + 64 + 4 * u);
        r[3] = gg_u16<NT>(b + 128 + 2 * u);
    }
};

/* IQ3_S: d, qs[64], qh[8], signs[32], scales[4]. Sub-block ib, group l (8 values): two grid indices
 * qs[8 ib + 2l], qs[8 ib + 2l + 1], ninth bits 2l and 2l+1 of qh[ib]; signs[4 ib + l], bit t for
 * value t; db = d (1 + 2 n) with n sub-block ib's nibble of scales[ib / 2]. */
template <> struct Gg<GG_IQ3_S> {
    static constexpr int QK = 256, BB = 110, UPB = 8, NR = 4, TB = 2048;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b) | (gg_u8<NT>(b + 66 + u) << 16) | (gg_u8<NT>(b + 106 + (u >> 1)) << 24);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
        r[3] = gg_d32a2<NT>(b + 74 + 4 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t qh = (r[0] >> 16) & 0xffu;
        const uint32_t n = ((r[0] >> 24) >> (4 * (u & 1))) & 0xFu;
        const float db = gg_h2f(r[0] & 0xffffu) * (float)(int)(1 + 2 * n);
        const uint32_t cw = r[1 + (G >> 1)];
        const uint32_t g0 = grid[gg_byte(cw, 2 * (G & 1)) | (((qh >> (2 * G)) & 1u) << 8)];
        const uint32_t g1 = grid[gg_byte(cw, 2 * (G & 1) + 1) | (((qh >> (2 * G + 1)) & 1u) << 8)];
        const uint32_t sg = gg_byte(r[3], G);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? g0 : g1, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* Q2_0: d, qs[16]; 64 values, value j in bits 2 (j % 4) of qs[j / 4]; y = (code - 1) d. */
template <> struct Gg<GG_Q2_0> {
    static constexpr int QK = 64, BB = 18, UPB = 2, NR = 3, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<false>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
        const uint32_t cw = r[1 + (G >> 1)] >> (16 * (G & 1));
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = (float)((int)((cw >> (2 * t)) & 3u) - 1) * d;
    }
};

/* IQ4_NL: d, qs[16]. y[j] = d * kvalues[qs[j] & 15], y[j + 16] = d * kvalues[qs[j] >> 4]. */
template <> struct Gg<GG_IQ4_NL> {
    static constexpr int QK = 32, BB = 18, UPB = 1, NR = 5, TB = 64;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16<false>(b);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[1 + i] = gg_d32a2<NT>(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const float* kv = (const float*)tab;
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[1 + 2 * (G & 1) + t / 4], t % 4);
            w[t] = d * kv[G >= 2 ? (by >> 4) : (by & 0xFu)];
        }
    }
};

#ifdef Q4G_I8
/* IQ3_XXS (experimental, with the Q4G_I8 kernels): d, qs[96]. Eight 32-value sub-blocks: codes[8] (a grid index for each
 * four values), then scales_and_signs (aux32 = four scale bits << 28 and four seven-bit sign masks; db = d (0.5 + scale) 0.5).
 * Group G (8 values) is grid[code 2G], grid[code 2G + 1], negated by bit t of ksigns(aux >> 7 G). As llama.cpp's
 * dequantize_row_iq3_xxs. */
template <> struct Gg<GG_IQ3_XXS> {
    static constexpr int QK = 256, BB = 98, UPB = 8, NR = 4, TB = 1024;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<false>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
        r[3] = gg_d32a2<NT>(b + 66 + 4 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t aux = r[3];
        const float db = gg_h2f(r[0]) * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t cw = r[1 + (G >> 1)];
        const uint32_t g0 = grid[gg_byte(cw, 2 * (G & 1))], g1 = grid[gg_byte(cw, 2 * (G & 1) + 1)];
        const uint32_t sx = (aux >> (7 * G)) & 127u;
        const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? g0 : g1, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};
#endif

/* K56 (Q4G_GV_K56, off by default; docs/attempts, 18 Dec): stock's q5_K and q6_K dense decode rows served here, so their launch (rows a
 * wave, chaining) can be set. The two types exactly as libr4d/r4d_ds41_ggml.hip decodes them (Radiance 2.10.1,
 * Apache-2.0, LICENSE.radiance): the same loads into the same raw dwords and the same per-value formula, so a row's
 * sum is the same bits. Only the NT template parameter is added, as on this file's other types.
 *
 * Q5_K: d, dmin, scales[12], qh[32], qs[128]. Chunk j of 64: d1 = d * sc, m1 = dmin * m from
 * scale_min_k4(2j + hi); y = d1 * (nibble + 16 * qh bit (2j + hi)) - m1. A unit is one l-range of
 * 8 (l0 = 8 (u & 3)) over the chunk pair jp = u >> 2: groups (j = 2jp + G/2, hi = G & 1). */
template <> struct Gg<GG_Q5_K> {
    static constexpr int QK = 256, BB = 176, UPB = 8, NR = 10, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int jp = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32<NT>(b);
        r[1] = gg_d32<NT>(b + 4);
        r[2] = gg_d32<NT>(b + 8);
        r[3] = gg_d32<NT>(b + 12);
        r[4] = gg_d32<NT>(b + 16 + l0);
        r[5] = gg_d32<NT>(b + 20 + l0);
        r[6] = gg_d32<NT>(b + 48 + 64 * jp + l0);
        r[7] = gg_d32<NT>(b + 52 + 64 * jp + l0);
        r[8] = gg_d32<NT>(b + 80 + 64 * jp + l0);
        r[9] = gg_d32<NT>(b + 84 + 64 * jp + l0);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 64 * (g >> 1) + 32 * (g & 1) + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        constexpr int JL = G >> 1, HI = G & 1;
        const int jp = u >> 2;
        const float d = gg_h2f(r[0] & 0xffffu), dmin = gg_h2f(r[0] >> 16);
        const uint32_t qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint32_t sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint32_t mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
        const int hs = 4 * jp + G;            /* the qh bit: 2j + hi */
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[6 + 2 * JL + t / 4], t % 4);
            const uint32_t q = HI ? (qlb >> 4) : (qlb & 0xFu);
            const uint32_t hb = (gg_byte(r[4 + t / 4], t % 4) >> hs) & 1u;
            w[t] = d1 * (float)(int)(q + (hb << 4)) - m1;
        }
    }
};

/* Q6_K (K56, as above): ql[128], qh[64], scales[16] (int8), d. Half h of 128: y[l + 32q] =
 * d * sc[is + 2q] * (q6 - 32), q6 = ql nibble | 2 qh bits << 4. A unit is one l-range of 8
 * (l0 = 8 (u & 3)) of half h = u >> 2 over the four quarters q (the groups). */
template <> struct Gg<GG_Q6_K> {
    static constexpr int QK = 256, BB = 210, UPB = 8, NR = 9, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int h = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b + 64 * h + l0);
        r[1] = gg_d32a2<NT>(b + 64 * h + l0 + 4);
        r[2] = gg_d32a2<NT>(b + 64 * h + 32 + l0);
        r[3] = gg_d32a2<NT>(b + 64 * h + 36 + l0);
        r[4] = gg_d32a2<NT>(b + 128 + 32 * h + l0);
        r[5] = gg_d32a2<NT>(b + 132 + 32 * h + l0);
        r[6] = gg_d32a2<NT>(b + 192 + 8 * h);
        r[7] = gg_d32a2<NT>(b + 196 + 8 * h);
        r[8] = gg_u16<NT>(b + 208);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 32 * g + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        const int is = (u & 3) >> 1;
        const int sc = gg_sbyte(G < 2 ? r[6] : r[7], 2 * (G & 1) + is);
        const float ds = gg_h2f(r[8]) * (float)sc;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[(G & 1) * 2 + t / 4], t % 4);
            const uint32_t nib = G >= 2 ? (qlb >> 4) : (qlb & 0xFu);
            const uint32_t hb = (gg_byte(r[4 + t / 4], t % 4) >> (2 * G)) & 3u;
            w[t] = ds * (float)((int)(nib | (hb << 4)) - 32);
        }
    }
};

/* The types ISTA-DASLab's Q2_0, IQ2_XS and IQ3_XXS builds add to the two first served (Dec 2026).
 *
 * IQ2_XXS: d, qs[32] u16. Sub-block ib: aux0 = four grid indices, aux1 = 4 x 7 sign bits and the scale; db = d (0.5 +
 * (aux1 >> 28)) 0.25. Radiance's own Gg<GG_IQ2_XXS> (libr4d/r4d_ds41_ggml.hip, Apache-2.0): its rows serve the prompt and
 * the steps past the int8 kernel's; this copy is the int8 kernel's loads and the checks' exact form. */
template <> struct Gg<GG_IQ2_XXS> {
    static constexpr int QK = 256, BB = 66, UPB = 8, NR = 3, TB = 2048;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<false>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const float db = gg_h2f(r[0]) * (0.5f + (float)(r[2] >> 28)) * 0.25f;
        const uint32_t gi = gg_byte(r[1], G);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
        const uint32_t sx = (r[2] >> (7 * G)) & 127u;
        const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? lo : hi, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* IQ2_XS: d, qs[32] u16, scales[8]. Group l of sub-block ib is qs[4 ib + l]: nine bits of grid index, seven of signs
 * (the eighth their parity); db = d (0.5 + n) 0.25, n the low nibble of scales[ib] for l 0..1, the high for 2..3. */
template <> struct Gg<GG_IQ2_XS> {
    static constexpr int QK = 256, BB = 74, UPB = 8, NR = 3, TB = 4096;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b) | (gg_u8<NT>(b + 66 + u) << 16);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const float db = gg_h2f(r[0] & 0xffffu) * (0.5f + (float)((r[0] >> (G < 2 ? 16 : 20)) & 0xFu)) * 0.25f;
        const uint32_t q = (r[1 + (G >> 1)] >> (16 * (G & 1))) & 0xffffu;
        const uint32_t lo = grid[2 * (q & 511u)], hi = grid[2 * (q & 511u) + 1];
        const uint32_t sx = q >> 9, sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? lo : hi, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* IQ1_M: qs[32], qh[16], four u16 of scales. Group l of sub-block ib: grid index qs[4 ib + l] | three bits of its qh
 * nibble << 8, the nibble's fourth bit the sign of delta = +-0.125; dl = d (2 s + 1), s three bits of the scale word
 * ib / 2 for each 16 values; y = dl (grid + delta). d is spread over the four scale words' top nibbles. The table holds
 * grid + 1 (0, 1, 2), so grid + delta = byte + (delta - 1), exact either way. */
template <> struct Gg<GG_IQ1_M> {
    static constexpr int QK = 256, BB = 56, UPB = 8, NR = 4, TB = 16384;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_d32a2<NT>(b + 48);
        r[1] = gg_d32a2<NT>(b + 52);
        r[2] = gg_d32a2<NT>(b + 4 * u);
        r[3] = gg_u16<NT>(b + 32 + 2 * u);
    }
    __device__ static __forceinline__ uint32_t d16(uint32_t s01, uint32_t s23) {
        return ((s01 >> 12) & 0xFu) | ((s01 >> 24) & 0xF0u) | ((s23 >> 4) & 0xF00u) | ((s23 >> 16) & 0xF000u);
    }
    /* The six scale bits of sub-block u: s of its first 16 values, then of its last. */
    __device__ static __forceinline__ uint32_t sc6(const uint32_t* r, int u) {
        return ((u < 4 ? r[0] : r[1]) >> (16 * ((u >> 1) & 1) + 6 * (u & 1))) & 63u;
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const float dl = gg_h2f(d16(r[0], r[1])) * (float)(int)(2 * ((sc6(r, u) >> (G < 2 ? 0 : 3)) & 7u) + 1);
        const uint32_t h = (r[3] >> (4 * G)) & 15u;
        const float c = (h & 8u) ? -1.125f : -0.875f;
        const uint32_t gi = gg_byte(r[2], G) | ((h & 7u) << 8);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = dl * ((float)gg_byte(t < 4 ? lo : hi, t % 4) + c);
    }
};

/* IQ1_S: d (f16), qs (2-bit codes), qh (sign + scale). The shared iq1 grid (kQgIq1GridP1, identical
 * to IQ1_M's) decodes the byte pairs; y = dl * (grid byte + c). */
template <> struct Gg<GG_IQ1_S> {
    static constexpr int QK = 256, BB = 50, UPB = 8, NR = 3, TB = 16384;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 4 * u);
        r[2] = gg_u16<NT>(b + 34 + 2 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t qh = r[2];
        const float dl = gg_h2f(r[0]) * (float)(int)(2 * ((qh >> 12) & 7u) + 1);
        const float c = (qh & 0x8000u) ? -1.125f : -0.875f;
        const uint32_t gi = gg_byte(r[1], G) | (((qh >> (3 * G)) & 7u) << 8);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = dl * ((float)gg_byte(t < 4 ? lo : hi, t % 4) + c);
    }
};

/* Q3_K: hmask[32], qs[64], scales[12], d. Value l of 32-value run s (of 4) of half j: two bits of qs[32 j + l] at 2 s, the
 * third bit 4 j + s of hmask[l]; y = d (sc - 32) (q - 4), a six-bit sc each 16 values. A unit is one l-range of 8
 * (l0 = 8 (u & 3)) over the four runs of half j = u >> 2, as the other K-quants' units here. */
template <> struct Gg<GG_Q3_K> {
    static constexpr int QK = 256, BB = 110, UPB = 8, NR = 8, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int j = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b + l0);
        r[1] = gg_d32a2<NT>(b + l0 + 4);
        r[2] = gg_d32a2<NT>(b + 32 + 32 * j + l0);
        r[3] = gg_d32a2<NT>(b + 36 + 32 * j + l0);
        r[4] = gg_d32a2<NT>(b + 96);
        r[5] = gg_d32a2<NT>(b + 100);
        r[6] = gg_d32a2<NT>(b + 104);
        r[7] = gg_u16<NT>(b + 108);
    }
    /* The scale of run G's l-half `lh`, half j: s = 8 j + 2 G + lh of sixteen; words r[0..2] are scales[12]. */
    __device__ static __forceinline__ int sc(const uint32_t* r, int j, int k) {
        const uint32_t lo = (gg_byte(r[k >> 2], k & 3) >> (4 * j)) & 15u;
        const uint32_t hi = (gg_byte(r[2], k & 3) >> (4 * j + 2 * (k >> 2))) & 3u;
        return (int)(lo | (hi << 4)) - 32;
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 128 * (u >> 2) + 32 * g + 8 * (u & 3); }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        const int j = u >> 2;
        const float dl = gg_h2f(r[7]) * (float)sc(r + 4, j, 2 * G + ((u & 3) >> 1));
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t q = (gg_byte(r[2 + t / 4], t % 4) >> (2 * G)) & 3u;
            const uint32_t h = (gg_byte(r[t / 4], t % 4) >> (4 * j + G)) & 1u;
            w[t] = dl * (float)((int)(q + 4u * h) - 4);
        }
    }
};

/* Q2_K: scales[16] (low nibble scale, high nibble min), qs[64] two-bit codes in k_low2's order,
 * d, dmin. Value v: y = d (sc q) - dmin m4, sc/min the nibbles of scales[8 (v/128) + (v%128)/16].
 * Q3_K's unit scheme: u over eight, j = u >> 2 the 128 half, G the 32-run, eight values each. */
template <> struct Gg<GG_Q2_K> {
    static constexpr int QK = 256, BB = 84, UPB = 8, NR = 6, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int j = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b + 8 * j);
        r[1] = gg_d32a2<NT>(b + 8 * j + 4);
        r[2] = gg_d32a2<NT>(b + 16 + 32 * j + l0);
        r[3] = gg_d32a2<NT>(b + 16 + 32 * j + l0 + 4);
        r[4] = gg_u16<NT>(b + 80);
        r[5] = gg_u16<NT>(b + 82);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 128 * (u >> 2) + 32 * g + 8 * (u & 3); }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        const float d = gg_h2f(r[4]), mn = gg_h2f(r[5]);
        const int k = 2 * G + ((u & 3) >= 2 ? 1 : 0);  /* the unit's one scale byte: scales[8j + k] */
        const uint32_t sc = gg_byte(r[k >> 2], k & 3);
        const float dl = d * (float)(sc & 15u), ml = mn * (float)(sc >> 4);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t q = (gg_byte(r[2 + t / 4], t % 4) >> (2 * G)) & 3u;
            w[t] = dl * (float)q - ml;
        }
    }
};

/* Q4_0: d, qs[16]: IQ4_NL's layout with the plain levels, y = (q - 8) d. */
template <> struct Gg<GG_Q4_0> {
    static constexpr int QK = 32, BB = 18, UPB = 1, NR = 5, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16<false>(b);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[1 + i] = gg_d32a2<NT>(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[1 + 2 * (G & 1) + t / 4], t % 4);
            w[t] = (float)((int)(G >= 2 ? (by >> 4) : (by & 0xFu)) - 8) * d;
        }
    }
};

/* Q5_0: d, qh[4], qs[16]: Q4_0's nibbles with a fifth bit, bit k of qh for value k; y = (q - 16) d. */
template <> struct Gg<GG_Q5_0> {
    static constexpr int QK = 32, BB = 22, UPB = 1, NR = 6, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16<false>(b);
#pragma unroll
        for (int i = 0; i < 5; ++i) r[1 + i] = gg_d32a2<NT>(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[2 + 2 * (G & 1) + t / 4], t % 4);
            const uint32_t q = (G >= 2 ? (by >> 4) : (by & 0xFu)) | (((r[1] >> (8 * G + t)) & 1u) << 4);
            w[t] = (float)((int)q - 16) * d;
        }
    }
};
/* Q8_0: d (f16), qs[32] (int8). y = qs * d. */
template <> struct Gg<GG_Q8_0> {
    static constexpr int QK = 32, BB = 34, UPB = 1, NR = 9, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16<false>(b);
#pragma unroll
        for (int i = 0; i < 8; ++i) r[1 + i] = gg_d32a2<NT>(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = (float)gg_sbyte(r[1 + 2 * G + t / 4], t % 4) * d;
    }
};

template <> struct Gg<GG_Q2_0U> : Gg<GG_Q2_0> {};

/* The float logical form: 32 values a unit, read as they are. */
template <> struct Gg<GG_F32> {
    static constexpr int QK = 32, BB = 128, UPB = 1, NR = 32, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] = gg_d32<NT>(b + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = __uint_as_float(r[8 * G + t]);
    }
};

/* TQK6/TQK7 (trellis, Agention): a 128-weight block is d (fp16) + 2K bytes of states; step t (4
 * weights) takes its 16-bit state from bit (31-t)*K of the circular 32K-bit stream and decodes to
 * two codebook pairs: x = (s & TQ_STATE_MASK) * 0x9e3779b1, the pairs x>>21 and (x>>10)&2047 of
 * the 2048-point lut (tq.cuh's TQK branch). Unit u = 32 weights = steps 8u..8u+7, group g = 8
 * weights = steps 8u+2g and 8u+2g+1; the unit's states lie in 5 consecutive (mod 2K) u16 words
 * from word (24-8u)*K >> 4 (worst span 7K + 15 + 16 bits <= 5 words). */
template <int K> struct GgTqK {
    static constexpr int QK = 128, BB = 2 + 4*K, UPB = 4, NR = 6, TB = 8192, NW = 2*K;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
        const int bw = ((24 - 8*u)*K) >> 4;
#pragma unroll
        for (int j = 0; j < 5; ++j)
            r[1 + j] = gg_u16<NT>(b + 2 + 2*((bw + j) % NW));
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32*u + 8*g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void* tab, float* w) {
        const float d = gg_h2f(r[0]);
        const uint32_t* lut = (const uint32_t*)tab;
        const int boff = ((24 - 8*u)*K) & 15;   /* the window's bit 0 is below the base bit */
#pragma unroll
        for (int i = 0; i < 2; ++i) {           /* steps 8u+2g+i */
            const int o = (7 - 2*G - i)*K + boff;
            const uint32_t q = o >> 4, s = o & 15;
            const uint32_t st = s ? (((r[1 + q] >> s) | (r[2 + q] << (16 - s))) & 0xffffu) : r[1 + q];
            const uint32_t x = (st & TQ_STATE_MASK) * 0x9e3779b1u;
            const uint32_t p0 = lut[x >> 21], p1 = lut[(x >> 10) & 2047u];
            w[4*i + 0] = d * gg_h2f(p0 & 0xffffu);
            w[4*i + 1] = d * gg_h2f(p0 >> 16);
            w[4*i + 2] = d * gg_h2f(p1 & 0xffffu);
            w[4*i + 3] = d * gg_h2f(p1 >> 16);
        }
    }
};
template <> struct Gg<GG_TQK6> : GgTqK<6> {};
template <> struct Gg<GG_TQK7> : GgTqK<7> {};

/* The type's table into LDS at `lds`, by the whole block; the caller barriers. */
template <int T>
__device__ __forceinline__ void gg_load_table(uint8_t* lds) {
    constexpr int TB = Gg<T>::TB;
    if constexpr (TB > 0) {
        const r4d_u32x4* src = (T == GG_TQK6 || T == GG_TQK7) ? (const r4d_u32x4*)(const void*)tq2t_lut_f16
                             : (T == GG_IQ2_S || T == GG_IQ2_S2) ? (const r4d_u32x4*)(const void*)kGgIq2sGrid
                             : (T == GG_IQ3_S)   ? (const r4d_u32x4*)(const void*)kGgIq3sGrid
                             : (T == GG_IQ2_XXS) ? (const r4d_u32x4*)(const void*)kQgIq2xxsGrid
                             : (T == GG_IQ2_XS)  ? (const r4d_u32x4*)(const void*)kQgIq2xsGrid
                             : (T == GG_IQ1_M || T == GG_IQ1_S) ? (const r4d_u32x4*)(const void*)kQgIq1GridP1
#ifdef Q4G_I8
                             : (T == GG_IQ3_XXS) ? (const r4d_u32x4*)(const void*)kQgIq3xxsGrid
#endif
                                                 : (const r4d_u32x4*)(const void*)kGgIq4nlValues;
        r4d_u32x4* dst = (r4d_u32x4*)lds;
        for (int i = (int)threadIdx.x; i < TB / 16; i += (int)blockDim.x) dst[i] = src[i];
    }
}

