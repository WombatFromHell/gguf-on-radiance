/* q4g_wmma.hip -- the large-M (prefill) rows of q4g_kernels on v_wmma_f32_16x16x16_bf16.
 *
 * The kernel and its comment below are Radiance 2.9.0's libr4d/r4d_ds41_ggml.hip (Apache-2.0,
 * LICENSE.radiance), unchanged but for an odd slab count; the per-type decoders are ours. */
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"
#include "q4g_wmma.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {

#include "q4g_dev.h"

/* Radiance 2.9.0's description of this kernel:
 *
 *
 * The large-M rows on v_wmma_f32_16x16x16_bf16 with the scale factored out. libref's weight value
 * is d * s * g with d the f16 widened exactly, s the block's sub-scale and g a small grid integer;
 * the WMMA sees only bf16-exact operands -- the bf16 activation and an unscaled grid value -- so
 * every product is exact, a scale group of them sums in f32 (P), and the group's f32 scale
 * multiplies P once into the f32 accumulator (fma). Each weight value is libref's exactly; only
 * the order and rounding of the sum differ (no decode-band pass reaches these rows).
 *   IQ1_S:   (2 s + 1) (g + delta) = (2 s + 1) (8 g +- 1) / 8 is an odd integer <= 135 over 8,
 *            exact in bf16, so the sub-scale folds into the value and d applies once a slab.
 *   IQ2_XXS: +-grid (8, 25, 43); db = d (0.5 + s) 0.25 once a 32-value sub-block.
 *   Q8_0:    q (int8); d once a block.
 *   Q6_K:    q - 32; d sc once a 16-value group.
 *   Q5_K:    q (0..31); d1 once a 32-value group, and - m1 (sum x) from the staged rows' group sums.
 * Fragments (wave32, gfx12): A lane L is row L % 16, B lane L column L % 16, each lane half 8 K
 * values -- which 8 is the kernel's choice as long as A and B agree; here a lane half takes 8
 * consecutive values of one scale group, so a B fragment is one decoded unit group. D lane L is
 * column L % 16, rows 8 (L / 16) + e.
 *
 * MoE (gg_wm_kernel): a block is one expert's BM = 16 MT sorted rows (as the tiled kernel assigns
 * them) by 256 weight rows; wave w owns 32 weight rows (two 16-column tiles) and decodes their
 * blocks straight into B fragments: the I-quants by four v_perm_b32 from an LDS selector table
 * (each grid entry's 8 values as byte selectors into a two-dword pool of the bf16 values), the next
 * slab's raw words prefetched. The activation slab (BM rows x 128 values) is staged in LDS; 16-row
 * tiles with no live row skip their WMMAs, and a tile of dead rows only writes its zeros. */

constexpr int kWmS = 128;            /* values a slab */
constexpr int kWmXP = kWmS + 8;      /* bf16 a staged activation row: 272 bytes, rows 4 banks apart */
constexpr int kWmBN = 256;           /* weight rows a block: 8 waves x 2 tiles of 16 */

typedef __bf16 gg_v8bf __attribute__((ext_vector_type(8)));
typedef float gg_v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ gg_v8f gg_wmma(r4d_u32x4 a, r4d_u32x4 b, gg_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(gg_v8bf, a),
                                                             __builtin_bit_cast(gg_v8bf, b), c);
}
/* Keep eight values computed here (an empty asm reading and writing each, one VGPR apiece). */
__device__ __forceinline__ void gg_pin8(gg_v8f& v) {
    float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3], a4 = v[4], a5 = v[5], a6 = v[6], a7 = v[7];
    asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7));
    v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3; v[4] = a4; v[5] = a5; v[6] = a6; v[7] = a7;
}
/* A wave-uniform pointer in SGPRs (for the scalar prefetch). */
__device__ __forceinline__ const uint8_t* gg_sptr(const uint8_t* p) {
    const uint64_t u = (uint64_t)p;
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)u);
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(u >> 32));
    return (const uint8_t*)(((uint64_t)hi << 32) | lo);
}
/* libref's products with an infinite d mix signs (and zeros): NaN. */
__device__ __forceinline__ float gg_wm_fin(float s) { return __builtin_isinf(s) ? __builtin_nanf("") : s; }

template <int T> struct Wq;

/* Common: no staged activation sums (XG 0), no min term. A type with XG > 0 has its staged rows'
 * sums over XG-value groups, times XGK, in LDS: they start each chain (C), and Q5_K's min term
 * reads them again. */
struct WqBase {
    static constexpr int XG = 0, MINS = 0, CINIT = 0, ROLL = 0, GUARD = 0;
    /* Raw words loaded a slab ahead into a second set (bit k: word k); ROLL types reload the
     * others in place after their last use (reload<J>), which leaves a word whose next-slab first
     * use comes soon after its last use too little time to arrive -- those go early. */
    static constexpr uint32_t EARLY = 0xffffffffu;
    /* B fragments a K step ahead (decoded behind the previous step's WMMAs); the wide K-quant
     * blocks (Q6_K, Q5_K) decode in their own step: the second fragment set and the inits it
     * keeps live cost them a block a WGP (> 240 VGPRs). */
    static constexpr int PIPE = 1;
    /* A K step's LDS table reads, issued a step ahead of its decode (none for the K-quants). */
    struct Pf {};
    template <int J>
    __device__ static __forceinline__ void pre(const uint32_t*, int, const uint8_t*, Pf&) {}
    template <int J>
    __device__ static __forceinline__ void reload(const uint8_t*, int, int, uint32_t*) {}
    static constexpr float XGK = 0.0f;
    __device__ static __forceinline__ float mins(const uint32_t*, int, int) { return 0.0f; }
};

/* Two f32 values exact in bf16 as a bf16 pair, `a` low. */
__device__ __forceinline__ uint32_t gg_wm_pk(float a, float b) {
    return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
}
/* 256 sign masks by sign byte: 0x8000 in the bf16 of value t when bit t is set. */
__device__ __forceinline__ void gg_wm_signs(uint8_t* lds) {
    for (int i = (int)threadIdx.x; i < 256; i += (int)blockDim.x) {
        r4d_u32x4 v;
#pragma unroll
        for (int p = 0; p < 4; ++p) v[p] = (((i >> (2 * p)) & 1u) << 15) | (((i >> (2 * p + 1)) & 1u) << 31);
        ((r4d_u32x4*)(void*)lds)[i] = v;
    }
}

/* ================================================================== our types
 *
 * Values are Gg<T>::dec's in q4g_kernels.hip (llama.cpp's formulas); here the grid value goes to
 * the WMMA as bf16 and the scale is applied to the group's f32 sum. */

/* IQ2_S. Slab s is half s & 1 of block s >> 1; K step J is sub-block J >> 1, group 2 (J & 1) + h.
 * The scale nibble changes every 16 values, so every K step. Table: the 1024 grid entries as byte
 * selectors (8 / 25 / 43 -> 0 / 1 / 2) into the pools below, then 256 sign masks by sign byte. */
template <> struct Wq<GG_IQ2_S> : WqBase {
    static constexpr int RAW = 11, SPG = 1, TB = 1024 * 8 + 256 * 16;
    static constexpr uint32_t LO = 0x002CC800u, HI = 0x00424141u;   /* bf16 8, 25, 43 */
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 82;
        const int u0 = 4 * (s & 1);
        r[0] = gg_u16(b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[1 + 2 * i] = *(gg_gu32a2)(const void*)(b + 2 + 4 * (u0 + i));
            r[2 + 2 * i] = *(gg_gu32a2)(const void*)(b + 34 + 4 * (u0 + i));
        }
        r[9] = *(gg_gu32a2)(const void*)(b + 66 + u0);
        r[10] = *(gg_gu32a2)(const void*)(b + 74 + u0);
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int) {
        const uint32_t n = (r[10] >> (4 * q)) & 15u;
        return gg_wm_fin(gg_h2f(r[0])) * (0.5f + (float)n) * 0.25f;
    }
    struct Pf { gg_u32x2 g; r4d_u32x4 sm; };
    template <int J>
    __device__ static __forceinline__ void pre(const uint32_t* r, int h, const uint8_t* tab, Pf& f) {
        constexpr int SB = J >> 1;
        const int G = 2 * (J & 1) + h;
        const uint32_t qh = gg_byte(r[9], SB);
        const uint32_t gi = gg_byte(r[1 + 2 * SB], G) | (((qh >> (2 * G)) & 3u) << 8);
        f.g = *(const gg_u32x2*)(const void*)(tab + 8 * gi);
        f.sm = *(const r4d_u32x4*)(const void*)(tab + 8192 + 16 * gg_byte(r[2 + 2 * SB], G));
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t*, int, const Pf& f, int) {
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t gw = w ? f.g.y : f.g.x;
            const uint32_t lo = __builtin_amdgcn_perm(LO, LO, gw), hi = __builtin_amdgcn_perm(HI, HI, gw);
            b[2 * w] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
            b[2 * w + 1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
        }
        return b ^ f.sm;
    }
    __device__ static __forceinline__ void table(uint8_t* lds) {
        const int tid = (int)threadIdx.x;
        for (int i = tid; i < 1024; i += (int)blockDim.x) {
            const uint64_t g = kGgIq2sGrid[i];
            gg_u32x2 v;
            uint32_t w[2] = { 0u, 0u };
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t by = (uint32_t)(g >> (8 * p)) & 0xffu;
                w[p / 4] |= (by == 8u ? 0u : by == 25u ? 1u : 2u) << (8 * (p % 4));
            }
            v.x = w[0];
            v.y = w[1];
            ((gg_u32x2*)(void*)lds)[i] = v;
        }
        gg_wm_signs(lds + 8192);
    }
};

/* IQ2_S in two-block super-blocks (q4g_sb2.h, Q4G_IQ2S_SB2=1). Slab s is units 4 (s & 3) .. + 3 of super-block
 * s >> 2, which are sub-blocks 4 (s & 1) .. + 3 of block s >> 1: the words Wq<GG_IQ2_S>::load reads, bit for bit
 * (r[9] the four qh bytes, r[10] the four scale bytes, gathered from the unit's interleaved qh|sc halves), so every
 * other part is Wq<GG_IQ2_S>'s. */
template <> struct Wq<GG_IQ2_S2> : Wq<GG_IQ2_S> {
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 2) * 164;
        const int w0 = 4 * (s & 3);
        r[0] = gg_u16(b + 160 + 2 * ((s >> 1) & 1));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[1 + 2 * i] = gg_d32(b + 4 * (w0 + i));
            r[2 + 2 * i] = gg_d32(b + 64 + 4 * (w0 + i));
        }
        const uint32_t p0 = gg_d32(b + 128 + 2 * w0), p1 = gg_d32(b + 132 + 2 * w0);   /* q0 s0 q1 s1 | q2 s2 q3 s3 */
        r[9] = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
        r[10] = __builtin_amdgcn_perm(p1, p0, 0x07050301u);
    }
};

/* IQ4_NL. Slab s is blocks 4s .. 4s + 3 (d, qs[16]; value j the low nibble of qs[j], value j + 16
 * the high one). K step J is the low (J & 1 = 0) or high nibbles of qs[8h .. 8h + 7] of block J >> 1.
 * The sixteen levels as bf16 byte pools in registers: no table. */
constexpr uint32_t gg_wm_pool(int first, int shift) {
    constexpr int kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    uint32_t w = 0;
    for (int i = 0; i < 4; ++i)
        w |= ((__builtin_bit_cast(uint32_t, (float)kv[first + i]) >> (16 + shift)) & 0xffu) << (8 * i);
    return w;
}
template <> struct Wq<GG_IQ4_NL> : WqBase {
    static constexpr int RAW = 12, SPG = 2, TB = 0;
    __device__ static __forceinline__ int xoff(int J, int h) { return 32 * (J >> 1) + 16 * (J & 1) + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int h, uint32_t* r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t* b = row + (long long)(4 * s + i) * 18;
            r[3 * i] = gg_u16(b);
            const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 2 + 8 * h);
            r[3 * i + 1] = q.x;
            r[3 * i + 2] = q.y;
        }
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int) { return gg_wm_fin(gg_h2f(r[3 * q])); }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t* r, int, const Pf&, int) {
        constexpr uint32_t L0 = gg_wm_pool(0, 0), L1 = gg_wm_pool(4, 0), L2 = gg_wm_pool(8, 0), L3 = gg_wm_pool(12, 0);
        constexpr uint32_t H0 = gg_wm_pool(0, 8), H1 = gg_wm_pool(4, 8), H2 = gg_wm_pool(8, 8), H3 = gg_wm_pool(12, 8);
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t nib = (r[3 * (J >> 1) + 1 + w] >> (4 * (J & 1))) & 0x0F0F0F0Fu;
            const uint32_t sel = nib & 0x07070707u, m = ((nib >> 3) & 0x01010101u) * 0xFFu;
            const uint32_t lo = (__builtin_amdgcn_perm(L3, L2, sel) & m) | (__builtin_amdgcn_perm(L1, L0, sel) & ~m);
            const uint32_t hi = (__builtin_amdgcn_perm(H3, H2, sel) & m) | (__builtin_amdgcn_perm(H1, H0, sel) & ~m);
            b[2 * w] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
            b[2 * w + 1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
        }
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t*) {}
};

/* IQ3_S. Slab s is half s & 1 of block s >> 1; K step J is sub-block J >> 1, group 2 (J & 1) + h;
 * one scale a sub-block. Table: the 512 grid entries as four bf16, then 256 sign masks. */
template <> struct Wq<GG_IQ3_S> : WqBase {
    static constexpr int RAW = 14, SPG = 2, TB = 512 * 8 + 256 * 16;
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 110;
        const int u0 = 4 * (s & 1);
        r[0] = gg_u16(b) | (gg_u16(b + 106 + 2 * (s & 1)) << 16);
        r[1] = *(gg_gu32a2)(const void*)(b + 66 + u0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 2 + 8 * (u0 + i));
            r[2 + 3 * i] = q.x;
            r[3 + 3 * i] = q.y;
            r[4 + 3 * i] = *(gg_gu32a2)(const void*)(b + 74 + 4 * (u0 + i));
        }
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int) {
        const uint32_t n = (r[0] >> (16 + 4 * q)) & 15u;
        return gg_wm_fin(gg_h2f(r[0] & 0xffffu)) * (float)(int)(1u + 2u * n);
    }
    struct Pf { gg_u32x2 g0, g1; r4d_u32x4 sm; };
    template <int J>
    __device__ static __forceinline__ void pre(const uint32_t* r, int h, const uint8_t* tab, Pf& f) {
        constexpr int SB = J >> 1;
        const int G = 2 * (J & 1) + h;
        const uint32_t cw = G < 2 ? r[2 + 3 * SB] : r[3 + 3 * SB];
        const uint32_t qh = gg_byte(r[1], SB);
        const uint32_t gi0 = gg_byte(cw, 2 * (G & 1)) | (((qh >> (2 * G)) & 1u) << 8);
        const uint32_t gi1 = gg_byte(cw, 2 * (G & 1) + 1) | (((qh >> (2 * G + 1)) & 1u) << 8);
        f.g0 = *(const gg_u32x2*)(const void*)(tab + 8 * gi0);
        f.g1 = *(const gg_u32x2*)(const void*)(tab + 8 * gi1);
        f.sm = *(const r4d_u32x4*)(const void*)(tab + 4096 + 16 * gg_byte(r[4 + 3 * SB], G));
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t*, int, const Pf& f, int) {
        r4d_u32x4 b;
        b[0] = f.g0.x;
        b[1] = f.g0.y;
        b[2] = f.g1.x;
        b[3] = f.g1.y;
        return b ^ f.sm;
    }
    __device__ static __forceinline__ void table(uint8_t* lds) {
        const int tid = (int)threadIdx.x;
        for (int i = tid; i < 512; i += (int)blockDim.x) {
            const uint32_t g = kGgIq3sGrid[i];
            gg_u32x2 v;
            v.x = gg_wm_pk((float)gg_byte(g, 0), (float)gg_byte(g, 1));
            v.y = gg_wm_pk((float)gg_byte(g, 2), (float)gg_byte(g, 3));
            ((gg_u32x2*)(void*)lds)[i] = v;
        }
        gg_wm_signs(lds + 4096);
    }
};

/* Q2_0. Slab s is blocks 2s, 2s + 1; K step J is values 16 (J & 3) + 8h .. + 7 of block J >> 2, so
 * two bytes of qs. Table: a byte's four values (code - 1) as bf16. */
template <> struct Wq<GG_Q2_0> : WqBase {
    static constexpr int RAW = 10, SPG = 4, TB = 256 * 8;
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int, uint32_t* r) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint8_t* b = row + (long long)(2 * s + i) * 18;
            r[5 * i] = gg_u16(b);
            const gg_u32x2 q0 = *(gg_gu64a2)(const void*)(b + 2);
            const gg_u32x2 q1 = *(gg_gu64a2)(const void*)(b + 10);
            r[5 * i + 1] = q0.x;
            r[5 * i + 2] = q0.y;
            r[5 * i + 3] = q1.x;
            r[5 * i + 4] = q1.y;
        }
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int) { return gg_wm_fin(gg_h2f(r[5 * q])); }
    struct Pf { gg_u32x2 g0, g1; };
    template <int J>
    __device__ static __forceinline__ void pre(const uint32_t* r, int h, const uint8_t* tab, Pf& f) {
        const uint32_t cw = r[5 * (J >> 2) + 1 + (J & 3)];
        f.g0 = *(const gg_u32x2*)(const void*)(tab + 8 * gg_byte(cw, 2 * h));
        f.g1 = *(const gg_u32x2*)(const void*)(tab + 8 * gg_byte(cw, 2 * h + 1));
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t*, int, const Pf& f, int) {
        r4d_u32x4 b;
        b[0] = f.g0.x;
        b[1] = f.g0.y;
        b[2] = f.g1.x;
        b[3] = f.g1.y;
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t* lds) {
        const int tid = (int)threadIdx.x;
        for (int i = tid; i < 256; i += (int)blockDim.x) {
            gg_u32x2 v;
            v.x = gg_wm_pk((float)((i & 3) - 1), (float)(((i >> 2) & 3) - 1));
            v.y = gg_wm_pk((float)(((i >> 4) & 3) - 1), (float)(((i >> 6) & 3) - 1));
            ((gg_u32x2*)(void*)lds)[i] = v;
        }
    }
};

/* Four bf16 byte pools of sixteen levels picked by each nibble of `nib` (one a byte) as two bf16
 * pairs: LV(i) is level i. */
constexpr int gg_wm_q4(int i) { return i; }
template <int (*LV)(int)>
constexpr uint32_t gg_wm_pool_of(int first, int shift) {
    uint32_t w = 0;
    for (int i = 0; i < 4; ++i)
        w |= ((__builtin_bit_cast(uint32_t, (float)LV(first + i)) >> (16 + shift)) & 0xffu) << (8 * i);
    return w;
}
template <int (*LV)(int)>
__device__ __forceinline__ void gg_wm_nib(uint32_t nib, uint32_t* out) {
    constexpr uint32_t L0 = gg_wm_pool_of<LV>(0, 0), L1 = gg_wm_pool_of<LV>(4, 0);
    constexpr uint32_t L2 = gg_wm_pool_of<LV>(8, 0), L3 = gg_wm_pool_of<LV>(12, 0);
    constexpr uint32_t H0 = gg_wm_pool_of<LV>(0, 8), H1 = gg_wm_pool_of<LV>(4, 8);
    constexpr uint32_t H2 = gg_wm_pool_of<LV>(8, 8), H3 = gg_wm_pool_of<LV>(12, 8);
    const uint32_t sel = nib & 0x07070707u, m = ((nib >> 3) & 0x01010101u) * 0xFFu;
    const uint32_t lo = (__builtin_amdgcn_perm(L3, L2, sel) & m) | (__builtin_amdgcn_perm(L1, L0, sel) & ~m);
    const uint32_t hi = (__builtin_amdgcn_perm(H3, H2, sel) & m) | (__builtin_amdgcn_perm(H1, H0, sel) & ~m);
    out[0] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
    out[1] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
}
constexpr int gg_wm_nl(int i) {
    constexpr int kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    return kv[i];
}

/* Q4_K, after stock's Q5_K: the nibble goes to the WMMA as is, d sc scales the group's sum and the
 * min term is -dmin m times the staged rows' 32-value group sums. Slab s is chunks 2c, 2c + 1 of
 * block s >> 1 (c = s & 1); K step J is scale group J >> 1 = (chunk jl, nibble half), l-half J & 1.
 * ql pair i = (chunk 2c + (i >> 1), l-half i & 1). */
template <> struct Wq<GG_Q4_K> : WqBase {
    static constexpr int RAW = 12, SPG = 2, TB = 0, XG = 32, MINS = 1, ROLL = 1, GUARD = 1, PIPE = 0;
    static constexpr uint32_t EARLY = 0x00fu;   /* d / dmin and scales */
    static constexpr float XGK = 1.0f;
    __device__ static __forceinline__ int xoff(int J, int h) { return 16 * J + 8 * h; }
    __device__ static __forceinline__ void lql(const uint8_t* b, int c, int h, int i, uint32_t* r) {
        const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 16 + 32 * (2 * c + (i >> 1)) + 16 * (i & 1) + 8 * h);
        r[4 + 2 * i] = q.x;
        r[5 + 2 * i] = q.y;
    }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int h, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 144;
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = *(gg_gu32a2)(const void*)(b + 4 * i);
#pragma unroll
        for (int i = 0; i < 4; ++i) lql(b, s & 1, h, i, r);
    }
    template <int J>
    __device__ static __forceinline__ void reload(const uint8_t* row, int s, int h, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 144;
        if constexpr (J == 2 || J == 3) lql(b, s & 1, h, J - 2, r);
        if constexpr (J >= 6) lql(b, s & 1, h, J - 4, r);
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int g, int s) {
        const uint32_t qa = gg_byte(r[1], g), qc = gg_byte(r[3], g);
        const uint32_t sc = (s & 1) ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        return gg_wm_fin(gg_h2f(r[0] & 0xffffu)) * (float)sc;
    }
    __device__ static __forceinline__ float mins(const uint32_t* r, int g, int s) {
        const uint32_t qb = gg_byte(r[2], g), qc = gg_byte(r[3], g);
        const uint32_t mn = (s & 1) ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        return -(gg_wm_fin(gg_h2f(r[0] >> 16)) * (float)mn);
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t* r, int, const Pf&, int) {
        constexpr int G = J >> 1, QL = 4 + 2 * (2 * (G >> 1) + (J & 1)), HI = G & 1;
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t p[2];
            gg_wm_nib<gg_wm_q4>((r[QL + w] >> (4 * HI)) & 0x0F0F0F0Fu, p);
            b[2 * w] = p[0];
            b[2 * w + 1] = p[1];
        }
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t*) {}
};

/* IQ4_XS: IQ4_NL's levels with one scale a 32-value sub-block, d (ls - 32). Slab s is sub-blocks
 * 4 (s & 1) .. + 3 of block s >> 1; K steps as IQ4_NL's. */
template <> struct Wq<GG_IQ4_XS> : WqBase {
    static constexpr int RAW = 10, SPG = 2, TB = 0;
    __device__ static __forceinline__ int xoff(int J, int h) { return 32 * (J >> 1) + 16 * (J & 1) + 8 * h; }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int h, uint32_t* r) {
        const uint8_t* b = row + (long long)(s >> 1) * 136;
        r[0] = *(gg_gu32a2)(const void*)b;
        r[1] = *(gg_gu32a2)(const void*)(b + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 8 + 16 * (4 * (s & 1) + i) + 8 * h);
            r[2 + 2 * i] = q.x;
            r[3 + 2 * i] = q.y;
        }
    }
    __device__ static __forceinline__ float scale(const uint32_t* r, int q, int s) {
        const int u = 4 * (s & 1) + q;
        const uint32_t lo = (gg_byte(r[1], u >> 1) >> (4 * (u & 1))) & 15u;
        const uint32_t hi = ((r[0] >> 16) >> (2 * u)) & 3u;
        return gg_wm_fin(gg_h2f(r[0] & 0xffffu)) * (float)((int)(lo | (hi << 4)) - 32);
    }
    template <int J>
    __device__ static __forceinline__ r4d_u32x4 bfrag(const uint32_t* r, int, const Pf&, int) {
        r4d_u32x4 b;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t p[2];
            gg_wm_nib<gg_wm_nl>((r[2 + 2 * (J >> 1) + w] >> (4 * (J & 1))) & 0x0F0F0F0Fu, p);
            b[2 * w] = p[0];
            b[2 * w + 1] = p[1];
        }
        return b;
    }
    __device__ static __forceinline__ void table(uint8_t*) {}
};

template <int T, int MT, bool MOE, typename OT>
__global__ __launch_bounds__(256) void gg_wm_kernel(GgTiledArgs A) {
    using W = Wq<T>;
    using Pf = typename W::Pf;
    constexpr int BM = 16 * MT;
    constexpr int XE = BM * kWmXP;                                  /* bf16 a staged slab */
    constexpr int XGE = W::XG > 0 ? kWmS / W::XG * BM : 0;          /* floats a slab's group sums */
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    __shared__ int s_e, s_r0, s_r1, s_nmt, s_any;
    __shared__ int s_tok[BM];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    int e = 0, r0, r1;
    if constexpr (MOE) {
        /* Slot blockIdx.x -> (expert, its tile), as gg_tiled_kernel. (Chunk-major -- a tile's 256-row
         * chunks together -- wins the all-VRAM bench but costs the real serve ~1.5x: the tiered
         * experts' weights stream better spread across the dispatch.) */
        if (wave == 0) {
            if (lane == 0) s_e = -1;
            const uint32_t slot = blockIdx.x;
            uint32_t base = 0;
            for (int e0 = 0; e0 < A.n_expert; e0 += 32) {
                const int ee = e0 + lane;
                int s = 0, t = 0;
                if (ee < A.n_expert) gg_range(A.off, ee, A.n_expert, A.M, &s, &t);
                const uint32_t tiles = (uint32_t)((t - s + BM - 1) / BM);
                const uint32_t inc = r4d_wave_prefix_u32(tiles, lane);
                const uint32_t tot = (uint32_t)__builtin_amdgcn_readlane((int)inc, 31);
                if (slot < base + tot) {
                    if (slot >= base + inc - tiles && slot < base + inc) {
                        s_e = ee;
                        s_r0 = s + (int)(slot - (base + inc - tiles)) * BM;
                        s_r1 = min(s_r0 + BM, t);
                    }
                    break;
                }
                base += tot;
            }
        }
        __syncthreads();
        e = s_e;
        if (e < 0) return;
        r0 = s_r0;
        r1 = s_r1;
    } else {
        r0 = (int)blockIdx.x * BM;
        r1 = min(r0 + BM, A.M);
    }
    if (tid == 0) {
        s_nmt = 0;
        s_any = 0;
    }
    if (tid < BM) {
        const int i = r0 + tid;
        int tk = -1;
        if (i < r1) {
            if constexpr (MOE) tk = gg_moe_tok(A.sorted, i, A.top_k, A.a_sorted, A.AR);
            else tk = i;
        }
        s_tok[tid] = tk;
    }
    __syncthreads();
    if (tid < BM && s_tok[tid] >= 0) {
        atomicMax(&s_nmt, tid / 16 + 1);
        atomicMax(&s_any, s_tok[tid]);
    }
    __syncthreads();
    const int nmt = __builtin_amdgcn_readfirstlane(s_nmt);   /* 16-row tiles up to the last live row */
    const int n0 = (int)blockIdx.y * kWmBN;
    if (nmt == 0) {
        for (int i = tid; i < (r1 - r0) * kWmBN; i += 256) {
            const int n = n0 + (i & (kWmBN - 1));
            if (n < A.N) gg_put((OT*)A.y + (long long)(r0 + i / kWmBN) * A.y_ld + n, 0.0f);
        }
        return;
    }
    W::table(gg_smem);
    /* Two staged slabs (slab s in buffer s & 1) and, XG > 0, their rows' group sums times XGK,
     * [group][row]. One barrier a slab: slab s + 1 is stored into the other buffer once slab s is
     * computed, and the barrier after it both publishes it and frees buffer s & 1. */
    uint16_t* Xs = (uint16_t*)(void*)(gg_smem + W::TB);
    float* Xg = (float*)(void*)(gg_smem + W::TB + 2 * XE * 2);
    const uint8_t* wb = A.w;
    if constexpr (MOE) wb = A.wtab ? A.wtab[e] : A.w + (long long)e * A.w_es;
    const int h = lane >> 4, c16 = lane & 15;
    const uint8_t* wr[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int n = n0 + wave * 32 + nt * 16 + c16;
        wr[nt] = wb + (long long)(n < A.N ? n : A.N - 1) * A.w_ld;
    }
    /* Activation staging: MT 16-byte chunks a thread a slab (row q >> 4, values 8 (q & 15)); the
     * sixteen chunks of a row are sixteen consecutive lanes, so a group's sum is a shuffle away.
     * A dead row stages a live row (rows are independent; its outputs are written as zeros), so
     * every load is unconditional. */
    const int tany = s_any;
    const uint16_t* xsrc[MT];
    int xdo[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int q = tid + 256 * i, row = q >> 4, kc = (q & 15) * 8;
        const int tk = s_tok[row];
        xsrc[i] = A.x + (long long)(tk >= 0 ? tk : tany) * A.x_ld + kc;
        xdo[i] = row * kWmXP + kc;
    }
    r4d_u32x4 xr[MT];
    auto xload = [&](int s) {
#pragma unroll
        for (int i = 0; i < MT; ++i) xr[i] = *(gg_gu128)(const void*)(xsrc[i] + s * kWmS);
    };
    auto xstore = [&](int b) {
        uint16_t* xs = Xs + b * XE;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            *(r4d_u32x4*)(void*)(xs + xdo[i]) = xr[i];
            if constexpr (W::XG > 0) {
                const int q = tid + 256 * i;
                float sm = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) sm += bf16w_lo(xr[i][k]) + bf16w_hi(xr[i][k]);
                /* Lane-pair (quad) sums by DPP, not an LDS bpermute queued behind the slab's LDS
                 * traffic; every lane of the group then holds the same sum (a + b == b + a) and
                 * stores it. */
                sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0xB1, 0xF, 0xF, false));
                if constexpr (W::XG == 32)
                    sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0x4E, 0xF, 0xF, false));
                Xg[b * XGE + ((q & 15) * 8 / W::XG) * BM + (q >> 4)] = W::XGK * sm;
            }
        }
    };
    const int S = A.K / kWmS;
    /* Weight rows prefetched into L2 three slabs ahead (s_prefetch_data, no VGPRs): every second
     * slab each wave touches its 32 rows' bytes of slabs s + 3, s + 4 (PFL + 1 lines of 128 B), so
     * the register loads a slab ahead hit L2 instead of waiting out DRAM. */
    const uint8_t* prow = gg_sptr(wb + (long long)(n0 + __builtin_amdgcn_readfirstlane(wave) * 32) * A.w_ld);
    const int prmax = __builtin_amdgcn_readfirstlane(A.N - 1 - (n0 + wave * 32));   /* rows past N: the last */
    const long long psb = A.w_ld / S;                                             /* bytes a slab a row */
    const int pfl = (int)min(31LL, (2 * psb + 127) / 128);
    auto prefetch = [&](int s) {
        const uint8_t* p = prow + (long long)min(s + 3, S - 1) * psb;
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
            __builtin_amdgcn_s_prefetch_data(p, pfl);
            if (i < prmax) p += A.w_ld;
        }
    };
    const uint16_t* xa = Xs + c16 * kWmXP;
    const float* xgl = Xg + 8 * h;
    /* The whole K loop for NM live 16-row tiles (NM a constant: no branch splits a step, and its
     * LDS reads issue ahead of the WMMAs). GUARD (Q5_K): one loop for every live count, a tile at
     * a time behind a guard (its branch-free bodies spill). */
    auto run = [&](auto nmc) {
        constexpr int NM = decltype(nmc)::value;
        auto live = [&](int mt) { return !W::GUARD || mt < nmt; };
        gg_v8f acc[NM][2];
#pragma unroll
        for (int i = 0; i < NM; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) acc[i][j] = (gg_v8f)(0.0f);
        /* Raw weight words: the EARLY ones in two sets (slab s computes from set s & 1 while set
         * (s + 1) & 1 loads), the ROLL types' others in one set reloaded in place. */
        uint32_t rE[2][2][W::RAW], rR[2][W::RAW];
        xload(0);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            uint32_t t[W::RAW];
            W::load(wr[nt], 0, h, t);
#pragma unroll
            for (int k = 0; k < W::RAW; ++k) {
                if ((W::EARLY >> k) & 1u) rE[0][nt][k] = t[k];
                else rR[nt][k] = t[k];
            }
        }
        xstore(0);
        xload(1);
        /* B fragments run a K step ahead: step J computes step J + 1's (step 7 the next slab's step
         * 0) after issuing its own WMMAs, which hide the table reads (issued at the step's start)
         * and give the WMMAs' results time before the scale fmas. */
        r4d_u32x4 bf[2][2];
        Pf pf[2];
        lds_barrier();   /* the table (and slab 0) complete before step 0's table reads */
        {
            uint32_t rc[2][W::RAW];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) rc[nt][k] = ((W::EARLY >> k) & 1u) ? rE[0][nt][k] : rR[nt][k];
            if constexpr (W::PIPE) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) W::template pre<0>(rc[nt], h, gg_smem, pf[nt]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) bf[0][nt] = W::template bfrag<0>(rc[nt], h, pf[nt], 0);
            }
        }
        /* Slab s from buffer / raw set PB = s & 1. Step J: (a) step J + 1's A fragments and table
         * reads, (b) its WMMAs, (c) step J + 1's chain inits (CINIT), (d) step J + 1's B fragments,
         * (e) its scale fmas, then the ROLL reloads. */
        auto slab = [&](auto pc, int s) {
            constexpr int PB = decltype(pc)::value;
            uint32_t rc[2][W::RAW];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) rc[nt][k] = ((W::EARLY >> k) & 1u) ? rE[PB][nt][k] : rR[nt][k];
            /* Every load is unconditional (past the end they reread the last slab): a load skipped
             * on some path leaves the wait-count pass assuming the worst, a wait for the loads just
             * issued. */
            const int sn = s + 1 < S ? s + 1 : s;
            if constexpr (PB == 0) prefetch(s);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t t[W::RAW];
                W::load(wr[nt], sn, h, t);   /* the non-early words' loads are dead */
#pragma unroll
                for (int k = 0; k < W::RAW; ++k)
                    if ((W::EARLY >> k) & 1u) rE[PB ^ 1][nt][k] = t[k];
            }
            const uint16_t* xb = xa + PB * XE;
            const float* xg = xgl + PB * XGE;
            gg_v8f P[NM][2];
            r4d_u32x4 af[2][NM];
            gg_v8f ci[NM];
#pragma unroll
            for (int mt = 0; mt < NM; ++mt) {
                if (live(mt)) {
                    af[0][mt] = *(const r4d_u32x4*)(const void*)(xb + mt * 16 * kWmXP + W::xoff(0, h));
                    if constexpr (W::CINIT && W::PIPE) ci[mt] = *(const gg_v8f*)(const void*)(xg + mt * 16);
                }
            }
            gg_for<8>([&](auto jc) {
                constexpr int J = decltype(jc)::value, C = J & 1;
                /* (a) */
                if constexpr (!W::PIPE) {   /* (Pf is empty) */
                    if constexpr (J < 7) {
#pragma unroll
                        for (int mt = 0; mt < NM; ++mt)
                            if (live(mt))
                                af[C ^ 1][mt] = *(const r4d_u32x4*)(const void*)(xb + mt * 16 * kWmXP + W::xoff(J + 1, h));
                    }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) bf[C][nt] = W::template bfrag<J>(rc[nt], h, pf[nt], s);
                } else if constexpr (J < 7) {
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
                        if (live(mt))
                            af[C ^ 1][mt] = *(const r4d_u32x4*)(const void*)(xb + mt * 16 * kWmXP + W::xoff(J + 1, h));
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) W::template pre<J + 1>(rc[nt], h, gg_smem, pf[nt]);
                } else {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                        for (int k = 0; k < W::RAW; ++k) rc[nt][k] = ((W::EARLY >> k) & 1u) ? rE[PB ^ 1][nt][k] : rR[nt][k];
                        W::template pre<0>(rc[nt], h, gg_smem, pf[nt]);
                    }
                }
                gg_v8f g8[NM];
                if constexpr (W::MINS && W::PIPE && J % W::SPG == W::SPG - 1) {
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
                        if (live(mt)) g8[mt] = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
                }
                /* (b) */
#pragma unroll
                for (int mt = 0; mt < NM; ++mt) {
                    if (live(mt)) {
                        if constexpr (J % W::SPG == 0) {
                            gg_v8f c0 = (gg_v8f)(0.0f);
                            if constexpr (W::CINIT && W::PIPE) c0 = ci[mt];
                            else if constexpr (W::CINIT) c0 = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) P[mt][nt] = gg_wmma(af[C][mt], bf[C][nt], c0);
                        } else {
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) P[mt][nt] = gg_wmma(af[C][mt], bf[C][nt], P[mt][nt]);
                        }
                    }
                }
                /* (c) */
                if constexpr (W::CINIT && W::PIPE && J < 7 && (J + 1) % W::SPG == 0) {
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
                        if (live(mt)) ci[mt] = *(const gg_v8f*)(const void*)(xg + ((J + 1) * 16 / W::XG) * BM + mt * 16);
                }
                /* (d) */
                if constexpr (W::PIPE) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        bf[C ^ 1][nt] = W::template bfrag<(J + 1) & 7>(rc[nt], h, pf[nt], J < 7 ? s : sn);
                }
                /* (e) */
                if constexpr (J % W::SPG == W::SPG - 1) {
                    float sc[2], mn[2];
                    if constexpr (J < 7 || !W::PIPE) {
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            sc[nt] = W::scale(rc[nt], J / W::SPG, s);
                            if constexpr (W::MINS) mn[nt] = W::mins(rc[nt], J / W::SPG, s);
                        }
                    } else {   /* rc is the next slab's now: this slab's words */
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            uint32_t ro[W::RAW];
#pragma unroll
                            for (int k = 0; k < W::RAW; ++k) ro[k] = ((W::EARLY >> k) & 1u) ? rE[PB][nt][k] : rR[nt][k];
                            sc[nt] = W::scale(ro, J / W::SPG, s);
                            if constexpr (W::MINS) mn[nt] = W::mins(ro, J / W::SPG, s);
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt) {
                        if (live(mt)) {
                            if constexpr (W::MINS && !W::PIPE) g8[mt] = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                                for (int q = 0; q < 8; ++q) {
                                    acc[mt][nt][q] = __builtin_fmaf(P[mt][nt][q], sc[nt], acc[mt][nt][q]);
                                    if constexpr (W::MINS) acc[mt][nt][q] = __builtin_fmaf(g8[mt][q], mn[nt], acc[mt][nt][q]);
                                }
                        }
                    }
                    /* The step's sums here (each value its own VGPR, so they stay in-place v_fmac /
                     * dual-issue), not sunk past the slab with every P kept live. */
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) gg_pin8(acc[mt][nt]);
                }
                if constexpr (W::ROLL) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) W::template reload<J>(wr[nt], sn, h, rR[nt]);
                }
                /* Mid-slab: stage slab s + 1 into the other buffer (its loads, issued mid-slab s - 1,
                 * had a slab to land) and start slab s + 2's; the slab's remaining steps hide it. The
                 * barrier after the slab both publishes s + 1 and frees this buffer (the last slab
                 * stages a buffer nobody reads). */
                if constexpr (J == 3) {
                    xstore(PB ^ 1);
                    xload(s + 2 < S ? s + 2 : S - 1);
                }
                /* A step's reads issue together, but no further ahead: hoisting the next steps'
                 * fragments spills the wide-block types. */
                __builtin_amdgcn_sched_barrier(0);
            });
            lds_barrier();
        };
        for (int s = 0; s + 1 < S; s += 2) {
            slab(std::integral_constant<int, 0>{}, s);
            slab(std::integral_constant<int, 1>{}, s + 1);
        }
        if (S & 1) slab(std::integral_constant<int, 0>{}, S - 1);   /* K = 640: five slabs */
        gg_for<MT>([&](auto mc) {
            constexpr int mt = decltype(mc)::value;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = n0 + wave * 32 + nt * 16 + c16;
                if (n >= A.N) continue;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int lr = mt * 16 + 8 * h + q, row = r0 + lr;
                    if (row >= r1) continue;
                    float v = 0.0f;
                    if constexpr (mt < NM) v = s_tok[lr] >= 0 ? acc[mt][nt][q] : 0.0f;
                    gg_put((OT*)A.y + (long long)row * A.y_ld + n, v);
                }
            }
        });
    };
    if constexpr (W::GUARD) {
        run(std::integral_constant<int, MT>{});
    } else {
        gg_for<MT>([&](auto ic) {
            constexpr int NM = decltype(ic)::value + 1;
            if (nmt == NM) run(std::integral_constant<int, NM>{});
        });
    }
}

constexpr int kWmMT = 3;                 /* 16-row tiles a block */

template <int T>
int gg_launch_wm_t(RadStream s, bool moe, bool f32out, const GgTiledArgs& A, dim3 grid) {
    constexpr int BM = 16 * kWmMT;
    constexpr int XGE = Wq<T>::XG > 0 ? kWmS / (Wq<T>::XG > 0 ? Wq<T>::XG : 1) * BM : 0;
    const unsigned lds = (unsigned)(Wq<T>::TB + 2 * BM * kWmXP * 2 + 2 * XGE * 4);
    if (moe) return R4D_EMIT(s, (gg_wm_kernel<T, kWmMT, true, uint16_t>), grid, dim3(256), lds, A);
    if (f32out) return R4D_EMIT(s, (gg_wm_kernel<T, kWmMT, false, float>), grid, dim3(256), lds, A);
    return R4D_EMIT(s, (gg_wm_kernel<T, kWmMT, false, uint16_t>), grid, dim3(256), lds, A);
}

}  /* namespace */

/* Q4G_NO_WMMA: "1" turns every matrix-core row off, a list ("iq3_s,q2_0") only those types'. */
static bool wm_off(int ty) {
    static const char* const e = std::getenv("Q4G_NO_WMMA");
    if (!e || !*e || !std::strcmp(e, "0")) return false;
    const char* name = ty == GG_IQ2_S ? "iq2_s" : ty == GG_IQ3_S ? "iq3_s" : ty == GG_Q2_0 ? "q2_0"
                     : ty == GG_Q4_K ? "q4_K" : ty == GG_IQ4_XS ? "iq4_xs" : "iq4_nl";
    return !std::strcmp(e, "1") || std::strstr(e, name) != nullptr;
}

bool q4g_wm_ok(int ty, int K) {
    if (K % kWmS || wm_off(ty)) return false;
    switch (ty) {
    case GG_IQ2_S: return K % 256 == 0;
    case GG_IQ4_NL: return true;
    case GG_IQ3_S: return K % 256 == 0;
    case GG_Q2_0: return true;
    case GG_Q4_K:
    case GG_IQ4_XS: return K % 256 == 0;
    default: return false;
    }
}

int q4g_launch_wm(RadStream s, int ty, bool moe, bool f32out, const GgTiledArgs& A) {
    constexpr int BM = 16 * kWmMT;
    /* At most one partial block an expert. */
    const dim3 grid((unsigned)((A.M + BM - 1) / BM + (moe ? A.n_expert : 0)), (unsigned)((A.N + kWmBN - 1) / kWmBN));
    if (grid.y > 65535u) return R4D_NO(RAD_E_SHAPE);
    switch (ty) {
    case GG_IQ2_S: return gg_launch_wm_t<GG_IQ2_S>(s, moe, f32out, A, grid);
    case GG_IQ2_S2: return gg_launch_wm_t<GG_IQ2_S2>(s, moe, f32out, A, grid);
    case GG_IQ4_NL: return gg_launch_wm_t<GG_IQ4_NL>(s, moe, f32out, A, grid);
    case GG_IQ3_S: return gg_launch_wm_t<GG_IQ3_S>(s, moe, f32out, A, grid);
    case GG_Q2_0: return gg_launch_wm_t<GG_Q2_0>(s, moe, f32out, A, grid);
    case GG_Q4_K: return gg_launch_wm_t<GG_Q4_K>(s, moe, f32out, A, grid);
    case GG_IQ4_XS: return gg_launch_wm_t<GG_IQ4_XS>(s, moe, f32out, A, grid);
    default: return R4D_NO(RAD_E_DTYPE);
    }
}
