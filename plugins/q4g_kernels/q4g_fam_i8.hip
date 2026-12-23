/* q4g_fam_i8.hip -- int8 expert-decode family (kernel TU split, .pi/PLAN-kernels-split.md):
 * env switches, I8U specs, the i8 kernels and the ty-keyed gg_i8_moe entry. Move-don't-rewrite
 * out of q4g_kernels.hip; the instantiation matrix must stay identical (oracle-gated). */
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "q4g_fam.h"
#include "q4g_rows.h"
#include "q4g_devshim.h"

/* ===== PROTOTYPE (not served): iq2_s experts, decode band (one or two tokens), int8 x int8. Weights stay exact:
 * the grid's int8 magnitudes get their signs by byte arithmetic and go through v_dot4_i32_iu8 against the
 * activations, quantised per 32 values (symmetric, amax / 127, round to nearest) when staged; one f32 scale a
 * sub-block half. The activations are the only approximation. */
int q4g_proto_i8 = std::getenv("Q4G_I8") ? std::atoi(std::getenv("Q4G_I8")) : 0;
/* Q4G_FORCE_DECODE=1 (test only): iq2_s experts take the decode band at any token count, so a prompt goes through
 * the same kernel as decoding (the exact one, or the int8 one with Q4G_I8=1), for the output test. */
/* Q4G_I8_TYPES=iq2_s,iq4_nl,iq3_s,q2_0,iq3_xxs,iq2_xxs,iq2_xs,iq1_m (default all): which types take the int8 kernel when Q4G_I8=1. */
static bool q4g_i8_type(int ty) {
    static const char* const e = std::getenv("Q4G_I8_TYPES");
    if (!e) return true;
    const char* name = ty == GG_IQ2_S ? "iq2_s" : ty == GG_IQ3_S ? "iq3_s" : ty == GG_Q2_0 ? "q2_0" : ty == GG_IQ3_XXS ? "iq3_xxs"
                     : ty == GG_IQ2_XXS ? "iq2_xxs" : ty == GG_IQ2_XS ? "iq2_xs" : ty == GG_IQ1_M ? "iq1_m" : "iq4_nl";
    return std::strstr(e, name) != nullptr;
}
/* Q4G_I8_MAXM (q4g_rows.h): the most token rows of an expert step the int8 kernels are built for (default 4: two
 * requests' decode and depth-1 verify). Q4G_I8_ROWS picks the cap at run time, up to it (default: it): with S sequences at MTP depth 1
 * a step has 2 S rows. Each row's staging, dot, multiply-add order and wave sum are its own, so a row's bits are the
 * same whatever else is in the step; only a row past the cap changes, to the exact kernel's bits. */
static const int q4g_i8_rows = [] {
    const int v = q4g_i8_rows_cap();
    if (v != Q4G_I8_MAXM && std::getenv("Q4G_I8"))
        std::fprintf(stderr, "q4g: Q4G_I8_ROWS=%d: int8 expert kernels on steps of up to %d token rows (build cap %d)\n",
                     v, v, Q4G_I8_MAXM);
    return v;
}();
/* The block types gg_i8_kernel has a dot for. */
bool q4g_i8_has(int ty) {
    return ty == GG_IQ2_S || ty == GG_IQ4_NL || ty == GG_IQ3_S || ty == GG_Q2_0 || ty == GG_IQ3_XXS || ty == GG_IQ2_XXS ||
           ty == GG_IQ2_XS || ty == GG_IQ1_M;
}
/* Q4G_I8_UPQ2 (default 1, read once at load): q2_0 experts wider than 1024 values (a gate or up) take the int8 kernel's
 * gate_up forms (GG_Q2_0U: rows issued together, activations held); 0 keeps the down form. The same bits. */
int q4g_i8_upq2 = std::getenv("Q4G_I8_UPQ2") ? std::atoi(std::getenv("Q4G_I8_UPQ2")) : 1;
const bool q4g_force_decode = std::getenv("Q4G_FORCE_DECODE") != nullptr;
/* The int8 kernel's load forms (gg_i8_kernel's OPT), each off unless its variable is 1; read at load, as Q4G_I8 is.
 * Not static, so a test (moe_bench) can set them. */
static int q4g_env1(const char* n) { const char* e = std::getenv(n); return e && std::atoi(e) == 1 ? 1 : 0; }
int q4g_i8_early = q4g_env1("Q4G_I8_EARLY");   /* B2 step 1: gate_up first-row loads before the LDS setup */
int q4g_i8_pipe = q4g_env1("Q4G_I8_PIPE");     /* B2 step 2: gate_up row r + 1 loaded while row r decodes */
int q4g_i8_wide = q4g_env1("Q4G_I8_WIDE");     /* gate_up row loads issued together */
int q4g_i8_tri = q4g_env1("Q4G_I8_TRI");       /* B1: down types at K <= 1024, three rows a wave */
/* B19: Q4G_I8_HOLD=1, 2 or 3, gate_up types, the row loop's scales (1), also the first unit's activations (2) or all
 * three units' activations (3) held in registers; 0 or unset is the kernel as it was. Ignored with EARLY or PIPE. */
static int q4g_env_hold() {
    const char* e = std::getenv("Q4G_I8_HOLD");
    const int v = e ? std::atoi(e) : 0;
    if (v < 1 || v > 3) return 0;
    std::fprintf(stderr, "q4g: Q4G_I8_HOLD=%d: int8 gate_up rows hold their activations in registers\n", v);
    return v;
}
int q4g_i8_hold = q4g_env_hold();
/* Q4G_I8_QUAD=1: steps of 3 or more token rows take the int8 kernel in passes of 4 rows (kI8Quad), so an expert with
 * up to 4 rows in the step reads each weight row once. Only in a build whose token cap is above 2 (Q4G_I8_MAXM); NT
 * and the early/pipe forms keep passes of 2 (the same bits either way: tests/quad_check.sh, tests/rows_check.sh). */
int q4g_i8_quad = q4g_env1("Q4G_I8_QUAD");
/* G10: see kI8Uni. ON by default (pat, 2026-12-17: bit-identical text over 6 boots, ms/step 18.60 vs 18.70, never more
 * VGPRs); Q4G_I8_UNI=0 turns it off. Off in a wave64 bench build (Q4G_W64_BENCH): readfirstlane is per hardware wave. */
static int q4g_env_uni() {
#ifdef Q4G_W64_BENCH
    return 0;
#else
    const char* e = std::getenv("Q4G_I8_UNI");
    if (e && std::atoi(e) == 0 && e[0] == '0') return 0;
    return 1;
#endif
}
int q4g_i8_uni = q4g_env_uni();
/* G10: Q4G_I8_UNIP=1 (off by default, needs UNI): the expert's weight base pointer in SGPRs too, see kI8UniP.
 * Q4G_I8_WAVES=n (n = 10, 12 or 14, off by default): the gate_up forms pinned to n waves per SIMD (amdgpu_waves_per_eu), see kI8WavesShift. */
static int q4g_env_n(const char* name, const char* what, int lo, int hi) {
    const char* e = std::getenv(name);
    const int v = e ? std::atoi(e) : 0;
    if (v < lo || v > hi) return 0;
    std::fprintf(stderr, "q4g: %s=%d: %s\n", name, v, what);
    return v;
}
int q4g_i8_unip = q4g_env_n("Q4G_I8_UNIP", "int8 expert kernels hold the expert's weight pointer in SGPRs", 1, 1);
int q4g_i8_waves = q4g_env_n("Q4G_I8_WAVES", "gate_up int8 kernels pinned to this many waves per SIMD (10, 12 or 14 only)", 10, 14);
/* C1: Q4G_I8_CU=1 launches gg_i8_cu_kernel (CU mode) for the served int8 forms; see that kernel. */
static int q4g_env_cu() {
    if (!q4g_env1("Q4G_I8_CU")) return 0;
    std::fprintf(stderr, "q4g: Q4G_I8_CU=1: int8 expert kernels in CU mode\n");
    return 1;
}
int q4g_i8_cu = q4g_env_cu();
static int q4g_i8_opt_up() { return q4g_i8_early | (q4g_i8_pipe << 1) | (q4g_i8_wide << 2); }
namespace {
__device__ __forceinline__ int gg_sd4(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
}
/* grid magnitudes (4 bytes) with the sign bits s4 (bit t = value t negative) applied: two's complement a byte at a
 * time; the magnitudes are at most 43, so no byte carries into the next. */
__device__ __forceinline__ uint32_t gg_signw(uint32_t g, uint32_t s4) {
    const uint32_t b1 = (s4 * 0x00204081u) & 0x01010101u;
    return (g ^ (b1 * 0xFFu)) + b1;
}
/* One 32-value unit of a weight row against up to two quantised activation rows: out[m] = the unit's dot product in
 * f32 with the weight's own scales folded in (the activation scale is applied by the caller). */
template <int TY> struct I8U;
/* The types served as an expert's gate and up (K = 2560), which take the gate_up forms below. */
constexpr bool gg_i8_up(int ty) {
    return ty == GG_IQ2_S || ty == GG_IQ2_S2 || ty == GG_IQ3_S || ty == GG_IQ3_XXS || ty == GG_IQ2_XXS || ty == GG_IQ2_XS ||
           ty == GG_IQ1_M || ty == GG_Q2_0U;
}
template <> struct I8U<GG_IQ2_S> {
    static constexpr bool PERM = false;
    template <int RM = 2>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        const float d = gg_h2f(r[0]);
        const uint32_t qh = r[3] & 0xffu, sc = r[3] >> 8;
        const float db0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f, db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        int i01[RM] = {}, i23[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t gi = gg_byte(r[1], G) | (((qh >> (2 * G)) & 3u) << 8);
            const uint32_t sg = gg_byte(r[2], G);
            const uint32_t wl = gg_signw(grid[2 * gi], sg & 0xFu), wh = gg_signw(grid[2 * gi + 1], sg >> 4);
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                if (m < mc) {
                    const int sdot = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], 0));
                    if (G < 2) i01[m] += sdot; else i23[m] += sdot;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = db0 * (float)i01[m] + db1 * (float)i23[m];
    }
};
/* sb2 (q4g_sb2.h): the same raw words as iq2_s, so the same dot. */
template <> struct I8U<GG_IQ2_S2> : I8U<GG_IQ2_S> {};
/* iq4_nl: the 16 int8 values sit in four registers; a byte of 4-bit indices becomes int8 by two byte permutes and a select. */
template <> struct I8U<GG_IQ4_NL> {
    static constexpr bool PERM = false;
    /* kvalues_iq4nl = -127 -104 -83 -65 -49 -35 -22 -10 | 1 13 25 38 53 69 89 113 as little-endian dwords: */
    static constexpr uint32_t T0L = 0xBFAD9881u, T0H = 0xF6EADDCFu, T1L = 0x26190D01u, T1H = 0x71594535u;
    __device__ static __forceinline__ uint32_t cv(uint32_t idx4) {
        const uint32_t sel = idx4 & 0x07070707u;
        const uint32_t a = __builtin_amdgcn_perm(T0H, T0L, sel), b = __builtin_amdgcn_perm(T1H, T1L, sel);
        const uint32_t m = ((idx4 >> 3) & 0x01010101u) * 0xFFu;
        return (b & m) | (a & ~m);
    }
    template <int RM = 2>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t*, const uint32_t* const* xp, const int*, int mc, float* out) {
        const float d = gg_h2f(r[0]);
        int acc[RM] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = r[1 + i];
            const uint32_t wl = cv(w & 0x0F0F0F0Fu), wh = cv((w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int m = 0; m < RM; ++m)
                if (m < mc) acc[m] = gg_sd4(wh, xp[m][4 + i], gg_sd4(wl, xp[m][i], acc[m]));
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = d * (float)acc[m];
    }
};
template <> struct I8U<GG_IQ3_S> {
    static constexpr bool PERM = false;
    template <int RM = 2>
    __device__ static __forceinline__ void dot(const uint32_t* r, int u, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        const uint32_t qh = (r[0] >> 16) & 0xffu;
        const uint32_t n = ((r[0] >> 24) >> (4 * (u & 1))) & 0xFu;
        const float db = gg_h2f(r[0] & 0xffffu) * (float)(int)(1 + 2 * n);
        const uint32_t sgw = r[3];
        int acc[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t cw = r[1 + (G >> 1)];
            const uint32_t g0 = grid[gg_byte(cw, 2 * (G & 1)) | (((qh >> (2 * G)) & 1u) << 8)];
            const uint32_t g1 = grid[gg_byte(cw, 2 * (G & 1) + 1) | (((qh >> (2 * G + 1)) & 1u) << 8)];
            const uint32_t sg = gg_byte(sgw, G);
            const uint32_t wl = gg_signw(g0, sg & 0xFu), wh = gg_signw(g1, sg >> 4);
#pragma unroll
            for (int m = 0; m < RM; ++m)
                if (m < mc) acc[m] = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], acc[m]));
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = db * (float)acc[m];
    }
};
/* q2_0: codes 0..3 (weight = code - 1). The activation is staged in plane order (PERM): dword 4 h + t holds values
 * 16 h + 4 k + t, k = 0..3, so a plane of the weight word, (w >> 2t) & 0x03030303, meets it byte for byte. The "-1" is
 * the activation's sum, taken once at staging. */
template <> struct I8U<GG_Q2_0> {
    static constexpr bool PERM = true;
    template <int RM = 2>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t*, const uint32_t* const* xp, const int* isum, int mc, float* out) {
        const float d = gg_h2f(r[0]);
        int acc[RM] = {};
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t pl = (r[1 + h] >> (2 * t)) & 0x03030303u;
#pragma unroll
                for (int m = 0; m < RM; ++m)
                    if (m < mc) acc[m] = gg_sd4(pl, xp[m][4 * h + t], acc[m]);
            }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = d * (float)(acc[m] - isum[m]);
    }
};
#ifdef Q4G_I8
template <> struct I8U<GG_IQ3_XXS> {
    static constexpr bool PERM = false;
    template <int RM = 2>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        const uint32_t aux = r[3];
        const float db = gg_h2f(r[0]) * (0.5f + (float)(aux >> 28)) * 0.5f;
        int acc[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t cw = r[1 + (G >> 1)];
            const uint32_t g0 = grid[gg_byte(cw, 2 * (G & 1))], g1 = grid[gg_byte(cw, 2 * (G & 1) + 1)];
            const uint32_t sx = (aux >> (7 * G)) & 127u;
            const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
            const uint32_t wl = gg_signw(g0, sg & 0xFu), wh = gg_signw(g1, sg >> 4);
#pragma unroll
            for (int m = 0; m < RM; ++m)
                if (m < mc) acc[m] = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], acc[m]));
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = db * (float)acc[m];
    }
};
#endif
/* iq2_xxs: one scale a sub-block, the signs and their parity as iq3_xxs', iq2's grid bytes (8, 25, 43). */
template <> struct I8U<GG_IQ2_XXS> {
    static constexpr bool PERM = false;
    template <int RM = 2>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        const float db = gg_h2f(r[0]) * (0.5f + (float)(r[2] >> 28)) * 0.25f;
        int acc[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t gi = gg_byte(r[1], G), sx = (r[2] >> (7 * G)) & 127u;
            const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
            const uint32_t wl = gg_signw(grid[2 * gi], sg & 0xFu), wh = gg_signw(grid[2 * gi + 1], sg >> 4);
#pragma unroll
            for (int m = 0; m < RM; ++m)
                if (m < mc) acc[m] = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], acc[m]));
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = db * (float)acc[m];
    }
};
/* iq2_xs: iq2_s' two scales a sub-block. */
template <> struct I8U<GG_IQ2_XS> {
    static constexpr bool PERM = false;
    template <int RM = 2>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        const float d = gg_h2f(r[0] & 0xffffu);
        const float db0 = d * (0.5f + (float)((r[0] >> 16) & 0xFu)) * 0.25f, db1 = d * (0.5f + (float)((r[0] >> 20) & 0xFu)) * 0.25f;
        int i01[RM] = {}, i23[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t q = (r[1 + (G >> 1)] >> (16 * (G & 1))) & 0xffffu, gi = q & 511u, sx = q >> 9;
            const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
            const uint32_t wl = gg_signw(grid[2 * gi], sg & 0xFu), wh = gg_signw(grid[2 * gi + 1], sg >> 4);
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                if (m < mc) {
                    const int sdot = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], 0));
                    if (G < 2) i01[m] += sdot; else i23[m] += sdot;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = db0 * (float)i01[m] + db1 * (float)i23[m];
    }
};
/* iq1_m: eight times a weight's grid + delta is the odd integer 8 g +- 1, so the weights stay exact as int8 (-9 .. 9) and the
 * eighth joins the scale. From the table's byte b = g + 1: 8 b - 7 or 8 b - 9 a byte at a time; adding the constant's low
 * seven bits and flipping the top one is that sum with no carry between bytes (8 b + 0x79 <= 0x89). */
template <> struct I8U<GG_IQ1_M> {
    static constexpr bool PERM = false;
    template <int RM = 2>
    __device__ static __forceinline__ void dot(const uint32_t* r, int u, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        using Q = Gg<GG_IQ1_M>;
        const float d = gg_h2f(Q::d16(r[0], r[1])) * 0.125f;
        const uint32_t s6 = Q::sc6(r, u);
        const float dl0 = d * (float)(int)(2 * (s6 & 7u) + 1), dl1 = d * (float)(int)(2 * (s6 >> 3) + 1);
        int i01[RM] = {}, i23[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t h = (r[3] >> (4 * G)) & 15u, gi = gg_byte(r[2], G) | ((h & 7u) << 8);
            const uint32_t k7 = (h & 8u) ? 0x77777777u : 0x79797979u;
            const uint32_t wl = ((grid[2 * gi] << 3) + k7) ^ 0x80808080u, wh = ((grid[2 * gi + 1] << 3) + k7) ^ 0x80808080u;
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                if (m < mc) {
                    const int sdot = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], 0));
                    if (G < 2) i01[m] += sdot; else i23[m] += sdot;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = dl0 * (float)i01[m] + dl1 * (float)i23[m];
    }
};
template <> struct I8U<GG_Q2_0U> : I8U<GG_Q2_0> {};
/* OPT: the forms behind the runtime switches (read at load, as Q4G_I8 is; all off is the kernel as it was). Each acts
 * only on the types it names and changes only when weight loads are issued: the same bytes reach the same registers,
 * and the arithmetic, its order and r4d_wave_sum are as before, so every output is the same.
 *   kI8Early  Q4G_I8_EARLY=1  gate_up types (iq2_s and its sb2 form, iq3_s, iq3_xxs): each wave finds the expert its block takes first
 *                             (the same walk and values as the live list) and loads its first row, all three units at
 *                             once, before the grid table and the staging go into LDS, so the loads are in flight
 *                             under that setup; the row loop then skips its loads once.
 *   kI8Pipe   Q4G_I8_PIPE=1   gate_up types: also load row r + 1 while row r decodes.
 *   kI8Wide   Q4G_I8_WIDE=1   gate_up types: the row loop issues a row's three units unconditionally (a lane past
 *                             the row's end loads the row's last unit and does not use it), so they go out together.
 * Pipe and Wide take the gate_up kernels past today's 93-107 VGPRs (about 123-154 on clang 20): kept only if
 * moe_bench is faster, since the same idea on the exact kernel lost to register pressure.
 *   kI8Tri    Q4G_I8_TRI=1    down types (q2_0, iq4_nl) at K <= 1024 (K = 640: 20 units, lanes 20-31 idle): three
 *                             rows a wave, one in each F slot (rows rg, rg + 1, rg + 2 of the item's row groups),
 *                             loaded together (an idle lane loads the row's last unit and does not use it). Each row
 *                             keeps lane = unit, its one F term (0 + scale x unit dot) and the same r4d_wave_sum. */
constexpr int kI8Early = 1, kI8Pipe = 2, kI8Wide = 4, kI8Tri = 8;
/* B3 (Q4G_FOLD_SILU): the down types' staging reads [gate | up] rows and computes silu_mul (gg_silu_x8). */
constexpr int kI8Silu = 16;
/* Q4G_I8_QUAD=1: passes of 4 token rows (needs a Q4G_I8_MAXM >= 3 build, i8m4); see q4g_i8_body.inc's RM. */
constexpr int kI8Quad = 256;
/* B8 (Q4G_NT_MOE): the weight reads hinted non-temporal (Gg<T>::load's NT). */
constexpr int kI8Nt = 32;
/* G10 (Q4G_I8_UNI): the wave-uniform values (the wave's row, the expert, its row range) go through readfirstlane, so the
 * row address and loop bounds live in SGPRs. The same arithmetic on the same values: the same bits. Not with EARLY, PIPE,
 * NT or hold forms 1 and 2 (the forms served are OPT 0, WIDE, TRI, silu and hold 3). */
constexpr int kI8Uni = 512;
constexpr int kI8UniP = 2048;          /* G10: the expert's weight base pointer through gg_uniform (UNI forms only) */
constexpr int kI8WavesShift = 12;      /* G10: bits 12-15: waves per SIMD the kernel is pinned to (gg_i8_wv_kernel); 0 = none */
/* B19 (Q4G_I8_HOLD): bits 6-7 = the hold form, gate_up types only, not with kI8Early or kI8Pipe (their `held` rows).
 * After the staging barrier each lane loads, once a pass of token rows, the values the row loop re-reads from LDS for
 * every weight row of the item: form 1 the six activation scales sx[m * ng + V] (3 units x 2 rows), form 2 also the
 * F = 0 unit's int8 activations (2 rows x 8 words), form 3 all three units' (2 x 3 x 8 words). They come from the same
 * LDS addresses after the same barrier and nothing writes those addresses until the next pass's barrier, so the dot
 * and the multiply-add see the same values in the same order: the output is the same bits. */
constexpr int kI8HoldShift = 6;
}  /* namespace */
#ifdef Q4G_I8
/* CH `r4dchain`: the chained form (r4d_chain.h); every block reaches the add. */
template <int TY, class CH = R4dUnchained, int OPT = 0>
__global__ __launch_bounds__(kGgThreads) void gg_i8_kernel(GgGemvArgs A) {
#include "q4g_i8_body.inc"
}
/* C1 (Q4G_I8_CU=1, plan 0m item 7; off by default): the same kernel built in CU mode (the compute-unit mode, as
 * -mcumode, for this function only): a block's waves run on one compute unit's two SIMDs and share its L0 and LDS
 * instead of a work-group processor's four. Same source, same instructions apart from the mode's own scheduling and
 * cache use, so the same bits. Launched only for the served forms: OPT 0, WIDE (4), TRI (8) and the silu fold (16, 24).
 * shortcut: the rocm-10 clang has no `cumode` target feature and warns and ignores it, so this kernel is today a
 * plain duplicate of gg_i8_kernel and Q4G_I8_CU is a no-op; restore the attribute on a toolchain that honours it. */
template <int TY, class CH = R4dUnchained, int OPT = 0>
__global__ __launch_bounds__(kGgThreads) __attribute__((amdgpu_waves_per_eu((OPT >> kI8WavesShift) & 15, (OPT >> kI8WavesShift) & 15)))
void gg_i8_wv_kernel(GgGemvArgs A) {
#include "q4g_i8_body.inc"
}
template <int TY, class CH = R4dUnchained, int OPT = 0>
__global__ __launch_bounds__(kGgThreads) void gg_i8_cu_kernel(GgGemvArgs A) {
#include "q4g_i8_body.inc"
}
#endif


#ifdef Q4G_I8
/* One int8 expert launch: gg_i8_kernel, or with C1 (q4g_i8_cu) its CU-mode twin for the forms it is built for. */
template <int T, class CH, int O>
int gg_i8_emit(RadStream s, dim3 g8, unsigned lds8, const GgGemvArgs& A) {
    constexpr int kHoldForm = (O >> kI8HoldShift) & 3, kWv = (O >> kI8WavesShift) & 15;
    constexpr bool kUpT = gg_i8_up(T);
    if constexpr (!(O & (kI8Uni | kI8Early | kI8Pipe | kI8Nt)) && (kHoldForm == 0 || kHoldForm == 3))
        if (q4g_i8_uni) return gg_i8_emit<T, CH, O | kI8Uni>(s, g8, lds8, A);
    if constexpr ((O & kI8Uni) && !(O & kI8UniP) && kWv == 0)
        if (q4g_i8_unip) return gg_i8_emit<T, CH, O | kI8UniP>(s, g8, lds8, A);
    if constexpr ((O & kI8Uni) && kWv == 0 && kUpT)
    {
        if (q4g_i8_waves == 10) return gg_i8_emit<T, CH, O | (10 << kI8WavesShift)>(s, g8, lds8, A);
        if (q4g_i8_waves == 12) return gg_i8_emit<T, CH, O | (12 << kI8WavesShift)>(s, g8, lds8, A);
        if (q4g_i8_waves == 14) return gg_i8_emit<T, CH, O | (14 << kI8WavesShift)>(s, g8, lds8, A);
    }
    if constexpr (kWv != 0)
        return R4D_EMIT(s, (gg_i8_wv_kernel<T, CH, O>), g8, dim3(kGgThreads), lds8, A);
    if constexpr (O == 0 || O == kI8Wide || O == kI8Tri || O == kI8Silu || O == (kI8Silu | kI8Tri))
        if (q4g_i8_cu) return R4D_EMIT(s, (gg_i8_cu_kernel<T, CH, O>), g8, dim3(kGgThreads), lds8, A);
    return R4D_EMIT(s, (gg_i8_kernel<T, CH, O>), g8, dim3(kGgThreads), lds8, A);
}
#endif

/* The i8 gate + per-type dispatch gg_moe's decode band used to inline: 0 = not taken (fall
 * through to the gemv path), else the launch result. Args are exactly what the gate read. */
int gg_i8_moe(RadStream s, int ty, int lt, bool chain, int xf, bool force_dec,
              long long K, long long tokens, long long L, int ipe, GgGemvArgs& A, bool* taken) {
    *taken = false;
#ifdef Q4G_I8
        if (q4g_proto_i8 && q4g_i8_has(ty) && q4g_i8_type(ty) && K <= 3072 && (tokens <= q4g_i8_rows || force_dec) &&
            (xf == kXfNone || ty == GG_Q2_0 || ty == GG_IQ4_NL)) {
            *taken = true;
#if Q4G_I8_MAXM > 2
            const bool quad = q4g_i8_quad && tokens > 2 && !q4g_nt_moe;
#else
            const bool quad = false;
#endif
            const long long lds8 = quad ? A.x_off + 4 * K + 8 * (K / 32) * 4 : A.x_off + 2 * K + 4 * (K / 32) * 4;
            const long long items8 = L * ipe;
            const dim3 g8((unsigned)(items8 < 256 ? items8 : 256));
#define GG_I8_EMIT_O(T, O) { if (chain) return gg_i8_emit<T, r4dchain, O>(s, g8, (unsigned)lds8, A); \
                                return gg_i8_emit<T, R4dUnchained, O>(s, g8, (unsigned)lds8, A); }
#if Q4G_I8_MAXM > 2
#define GG_I8_QUAD_UP(T) { if (quad && !q4g_i8_early && !q4g_i8_pipe) { \
                    if (q4g_i8_hold && q4g_i8_wide) { if (q4g_i8_hold == 1) GG_I8_EMIT_O(T, 324) if (q4g_i8_hold == 2) GG_I8_EMIT_O(T, 388) GG_I8_EMIT_O(T, 452) } \
                    if (q4g_i8_hold == 1) GG_I8_EMIT_O(T, 320) if (q4g_i8_hold == 2) GG_I8_EMIT_O(T, 384) if (q4g_i8_hold == 3) GG_I8_EMIT_O(T, 448) \
                    if (!q4g_i8_hold && !q4g_i8_wide) GG_I8_EMIT_O(T, 256) } }
#define GG_I8_QUAD(T) { if (quad) { if (xf == kXfSilu) { if (q4g_i8_tri) GG_I8_EMIT_O(T, 280) GG_I8_EMIT_O(T, 272) } \
                                    if (q4g_i8_tri) GG_I8_EMIT_O(T, 264) GG_I8_EMIT_O(T, 256) } }
#else
#define GG_I8_QUAD_UP(T)
#define GG_I8_QUAD(T)
#endif
#define GG_I8_EMIT_UP(T) { GG_I8_QUAD_UP(T) if (q4g_i8_hold && !q4g_nt_moe && !q4g_i8_early && !q4g_i8_pipe) { \
                    if (q4g_i8_wide) { if (q4g_i8_hold == 1) GG_I8_EMIT_O(T, 68) if (q4g_i8_hold == 2) GG_I8_EMIT_O(T, 132) GG_I8_EMIT_O(T, 196) } \
                    if (q4g_i8_hold == 1) GG_I8_EMIT_O(T, 64) if (q4g_i8_hold == 2) GG_I8_EMIT_O(T, 128) GG_I8_EMIT_O(T, 192) } \
                if (q4g_nt_moe && q4g_i8_opt_up() <= 1) { if (q4g_i8_opt_up()) GG_I8_EMIT_O(T, 33) GG_I8_EMIT_O(T, 32) } \
                switch (q4g_i8_opt_up()) { \
                case 1: GG_I8_EMIT_O(T, 1) case 2: GG_I8_EMIT_O(T, 2) case 3: GG_I8_EMIT_O(T, 3) case 4: GG_I8_EMIT_O(T, 4) \
                case 5: GG_I8_EMIT_O(T, 5) case 6: GG_I8_EMIT_O(T, 6) case 7: GG_I8_EMIT_O(T, 7) default: GG_I8_EMIT_O(T, 0) } }
#define GG_I8_EMIT(T) { GG_I8_QUAD(T) if (q4g_nt_moe) { if (xf == kXfSilu) { if (q4g_i8_tri) GG_I8_EMIT_O(T, 56) GG_I8_EMIT_O(T, 48) } \
                                         if (q4g_i8_tri) GG_I8_EMIT_O(T, 40) GG_I8_EMIT_O(T, 32) } \
                       if (xf == kXfSilu) { if (q4g_i8_tri) GG_I8_EMIT_O(T, 24) GG_I8_EMIT_O(T, 16) } \
                       if (q4g_i8_tri) GG_I8_EMIT_O(T, 8) GG_I8_EMIT_O(T, 0) }
            if (lt == GG_IQ2_S2) GG_I8_EMIT_UP(GG_IQ2_S2)
            if (ty == GG_IQ2_S) GG_I8_EMIT_UP(GG_IQ2_S)
            if (ty == GG_IQ3_XXS) GG_I8_EMIT_UP(GG_IQ3_XXS)
            if (ty == GG_IQ3_S) GG_I8_EMIT_UP(GG_IQ3_S)
            if (ty == GG_IQ2_XXS) GG_I8_EMIT_UP(GG_IQ2_XXS)
            if (ty == GG_IQ2_XS) GG_I8_EMIT_UP(GG_IQ2_XS)
            if (ty == GG_IQ1_M) GG_I8_EMIT_UP(GG_IQ1_M)
            if (ty == GG_Q2_0 && xf == kXfNone && K > 1024 && q4g_i8_upq2) GG_I8_EMIT_UP(GG_Q2_0U)
            if (ty == GG_Q2_0) GG_I8_EMIT(GG_Q2_0)
            GG_I8_EMIT(GG_IQ4_NL)
#undef GG_I8_EMIT
#undef GG_I8_EMIT_UP
#undef GG_I8_QUAD
#undef GG_I8_QUAD_UP
#undef GG_I8_EMIT_O
        }
#endif
    return 0;
}
