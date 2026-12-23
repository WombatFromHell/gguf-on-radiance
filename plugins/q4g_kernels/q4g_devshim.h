/* q4g_devshim.h -- device preamble shared by the kernel TUs: the anon-namespace device headers
 * (q4g_dev.h, tq_lut.h, q4g_gg.h) and the small device helpers every family kernel uses.
 * Include once per TU, inside nothing (it opens its own anonymous namespace). */
#include "q4g_fam.h"

namespace {
/* The ballot of a logical 32-lane wave. The wave64 bench build (tests/moe_bench_w64.sh, -mwavefrontsize64 -DQ4G_W64_BENCH,
 * the whole file in wave64, 256 threads = 4 hardware waves of two logical waves, lane = tid & 31) takes its half's bits. */
__device__ __forceinline__ uint32_t gg_ballot32(int tid, bool p) {
#ifdef Q4G_W64_BENCH
    return (uint32_t)(__builtin_amdgcn_ballot_w64(p) >> (tid & 32));
#else
    (void)tid;
    return (uint32_t)__builtin_amdgcn_ballot_w32(p);
#endif
}

/* G10 (Q4G_I8_UNIP): a wave-uniform pointer held in scalar registers (Radiance's own `uniform()`, r4d_moe_iqr.hip): its loads
 * take the base from SGPRs and the lane's offset beside it. The same address, so the same bits. Only for a pointer that IS uniform. */
template <class T>
__device__ __forceinline__ T* gg_uniform(T* p) {
    const uint64_t u = (uint64_t)p;
    const uint64_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)u);
    const uint64_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(u >> 32));
    return (T*)(hi << 32 | lo);
}

#include "q4g_dev.h"
#include "tq_lut.h"

#include "q4g_gg.h"
/* Eight bf16 activations widened to f32 (exact). `al`: the address is 16-byte aligned. */
__device__ __forceinline__ void gg_x8(const uint16_t* p, bool al, float* v) {
    uint32_t q[4];
    if (al) {
        const r4d_u32x4 t = *(gg_gu128)(const void*)p;
        q[0] = t[0]; q[1] = t[1]; q[2] = t[2]; q[3] = t[3];
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = ldg_u16(p + 2 * i) | (ldg_u16(p + 2 * i + 1) << 16);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[2 * i] = bf16w_lo(q[i]); v[2 * i + 1] = bf16w_hi(q[i]); }
}

/* The same eight bf16 as four bf16-pair dwords, unconverted. */
__device__ __forceinline__ void gg_x8raw(const uint16_t* p, bool al, uint32_t* q) {
    if (al) {
        const r4d_u32x4 t = *(gg_gu128)(const void*)p;
        q[0] = t[0]; q[1] = t[1]; q[2] = t[2]; q[3] = t[3];
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = ldg_u16(p + 2 * i) | (ldg_u16(p + 2 * i + 1) << 16);
    }
}

/* B3: eight values of libr4d's silu_mul over a [gate | up] row (r4d_model_bf16.hip silu_mul_body: the gate's SiLU
 * times up in f32, rounded to bf16 once), from gate column p - xrow and up K columns on; widened exactly. */
__device__ __forceinline__ void gg_silu_x8(const uint16_t* p, int K, bool al, float* v) {
    float gt[8], up[8];
    gg_x8(p, al, gt);
    gg_x8(p + K, al, up);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float g = gt[t];
        v[t] = bf16_to_f32(f32_to_bf16((g / (1.0f + expf(-g))) * up[t]));
    }
}

/* The activation row a pass row reads (null: a dropped slot, a row of zeros). */
template <bool MOE>
__device__ __forceinline__ const uint16_t* gg_xrow(const GgGemvArgs& A, int i) {
    int row;
    if constexpr (MOE) row = gg_moe_tok(A.sorted, i, A.top_k, A.a_sorted, A.AR);
    else row = i;
    return row >= 0 ? A.x + (long long)row * A.x_ld : nullptr;
}


/* ================================================================== gemv (decode) */
constexpr int kGgWaves = 8;
constexpr int kGgThreads = 256;

/* A staged row: its values with 4 floats of pad after every 32, so the eight lanes of a block's
 * sub-blocks read different banks. */
__device__ __forceinline__ int gg_xphys(int kk) { return kk + ((kk >> 5) << 2); }


/* B5: where column c of the regrouped row sits in the delta net's own order (q4g_ssm_regroup): head p = r * ng + k
 * of the regrouped row is head k * R + r of the input. Eight values from c (a multiple of 8) stay in one head. */
__device__ __forceinline__ int gg_regroup_col(const GgFoldArgs& F, int c) {
    const int p = c / F.hv, d = c - p * F.hv, r = p / F.ng, k = p - r * F.ng;
    return (k * F.R + r) * F.hv + d;
}

/* Eight staged values from column c of a row (`xrow`, pass row `row`), as the folded op in front computes them. */
template <int XF>
__device__ __forceinline__ void gg_xf8(const GgGemvArgs& A, const uint16_t* xrow, int row, int c, float* v) {
    const GgFoldArgs& F = static_cast<const GgFoldArgs&>(A);
    (void)row;
    if constexpr (XF == kXfRegroup) gg_x8(xrow + gg_regroup_col(F, c), A.x_al != 0, v);
    if constexpr (XF == kXfSilu) gg_silu_x8(xrow + c, A.K, A.x_al != 0, v);
    if constexpr (XF == kXfAct) {
        /* B4: libr4d's act_mul with act silu (r4d_encoder_bf16.hip act_of<0>, act_mul_kernel): the SiLU of the gate
         * rounded to bf16, times the up value, rounded to bf16; the bf16 widened exactly, as gg_x8 widens it. */
        float gt[8], up[8];
        gg_x8(xrow + c, A.x_al != 0, gt);
        gg_x8(F.x2 + (long long)row * F.x2_ld + c, F.x2_al != 0, up);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float g = bf16_to_f32(f32_to_bf16(gt[t] / (1.0f + expf(-gt[t]))));
            v[t] = bf16_to_f32(f32_to_bf16(g * up[t]));
        }
    }
}


/* Values [k0, k1) of rows p0 .. p0 + mc - 1 widened into LDS by the block, `xr` floats a row. */
template <bool MOE, int XF = kXfNone, int NTH = kGgThreads>
__device__ __forceinline__ void gg_stage(const GgGemvArgs& A, float* xs, int p0, int mc, int k0,
                                         int k1, int xr) {
    const int c8n = (k1 - k0) >> 3;
    for (int idx = (int)threadIdx.x; idx < mc * c8n; idx += NTH) {
        const int m = idx / c8n, kk = (idx - m * c8n) << 3;
        const uint16_t* xrow = gg_xrow<MOE>(A, p0 + m);
        float v[8];
        if (xrow) {
            if constexpr (XF == kXfNone) gg_x8(xrow + k0 + kk, A.x_al != 0, v);
            else gg_xf8<XF>(A, xrow, p0 + m, k0 + kk, v);
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) v[t] = 0.0f;
        }
        float* d = xs + m * xr + gg_xphys(kk);
        *(float4*)d = make_float4(v[0], v[1], v[2], v[3]);
        *(float4*)(d + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
}

/* One unit of RPW rows into the sums; the staged rows hold values from kb on, xr floats a row. */
template <int T, int RPW>
__device__ __forceinline__ void gg_unit(const uint32_t (&raw)[RPW][Gg<T>::NR], int U,
                                        const float* xs, int xr, int kb, int mc, const void* tab,
                                        const bool (&ok)[RPW], float (&acc)[RPW][kGgXM]) {
    using Q = Gg<T>;
    const int b = U / Q::UPB, u = U - b * Q::UPB;
    gg_for<4>([&](auto gi) {
        constexpr int G = decltype(gi)::value;
        const int kk = b * Q::QK + Q::goff(u, G) - kb;
        float w[RPW][8];
#pragma unroll
        for (int r = 0; r < RPW; ++r)
            if (ok[r]) Q::template dec<G>(raw[r], u, tab, w[r]);
#pragma unroll
        for (int m = 0; m < kGgXM; ++m) {
            if (m < mc) {
                const float* xp = xs + m * xr + gg_xphys(kk);
                const float4 a = *(const float4*)xp;
                const float4 c = *(const float4*)(xp + 4);
                const float xv[8] = { a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w };
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    if (ok[r]) {
#pragma unroll
                        for (int t = 0; t < 8; ++t) acc[r][m] += xv[t] * w[r][t];
                    }
            }
        }
    });
}

/* Units [U0, U1) of rows n0.. into the sums: lane = unit mod 32 (U0 a multiple of 32), UF units
 * a lane in flight (eight for the three-word I-quant units, two for the K-quants' and q8_0's). A
 * lane's units and their order are the same whether K is staged whole or in chunks of a multiple
 * of 32 units, so the bits do not depend on M or on the path. */
template <int T, int RPW, bool NT = false>
__device__ __forceinline__ void gg_row(const GgGemvArgs& A, const uint8_t* wb, const float* xs,
                                       int xr, int kb, int U0, int U1, int n0, int mc, int lane,
                                       const void* tab, float (&acc)[RPW][kGgXM]) {
    using Q = Gg<T>;
    constexpr int UF = Q::NR <= 4 ? (RPW == 1 ? 8 : 4) : 2;
    bool ok[RPW];
    const uint8_t* wr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        ok[r] = n0 + r < A.N;
        wr[r] = wb + (long long)(ok[r] ? n0 + r : 0) * A.w_ld;
    }
    for (int U = U0 + lane; U < U1; U += 32 * UF) {
        uint32_t raw[UF][RPW][Q::NR];
        gg_for<UF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            const int V = U + 32 * F;
            if (V < U1) {
                const int b = V / Q::UPB;
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    if (ok[r]) Q::template load<NT>(wr[r] + (long long)b * Q::BB, V - b * Q::UPB, raw[F][r]);
            }
        });
        gg_for<UF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            const int V = U + 32 * F;
            if (V < U1) gg_unit<T, RPW>(raw[F], V, xs, xr, kb, mc, tab, ok, acc);
        });
    }
}

/* ---- B6: the dense decode rows' loads issued earlier (Q4G_GV_EARLY, plan item 4).
 *
 * PF, a bit set, picks where the loads of gg_row issue; the arithmetic is gg_row's and gg_stage's to the bit:
 *   bit 0 (early): the block's first weight load group, the type's LDS table and the first pass's staged
 *     activations are all loaded before any of them is stored or decoded, then one barrier. Today the three wait
 *     one behind the other (table, barrier, staging, barrier, weights).
 *   bit 1 (next): in gg_row_pf each load group after the first issues before the group in front of it decodes.
 * PF 0 is the kernel as it was. Every value is loaded from the same address as before, of memory no launch writes
 * during a decode step (weights) or that this launch only reads (x, the tables), and is decoded, widened and summed
 * by the same code in the same order, so the outputs are the same bits. The only other loads are in-bounds reads
 * whose results are never used (gg_ldgrp_all, gg_stage_ld). Dense rows only (MOE false). */
template <int T, int RPW>
constexpr int kGgUF = Gg<T>::NR <= 4 ? (RPW == 1 ? 8 : 4) : 2;      /* gg_row's UF */

/* The same group with every load issued: a unit past U1 reads unit U1 - 1 and a row past N row 0 (gg_rowptr), and
 * neither is decoded. With no load behind a branch the compiler knows how many are in flight and waits for the ones
 * it needs (s_wait_loadcnt N), not for all. U1 >= 1. */
template <int T, int RPW, bool NT = false>
__device__ __forceinline__ void gg_ldgrp_all(const uint8_t* const (&wr)[RPW], int U, int U1,
                                             uint32_t (&raw)[kGgUF<T, RPW>][RPW][Gg<T>::NR]) {
    using Q = Gg<T>;
    gg_for<kGgUF<T, RPW>>([&](auto fi) {
        constexpr int F = decltype(fi)::value;
        const int V = min(U + 32 * F, U1 - 1);
        const int b = V / Q::UPB;
#pragma unroll
        for (int r = 0; r < RPW; ++r) Q::template load<NT>(wr[r] + (long long)b * Q::BB, V - b * Q::UPB, raw[F][r]);
    });
}

/* A lane's load group at U of rows n0.. (units U + 32 F < U1), exactly as gg_row's loop body loads it. */
template <int T, int RPW, bool NT = false>
__device__ __forceinline__ void gg_ldgrp(const uint8_t* const (&wr)[RPW], const bool (&ok)[RPW], int U, int U1,
                                         uint32_t (&raw)[kGgUF<T, RPW>][RPW][Gg<T>::NR]) {
    using Q = Gg<T>;
    gg_for<kGgUF<T, RPW>>([&](auto fi) {
        constexpr int F = decltype(fi)::value;
        const int V = U + 32 * F;
        if (V < U1) {
            const int b = V / Q::UPB;
#pragma unroll
            for (int r = 0; r < RPW; ++r)
                if (ok[r]) Q::template load<NT>(wr[r] + (long long)b * Q::BB, V - b * Q::UPB, raw[F][r]);
        }
    });
}

template <int T, int RPW>
__device__ __forceinline__ void gg_rowptr(const GgGemvArgs& A, const uint8_t* wb, int n0, bool (&ok)[RPW],
                                          const uint8_t* (&wr)[RPW]) {
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        ok[r] = n0 + r < A.N;
        wr[r] = wb + (long long)(ok[r] ? n0 + r : 0) * A.w_ld;
    }
}

/* gg_row with its loads moved (PF above): `pre` is the first group, already loaded by gg_ldgrp with this U0 + lane,
 * U1, n0 and wb, when `use_pre`. Same units, same gg_unit calls in the same order. */
template <int T, int RPW, int PF, bool NT = false>
__device__ __forceinline__ void gg_row_pf(const GgGemvArgs& A, const uint8_t* wb, const float* xs, int xr, int kb,
                                          int U0, int U1, int n0, int mc, int lane, const void* tab,
                                          float (&acc)[RPW][kGgXM],
                                          const uint32_t (&pre)[kGgUF<T, RPW>][RPW][Gg<T>::NR], bool use_pre) {
    using Q = Gg<T>;
    constexpr int UF = kGgUF<T, RPW>;
    bool ok[RPW];
    const uint8_t* wr[RPW];
    gg_rowptr<T, RPW>(A, wb, n0, ok, wr);
    int U = U0 + lane;
    if (U >= U1) return;                              /* gg_row's loop would not run */
    uint32_t raw[UF][RPW][Q::NR];
    if (use_pre) {
#pragma unroll
        for (int f = 0; f < UF; ++f)
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int i = 0; i < Q::NR; ++i) raw[f][r][i] = pre[f][r][i];
    } else {
        gg_ldgrp<T, RPW, NT>(wr, ok, U, U1, raw);
    }
    auto dec = [&](int Ud, const uint32_t (&rw)[UF][RPW][Q::NR]) {
        gg_for<UF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            const int V = Ud + 32 * F;
            if (V < U1) gg_unit<T, RPW>(rw[F], V, xs, xr, kb, mc, tab, ok, acc);
        });
    };
    for (;;) {
        const int Un = U + 32 * UF;
        if constexpr ((PF & 2) != 0) {
            if (Un < U1) {
                uint32_t nx[UF][RPW][Q::NR];
                gg_ldgrp_all<T, RPW, NT>(wr, Un, U1, nx);   /* the next group in flight while this one decodes */
                dec(U, raw);
#pragma unroll
                for (int f = 0; f < UF; ++f)
#pragma unroll
                    for (int r = 0; r < RPW; ++r)
#pragma unroll
                        for (int i = 0; i < Q::NR; ++i) raw[f][r][i] = nx[f][r][i];
                U = Un;
                continue;
            }
            dec(U, raw);
            break;
        } else {
            dec(U, raw);
            if (Un >= U1) break;
            U = Un;
            gg_ldgrp<T, RPW, NT>(wr, ok, U, U1, raw);
        }
    }
}

/* At most 4 x 16 bytes of activations a thread: a pass's staged values, whole or its first chunk, are mc * c8n <=
 * 1024 eight-value pieces (gg_xbuf: mc x (K + K / 8) <= 9216 floats, or xm x (KC + KC / 8) <= 9216). */
constexpr int kGgPreX = 4;

/* gg_stage's loads for values [0, k1) of rows 0 .. mc - 1 (dense: every row present), into registers; a piece past
 * the end reads piece 0 again and is not stored (every load issued, as gg_ldgrp_all). */
template <int XF = kXfNone>
__device__ __forceinline__ void gg_stage_ld(const GgGemvArgs& A, int mc, int k1, uint32_t (&q)[kGgPreX][4]) {
    static_assert(XF == kXfNone || XF == kXfRegroup, "B6's early staging: plain or regrouped reads");
    const int c8n = k1 >> 3;
    const uint16_t* p[kGgPreX];
#pragma unroll
    for (int j = 0; j < kGgPreX; ++j) {
        int idx = (int)threadIdx.x + j * kGgThreads;
        idx = idx < mc * c8n ? idx : 0;
        const int m = idx / c8n, kk = (idx - m * c8n) << 3;
        if constexpr (XF == kXfNone) p[j] = A.x + (long long)m * A.x_ld + kk;
        else p[j] = A.x + (long long)m * A.x_ld + gg_regroup_col(static_cast<const GgFoldArgs&>(A), kk);
    }
    /* gg_x8raw's alignment test once for all four, so the loads issue back to back with no wait between them. */
    if (A.x_al != 0) {
#pragma unroll
        for (int j = 0; j < kGgPreX; ++j) gg_x8raw(p[j], true, q[j]);
    } else {
#pragma unroll
        for (int j = 0; j < kGgPreX; ++j) gg_x8raw(p[j], false, q[j]);
    }
}

/* ... and their stores, as gg_stage stores them (gg_x8's widening: exact). */
__device__ __forceinline__ void gg_stage_st(float* xs, int mc, int k1, int xr, const uint32_t (&q)[kGgPreX][4]) {
    const int c8n = k1 >> 3;
#pragma unroll
    for (int j = 0; j < kGgPreX; ++j) {
        const int idx = (int)threadIdx.x + j * kGgThreads;
        if (idx < mc * c8n) {
            const int m = idx / c8n, kk = (idx - m * c8n) << 3;
            float v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) { v[2 * i] = bf16w_lo(q[j][i]); v[2 * i + 1] = bf16w_hi(q[j][i]); }
            float* d = xs + m * xr + gg_xphys(kk);
            *(float4*)d = make_float4(v[0], v[1], v[2], v[3]);
            *(float4*)(d + 4) = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
}

/* The type's LDS table (gg_load_table) split into its load and its store: at most one 16-byte piece a thread for
 * the dense types (TB <= 4096). */
template <int T>
__device__ __forceinline__ r4d_u32x4 gg_table_ld() {
    constexpr int TB = Gg<T>::TB;
    r4d_u32x4 v = { 0u, 0u, 0u, 0u };
    if constexpr (TB > 0) {
        static_assert(TB / 16 <= kGgThreads, "one piece a thread");
        const r4d_u32x4* src = (T == GG_IQ2_S)   ? (const r4d_u32x4*)(const void*)kGgIq2sGrid
                             : (T == GG_IQ3_S)   ? (const r4d_u32x4*)(const void*)kGgIq3sGrid
                             : (T == GG_IQ2_XXS) ? (const r4d_u32x4*)(const void*)kQgIq2xxsGrid
                             : (T == GG_IQ2_XS)  ? (const r4d_u32x4*)(const void*)kQgIq2xsGrid
                             : (T == GG_IQ1_M || T == GG_IQ1_S) ? (const r4d_u32x4*)(const void*)kQgIq1GridP1
#ifdef Q4G_I8
                             : (T == GG_IQ3_XXS) ? (const r4d_u32x4*)(const void*)kQgIq3xxsGrid
#endif
                                                 : (const r4d_u32x4*)(const void*)kGgIq4nlValues;
        v = src[(int)threadIdx.x < TB / 16 ? threadIdx.x : 0];   /* every thread loads; TB / 16 of them store */
    }
    return v;
}
template <int T>
__device__ __forceinline__ void gg_table_st(uint8_t* lds, r4d_u32x4 v) {
    constexpr int TB = Gg<T>::TB;
    if constexpr (TB > 0)
        if ((int)threadIdx.x < TB / 16) ((r4d_u32x4*)lds)[threadIdx.x] = v;
}

}
