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
}
