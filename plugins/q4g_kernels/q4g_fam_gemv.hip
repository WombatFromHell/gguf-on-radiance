/* q4g_fam_gemv.hip -- dense decode GEMV family (kernel TU split, .pi/HANDOFF-compile-opt.md):
 * gg_gemv_kernel + its ty-keyed gg_launch_gemv entry, moved out of q4g_kernels.hip so the backend
 * compiles it in parallel with the rest. Move-don't-rewrite; R4D_EMIT is compile-time capture, so
 * the kernel and its launcher live here together. w4/x kernels and the x launchers stay behind. */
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

namespace {
/* CH `r4dchain`: the chained form (r4d_chain.h); no block returns before its add.
 * PF: B6's load placement (above), dense rows only; 0 is the kernel as it was. */
template <int T, int RPW, bool MOE, typename OT, class CH = R4dUnchained, int PF = 0>
__global__ __launch_bounds__(kGgThreads) void gg_gemv_kernel(GgGemvArgs A) {
    constexpr int XF = kXfNone;
    constexpr int GW = kGgWaves;                    /* waves a block (B18's kernel below has 4) */
#include "q4g_gemv_body.inc"
}

template <int T, class CH>
int gg_launch_gemv_t(RadStream s, int rpw, bool moe, bool f32out, const GgGemvArgs& A, unsigned grid,
                     unsigned lds, int pf) {
    /* B6: the dense bf16 rows of the three types at one row a wave (M = 1, 2: decode and a depth-1 verify), with
     * their loads moved (gg_gemv_kernel's PF). M >= 3 keeps the base kernel and its register count. */
    if constexpr (T == GG_Q4_K || T == GG_IQ4_XS || T == GG_IQ4_NL) {
        if (pf != 0 && rpw == 1 && !moe && !f32out) {
#define GG_PF_X(P) R4D_EMIT(s, (gg_gemv_kernel<T, 1, false, uint16_t, CH, P>), dim3(grid), dim3(kGgThreads), lds, A)
            switch (pf) {
            case 1: return GG_PF_X(1);
            case 2: return GG_PF_X(2);
            default: return GG_PF_X(3);
            }
#undef GG_PF_X
        }
    }
    /* B14 (Q4G_GV_ROWS=3): the plain dense iq4_nl rows, three a wave; 2 takes the RPW 2 kernel below. */
    if constexpr (T == GG_IQ4_NL)
        if (rpw == 3 && !moe && !f32out)
            return R4D_EMIT(s, (gg_gemv_kernel<T, 3, false, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    if (moe) {
        if (rpw == 2 && T != GG_F32)
            return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 2), true, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
        return R4D_EMIT(s, (gg_gemv_kernel<T, 1, true, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    }
    if (f32out) {
        if (rpw == 2 && T != GG_F32)
            return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 2), false, float, CH>), dim3(grid), dim3(kGgThreads), lds, A);
        return R4D_EMIT(s, (gg_gemv_kernel<T, 1, false, float, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    }
    /* RPW (Q4G_GV_RPW_M3=4): four weight rows a wave on the plain dense rows; gg_gemm asks for it only there. */
    if (rpw == 4 && T != GG_F32)
        return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 4), false, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    if (rpw == 2 && T != GG_F32)
        return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 2), false, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    return R4D_EMIT(s, (gg_gemv_kernel<T, 1, false, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
}

}  /* namespace */

/* `chain` here and in the launches below: the chained forms (r4d_chain.h). */
int gg_launch_gemv(RadStream s, int ty, int rpw, bool moe, bool f32out, const GgGemvArgs& A,
                   unsigned grid, unsigned lds, bool chain, int pf) {
#define GG_CALL_GEMV(T) (chain ? gg_launch_gemv_t<T, r4dchain>(s, rpw, moe, f32out, A, grid, lds, pf) \
                               : gg_launch_gemv_t<T, R4dUnchained>(s, rpw, moe, f32out, A, grid, lds, pf))
    switch (ty) {
    case GG_Q4_K: return GG_CALL_GEMV(GG_Q4_K);
    case GG_IQ4_XS: return GG_CALL_GEMV(GG_IQ4_XS);
    case GG_IQ2_S: return GG_CALL_GEMV(GG_IQ2_S);
    case GG_IQ2_S2: return GG_CALL_GEMV(GG_IQ2_S2);
    case GG_IQ3_S: return GG_CALL_GEMV(GG_IQ3_S);
    case GG_Q2_0: return GG_CALL_GEMV(GG_Q2_0);
    case GG_IQ4_NL: return GG_CALL_GEMV(GG_IQ4_NL);
    case GG_Q5_K: return GG_CALL_GEMV(GG_Q5_K);
    case GG_Q6_K: return GG_CALL_GEMV(GG_Q6_K);
    case GG_IQ2_XXS: return GG_CALL_GEMV(GG_IQ2_XXS);
    case GG_IQ2_XS: return GG_CALL_GEMV(GG_IQ2_XS);
    case GG_IQ1_M: return GG_CALL_GEMV(GG_IQ1_M);
    case GG_Q3_K: return GG_CALL_GEMV(GG_Q3_K);
    case GG_Q2_K: return GG_CALL_GEMV(GG_Q2_K);
    case GG_Q4_0: return GG_CALL_GEMV(GG_Q4_0);
    case GG_Q5_0: return GG_CALL_GEMV(GG_Q5_0);
#ifdef Q4G_I8
    case GG_IQ3_XXS: return GG_CALL_GEMV(GG_IQ3_XXS);
#endif
    case GG_F32: return GG_CALL_GEMV(GG_F32);
    case GG_Q8_0: return GG_CALL_GEMV(GG_Q8_0);
    case GG_IQ1_S: return GG_CALL_GEMV(GG_IQ1_S);
    case GG_TQK6: return GG_CALL_GEMV(GG_TQK6);
    case GG_TQK7: return GG_CALL_GEMV(GG_TQK7);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_GEMV
}
