/* q4g_fam_gemvx.hip -- folded dense GEMV family (kernel TU split, .pi/PLAN-kernels-split.md S4b):
 * gg_gemv_x_kernel + its xf-keyed gg_launch_xw entry, moved out of q4g_kernels.hip so the backend
 * compiles it in parallel with the rest. Move-don't-rewrite; R4D_EMIT is compile-time capture, so
 * the kernel and its launchers live here together. gg_launch_x<XF> is instantiated by the wrapper's
 * switch over the XF values the orchestrator passes. */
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
/* The folded forms (XF): the same body over GgFoldArgs. */
template <int T, int RPW, bool MOE, typename OT, class CH, int PF, int XF>
__global__ __launch_bounds__(kGgThreads) void gg_gemv_x_kernel(GgFoldArgs A) {
    constexpr int GW = kGgWaves;
#include "q4g_gemv_body.inc"
}

/* The folded forms (gg_gemv_x_kernel), bf16 out. PF as gg_launch_gemv_t's, for the forms whose staging B6's early
 * loads can take (gg_stage_ld: plain or regrouped). */
template <int T, class CH, int XF>
int gg_launch_x_t(RadStream s, int rpw, bool moe, const GgFoldArgs& A, unsigned grid, unsigned lds, int pf) {
    constexpr int XK = XF & kXfKind;
    if constexpr ((T == GG_Q4_K || T == GG_IQ4_XS || T == GG_IQ4_NL) && (XK == kXfRegroup || XK == kXfNone || XK == kXfPair)) {
        if (pf != 0 && rpw == 1 && !moe) {
#define GG_PF_XF(P) R4D_EMIT(s, (gg_gemv_x_kernel<T, 1, false, uint16_t, CH, P, XF>), dim3(grid), dim3(kGgThreads), lds, A)
            switch (pf) {
            case 1: return GG_PF_XF(1);
            case 2: return GG_PF_XF(2);
            default: return GG_PF_XF(3);
            }
#undef GG_PF_XF
        }
    }
    if constexpr (XK != kXfPair) {   /* B13 is dense rows only */
        if (moe) {
            if (rpw == 2) return R4D_EMIT(s, (gg_gemv_x_kernel<T, 2, true, uint16_t, CH, 0, XF>), dim3(grid), dim3(kGgThreads), lds, A);
            return R4D_EMIT(s, (gg_gemv_x_kernel<T, 1, true, uint16_t, CH, 0, XF>), dim3(grid), dim3(kGgThreads), lds, A);
        }
    }
    if (rpw == 2) return R4D_EMIT(s, (gg_gemv_x_kernel<T, 2, false, uint16_t, CH, 0, XF>), dim3(grid), dim3(kGgThreads), lds, A);
    return R4D_EMIT(s, (gg_gemv_x_kernel<T, 1, false, uint16_t, CH, 0, XF>), dim3(grid), dim3(kGgThreads), lds, A);
}

/* The six block types a folded dense op takes (the plugin's own dense rows' types and iq4_nl). */
template <int XF>
int gg_launch_x(RadStream s, int ty, int rpw, bool moe, const GgFoldArgs& A, unsigned grid, unsigned lds,
                bool chain, int pf) {
#define GG_CALL_X(T) (chain ? gg_launch_x_t<T, r4dchain, XF>(s, rpw, moe, A, grid, lds, pf) \
                            : gg_launch_x_t<T, R4dUnchained, XF>(s, rpw, moe, A, grid, lds, pf))
    switch (ty) {
    case GG_Q4_K: return GG_CALL_X(GG_Q4_K);
    case GG_IQ4_XS: return GG_CALL_X(GG_IQ4_XS);
    case GG_IQ2_S: return GG_CALL_X(GG_IQ2_S);
    case GG_IQ3_S: return GG_CALL_X(GG_IQ3_S);
    case GG_Q2_0: return GG_CALL_X(GG_Q2_0);
    case GG_IQ4_NL: return GG_CALL_X(GG_IQ4_NL);
    case GG_IQ2_S2:   /* B10's iq2_s experts (moe only): B3's silu down and B8's hinted reads */
        if constexpr ((XF & kXfKind) == kXfNone || (XF & kXfKind) == kXfSilu) return GG_CALL_X(GG_IQ2_S2);
        return R4D_NO(RAD_E_DTYPE);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_X
}

}  /* namespace */

/* Folded dense GEMV (non-template entry called from q4g_kernels.hip): xf-keyed launch of gg_launch_x. */
int gg_launch_xw(RadStream s, int ty, int xf, int rpw, bool moe, const GgFoldArgs& A,
                 unsigned grid, unsigned lds, bool chain, int pf) {
    switch (xf) {
    case kXfRegroup:         return gg_launch_x<kXfRegroup>(s, ty, rpw, moe, A, grid, lds, chain, pf);
    case kXfSilu:            return gg_launch_x<kXfSilu>(s, ty, rpw, moe, A, grid, lds, chain, pf);
    case kXfAct:             return gg_launch_x<kXfAct>(s, ty, rpw, moe, A, grid, lds, chain, pf);
    case kXfPair:            return gg_launch_x<kXfPair>(s, ty, rpw, moe, A, grid, lds, chain, pf);
    case kXfNt:              return gg_launch_x<kXfNt>(s, ty, rpw, moe, A, grid, lds, chain, pf);
    case kXfRegroup | kXfNt: return gg_launch_x<kXfRegroup | kXfNt>(s, ty, rpw, moe, A, grid, lds, chain, pf);
    case kXfSilu | kXfNt:    return gg_launch_x<kXfSilu | kXfNt>(s, ty, rpw, moe, A, grid, lds, chain, pf);
    case kXfAct | kXfNt:     return gg_launch_x<kXfAct | kXfNt>(s, ty, rpw, moe, A, grid, lds, chain, pf);
    case kXfPair | kXfNt:    return gg_launch_x<kXfPair | kXfNt>(s, ty, rpw, moe, A, grid, lds, chain, pf);
    default:                 return R4D_NO(RAD_E_DTYPE);
    }
}