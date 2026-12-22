/* q4g_fam.h -- shared decls for the q4g kernel TUs: the args structs the launch wrappers and
 * the orchestrator agree on, the env-switch globals (defined once in q4g_kernels.hip), and the
 * i8 MoE entry (defined in q4g_fam_i8.hip). Include after the r4d/hip chain. */
#pragma once
#include <cstdint>
#include "r4d.h"
#include "q4g_wmma.h"

/* ---- env switches (definitions in q4g_kernels.hip or q4g_fam_i8.hip; read by family TUs) ---- */
extern int q4g_proto_i8, q4g_i8_upq2, q4g_i8_early, q4g_i8_pipe, q4g_i8_wide, q4g_i8_tri;
extern int q4g_i8_hold, q4g_i8_quad, q4g_i8_uni, q4g_i8_unip, q4g_i8_waves, q4g_i8_cu;
extern int q4g_nt_dense, q4g_nt_moe, q4g_gv_pf;
int q4g_gv_pf_for(int ty);
extern const bool q4g_force_decode;

constexpr int kGgXM = 8;                 /* activation rows a pass */

struct GgGemvArgs {
    const uint16_t* x;
    long long x_ld;                      /* elements */
    const uint8_t* w;                    /* plain weight, or stacked experts */
    const uint8_t* const* wtab;          /* expert table (device pointers), or null */
    long long w_ld;                      /* bytes a weight row */
    long long w_es;                      /* bytes an expert (stacked) */
    void* y;
    long long y_ld;
    const int32_t* sorted;
    const int32_t* off;
    int M;                               /* GEMM: activation rows; MoE: output rows T */
    int N, K;
    int XM;                              /* activation rows a pass, <= kGgXM */
    int XLM;                             /* rows whose whole K fits the LDS buffer (0..XM) */
    int XR;                              /* floats a whole staged row (K plus its pad) */
    int KC;                              /* values a chunk when the pass's rows do not fit whole */
    int rgpi;                            /* row groups a work item */
    int ipe;                             /* work items an expert (GEMM: in all) */
    int n_expert, top_k, a_sorted, AR, x_al;
    int live_off, x_off;                 /* LDS byte offsets of the live list and the rows */
};

/* ---- G3's folds (plan items B5, B4, B3), each behind its own switch, off by default (see the ops at the end).
 * A folded launch stages its activations from where the op in front of it would have read them, computed as that op
 * computes them, so the GEMM sees the same bf16 values in the same order and its sums are the same bits. XF picks the
 * staging (gg_xf8): 0 is the plain read every base kernel keeps. The folded kernels take GgFoldArgs, which extends
 * GgGemvArgs, so the base kernels' arguments do not change. */
constexpr int kXfNone = 0, kXfRegroup = 1, kXfSilu = 2, kXfAct = 3;
/* B13: two dense GEMMs over the same x and shape in one launch (the shared expert's gate and up): work items
 * [0, ipe) are the first's row groups, [ipe, 2 ipe) the second's, each computed exactly as its own launch would. */
constexpr int kXfPair = 4;
/* B8: a bit beside the fold, the weight reads hinted non-temporal (gg_u16 and the rest, NT). */
constexpr int kXfKind = 7, kXfNt = 8;

struct GgFoldArgs : GgGemvArgs {
    int hv, ng, R;                       /* B5: head_v, n_group (the K heads), n_head_v / n_group */
    const uint16_t* x2;                  /* B4: the up plane (x is the gate), its row pitch and 16-byte alignment */
    long long x2_ld;
    int x2_al;
    const uint8_t* w2;                   /* B13: the second weight (same type, shape and row pitch) and its output */
    void* y2;
};
bool q4g_i8_has(int ty);
int gg_i8_moe(RadStream s, int ty, int lt, bool chain, int xf, bool force_dec,
              long long K, long long tokens, long long L, int ipe, GgGemvArgs& A, bool* taken);

/* Dense decode GEMV (defined in q4g_fam_gemv.hip): ty-keyed launch of gg_gemv_kernel. */
int gg_launch_gemv(RadStream s, int ty, int rpw, bool moe, bool f32out, const GgGemvArgs& A,
                   unsigned grid, unsigned lds, bool chain, int pf = 0);

/* Folded dense GEMV (defined in q4g_fam_gemvx.hip): xf-keyed launch of gg_gemv_x_kernel. */
int gg_launch_xw(RadStream s, int ty, int xf, int rpw, bool moe, const GgFoldArgs& A,
                 unsigned grid, unsigned lds, bool chain, int pf);


