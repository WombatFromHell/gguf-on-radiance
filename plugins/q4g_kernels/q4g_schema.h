/* The ops core's vocabulary does not have, declared identically by every library that has a row for
 * them: q4g_ssm_regroup, and G3's folded forms (plan items B5, B4, B3), which only this plugin serves. */
#pragma once
#include "rad_abi.h"

static const RadParamSpec kQ4gRegroupP[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },        { "head_v", RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_head_v", RAD_P_INT, RAD_REQUIRED, 0 }, { "n_group", RAD_P_INT, RAD_REQUIRED, 0 },
    { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kQ4gRegroupO[] = { { "x", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };
static const RadOpSchema kQ4gRegroupSchema = {
    "q4g_ssm_regroup", kQ4gRegroupP, 5, kQ4gRegroupO, 2,
    "y[M, n_head_v * head_v]: head p = r * n_group + k takes x's head k * (n_head_v / n_group) + r",
};

/* B5: gemm_nt_ggml over x in the delta net's own head order, regrouped as q4g_ssm_regroup regroups it. */
static const RadParamSpec kQ4gGemmRegroupP[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },        { "N", RAD_P_INT, RAD_REQUIRED, 0 },
    { "K", RAD_P_INT, RAD_REQUIRED, 0 },        { "type", RAD_P_STR, RAD_REQUIRED, 0 },
    { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },    { "head_v", RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_head_v", RAD_P_INT, RAD_REQUIRED, 0 }, { "n_group", RAD_P_INT, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kQ4gGemmRegroupO[] = {
    { "x", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "y", RAD_OPD_OUT, 0 } };
static const RadOpSchema kQ4gGemmRegroupSchema = {
    "q4g_gemm_nt_ggml_regroup", kQ4gGemmRegroupP, 8, kQ4gGemmRegroupO, 3,
    "y[M, N] = regroup(x)[M, K] . w[N, K]^T over llama.cpp blocks; regroup as q4g_ssm_regroup, K = head_v * n_head_v",
};

/* B4: gemm_nt_ggml over act_mul(gate, up) (act silu), computed in the staging. The weight is operand 1, as in
 * gemm_nt_ggml, so the plugin's layout hook joins its blocks the same way. */
static const RadParamSpec kQ4gGemmActP[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },     { "N", RAD_P_INT, RAD_REQUIRED, 0 },
    { "K", RAD_P_INT, RAD_REQUIRED, 0 },     { "type", RAD_P_STR, RAD_REQUIRED, 0 },
    { "dtype", RAD_P_STR, RAD_REQUIRED, 0 }, { "act", RAD_P_STR, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kQ4gGemmActO[] = {
    { "gate", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "up", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };
static const RadOpSchema kQ4gGemmActSchema = {
    "q4g_gemm_nt_ggml_act", kQ4gGemmActP, 6, kQ4gGemmActO, 4,
    "y[M, N] = act_mul(gate, up)[M, K] . w[N, K]^T over llama.cpp blocks; act_mul as libr4d's (act silu)",
};

/* B3: moe_gemm_ggml's down over silu_mul([gate | up]), computed in the staging. `a` is [rows, 2 K] in sorted order. */
static const RadParamSpec kQ4gMoeSiluP[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },        { "N", RAD_P_INT, RAD_REQUIRED, 0 },
    { "K", RAD_P_INT, RAD_REQUIRED, 0 },        { "n_expert", RAD_P_INT, RAD_REQUIRED, 0 },
    { "top_k", RAD_P_INT, RAD_REQUIRED, 0 },    { "a_order", RAD_P_STR, RAD_REQUIRED, 0 },
    { "type", RAD_P_STR, RAD_REQUIRED, 0 },     { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kQ4gMoeSiluO[] = {
    { "a", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WTAB, 0 }, { "sorted", RAD_OPD_IN, 0 }, { "offset", RAD_OPD_IN, 0 },
    { "y", RAD_OPD_OUT, 0 } };
static const RadOpSchema kQ4gMoeSiluSchema = {
    "q4g_moe_gemm_ggml_silu", kQ4gMoeSiluP, 8, kQ4gMoeSiluO, 5,
    "y[i] = silu_mul(a[row(i)]) . w[e(i)]^T over the expert-sorted rows; silu_mul as libr4d's, gate first",
};
