/* The one op core's vocabulary does not have, declared identically by every library that has a row
 * for it. */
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
