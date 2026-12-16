/* q4g_rows.h -- the row caps of the decode-band rows that a step of several sequences reaches, as build-time
 * ceilings and run-time values. Included by q4g_plugin.cpp (the rows' constraints) and by the kernel units (the
 * dispatch), so both read the same variable the same way. Every value is read once, at load.
 *
 * A step's row count is the sequences in it times (1 + the draft depth): one request at MTP depth 1 is 2 rows, two
 * requests 4, four 8, eight 16. The decode band of every GGUF row here ends at 16 (BAND in q4g_plugin.cpp); past
 * it the prompt kernels (tiled, WMMA) serve, which sum in another order. So 16 is the ceiling for every cap here.
 *
 *   Q4G_I8_MAXM (build)  the most token rows the int8 expert kernels are built for (default 4: two requests at MTP depth 1). Above 2 the build
 *                        also carries the passes of 4 rows (Q4G_I8_QUAD).
 *   Q4G_I8_ROWS (run)    the most token rows a step may have and still take the int8 expert kernels (default
 *                        Q4G_I8_MAXM, 4 unless the build says otherwise; set 2 for the bits of the earlier cap of 2; lower
 *                        it to compare a wider build with a narrower one). A step with more rows takes the exact
 *                        kernels, whose bits differ from the int8 ones. The expert op does not know decode from
 *                        prompt, so a prompt chunk of up to this many tokens takes the int8 kernels too.
 *   Q4G_HC_MAXM (build)  the most rows the plugin's hc_read / hc_write_read rows are built for (default 8).
 *   Q4G_HC_ROWS (run)    the most rows those rows declare (default 8, the served behaviour; at most Q4G_HC_MAXM).
 *                        Above it Radiance's own hc rows serve, which switch to their tiled forms at 9 rows.
 *   Q4G_MOE_CHAIN_ROWS   the most token rows of an expert step that launch chained (default 4, as before; at most
 *                        16). Above it the expert kernels launch plain. Speed only: chaining never changes a bit. */
#pragma once
#include <cstdio>
#include <cstdlib>

#ifndef Q4G_I8_MAXM
#define Q4G_I8_MAXM 4
#endif
#ifndef Q4G_HC_MAXM
#define Q4G_HC_MAXM 8
#endif
static_assert(Q4G_I8_MAXM >= 1 && Q4G_I8_MAXM <= 16, "Q4G_I8_MAXM: 1..16, the decode band");
static_assert(Q4G_HC_MAXM >= 1 && Q4G_HC_MAXM <= 16, "Q4G_HC_MAXM: 1..16, the decode band");

/* An integer variable clamped to [lo, hi], `def` when unset or not a number. */
static inline int q4g_env_rows(const char* name, int def, int lo, int hi) {
    const char* e = std::getenv(name);
    int v = def;
    if (e && *e) {
        char* end = nullptr;
        const long l = std::strtol(e, &end, 10);
        if (end && *end == '\0') v = (int)l;
    }
    return v < lo ? lo : v > hi ? hi : v;
}
static inline int q4g_i8_rows_cap() {
    static const int v = q4g_env_rows("Q4G_I8_ROWS", Q4G_I8_MAXM, 1, Q4G_I8_MAXM);
    return v;
}
static inline int q4g_hc_rows_cap() {
    static const int v = q4g_env_rows("Q4G_HC_ROWS", 8 < Q4G_HC_MAXM ? 8 : Q4G_HC_MAXM, 1, Q4G_HC_MAXM);
    return v;
}
static inline int q4g_moe_chain_rows() {
    static const int v = q4g_env_rows("Q4G_MOE_CHAIN_ROWS", 4, 0, 16);
    return v;
}
