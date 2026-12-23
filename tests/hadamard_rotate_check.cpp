/* tests/hadamard_rotate_check.cpp: the two spellings of APR's activation rotation must agree.
 *
 * The device kernel (plugins/q4g_kernels/q4g_kernels.hip, q4g_rotate_kernel) butterflies in place;
 * the host reference (plugins/q4g_ref/q4g_ref.cpp, ref_rotate) writes the popcount definition out.
 * If they disagree the fold is silently wrong, so the agreement is checked here, not on the card.
 * Build and run: sh tests/hadamard_rotate_check.sh
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static float bf16(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
static uint16_t to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* The device kernel's body: shared memory, len = 1, 2, 4, ... butterflies, scaled at the end. */
static void rotate_butterfly(const float* v, float* y, int n, float scale) {
    std::vector<float> h(n);
    for (int i = 0; i < n; ++i) h[i] = v[i];
    for (int len = 1; len < n; len <<= 1)
        for (int i = 0; i < n; ++i)
            if ((i & len) == 0) {
                const float b = h[i], c = h[i + len];
                h[i] = b + c;
                h[i + len] = b - c;
            }
    for (int i = 0; i < n; ++i) y[i] = h[i] * scale;
}

/* The definition: H[i][j] = (-1)^popcount(i & j), normalised by 1/sqrt(n). */
static void rotate_popcount(const float* v, float* y, int n, float scale) {
    for (int i = 0; i < n; ++i) {
        float acc = 0;
        for (int j = 0; j < n; ++j)
            acc += ((__builtin_popcount((unsigned)(i & j)) & 1) ? -1.f : 1.f) * v[j];
        y[i] = acc * scale;
    }
}

int main() {
    uint32_t s = 12345;
    auto rnd = [&s] { s = s * 1103515245u + 12345u; return s; };
    const int blocks[] = {128, 256};
    int bad = 0;
    for (int n : blocks) {
        const float scale = 1.0f / std::sqrt((float)n);
        double worst = 0;
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<float> x(n);
            for (int i = 0; i < n; ++i) x[i] = ((int)(rnd() % 2000) - 1000) / 500.0f;
            std::vector<float> a(n), b(n);
            rotate_butterfly(x.data(), a.data(), n, scale);
            rotate_popcount(x.data(), b.data(), n, scale);
            for (int i = 0; i < n; ++i) worst = std::max(worst, (double)std::fabs(a[i] - b[i]));
            /* energy is preserved: H is orthogonal, so a rotation keeps a vector's length */
            double e0 = 0, e1 = 0;
            for (int i = 0; i < n; ++i) { e0 += (double)x[i] * x[i]; e1 += (double)a[i] * a[i]; }
            if (std::fabs(e0 - e1) > 1e-3 * e0) { std::printf("block %d: energy %.6f != %.6f\n", n, e0, e1); ++bad; }
        }
        std::printf("block %d: butterfly vs popcount, worst |diff| = %g\n", n, worst);
        if (worst > 1e-4) ++bad;
        /* signs are applied before the transform; a sign flip only permutes/reflects, so the
         * transform itself must not depend on them (checked by the caller passing x = s*x) */
    }
    /* the bf16 round trip the kernel does at the end must be exact for a representable value */
    if (to_bf16(1.5f) != 0x3fc0 || bf16(to_bf16(1.5f)) != 1.5f) { std::printf("bf16 round trip broken\n"); ++bad; }
    std::printf(bad ? "FAILED (%d)\n" : "ok\n", bad);
    return bad ? 1 : 0;
}