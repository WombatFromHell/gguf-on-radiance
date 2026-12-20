/* wmma_check -- run q4g_wmma.hip's kernels on the GPU through the HIP runtime and hold them to
 * llama.cpp's own dequantiser: random blocks, plain and expert-routed (stacked and by table), with
 * dropped slots and guard words past the output.
 *
 *   wmma_check libggml-base.so TYPE...          (tests/wmma_check.sh builds and runs it)
 *
 * The weight values are exact, only the order of the f32 sum differs from a straight one, so an
 * output may be off by the output rounding plus a few f32 ulps of sum |x w|. */
#include <hip/hip_runtime.h>

#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "q4g_wmma.h"
#include "block_scales.h"

extern "C" int q4g_moe_gemm_ggml(const RadArgs* a, RadStream s);   /* the server's ways in */
extern "C" int q4g_gemm_nt_ggml(const RadArgs* a, RadStream s);
extern "C" int q4g_logits_gemm_ggml(const RadArgs* a, RadStream s);
extern int q4g_proto_i8;

namespace {

typedef BlockType Type;

typedef void (*Dequant)(const void*, float*, int64_t);

std::mt19937 rng(20261211);

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

template <class T> T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    HIP(hipMalloc(&p, v.size() * sizeof(T)));
    HIP(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf2f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/* Random bytes reach every code; only each block's f16 scale (its first two bytes; Q4_K also its
 * f16 min scale, the next two) is made small (tests/block_scales.h). */
std::vector<uint8_t> blocks(const Type& t, long long n) {
    std::vector<uint8_t> b((size_t)(n * t.bb));
    for (auto& c : b) c = (uint8_t)rng();
    for (long long i = 0; i < n; ++i) {
        const uint16_t d = (uint16_t)(0x2000 + rng() % 0x1800);   /* about 0.008 .. 0.5 */
        set_scale(t, &b[(size_t)(i * t.bb)], d, (uint16_t)(0x2000 + rng() % 0x1800));
    }
    return b;
}

/* q2_0, for a ggml release without it: 64 values, d (q - 1), four two-bit codes a byte, the lowest bits first. */
void q2_0_row(const void* p, float* y, int64_t k) {
    const uint8_t* b = (const uint8_t*)p;
    for (int64_t i = 0; i < k / 64; ++i, b += 18) {
        uint16_t h;
        std::memcpy(&h, b, 2);
        const int e = (h >> 10) & 31;
        const float d = (h >> 15 ? -1.0f : 1.0f) * (e ? std::ldexp(1.0f + (h & 1023) / 1024.0f, e - 15) : std::ldexp((h & 1023) / 1024.0f, -14));
        for (int j = 0; j < 64; ++j) y[i * 64 + j] = d * (float)(((b[2 + j / 4] >> (2 * (j % 4))) & 3) - 1);
    }
}

struct Case {
    int M, N, K;                         /* MoE: M is the token count */
    int ne, top_k;                       /* ne = 0: plain GEMM */
    bool table, f32out;
    int order = 0;                       /* 0: launcher directly; entry point with a_order 1 token, 2 sorted;
                                          * dense entry point 3, logits entry point 4 */
};

int run(const Type& t, Dequant dq, const Case& c, bool timing) {
    const bool moe = c.ne > 0;
    const int T = moe ? c.M * c.top_k : c.M;
    const long long x_ld = c.K + 8, y_ld = c.N + 16, rb = (long long)(c.K / t.qk) * t.bb;
    const int E = moe ? c.ne : 1;
    const std::vector<uint8_t> w = blocks(t, (long long)E * c.N * (c.K / t.qk));
    std::vector<float> wf((size_t)((long long)E * c.N * c.K));
    for (long long r = 0; r < (long long)E * c.N; ++r) dq(&w[(size_t)(r * rb)], &wf[(size_t)(r * c.K)], c.K);
    const bool by_row = c.order == 2;     /* a holds one row a sorted slot */
    const int AR = by_row ? T : c.M;
    std::vector<uint16_t> x((size_t)(AR * x_ld));
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    for (auto& v : x) v = f2bf(u(rng));

    /* Sorted slots: expert e's rows are [off[e], off[e + 1]); skewed, some experts empty, some
     * slots dropped. */
    std::vector<int32_t> sorted((size_t)T, 0), off((size_t)E + 1, 0), ex((size_t)T, 0);
    if (moe) {
        std::vector<int> count((size_t)E, 0);
        for (int i = 0; i < T; ++i) count[(size_t)((rng() % E) * (rng() % E) / E)]++;
        for (int e = 0; e < E; ++e) off[(size_t)e + 1] = off[(size_t)e] + count[(size_t)e];
        std::vector<int> flat((size_t)T);
        for (int i = 0; i < T; ++i) flat[(size_t)i] = i;
        std::shuffle(flat.begin(), flat.end(), rng);
        for (int e = 0; e < E; ++e)
            for (int i = off[(size_t)e]; i < off[(size_t)e + 1]; ++i) {
                ex[(size_t)i] = e;
                sorted[(size_t)i] = (rng() % 17 == 0) ? -1 : flat[(size_t)i];
            }
    }

    const size_t yn = (size_t)(T * y_ld) + 64;
    const size_t esz = c.f32out ? 4 : 2;
    std::vector<uint8_t> y0(yn * esz, 0x5a);
    uint8_t* dw = upload(w);
    uint16_t* dx = upload(x);
    uint8_t* dy = upload(y0);
    int32_t* ds = upload(sorted);
    int32_t* df = upload(off);
    std::vector<const uint8_t*> tab((size_t)E);
    for (int e = 0; e < E; ++e) tab[(size_t)e] = dw + (long long)e * c.N * rb;
    const uint8_t** dt = upload(tab);

    GgTiledArgs A{};
    A.x = dx; A.x_ld = x_ld;
    A.w = c.table ? nullptr : dw; A.wtab = c.table ? dt : nullptr;
    A.w_ld = rb; A.w_es = (long long)c.N * rb;
    A.y = dy; A.y_ld = y_ld;
    A.sorted = ds; A.off = df;
    A.M = T; A.N = c.N; A.K = c.K;
    A.n_expert = c.ne; A.top_k = c.top_k; A.a_sorted = by_row ? 1 : 0; A.AR = AR; A.x_al = 1;
    auto tensor = [](void* d, uint32_t dt, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> stride) {
        RadTensor r{};
        r.data = d; r.dtype = dt; r.rank = (uint32_t)shape.size();
        std::copy(shape.begin(), shape.end(), r.shape);
        std::copy(stride.begin(), stride.end(), r.stride);
        return r;
    };
    int rc;
    if (c.order >= 3) {                   /* the dense layers' and the output layer's entry points */
        const bool lg = c.order == 4;
        const RadTensor ops[3] = { tensor(dx, RAD_BF16, { c.M, c.K }, { x_ld, 1 }), tensor(dw, RAD_U8, { c.N, rb }, { rb, 1 }),
                                   tensor(dy, lg ? RAD_F32 : RAD_BF16, { c.M, c.N }, { y_ld, 1 }) };
        const RadParam par[] = { { "type", RAD_P_STR, 0, 0, t.name, 0 }, { lg ? "n_vocab" : "N", RAD_P_INT, c.N, 0, nullptr, 0 },
                                 { lg ? "n_embd" : "K", RAD_P_INT, c.K, 0, nullptr, 0 } };
        RadArgs ra{};
        ra.t = ops; ra.n_t = 3; ra.p = par; ra.n_p = 3;
        rc = (lg ? q4g_logits_gemm_ggml : q4g_gemm_nt_ggml)(&ra, nullptr);
    } else if (c.order) {
        const RadTensor ops[5] = {
            tensor(dx, RAD_BF16, { AR, c.K }, { x_ld, 1 }),
            tensor(c.table ? (void*)dt : (void*)dw, RAD_U8, { c.ne, c.N, rb }, { c.table ? 0 : c.N * rb, rb, 1 }),
            tensor(ds, RAD_I32, { T }, { 1 }),
            tensor(df, RAD_I32, { c.ne + 1 }, { 1 }),
            tensor(dy, RAD_BF16, { T, c.N }, { y_ld, 1 }) };
        const RadParam par[] = {
            { "type", RAD_P_STR, 0, 0, t.name, 0 },   { "N", RAD_P_INT, c.N, 0, nullptr, 0 },
            { "K", RAD_P_INT, c.K, 0, nullptr, 0 },   { "n_expert", RAD_P_INT, c.ne, 0, nullptr, 0 },
            { "top_k", RAD_P_INT, c.top_k, 0, nullptr, 0 },
            { "a_order", RAD_P_STR, 0, 0, by_row ? "sorted" : "token", 0 } };
        RadArgs ra{};
        ra.t = ops; ra.n_t = 5; ra.p = par; ra.n_p = 6;
        rc = q4g_moe_gemm_ggml(&ra, nullptr);
    } else {
        if (!q4g_wm_ok(t.id, c.K)) { std::fprintf(stderr, "%s K=%d: no matrix-core row\n", t.name, c.K); return 1; }
        rc = q4g_launch_wm(nullptr, t.id, moe, c.f32out, A);
    }
    if ((rc == RAD_E_UNSUPPORTED || rc == RAD_E_DTYPE) && c.order && c.M > 16 && (!std::strcmp(t.name, "iq2_xxs") || !std::strcmp(t.name, "iq3_xxs"))) {
        std::printf("%-7s M=%d N=%d K=%d: refused, as it should be (Radiance's own prompt rows serve this type)\n", t.name, c.M, c.N, c.K);
        return 0;
    }
    if (rc) { std::fprintf(stderr, "launch failed: %d\n", rc); return 1; }
    HIP(hipDeviceSynchronize());
    std::vector<uint8_t> y(yn * esz);
    HIP(hipMemcpy(y.data(), dy, y.size(), hipMemcpyDeviceToHost));

    double worst = 0.0, e2 = 0.0, s2 = 0.0;
    long long bad = 0;
    std::vector<uint8_t> written(yn * esz, 0);
    for (int i = 0; i < T; ++i) {
        const int flat = moe ? sorted[(size_t)i] : i;
        const int tok = flat < 0 ? -1 : (by_row || !moe ? i : flat / c.top_k);
        const float* wm = &wf[(size_t)((long long)(moe ? ex[(size_t)i] : 0) * c.N * c.K)];
        for (int n = 0; n < c.N; ++n) {
            double s = 0.0, mag = 0.0;
            if (tok >= 0)
                for (int k = 0; k < c.K; ++k) {
                    const double p = (double)bf2f(x[(size_t)(tok * x_ld + k)]) * (double)wm[(long long)n * c.K + k];
                    s += p;
                    mag += std::fabs(p);
                }
            const size_t at = (size_t)(i * y_ld + n);
            float got;
            if (c.f32out) std::memcpy(&got, &y[at * 4], 4);
            else { uint16_t h; std::memcpy(&h, &y[at * 2], 2); got = bf2f(h); }
            std::memset(&written[at * esz], 1, esz);
            const double lim = (c.f32out ? 0.0 : std::fabs(s) / 256.0) + 4e-6 * mag;
            const double err = std::fabs((double)got - s);
            e2 += err * err; s2 += s * s;
            if (!(err <= lim)) ++bad;
            if (lim > 0 && err / lim > worst) worst = err / lim;
        }
    }
    /* An int8 launch (Q4G_I8) rounds the activations to 255 levels a token, so it is judged by the error of the whole
     * output: 255 levels over +-4 with uniform values give about 0.45 %. */
    const double rms = std::sqrt(e2 / (s2 > 0 ? s2 : 1));
    const bool i8 = q4g_proto_i8 && c.order && c.order < 3 && bad;
    if (i8 && rms < 0.01) bad = 0;
    long long stray = 0;
    for (size_t b = 0; b < y.size(); ++b)
        if (!written[b] && y[b] != 0x5a) ++stray;

    char shape[96];
    std::snprintf(shape, sizeof shape, "M=%d N=%d K=%d%s%s%s", c.M, c.N, c.K, moe ? " experts" : "",
                  c.table ? " table" : "", c.f32out ? " f32out" : c.order == 1 ? " entry" : c.order == 2 ? " entry sorted" : c.order == 3 ? " dense entry" : c.order == 4 ? " logits entry" : "");
    if (i8) std::printf("%-7s %-40s int8: rms error %.2f %% of the output\n", t.name, shape, 100 * rms);
    std::printf("%-7s %-40s worst %.3f of limit, %lld wrong, %lld stray bytes%s\n", t.name, shape, worst, bad, stray,
                (bad || stray) ? "  FAIL" : "  ok");
    if (timing) {
        hipEvent_t a, b;
        HIP(hipEventCreate(&a));
        HIP(hipEventCreate(&b));
        for (int i = 0; i < 20; ++i) q4g_launch_wm(nullptr, t.id, moe, c.f32out, A);
        HIP(hipEventRecord(a));
        for (int i = 0; i < 50; ++i) q4g_launch_wm(nullptr, t.id, moe, c.f32out, A);
        HIP(hipEventRecord(b));
        HIP(hipEventSynchronize(b));
        float ms = 0;
        HIP(hipEventElapsedTime(&ms, a, b));
        std::printf("        %.3f ms a launch, %.1f TFLOP/s\n", ms / 50, 2.0 * T * c.N * c.K / (ms / 50 * 1e9));
    }
    HIP(hipFree(dw)); HIP(hipFree(dx)); HIP(hipFree(dy)); HIP(hipFree(ds)); HIP(hipFree(df)); HIP(hipFree(dt));
    return (bad || stray) ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    void* ggml = argc > 2 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : nullptr;
    if (!ggml) { std::fprintf(stderr, "usage: wmma_check libggml-base.so TYPE...\n"); return 2; }
    int fails = 0;
    for (int a = 2; a < argc; ++a) {
        const Type* t = nullptr;
        t = block_type(argv[a]);
        if (!t) { std::fprintf(stderr, "unknown type %s\n", argv[a]); return 2; }
        Dequant dq = (Dequant)dlsym(ggml, (std::string("dequantize_row_") + t->name).c_str());
        if (!dq && !std::strcmp(t->name, "q2_0")) dq = q2_0_row;
        if (!dq) { std::fprintf(stderr, "ggml has no dequantize_row_%s\n", t->name); return 2; }
        const int K1 = t->qk <= 128 ? 640 : 512;   /* 640: the down projections' five slabs */
        const Case cases[] = {
            { 1, 256, 256, 0, 1, false, false },     { 47, 300, K1, 0, 1, false, false },
            { 49, 1280, 2560, 0, 1, false, false },  { 200, 512, K1, 0, 1, false, true },
            { 64, 1280, 2560, 24, 10, false, false }, { 33, 2560, K1, 40, 10, true, false },
            { 1, 1280, 2560, 24, 10, true, false },
        };
        const bool server_only = std::getenv("Q4G_NO_WMMA") != nullptr;   /* the other path: entry cases */
        if (!server_only && q4g_wm_ok(t->id, K1)) {
            for (const Case& c : cases) fails += run(*t, dq, c, false);
            /* A prompt chunk's expert shape, timed. */
            fails += run(*t, dq, { 128, 1280, t->qk <= 128 ? 640 : 2560, 24, 10, true, false }, true);
        }
        const int Ks = t->qk <= 128 ? 640 : 2560;
        for (const Case& c : { Case{ 40, 1280, Ks, 24, 10, true, false, 1 }, Case{ 40, 1280, Ks, 24, 10, true, false, 2 },
                               Case{ 17, 2560, Ks, 24, 10, false, false, 1 },
                               Case{ 1, 1280, Ks, 24, 10, true, false, 1 }, Case{ 2, 1280, Ks, 24, 10, true, false, 1 },
                               Case{ 1, 2560, 2560, 24, 10, true, false, 1 }, Case{ 1, 1280, 2560, 0, 1, false, false, 3 },
                               Case{ 2, 300, 512, 0, 1, false, false, 3 }, Case{ 16, 1280, 2560, 0, 1, false, false, 3 },
                               Case{ 17, 1280, 2560, 0, 1, false, false, 3 }, Case{ 100, 1280, 2560, 0, 1, false, false, 3 },
                               Case{ 1, 1280, 2560, 0, 1, false, true, 4 }, Case{ 40, 1280, 2560, 0, 1, false, true, 4 } })
            fails += run(*t, dq, c, false);
    }
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
