/* moe_bench -- time q4g's expert decode kernel through the server's own entry point (q4g_moe_gemm_ggml),
 * outside the server: random weights of the real shapes, a fresh random routing a launch (experts drawn at
 * random from 256 so no cache flatters it), median and spread of batches of launches.
 *   moe_bench TYPE N K TOKENS EXPERTS_USED [table|stacked]     e.g. iq2_s 1280 2560 1 10 table
 * TYPE: iq2_s iq3_s q2_0 (the types this plugin serves for decode). Built by tests/moe_bench.sh.
 * Q4G_IQ2S_SB2=1: iq2_s weights with K % 512 == 0 go to the card as the layout hook stores them then (q4g_sb2.h),
 * built from the same random blocks, so the checksum must equal the one without it. */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
#include "q4g_wmma.h"
#include "q4g_sb2.h"

extern "C" int q4g_moe_gemm_ggml(const RadArgs* a, RadStream s);
extern int q4g_proto_i8;      /* prototype switch (build with -DQ4G_I8) */

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: moe_bench TYPE N K TOKENS EXPERTS_USED [table|stacked]\n"); return 1; }
    const char* ty = argv[1];
    const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), M = std::atoi(argv[4]), used = std::atoi(argv[5]);
    const bool table = argc < 7 || std::strcmp(argv[6], "stacked") != 0;
    int qk = 256, bb = 82;
    if (!std::strcmp(ty, "iq3_s")) bb = 110; else if (!std::strcmp(ty, "q2_0")) { qk = 64; bb = 18; }
    else if (!std::strcmp(ty, "iq4_nl")) { qk = 32; bb = 18; }
    else if (!std::strcmp(ty, "iq3_xxs")) { qk = 256; bb = 98; }
    else if (std::strcmp(ty, "iq2_s")) { std::fprintf(stderr, "type?\n"); return 1; }
    const int E = 256, top_k = used / M > 0 ? used / M : 1, T = M * top_k;   /* T output rows: used experts, 1 row each */
    const long long rb = (long long)(K / qk) * bb, es = (long long)N * rb, x_ld = K + 8, y_ld = N + 16;
    /* random weights, small f16 scales */
    std::vector<uint8_t> w((size_t)(es * E));
    uint64_t s = 88172645463325252ull;
    for (size_t i = 0; i < w.size(); i += 8) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; std::memcpy(&w[i], &s, std::min<size_t>(8, w.size() - i)); }
    for (size_t b = 0; b + 2 <= w.size(); b += (size_t)bb) { const uint16_t d = 0x2800 + (uint16_t)(b % 0x1000); std::memcpy(&w[b], &d, 2); }
    if (q4g_sb2::applies(true, ty, K)) { q4g_sb2::pack_rows(w.data(), (long long)w.size()); std::printf("iq2_s experts as sb2 super-blocks (Q4G_IQ2S_SB2)\n"); }
    uint8_t* dw; HIP(hipMalloc(&dw, w.size())); HIP(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    std::vector<const uint8_t*> tab(E); for (int e = 0; e < E; ++e) tab[e] = dw + e * es;
    const uint8_t** dt; HIP(hipMalloc(&dt, E * sizeof(void*))); HIP(hipMemcpy(dt, tab.data(), E * sizeof(void*), hipMemcpyHostToDevice));
    std::vector<uint16_t> x((size_t)M * x_ld);
    { std::mt19937 xr(11); std::normal_distribution<float> nd(0.0f, 1.0f);
      for (auto& v : x) { const float f = nd(xr); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); } }
    uint16_t* dx; HIP(hipMalloc(&dx, x.size() * 2)); HIP(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    uint16_t* dy; HIP(hipMalloc(&dy, (size_t)T * y_ld * 2 + 64));
    /* R routings: `used` distinct experts, ascending, each with its slots */
    const int R = 64;
    std::vector<int32_t> srt((size_t)R * T), off((size_t)R * (E + 1));
    std::mt19937 rng(7);
    for (int r = 0; r < R; ++r) {
        std::vector<int> ex(E); for (int e = 0; e < E; ++e) ex[e] = e;
        std::shuffle(ex.begin(), ex.end(), rng); ex.resize(used > T ? T : used); std::sort(ex.begin(), ex.end());
        std::vector<int> cnt(E, 0);
        for (int i = 0; i < T; ++i) cnt[ex[i % ex.size()]]++;
        for (int e = 0; e < E; ++e) off[(size_t)r * (E + 1) + e + 1] = off[(size_t)r * (E + 1) + e] + cnt[e];
        for (int i = 0; i < T; ++i) srt[(size_t)r * T + i] = i;
    }
    int32_t *ds, *df;
    HIP(hipMalloc(&ds, srt.size() * 4)); HIP(hipMemcpy(ds, srt.data(), srt.size() * 4, hipMemcpyHostToDevice));
    HIP(hipMalloc(&df, off.size() * 4)); HIP(hipMemcpy(df, off.data(), off.size() * 4, hipMemcpyHostToDevice));
    auto tensor = [](void* d, uint32_t dtp, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> stride) {
        RadTensor r{}; r.data = d; r.dtype = dtp; r.rank = (uint32_t)shape.size();
        std::copy(shape.begin(), shape.end(), r.shape); std::copy(stride.begin(), stride.end(), r.stride); return r; };
    const RadParam par[] = { { "type", RAD_P_STR, 0, 0, ty, 0 }, { "N", RAD_P_INT, N, 0, nullptr, 0 }, { "K", RAD_P_INT, K, 0, nullptr, 0 },
                             { "n_expert", RAD_P_INT, E, 0, nullptr, 0 }, { "top_k", RAD_P_INT, top_k, 0, nullptr, 0 },
                             { "a_order", RAD_P_STR, 0, 0, "token", 0 } };
    auto launch = [&](int r) {
        const RadTensor ops[5] = { tensor(dx, RAD_BF16, { M, K }, { x_ld, 1 }),
            tensor(table ? (void*)dt : (void*)dw, RAD_U8, { E, N, rb }, { table ? 0 : es, rb, 1 }),
            tensor(ds + (size_t)r * T, RAD_I32, { T }, { 1 }), tensor(df + (size_t)r * (E + 1), RAD_I32, { E + 1 }, { 1 }),
            tensor(dy, RAD_BF16, { T, N }, { y_ld, 1 }) };
        RadArgs ra{}; ra.t = ops; ra.n_t = 5; ra.p = par; ra.n_p = 6;
        return q4g_moe_gemm_ggml(&ra, nullptr);
    };
    if (argc > 7 && !std::strcmp(argv[7], "i8")) {
        std::vector<uint16_t> ya((size_t)T * y_ld), yb((size_t)T * y_ld);
        double num = 0, den = 0, mx = 0;
        for (int r = 0; r < 4; ++r) {
            q4g_proto_i8 = 0; launch(r); HIP(hipDeviceSynchronize()); HIP(hipMemcpy(ya.data(), dy, ya.size() * 2, hipMemcpyDeviceToHost));
            q4g_proto_i8 = 1; launch(r); HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yb.data(), dy, yb.size() * 2, hipMemcpyDeviceToHost));
            for (int i = 0; i < T; ++i) for (int n = 0; n < N; ++n) {
                uint32_t ua = (uint32_t)ya[(size_t)i * y_ld + n] << 16, ub = (uint32_t)yb[(size_t)i * y_ld + n] << 16; float fa, fb;
                std::memcpy(&fa, &ua, 4); std::memcpy(&fb, &ub, 4);
                num += (double)(fa - fb) * (fa - fb); den += (double)fa * fa; mx = std::max(mx, (double)std::fabs(fa - fb));
            }
        }
        std::printf("int8 vs exact kernel on gaussian activations: relative rms error %.4f %%, max abs error %.3g\n", 100.0 * std::sqrt(num / den), mx);
    }
    {   /* a checksum of the outputs of four routings: two builds of the kernel must print the same one */
        std::vector<uint16_t> yc((size_t)T * y_ld); uint64_t h = 1469598103934665603ull;
        for (int r = 0; r < 4; ++r) {
            launch(r); HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yc.data(), dy, yc.size() * 2, hipMemcpyDeviceToHost));
            for (int i = 0; i < T; ++i) for (int n = 0; n < N; ++n) { h ^= yc[(size_t)i * y_ld + n]; h *= 1099511628211ull; }
        }
        std::printf("checksum %016llx\n", (unsigned long long)h);
    }
    for (int i = 0; i < 50; ++i) if (launch(i % R)) { std::fprintf(stderr, "launch refused\n"); return 1; }
    HIP(hipDeviceSynchronize());
    hipEvent_t a, b; HIP(hipEventCreate(&a)); HIP(hipEventCreate(&b));
    const int batch = 200, reps = 21;
    std::vector<float> us;
    for (int rp = 0; rp < reps; ++rp) {
        HIP(hipEventRecord(a, 0));
        for (int i = 0; i < batch; ++i) launch((rp * batch + i) % R);
        HIP(hipEventRecord(b, 0)); HIP(hipEventSynchronize(b));
        float ms; HIP(hipEventElapsedTime(&ms, a, b)); us.push_back(ms * 1000.0f / batch);
    }
    std::sort(us.begin(), us.end());
    std::printf("%-6s N=%-5d K=%-5d tokens=%d experts=%-2d %s  median %6.1f us  min %6.1f  max %6.1f  (%.0f MB read, %.0f GB/s at median)\n", ty, N, K, M, used,
                table ? "table  " : "stacked", us[reps / 2], us[0], us[reps - 1], (double)used * es / 1e6, (double)used * es / (us[reps / 2] * 1e3));
    return 0;
}
