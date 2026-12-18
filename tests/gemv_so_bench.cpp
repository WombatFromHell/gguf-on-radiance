/* gemv_so_bench -- time a built plugin's dense decode row (gemm_nt_ggml at 1-16 token rows) by loading the plugin .so
 * as the engine does and calling the row's launch, so the served build is what is timed and no kernel file is
 * recompiled. Settings come from the environment as in the server (Q4G_GV_RPW, Q4G_GV_K56: run it once per setting).
 *   gemv_so_bench PLUGIN.so TYPE N K M
 * TYPE: q4_K iq4_xs iq4_nl q5_K q6_K (q5_K / q6_K need Q4G_GV_K56=1). Same operands as tests/gemv_bench.cpp.
 * Prints "checksum HASH" and the median, min and max microseconds a launch and GB/s at the median. */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "q4g_wmma.h"

#include <dlfcn.h>
#include "rad_abi.h"
typedef int (*LaunchFn)(const RadArgs*, RadStream);

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: gemv_so_bench PLUGIN.so TYPE N K M\n"); return 1; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    auto count = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    const char* want_env = getenv("SOB_ROW");     /* any row by name, e.g. libr4d's gemm_nt_ggml_qk256_gemv */
    const char* want = want_env && *want_env ? want_env : getenv("Q4G_GV_K56") && atoi(getenv("Q4G_GV_K56")) == 1 && (!strcmp(argv[2], "q5_K") || !strcmp(argv[2], "q6_K"))
                           ? "q4g_gemm_k56_gemv" : "q4g_gemm_gemv";
    LaunchFn q4g_gemm_nt_ggml = nullptr;
    for (int i = 0; i < count(); ++i) if (!strcmp(at(i)->name, want)) q4g_gemm_nt_ggml = at(i)->launch;
    if (!q4g_gemm_nt_ggml) { std::fprintf(stderr, "no row %s\n", want); return 1; }
    ++argv; --argc;
    const char* ty = argv[1];
    const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), M = std::atoi(argv[4]);
    int qk = 256, bb = 0, nscale = 1;           /* nscale: f16 scales at the head of a block (q4_K: d, dmin) */
    if (!std::strcmp(ty, "q4_K")) { bb = 144; nscale = 2; }
    else if (!std::strcmp(ty, "iq4_xs")) bb = 136;
    else if (!std::strcmp(ty, "iq4_nl")) { qk = 32; bb = 18; }
    else if (!std::strcmp(ty, "q5_K")) { bb = 176; nscale = 2; }      /* K56 */
    else if (!std::strcmp(ty, "q6_K")) { bb = 210; nscale = 1; }      /* K56: its f16 d is at byte 208 (doff) */
    else { std::fprintf(stderr, "type? (q4_K iq4_xs iq4_nl q5_K q6_K)\n"); return 1; }
    const int doff = !std::strcmp(ty, "q6_K") ? 208 : 0;
    if (N <= 0 || K <= 0 || K % qk || M < 1 || M > 48) { std::fprintf(stderr, "shape? (K a multiple of %d, M 1..48)\n", qk); return 1; }
    const std::vector<int> pfs = { 0 };
    const bool rpwmode = false;
    const long long rb = (long long)(K / qk) * bb, wsz = (long long)N * rb;
    const int C = (int)std::max(2LL, (256LL << 20) / wsz + 1);          /* weight copies */
    std::vector<uint8_t> w((size_t)wsz);
    uint8_t* dw; HIP(hipMalloc(&dw, (size_t)wsz * C));
    uint64_t s = 88172645463325252ull;
    for (int c = 0; c < C; ++c) {
        for (size_t i = 0; i < w.size(); i += 8) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; std::memcpy(&w[i], &s, std::min<size_t>(8, w.size() - i)); }
        for (size_t b = 0; b + bb <= w.size(); b += (size_t)bb)
            for (int j = 0; j < nscale; ++j) { const uint16_t d = 0x2400 + (uint16_t)((b / bb + 7 * j + c) % 0x800); std::memcpy(&w[b + doff + 2 * j], &d, 2); }
        HIP(hipMemcpy(dw + (size_t)c * wsz, w.data(), w.size(), hipMemcpyHostToDevice));
    }
    const int XS = 4;
    std::vector<uint16_t> x((size_t)XS * M * K);
    { std::mt19937 xr(11); std::normal_distribution<float> nd(0.0f, 1.0f);
      for (auto& v : x) { const float f = nd(xr); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); } }
    uint16_t* dx; HIP(hipMalloc(&dx, x.size() * 2)); HIP(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    uint16_t* dy; HIP(hipMalloc(&dy, (size_t)M * N * 2 + 64));
    auto tensor = [](void* d, uint32_t dtp, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> stride) {
        RadTensor r{}; r.data = d; r.dtype = dtp; r.rank = (uint32_t)shape.size();
        std::copy(shape.begin(), shape.end(), r.shape); std::copy(stride.begin(), stride.end(), r.stride); return r; };
    const RadParam par[] = { { "type", RAD_P_STR, 0, 0, ty, 0 }, { "N", RAD_P_INT, N, 0, nullptr, 0 }, { "K", RAD_P_INT, K, 0, nullptr, 0 } };
    auto launch = [&](int wc, int xi) {
        const RadTensor ops[3] = { tensor(dx + (size_t)xi * M * K, RAD_BF16, { M, K }, { K, 1 }),
                                   tensor(dw + (size_t)wc * wsz, RAD_U8, { N, rb }, { rb, 1 }),
                                   tensor(dy, RAD_BF16, { M, N }, { N, 1 }) };
        RadArgs ra{}; ra.t = ops; ra.n_t = 3; ra.p = par; ra.n_p = 3;
        return q4g_gemm_nt_ggml(&ra, nullptr);
    };
    /* checksums */
    std::vector<uint64_t> sums;
    std::vector<uint16_t> yc((size_t)M * N);
    for (int pf : pfs) {
        (void)pf;
        uint64_t h = 1469598103934665603ull;
        for (int wc = 0; wc < 2; ++wc)
            for (int xi = 0; xi < XS; ++xi) {
                HIP(hipMemset(dy, 0xA5, (size_t)M * N * 2));
                if (launch(wc, xi)) { std::fprintf(stderr, "launch refused\n"); return 1; }
                HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yc.data(), dy, yc.size() * 2, hipMemcpyDeviceToHost));
                for (uint16_t v : yc) { h ^= v; h *= 1099511628211ull; }
            }
        sums.push_back(h);
        std::printf("checksum %016llx\n", (unsigned long long)h);
    }
    bool same = true;
    for (uint64_t h : sums) same = same && h == sums[0];
    std::printf("%s N=%d K=%d M=%d: %s\n", ty, N, K, M, same ? "identical" : "DIFFERENT");
    /* timing: rounds interleave the PFs so drift hits them alike */
    const int batch = 200, reps = 21, P = (int)pfs.size();
    std::vector<std::vector<float>> us(P);
    hipEvent_t a, b; HIP(hipEventCreate(&a)); HIP(hipEventCreate(&b));
    int seq = 0;
    for (int p = 0; p < P; ++p) { for (int i = 0; i < 50; ++i) launch(seq++ % C, i % XS); }
    HIP(hipDeviceSynchronize());
    for (int rp = 0; rp < reps; ++rp)
        for (int p = 0; p < P; ++p) {
            HIP(hipEventRecord(a, 0));
            for (int i = 0; i < batch; ++i) launch(seq++ % C, i % XS);
            HIP(hipEventRecord(b, 0)); HIP(hipEventSynchronize(b));
            float ms; HIP(hipEventElapsedTime(&ms, a, b)); us[p].push_back(ms * 1000.0f / batch);
        }
    for (int p = 0; p < P; ++p) {
        std::sort(us[p].begin(), us[p].end());
        const float med = us[p][reps / 2];
        std::printf("%-6s N=%-5d K=%-5d M=%-2d PF=%d  median %6.2f us  min %6.2f  max %6.2f  (%.1f MB, %.0f GB/s)  %+.1f %%\n", ty, N, K, M,
                    pfs[p], med, us[p][0], us[p][reps - 1], wsz / 1e6, wsz / (med * 1e3), 100.0 * (med / us[0][reps / 2] - 1.0));
    }
    return same ? 0 : 3;
}
