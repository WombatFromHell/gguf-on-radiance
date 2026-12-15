/* rows_check -- does a token's expert output depend on how many tokens share the step? Runs q4g's expert decode
 * kernel through the server's entry point (q4g_moe_gemm_ggml), outside the server, with a routing like the served
 * model's (each token picks TOP_K distinct experts of 256 at random), and compares, bit for bit, every output row of
 * an M-token launch with the same token launched alone. Then it times M-token launches.
 *   rows_check TYPE N K [TOP_K=10] [M...=1 2 4 8 16]          e.g. iq2_s 1280 2560 10 1 2 4 8 16
 * TYPE: iq2_s iq3_s iq3_xxs q2_0 iq4_nl. A step of S sequences at MTP depth 1 has M = 2 S token rows.
 * Each line says: rows identical or how many differ, the experts the step touched, and the median time a launch.
 * With Q4G_I8=1 the int8 kernels take steps of up to Q4G_I8_ROWS rows (q4g_rows.h); a step past it takes the exact
 * kernels, whose bits differ from the int8 ones, so with Q4G_I8_ROWS=2 the lines for M > 2 show the change that a
 * second request makes today. Built by tests/rows_check.sh. */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "q4g_wmma.h"
#include "q4g_rows.h"

extern "C" int q4g_moe_gemm_ggml(const RadArgs* a, RadStream s);
extern int q4g_proto_i8;

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static RadTensor tensor(void* d, uint32_t dt, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> stride) {
    RadTensor r{}; r.data = d; r.dtype = dt; r.rank = (uint32_t)shape.size();
    std::copy(shape.begin(), shape.end(), r.shape); std::copy(stride.begin(), stride.end(), r.stride); return r;
}

/* One step's routing: srt (flat slot t * top_k + k, grouped by expert) and off (E + 1 offsets). */
struct Route { std::vector<int32_t> srt, off; int distinct = 0; };
static Route route(const std::vector<std::vector<int>>& ex, int E, int top_k) {
    const int M = (int)ex.size();
    std::vector<std::pair<int, int>> slots;   /* (expert, flat) */
    for (int t = 0; t < M; ++t) for (int k = 0; k < top_k; ++k) slots.push_back({ ex[t][k], t * top_k + k });
    std::stable_sort(slots.begin(), slots.end(), [](auto& a, auto& b) { return a.first < b.first; });
    Route r; r.off.assign(E + 1, 0);
    for (auto& s : slots) { r.srt.push_back(s.second); r.off[s.first + 1]++; }
    for (int e = 0; e < E; ++e) { if (r.off[e + 1]) ++r.distinct; r.off[e + 1] += r.off[e]; }
    return r;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: rows_check TYPE N K [TOP_K] [M...]\n"); return 1; }
    const char* ty = argv[1];
    const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), top_k = argc > 4 ? std::atoi(argv[4]) : 10;
    std::vector<int> Ms;
    for (int i = 5; i < argc; ++i) Ms.push_back(std::atoi(argv[i]));
    if (Ms.empty()) Ms = { 1, 2, 4, 8, 16 };
    int qk = 256, bb = 82;
    if (!std::strcmp(ty, "iq3_s")) bb = 110; else if (!std::strcmp(ty, "q2_0")) { qk = 64; bb = 18; }
    else if (!std::strcmp(ty, "iq4_nl")) { qk = 32; bb = 18; }
    else if (!std::strcmp(ty, "iq3_xxs")) { qk = 256; bb = 98; }
    else if (std::strcmp(ty, "iq2_s")) { std::fprintf(stderr, "type?\n"); return 1; }
    const int E = 256, MMAX = *std::max_element(Ms.begin(), Ms.end());
    const long long rb = (long long)(K / qk) * bb, es = (long long)N * rb, x_ld = K + 8, y_ld = N + 16;
    std::printf("%s N=%d K=%d top_k=%d; int8 %s, Q4G_I8_ROWS=%d (build cap %d), passes of 4: Q4G_I8_QUAD=%s\n", ty, N, K, top_k,
                q4g_proto_i8 ? "on" : "off", q4g_i8_rows_cap(), Q4G_I8_MAXM, std::getenv("Q4G_I8_QUAD") ? std::getenv("Q4G_I8_QUAD") : "unset");

    std::vector<uint8_t> w((size_t)(es * E));
    uint64_t s = 88172645463325252ull;
    for (size_t i = 0; i < w.size(); i += 8) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; std::memcpy(&w[i], &s, std::min<size_t>(8, w.size() - i)); }
    for (size_t b = 0; b + 2 <= w.size(); b += (size_t)bb) { const uint16_t d = 0x2800 + (uint16_t)(b % 0x1000); std::memcpy(&w[b], &d, 2); }
    uint8_t* dw; HIP(hipMalloc(&dw, w.size())); HIP(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    std::vector<const uint8_t*> tab(E); for (int e = 0; e < E; ++e) tab[e] = dw + e * es;
    const uint8_t** dt; HIP(hipMalloc(&dt, E * sizeof(void*))); HIP(hipMemcpy(dt, tab.data(), E * sizeof(void*), hipMemcpyHostToDevice));
    std::vector<uint16_t> x((size_t)MMAX * x_ld);
    { std::mt19937 xr(11); std::normal_distribution<float> nd(0.0f, 1.0f);
      for (auto& v : x) { const float f = nd(xr); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); } }
    uint16_t* dx; HIP(hipMalloc(&dx, x.size() * 2)); HIP(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    const int TMAX = MMAX * top_k;
    uint16_t* dy; HIP(hipMalloc(&dy, (size_t)TMAX * y_ld * 2 + 64));
    int32_t *ds, *df;
    HIP(hipMalloc(&ds, (size_t)TMAX * 4)); HIP(hipMalloc(&df, (size_t)(E + 1) * 4));
    const RadParam par[] = { { "type", RAD_P_STR, 0, 0, ty, 0 }, { "N", RAD_P_INT, N, 0, nullptr, 0 }, { "K", RAD_P_INT, K, 0, nullptr, 0 },
                             { "n_expert", RAD_P_INT, E, 0, nullptr, 0 }, { "top_k", RAD_P_INT, top_k, 0, nullptr, 0 },
                             { "a_order", RAD_P_STR, 0, 0, "token", 0 } };
    /* Launch tokens [t0, t0 + m) with routing r; returns the T = m * top_k output rows, in sorted order. */
    auto launch = [&](const Route& r, int t0, int m, std::vector<uint16_t>* out) {
        const int T = m * top_k;
        HIP(hipMemcpy(ds, r.srt.data(), (size_t)T * 4, hipMemcpyHostToDevice));
        HIP(hipMemcpy(df, r.off.data(), (size_t)(E + 1) * 4, hipMemcpyHostToDevice));
        const RadTensor ops[5] = { tensor(dx + (size_t)t0 * x_ld, RAD_BF16, { m, K }, { x_ld, 1 }),
            tensor((void*)dt, RAD_U8, { E, N, rb }, { 0, rb, 1 }),
            tensor(ds, RAD_I32, { T }, { 1 }), tensor(df, RAD_I32, { E + 1 }, { 1 }),
            tensor(dy, RAD_BF16, { T, N }, { y_ld, 1 }) };
        RadArgs ra{}; ra.t = ops; ra.n_t = 5; ra.p = par; ra.n_p = 6;
        const int rc = q4g_moe_gemm_ggml(&ra, nullptr);
        if (rc) { std::fprintf(stderr, "launch refused (%d)\n", rc); std::exit(1); }
        if (out) { HIP(hipDeviceSynchronize()); out->resize((size_t)T * y_ld); HIP(hipMemcpy(out->data(), dy, out->size() * 2, hipMemcpyDeviceToHost)); }
    };
    std::mt19937 rng(7);
    auto pick = [&](int M) {
        std::vector<std::vector<int>> ex(M);
        for (auto& v : ex) { std::vector<int> all(E); for (int e = 0; e < E; ++e) all[e] = e; std::shuffle(all.begin(), all.end(), rng); v.assign(all.begin(), all.begin() + top_k); }
        return ex;
    };
    int bad = 0;
    for (int M : Ms) {
        /* The bit check, over 4 routings. */
        long long rows = 0, differ = 0; double dist = 0;
        for (int rep = 0; rep < 4; ++rep) {
            const auto ex = pick(M);
            const Route all = route(ex, E, top_k);
            dist += all.distinct;
            std::vector<uint16_t> yb; launch(all, 0, M, &yb);
            /* position of each flat slot in the batched output */
            std::vector<int> pos((size_t)M * top_k);
            for (size_t i = 0; i < all.srt.size(); ++i) pos[all.srt[i]] = (int)i;
            for (int t = 0; t < M; ++t) {
                const Route one = route({ ex[t] }, E, top_k);
                std::vector<uint16_t> y1; launch(one, t, 1, &y1);
                for (size_t i = 0; i < one.srt.size(); ++i) {
                    const int k = one.srt[i];          /* flat slot 0 * top_k + k */
                    ++rows;
                    if (std::memcmp(&y1[i * y_ld], &yb[(size_t)pos[t * top_k + k] * y_ld], (size_t)N * 2)) ++differ;
                }
            }
        }
        if (differ) ++bad;
        /* Timing: 64 fresh routings, batches of 200 launches, median of 15. */
        std::vector<Route> rs; for (int i = 0; i < 64; ++i) rs.push_back(route(pick(M), E, top_k));
        std::vector<int32_t> srt_all, off_all;
        int32_t *dsa, *dfa; const int T = M * top_k;
        for (auto& r : rs) { srt_all.insert(srt_all.end(), r.srt.begin(), r.srt.end()); off_all.insert(off_all.end(), r.off.begin(), r.off.end()); }
        HIP(hipMalloc(&dsa, srt_all.size() * 4)); HIP(hipMemcpy(dsa, srt_all.data(), srt_all.size() * 4, hipMemcpyHostToDevice));
        HIP(hipMalloc(&dfa, off_all.size() * 4)); HIP(hipMemcpy(dfa, off_all.data(), off_all.size() * 4, hipMemcpyHostToDevice));
        auto go = [&](int i) {
            const RadTensor ops[5] = { tensor(dx, RAD_BF16, { M, K }, { x_ld, 1 }), tensor((void*)dt, RAD_U8, { E, N, rb }, { 0, rb, 1 }),
                tensor(dsa + (size_t)(i % 64) * T, RAD_I32, { T }, { 1 }), tensor(dfa + (size_t)(i % 64) * (E + 1), RAD_I32, { E + 1 }, { 1 }),
                tensor(dy, RAD_BF16, { T, N }, { y_ld, 1 }) };
            RadArgs ra{}; ra.t = ops; ra.n_t = 5; ra.p = par; ra.n_p = 6;
            return q4g_moe_gemm_ggml(&ra, nullptr);
        };
        for (int i = 0; i < 50; ++i) go(i);
        HIP(hipDeviceSynchronize());
        hipEvent_t a, b; HIP(hipEventCreate(&a)); HIP(hipEventCreate(&b));
        std::vector<float> us;
        for (int rp = 0; rp < 15; ++rp) {
            HIP(hipEventRecord(a, 0)); for (int i = 0; i < 200; ++i) go(rp * 200 + i);
            HIP(hipEventRecord(b, 0)); HIP(hipEventSynchronize(b));
            float ms; HIP(hipEventElapsedTime(&ms, a, b)); us.push_back(ms * 1000.0f / 200);
        }
        std::sort(us.begin(), us.end());
        double used = 0; for (auto& r : rs) used += r.distinct; used /= rs.size();
        std::printf("M=%-2d rows %s (%lld of %lld differ)  experts touched %.1f  median %7.1f us  %.1f us a token  %.0f GB/s\n",
                    M, differ ? "DIFFER" : "identical", differ, rows, used, us[7], us[7] / M, used * es / (us[7] * 1e3));
        HIP(hipFree(dsa)); HIP(hipFree(dfa)); (void)dist;
    }
    std::printf(bad ? "FAIL: rows differ at %d of the step sizes\n" : "all rows identical\n", bad);
    return bad ? 1 : 0;
}
