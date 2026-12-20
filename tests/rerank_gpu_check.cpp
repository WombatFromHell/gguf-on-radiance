/* rerank_gpu_check -- q4g_kernels' logit_rerank over a GGUF head (q4g_logit_rerank_ggml), on the GPU
 * through the HIP runtime, on a case file of tests/rerank_ref_test.cpp's format. The ids go in as
 * one buffer that is both idx_in and idx, as the MTP block issues it; guard words after each output
 * row block must stay untouched.
 *
 *   rerank_gpu_check CASE.bin OUT.bin          (tests/rerank_gpu_check.sh builds and runs it) */
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "rad_abi.h"

extern "C" int q4g_logit_rerank_ggml(const RadArgs* a, RadStream s);

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s CASE.bin OUT.bin\n", argv[0]); return 2; }
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) return 2;
    long long h[6];
    if (std::fread(h, 8, 6, f) != 6) return 2;
    const int ty = (int)h[0], R = (int)h[3], M = (int)h[4];
    const long long K = h[1], V = h[2], voff = h[5];
    const long long rb = ty == 1 ? K / 32 * 34 : K / 256 * (ty == 2 ? 176 : ty == 3 ? 136 : 210);   /* q4g_rr::Type */
    std::vector<uint16_t> x((size_t)(M * K));
    std::vector<uint8_t> w((size_t)(V * rb));
    std::vector<int32_t> idx((size_t)M * R);
    if (std::fread(x.data(), 2, x.size(), f) != x.size() || std::fread(w.data(), 1, w.size(), f) != w.size() ||
        std::fread(idx.data(), 4, idx.size(), f) != idx.size())
        return 2;
    std::fclose(f);
    const int G = 16;                                             /* guard words past the rows */
    void *dx, *dw, *di, *dv;
    HIP(hipMalloc(&dx, x.size() * 2));
    HIP(hipMalloc(&dw, w.size()));
    HIP(hipMalloc(&di, (idx.size() + G) * 4));
    HIP(hipMalloc(&dv, (idx.size() + G) * 4));
    HIP(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    HIP(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    HIP(hipMemset(di, 0x5a, (idx.size() + G) * 4));
    HIP(hipMemset(dv, 0x5a, (idx.size() + G) * 4));
    HIP(hipMemcpy(di, idx.data(), idx.size() * 4, hipMemcpyHostToDevice));
    auto tensor = [](void* d, uint32_t dt, int64_t a, int64_t b) {
        RadTensor r{};
        r.data = d; r.dtype = dt; r.rank = 2;
        r.shape[0] = a; r.shape[1] = b; r.stride[0] = b; r.stride[1] = 1;
        return r;
    };
    const RadTensor ops[6] = { tensor(dx, RAD_BF16, M, K), tensor(dw, RAD_U8, V, rb), tensor(di, RAD_I32, M, R),
                               tensor(di, RAD_I32, M, R), tensor(dv, RAD_F32, M, R), RadTensor{} };
    const RadParam par[] = {
        { "type", RAD_P_STR, 0, 0, ty == 0 ? "q6_K" : ty == 1 ? "q8_0" : ty == 2 ? "q5_K" : "iq4_xs", 0 }, { "M", RAD_P_INT, M, 0, nullptr, 0 },
        { "R", RAD_P_INT, R, 0, nullptr, 0 }, { "n_vocab", RAD_P_INT, V, 0, nullptr, 0 },
        { "n_embd", RAD_P_INT, K, 0, nullptr, 0 }, { "vocab_off", RAD_P_INT, voff, 0, nullptr, 0 },
        { "dtype", RAD_P_STR, 0, 0, "bf16", 0 } };
    RadArgs ra{};
    ra.t = ops; ra.n_t = 6; ra.p = par; ra.n_p = 7;
    const int rc = q4g_logit_rerank_ggml(&ra, nullptr);
    if (rc) { std::fprintf(stderr, "launch failed: %d\n", rc); return 1; }
    HIP(hipDeviceSynchronize());
    std::vector<int32_t> oi(idx.size() + G);
    std::vector<float> ov(idx.size() + G);
    HIP(hipMemcpy(oi.data(), di, oi.size() * 4, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(ov.data(), dv, ov.size() * 4, hipMemcpyDeviceToHost));
    /* The same case with the head as the model declares it, [V, n_embd] u8, which is how a served
     * model hands it over: the kernel must take it and give the same bytes. */
    HIP(hipMemcpy(di, idx.data(), idx.size() * 4, hipMemcpyHostToDevice));
    HIP(hipMemset(dv, 0x5a, idx.size() * 4));
    const RadTensor ops2[6] = { ops[0], tensor(dw, RAD_U8, V, K), ops[2], ops[3], ops[4], RadTensor{} };
    ra.t = ops2;
    const int rc2 = q4g_logit_rerank_ggml(&ra, nullptr);
    if (rc2) { std::fprintf(stderr, "launch failed with the declared head shape: %d\n", rc2); return 1; }
    HIP(hipDeviceSynchronize());
    std::vector<int32_t> oi2(idx.size());
    std::vector<float> ov2(idx.size());
    HIP(hipMemcpy(oi2.data(), di, oi2.size() * 4, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(ov2.data(), dv, ov2.size() * 4, hipMemcpyDeviceToHost));
    if (std::memcmp(oi.data(), oi2.data(), idx.size() * 4) || std::memcmp(ov.data(), ov2.data(), idx.size() * 4)) {
        std::fprintf(stderr, "the declared head shape gives different output\n");
        return 1;
    }
    for (int g = 0; g < G; ++g) {
        uint32_t a, b;
        std::memcpy(&a, &oi[idx.size() + g], 4);
        std::memcpy(&b, &ov[idx.size() + g], 4);
        if (a != 0x5a5a5a5au || b != 0x5a5a5a5au) { std::fprintf(stderr, "guard word %d overwritten\n", g); return 1; }
    }
    FILE* o = std::fopen(argv[2], "wb");
    std::fwrite(oi.data(), 4, idx.size(), o);
    std::fwrite(ov.data(), 4, idx.size(), o);
    std::fclose(o);
    return 0;
}
