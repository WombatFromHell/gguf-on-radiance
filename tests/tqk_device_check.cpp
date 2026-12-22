/* tqk_device_check -- decode sampled TQK6/TQK7 blocks through the kernel's Gg<T> form ON DEVICE and
 * compare bit-exact against the host oracle (q4g_ref/tqk_ref.h, T1). Built and run by
 * tests/tqk_device_check.sh (podman, gfx1201).
 *   tqk_device_check <blocks.bin>   -- tqk_sample.py layout: <QQ n6 n7>, n6*26 B, n7*30 B */
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "q4g_gg.h"
#include "tqk_ref.h"

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

template <int T>
__global__ void tqk_decode_kernel(const uint8_t* w, float* out, int nblocks) {
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    gg_load_table<T>(smem);
    lds_barrier();
    if ((int)threadIdx.x != 0 || (int)blockIdx.x >= nblocks) return;
    const void* tab = smem;
    for (int u = 0; u < Gg<T>::UPB; ++u) {
        uint32_t r[Gg<T>::NR];
        Gg<T>::load(w + (size_t)blockIdx.x * Gg<T>::BB, u, r);
        gg_for<4>([&](auto gi) {
            constexpr int G = decltype(gi)::value;
            float v[8];
            Gg<T>::template dec<G>(r, u, tab, v);
            float* d = out + (size_t)blockIdx.x * 128 + Gg<T>::goff(u, G);
#pragma unroll
            for (int t = 0; t < 8; ++t) d[t] = v[t];
        });
    }
}

static std::vector<uint8_t> read_blob(const char* path, size_t* n6o, size_t* n7o) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(2); }
    std::fseek(f, 0, SEEK_END);
    const size_t n = (size_t)std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b(n);
    if (std::fread(b.data(), 1, n, f) != n) { std::fprintf(stderr, "short read\n"); std::exit(2); }
    std::fclose(f);
    if (n < 16) { std::fprintf(stderr, "blob too small\n"); std::exit(2); }
    uint64_t h[2];
    std::memcpy(h, b.data(), 16);
    *n6o = h[0]; *n7o = h[1];
    return std::vector<uint8_t>(b.begin() + 16, b.end());
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: tqk_device_check blocks.bin\n"); return 1; }
    size_t n6, n7;
    const std::vector<uint8_t> blob = read_blob(argv[1], &n6, &n7);
    const size_t nb = n6 + n7;
    if (blob.size() < n6 * 26 + n7 * 30) { std::fprintf(stderr, "blob size mismatch\n"); return 2; }

    uint8_t* dw = nullptr; float* dout = nullptr;
    HIP(hipMalloc(&dw, blob.size()));
    HIP(hipMalloc(&dout, nb * 128 * sizeof(float)));
    HIP(hipMemcpy(dw, blob.data(), blob.size(), hipMemcpyHostToDevice));

    if (n6) {
        tqk_decode_kernel<GG_TQK6><<<(int)n6, 256, Gg<GG_TQK6>::TB>>>(dw, dout, (int)n6);
        HIP(hipGetLastError());
    }
    if (n7) {
        tqk_decode_kernel<GG_TQK7><<<(int)n7, 256, Gg<GG_TQK7>::TB>>>(dw + n6 * 26, dout + n6 * 128, (int)n7);
        HIP(hipGetLastError());
    }
    std::vector<float> dev(nb * 128);
    HIP(hipMemcpy(dev.data(), dout, nb * 128 * sizeof(float), hipMemcpyDeviceToHost));

    /* Host oracle on the same bytes. */
    size_t bad = 0;
    float host[128];
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* blk = (i < n6) ? blob.data() + i * 26 : blob.data() + n6 * 26 + (i - n6) * 30;
        if (i < n6) tqk_ref_dequant6(blk, host, 128);
        else tqk_ref_dequant7(blk, host, 128);
        for (int t = 0; t < 128; ++t) {
            const float a = dev[i * 128 + t], b = host[t];
            if (!(a == b)) {
                if (bad < 5)
                    std::printf("MISMATCH block %zu (t%s) w%d: dev %08x host %08x\n",
                                i, i < n6 ? "qk6" : "qk7", t,
                                *(const uint32_t*)&a, *(const uint32_t*)&b);
                ++bad;
            }
        }
    }
    std::printf("%s: %zu blocks (%zu tqk6 + %zu tqk7), %zu/%zu mismatches\n",
                bad ? "FAIL" : "PASS", nb, n6, n7, bad, nb * 128);
    return bad ? 3 : 0;
}