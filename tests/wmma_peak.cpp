/* wmma_peak -- sustained matrix-core rate of one R9700 (gfx1201, wave32) for bf16, f16, fp8 x fp8 and iu8 x iu8
 * 16x16x16 WMMA: eight independent accumulators a wave, a long loop, every CU busy. Prints TFLOP/s (TOP/s). */
#include <hip/hip_runtime.h>
#include <cstdio>
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
#define LOOP 4096
template <int K> __global__ __launch_bounds__(128) void peak(float* out, int seed) {
    v8f c[8]; for (auto& x : c) x = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    v8i ci[8]; for (auto& x : ci) x = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
    v8bf a = {}; v8h h = {}; v2i q = {seed, seed};
    for (int i = 0; i < 8; ++i) { a[i] = (__bf16)(float)(threadIdx.x + i); h[i] = (_Float16)(float)(threadIdx.x + i); }
    for (int it = 0; it < LOOP; ++it) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (K == 0) c[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, a, c[j]);
            if (K == 1) c[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(h, h, c[j]);
            if (K == 2) c[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(q, q, c[j]);
            if (K == 3) ci[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, q, true, q, ci[j], false);
        }
    }
    float s = 0; for (int j = 0; j < 8; ++j) { s += c[j][0]; s += (float)ci[j][0]; }
    if (s == 1.2345f) out[0] = s;
}
template <int K> void run(const char* name) {
    float* d; hipMalloc(&d, 4);
    const int blocks = 64 * 16;
    peak<K><<<blocks, 128>>>(d, 1); hipDeviceSynchronize();
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    hipEventRecord(a); peak<K><<<blocks, 128>>>(d, 1); hipEventRecord(b); hipEventSynchronize(b);
    float ms; hipEventElapsedTime(&ms, a, b);
    const double ops = 2.0 * 16 * 16 * 16 * 8.0 * LOOP * (blocks * 4.0);
    std::printf("%-14s %7.1f T(FL)OP/s  (%.2f ms)\n", name, ops / (ms * 1e-3) / 1e12, ms);
}
int main() {
    hipDeviceProp_t p; hipGetDeviceProperties(&p, 0); std::printf("%s, %d CUs\n", p.name, p.multiProcessorCount);
    run<0>("bf16 x bf16"); run<1>("f16 x f16"); run<2>("fp8 x fp8"); run<3>("iu8 x iu8");
    return 0;
}
