// Ceiling test for the hc exponent repack: dot of every row of a cold bf16 matrix with x, raw bf16 vs
// 13.33-bit form (8-bit sign+mantissa plane + 5-bit exponent window plane, 6 values a word), matrices cycled so each read is cold.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#define HK(x) do{hipError_t e=(x); if(e){printf("%s: %s\n",#x,hipGetErrorString(e)); exit(2);}}while(0)
// raw: a wave a row, lane reads 8 bf16 (16 B) a step
__global__ void k_raw(const uint16_t* w, const float* x, float* y, int K) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const uint4* p = (const uint4*)(w + (long)row * K);
  float acc = 0.f;
  for (int i = lane; i < K / 8; i += 32) {
    uint4 v = p[i]; const float* xp = x + i * 8;
    acc += __uint_as_float(v.x << 16) * xp[0] + __uint_as_float(v.x & 0xffff0000u) * xp[1]
         + __uint_as_float(v.y << 16) * xp[2] + __uint_as_float(v.y & 0xffff0000u) * xp[3]
         + __uint_as_float(v.z << 16) * xp[4] + __uint_as_float(v.z & 0xffff0000u) * xp[5]
         + __uint_as_float(v.w << 16) * xp[6] + __uint_as_float(v.w & 0xffff0000u) * xp[7];
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor(acc, o);
  if (lane == 0) y[row] = acc;
}
// packed: a lane step = 12 values: 3 words sign+mantissa bytes (4 a word), 2 words of 5-bit exponent offsets (6 a word)
__global__ void k_pk(const uint32_t* sm, const uint32_t* ex, const float* x, float* y, int K, int ebase) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int S = K / 12;                       // steps a row
  const uint32_t* ps = sm + (long)row * S * 3; const uint32_t* pe = ex + (long)row * S * 2;
  float acc = 0.f;
  for (int i = lane; i < S; i += 32) {
    uint32_t s0 = ps[i * 3], s1 = ps[i * 3 + 1], s2 = ps[i * 3 + 2], e0 = pe[i * 2], e1 = pe[i * 2 + 1];
    uint32_t sw[3] = {s0, s1, s2}, ew[2] = {e0, e1}; const float* xp = x + i * 12;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
      uint32_t b = (sw[j >> 2] >> ((j & 3) * 8)) & 0xff;           // sign<<7 | mantissa
      uint32_t eo = (ew[j / 6] >> ((j % 6) * 5)) & 31;
      uint32_t bits = ((b & 0x80u) << 8) | ((uint32_t)(eo + ebase) << 7) | (b & 0x7fu);
      acc += __uint_as_float(bits << 16) * xp[j];
    }
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor(acc, o);
  if (lane == 0) y[row] = acc;
}
int main() {
  struct Sh { const char* n; int rows, K; } shapes[] = {{"down 320x10224", 320, 10224}, {"up 10240x324", 10240, 324}};
  for (auto sh : shapes) {
    const int R = sh.rows, K = sh.K, NM = (1200u << 20) / ((size_t)R * K * 2);
    uint16_t* w; uint32_t *sm, *ex; float *x, *y;
    HK(hipMalloc(&w, (size_t)NM * R * K * 2)); HK(hipMalloc(&sm, (size_t)NM * R * K)); HK(hipMalloc(&ex, (size_t)NM * R * (K / 12) * 8));
    HK(hipMalloc(&x, K * 4 + 64)); HK(hipMalloc(&y, R * 4));
    HK(hipMemset(w, 0x3f, (size_t)NM * R * K * 2)); HK(hipMemset(sm, 0x3f, (size_t)NM * R * K)); HK(hipMemset(ex, 0x11, (size_t)NM * R * (K / 12) * 8)); HK(hipMemset(x, 0x3f, K * 4 + 64));
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    for (int pass = 0; pass < 2; ++pass) for (int mode = 0; mode < 2; ++mode) {
      float best = 1e9;
      for (int rep = 0; rep < 5; ++rep) {
        HK(hipEventRecord(a));
        for (int m = 0; m < NM; ++m) {
          if (mode == 0) k_raw<<<R / 4, 128>>>(w + (size_t)m * R * K, x, y, K);
          else k_pk<<<R / 4, 128>>>(sm + (size_t)m * R * K / 4, ex + (size_t)m * R * (K / 12) * 2, x, y, K, 100);
        }
        HK(hipEventRecord(b)); HK(hipEventSynchronize(b)); float ms; hipEventElapsedTime(&ms, a, b); if (ms < best) best = ms;
      }
      if (pass) printf("%-16s %-6s %6.2f us a matrix  (%.0f GB/s of its own bytes)\n", sh.n, mode ? "packed" : "raw", best * 1000 / NM,
                        (mode ? (double)R * K * 13.33 / 8 : (double)R * K * 2) / (best * 1e-3 / NM) / 1e9);
    }
    hipFree(w); hipFree(sm); hipFree(ex);
  }
}
