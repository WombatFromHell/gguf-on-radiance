/* Drive the kernels through the HIP runtime instead of Radiance's stream (r4d_emit.h lets a test
 * define R4D_EMIT). */
#pragma once
#include <hip/hip_runtime.h>
#define R4D_EMIT(stream, kernel, grid, block, lds, ...) \
    ([&] { kernel<<<(grid), (block), (lds), (hipStream_t)0>>>(__VA_ARGS__); return (int)hipGetLastError(); }())
