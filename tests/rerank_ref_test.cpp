/* tests/rerank_ref_test.cpp -- the logit_rerank kernel over GGUF blocks (plugins/q4g_kernels,
 * q4g_rerank_kernel) run on the host in the kernel's own order: per candidate, lane l of a group of
 * 256 / Rp sums x[j] * w[j] for j = l, l + G, ..., then the group's sums are added as the kernel's LDS
 * tree; thread 0's padding and sort are q4g_rerank.h's own functions. tests/rerank_ref_test.py
 * writes the cases and checks the answers against numpy.
 *
 *   rerank_ref_test CASE.bin OUT.bin
 * CASE: int64 type K V R M voff, x bf16 [M, K], w u8 [V, K / QK * BB], idx_in i32 [M, R].
 * OUT:  idx i32 [M, R], val f32 [M, R]. */
#include "q4g_rerank.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace q4g_rr;

template <int T>
static void run(const std::vector<uint16_t>& x, const std::vector<uint8_t>& w, std::vector<int32_t>& idx,
                std::vector<float>& val, long long K, long long V, int R, int M, long long voff) {
    int lg = 0;
    while ((1 << lg) < R) ++lg;
    const int G = 256 >> lg;
    const long long rb = K / Blk<T>::QK * Blk<T>::BB;
    std::vector<float> red(256);
    for (int m = 0; m < M; ++m) {
        int sid[RMAX];
        float sval[RMAX];
        for (int c = 0; c < R; ++c) sid[c] = idx[(size_t)m * R + c];        /* read before any write */
        for (int tid = 0; tid < 256; ++tid) {
            const int g = tid >> (8 - lg), lane = tid & (G - 1);
            float acc = 0.f;
            if (g < R && in_rows(sid[g], voff, V)) {
                const uint8_t* row = w.data() + (sid[g] - voff) * rb;
                for (long long j = lane; j < K; j += G) {
                    const float p = bf16_to_f32(x[(size_t)m * K + j]) * row_elem<T>(row, (int)j);
                    acc = acc + p;
                }
            }
            red[tid] = acc;
        }
        for (int s = G >> 1; s > 0; s >>= 1) {
            std::vector<float> nxt = red;                                    /* one barrier step */
            for (int tid = 0; tid < 256; ++tid)
                if ((tid & (G - 1)) < s) nxt[tid] = red[tid] + red[tid + s];
            red.swap(nxt);
        }
        for (int c = 0; c < R; ++c) {
            if (in_rows(sid[c], voff, V)) {
                sval[c] = red[c * G];
            } else {
                sid[c] = -1;
                sval[c] = -__builtin_huge_valf();
            }
        }
        sort_pairs(sid, sval, R);
        for (int c = 0; c < R; ++c) {
            idx[(size_t)m * R + c] = sid[c];
            val[(size_t)m * R + c] = sval[c];
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s CASE.bin OUT.bin\n", argv[0]); return 2; }
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) return 2;
    long long h[6];
    if (std::fread(h, 8, 6, f) != 6) return 2;
    const int ty = (int)h[0], R = (int)h[3], M = (int)h[4];
    const long long K = h[1], V = h[2], voff = h[5];
    const long long rb = ty == Q8_0 ? K / 32 * 34 : K / 256 * (ty == Q5_K ? 176 : ty == IQ4_XS ? 136 : 210);
    std::vector<uint16_t> x((size_t)(M * K));
    std::vector<uint8_t> w((size_t)(V * rb));
    std::vector<int32_t> idx((size_t)M * R);
    std::vector<float> val((size_t)M * R);
    if (std::fread(x.data(), 2, x.size(), f) != x.size() || std::fread(w.data(), 1, w.size(), f) != w.size() ||
        std::fread(idx.data(), 4, idx.size(), f) != idx.size())
        return 2;
    std::fclose(f);
    if (ty == Q6_K) run<Q6_K>(x, w, idx, val, K, V, R, M, voff);
    else if (ty == Q5_K) run<Q5_K>(x, w, idx, val, K, V, R, M, voff);
    else if (ty == IQ4_XS) run<IQ4_XS>(x, w, idx, val, K, V, R, M, voff);
    else run<Q8_0>(x, w, idx, val, K, V, R, M, voff);
    FILE* o = std::fopen(argv[2], "wb");
    std::fwrite(idx.data(), 4, idx.size(), o);
    std::fwrite(val.data(), 4, val.size(), o);
    std::fclose(o);
    return 0;
}
