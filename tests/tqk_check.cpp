/* tests/tqk_check.cpp -- Phase 7 T1 check: plugins/q4g_ref/tqk_ref.h must reproduce the
 * Agention fork's dequantize_row_tqk6/7 bit-for-bit on sampled Gyro-S blocks.
 * Built and run by tests/tqk_check.sh; input is tests/tqk_sample.py output. */
#include "../plugins/q4g_ref/tqk_ref.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
void dequantize_row_tqk6(const void * x, float * y, int64_t k);
void dequantize_row_tqk7(const void * x, float * y, int64_t k);
}

static unsigned bits(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <tqk_blocks.bin>\n", argv[0]);
        return 2;
    }
    FILE * f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    uint64_t n6 = 0, n7 = 0;
    if (fread(&n6, 8, 1, f) != 1 || fread(&n7, 8, 1, f) != 1) { fprintf(stderr, "short header\n"); return 2; }

    uint64_t bad = 0, total = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const uint64_t n = pass ? n7 : n6;
        const size_t bs = pass ? 30 : 26;
        std::vector<uint8_t> blob(n * bs);
        if (fread(blob.data(), 1, blob.size(), f) != blob.size()) { fprintf(stderr, "short blob pass %d\n", pass); return 2; }
        std::vector<float> y_ref(QK_TQK), y_fork(QK_TQK);
        for (uint64_t i = 0; i < n; ++i) {
            const void * x = blob.data() + i * bs;
            if (pass) { tqk_ref_dequant7(x, y_ref.data(), QK_TQK); dequantize_row_tqk7(x, y_fork.data(), QK_TQK); }
            else      { tqk_ref_dequant6(x, y_ref.data(), QK_TQK); dequantize_row_tqk6(x, y_fork.data(), QK_TQK); }
            ++total;
            if (memcmp(y_ref.data(), y_fork.data(), sizeof(float) * QK_TQK) != 0) {
                if (bad < 5) {
                    for (int j = 0; j < QK_TQK; ++j)
                        if (y_ref[j] != y_fork[j]) {
                            printf("MISMATCH %s block %llu value %d: ref=%x fork=%x\n",
                                   pass ? "tqk7" : "tqk6", (unsigned long long) i, j,
                                   bits(y_ref[j]), bits(y_fork[j]));
                            break;
                        }
                }
                ++bad;
            }
        }
    }
    fclose(f);
    printf("%llu blocks compared, %llu mismatches\n", (unsigned long long) total, (unsigned long long) bad);
    return bad ? 1 : 0;
}