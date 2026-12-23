/* tests/tqk_planes_check.cpp -- the trellis expert types must survive a host round trip: a GGUF
 * import row is unpacked into its planes and packed back byte for byte, and the planes must add up
 * to exactly the block's bytes (a plane that is not whole 128-weight blocks would silently shift
 * every block after it). Built and run by tests/tqk_planes_check.sh. */
#include "lq_ggml_planes.h"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static int fails = 0;

static void bad(const char* what, const char* name, long n) {
    std::printf("%s %s: %ld wrong\n", what, name, n);
    ++fails;
}

static void round_trip(uint32_t gt, const char* name) {
    const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(gt);
    const lq::ggml::PackFn pack = lq::ggml::pack_of(gt);
    if (!k || !pack) { bad("lookup", name, 1); return; }

    const RadEncoding e = lq::ggml::encoding_of((lq::ggml::ggml_type)gt);
    if (!rad_enc_valid(&e)) { bad("encoding", name, 1); return; }

    const int64_t nb = 4096, cols = nb * k->block;
    std::vector<std::vector<uint8_t>> pl(e.n_planes);
    int64_t rows = 0;
    for (uint32_t i = 0; i < e.n_planes; ++i) {
        const int64_t rb = rad_enc_plane_bytes(&e.plane[i], 1, cols);
        rows += rb;
        pl[i].assign((size_t)rb + 8, 0x5A);   /* 8 guard bytes past the row */
    }
    if (rows != nb * (int64_t)k->block_bytes) bad("bytes", name, (long)rows);

    std::vector<uint8_t*> row(e.n_planes);
    for (uint32_t i = 0; i < e.n_planes; ++i) row[i] = pl[i].data();

    std::vector<uint8_t> b((size_t)nb * k->block_bytes);
    std::mt19937 rng(7);
    for (auto& v : b) v = (uint8_t)rng();
    k->unpack(b.data(), nb, row.data());

    std::vector<uint8_t> o(b.size(), 0xA5);
    pack(row.data(), nb, o.data());
    long wrong = 0;
    for (size_t i = 0; i < b.size(); ++i) wrong += o[i] != b[i];
    if (wrong) bad("pack", name, wrong);

    for (uint32_t i = 0; i < e.n_planes; ++i)   /* nothing may write past a plane's row */
        for (size_t g = pl[i].size() - 8; g < pl[i].size(); ++g)
            if (pl[i][g] != 0x5A) { bad("guard", name, 1); break; }

    if (!wrong) std::printf("pack %s: ok, %ld bytes\n", name, (long)b.size());
}

int main() {
    round_trip(145, "tqk6");
    round_trip(146, "tqk7");
    const RadEncoding e6 = lq::ggml::encoding_of((lq::ggml::ggml_type)145);
    const RadEncoding e7 = lq::ggml::encoding_of((lq::ggml::ggml_type)146);
    if (rad_enc_equal(&e6, &e7)) { std::puts("tqk6 and tqk7 encode the same"); ++fails; }
    std::puts(fails ? "FAILED" : "all passed");
    return fails != 0;
}