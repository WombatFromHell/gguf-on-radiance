/* p1_check -- drive the ggufimport plugin and hold its planes to llama.cpp's own dequantiser.
 *
 *   p1_check PLUGIN.so libggml-base.so FILE.gguf < jobs     (tests/jobs.py)
 *
 * For each weight: ask the plugin for its encoding, quantise in bands, decode the planes with
 * Radiance's decoder (core/format/encoding.cpp, compiled in), and compare with ggml's
 * dequantize_row_* over the same source rows. Where libquant can repack a type (and for Q2_0) the
 * planes are also turned back into blocks and compared byte for byte. */
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <sstream>
#include <vector>

#include <dlfcn.h>

#include "encoding.h"
#include "gguf_src.h"
#include "lq_ggml_planes.h"
#include "rad_abi.h"
#include "rad_quant.h"

using namespace ggufimp;
using Dequant = void (*)(const void*, float*, int64_t);

struct Piece { const Tensor* t; int64_t first, rows, value_rows; };
struct Stat {
    int weights = 0, failed = 0, repacked = 0;
    long long values = 0, exact = 0, blocks_exact = 0, blocks = 0;
    double worst = 0;
};

int main(int argc, char** argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: p1_check plugin libggml-base gguf\n"); return 2; }
    void* plugin = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    void* ggml = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!plugin || !ggml) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
    auto at = (const RadQuantizerInfo* (*)(int))dlsym(plugin, "rad_quant_at");
    const RadQuantizerInfo* q = at(0);
    Source src(argv[3]);
    RadParam opt{};
    opt.key = "src";
    opt.kind = RAD_P_STR;
    opt.sval = argv[3];
    const int64_t hk = src.meta("qwen4exp.ssm.group_count", 0);
    const int64_t hv = src.meta("qwen4exp.ssm.time_step_rank", 0);

    std::map<std::string, Stat> stats;
    int declined = 0, bad = 0, named = 0, unnamed = 0;
    std::string text;
    while (std::getline(std::cin, text)) {
        std::istringstream in(text);
        std::string name, kind, spec;
        int64_t rows, cols;
        in >> name >> rows >> cols >> kind;
        std::vector<Piece> pieces;
        while (in >> spec) {
            for (char& c : spec) if (c == ',') c = ' ';
            std::istringstream s(spec);
            std::string tn;
            Piece p{};
            s >> tn >> p.first >> p.rows >> p.value_rows;
            p.t = src.find(tn);
            if (!p.t) { std::fprintf(stderr, "%s: no tensor %s\n", name.c_str(), tn.c_str()); return 2; }
            pieces.push_back(p);
        }
        RadQuantWeight w{};
        w.name = name.c_str();
        w.rank = 2;
        w.shape[0] = rows;
        w.shape[1] = cols;
        w.rows = rows;
        w.cols = cols;
        w.layer = -1;
        w.expert = -1;
        RadEncoding e{};
        const int rc = q->encoding(&opt, 1, &w, &e);
        if (kind == "name") {   /* core's plan: the name must resolve, to this shape */
            if (rc == RAD_OK) ++named;
            else if (rc == RAD_E_UNSUPPORTED) ++declined;
            else { ++unnamed; ++bad; }
            continue;
        }
        if (kind == "decline") {
            if (rc == RAD_E_UNSUPPORTED) ++declined;
            else { std::fprintf(stderr, "%s: float tensor not declined (%d)\n", name.c_str(), rc); ++bad; }
            continue;
        }
        const uint32_t type = pieces[0].t->type;
        const TypeInfo& ti = *type_info(type);
        Stat& st = stats[ti.name];
        ++st.weights;
        if (rc != RAD_OK || !rad_enc_valid(&e)) {
            std::fprintf(stderr, "%s: encoding failed (%d)\n", name.c_str(), rc);
            ++st.failed;
            continue;
        }

        std::vector<std::vector<uint8_t>> planes((size_t)e.n_planes);
        std::vector<int64_t> row_bytes((size_t)e.n_planes, 0), block_rows((size_t)e.n_planes, 0);
        for (int i = 0; i < e.n_planes; ++i) {
            int64_t pr = 0, pc = 0;
            rad_enc_plane_dims(&e.plane[i], rows, cols, &pr, &pc);
            const int64_t rb = rad_enc_row_bytes(e.plane[i].dtype, pc);
            planes[(size_t)i].assign((size_t)(pr * rb), 0);
            if (e.plane[i].kind != RAD_PLANE_TABLE && e.plane[i].block[0] > 0) row_bytes[(size_t)i] = rb;
        }
        const int64_t band = 7;
        for (int64_t r0 = 0; r0 < rows; r0 += band) {
            std::vector<void*> ptr((size_t)e.n_planes);
            for (int i = 0; i < e.n_planes; ++i)
                ptr[(size_t)i] = planes[(size_t)i].data() + r0 * row_bytes[(size_t)i];
            if (q->quantize(&opt, 1, &w, nullptr, r0, std::min(band, rows - r0), ptr.data()) != RAD_OK) {
                std::fprintf(stderr, "%s: quantize failed\n", name.c_str());
                return 1;
            }
        }

        std::vector<const void*> data;
        for (auto& p : planes) data.push_back(p.data());
        rad::EncodedView view;
        rad::enc_view(e, rows, cols, data.data(), &view);

        const Dequant dq = (Dequant)dlsym(ggml, (std::string("dequantize_row_") + ti.name).c_str());
        if (!dq) { std::fprintf(stderr, "ggml has no dequantize_row_%s\n", ti.name); return 2; }
        const lq::ggml::PackFn pack = lq::ggml::pack_of(type);
        const int64_t nb = cols / ti.block;
        std::vector<float> got((size_t)cols), want((size_t)cols);
        std::vector<uint8_t> back((size_t)(nb * ti.bytes));
        int64_t r = 0;
        bool failed = false;
        for (const Piece& p : pieces) {
            /* source row of each piece row: core's tiled -> grouped permutation, inverted */
            std::vector<int64_t> from((size_t)p.rows);
            for (int64_t i = 0; i < p.rows; ++i) from[(size_t)i] = i;
            if (p.value_rows) {
                const int64_t R = hv / hk, unit = p.value_rows / hv, base = p.rows - p.value_rows;
                for (int64_t k = 0; k < hk; ++k)
                    for (int64_t j = 0; j < R; ++j)
                        for (int64_t u = 0; u < unit; ++u)
                            from[(size_t)(base + (k * R + j) * unit + u)] = base + (j * hk + k) * unit + u;
            }
            for (int64_t i = 0; i < p.rows; ++i, ++r) {
                const uint8_t* blocks = p.t->data + (p.first + from[(size_t)i]) * nb * ti.bytes;
                dq(blocks, want.data(), cols);
                std::string why;
                if (rad::enc_decode_rows(view, r, 1, got.data(), &why) != RAD_OK) {
                    std::fprintf(stderr, "%s: decode failed: %s\n", name.c_str(), why.c_str());
                    return 1;
                }
                for (int64_t c0 = 0; c0 < cols; c0 += ti.block) {
                    float peak = 0;
                    for (int64_t c = c0; c < c0 + ti.block; ++c) peak = std::max(peak, std::fabs(want[(size_t)c]));
                    for (int64_t c = c0; c < c0 + ti.block; ++c) {
                        const float a = got[(size_t)c], b = want[(size_t)c];
                        ++st.values;
                        if (a == b) { ++st.exact; continue; }
                        const double err = peak > 0 ? std::fabs((double)a - b) / peak : 1.0;
                        if (!(err <= 1e-5)) failed = true;
                        st.worst = std::max(st.worst, err);
                    }
                }
                uint8_t* row[RAD_ENC_MAX_PLANES] = {};
                for (int k = 0; k < e.n_planes; ++k)
                    if (row_bytes[(size_t)k]) row[k] = planes[(size_t)k].data() + r * row_bytes[(size_t)k];
                if (!pack) continue;
                pack(row, nb, back.data());
                for (int64_t b = 0; b < nb; ++b, ++st.blocks)
                    st.blocks_exact += !std::memcmp(&back[(size_t)(b * ti.bytes)], blocks + b * ti.bytes, (size_t)ti.bytes);
            }
        }
        if (r != rows) failed = true;
        if (failed) { std::fprintf(stderr, "%s: MISMATCH\n", name.c_str()); ++st.failed; }
    }
    if (named || unnamed) std::printf("planned names resolved: %d, refused: %d\n", named, unnamed);
    std::printf("%-8s %7s %6s %13s %9s %11s %s\n", "type", "weights", "failed", "values", "exact%",
                "worst/peak", "blocks repacked byte-identical");
    for (const auto& kv : stats) {
        const Stat& s = kv.second;
        std::printf("%-8s %7d %6d %13lld %9.3f %11.2e %s\n", kv.first.c_str(), s.weights, s.failed,
                    s.values, s.values ? 100.0 * s.exact / s.values : 0.0, s.worst,
                    s.blocks ? (std::to_string(s.blocks_exact) + "/" + std::to_string(s.blocks)).c_str() : "-");
        bad += s.failed + (s.blocks_exact != s.blocks);
    }
    std::printf("float tensors declined: %d\n%s\n", declined, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
