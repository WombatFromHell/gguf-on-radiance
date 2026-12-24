/* ggufimport -- a Radiance quantiser that imports a GGUF's blocks as affine planes, bit for bit.
 *
 *   <pattern>  ggufimport src=/path/model.gguf        (or the first shard of a split GGUF)
 *
 * Nothing is requantised: the f32 rows the converter hands over (decoded from the skeleton
 * checkpoint, tools/skeleton.py) are ignored, and the planes come from `src`.
 *
 * Engine weight -> GGUF source:
 *   blk.L.ffn_gate_up_exps.E.weight   ffn_gate_exps[E] rows, then ffn_up_exps[E] rows
 *   blk.L.ffn_down_exps.E.weight      ffn_down_exps[E]
 *   blk.L.ffn_gate_up_shexp.weight    ffn_gate_shexp, ffn_up_shexp   (same type only)
 *   blk.L.ssm_inz.weight              attn_qkv, attn_gate            (same type only)
 *   blk.L.attn_qg.weight              attn_q
 *   blk.L.ffn_swiglu_gate_shexp.weight  ffn_gate_shexp   (qwen4exp_gguf's split gate half)
 *   blk.L.ffn_gate_shexp.weight       ffn_gate_inp_shexp: in the engine this name is the shared
 *                                     expert's one-row gate, not llama.cpp's SwiGLU gate
 *   blk.L.ple_ngram.weight            per_layer_token_embd
 *   blk.L.qsa_qk.weight               indexer.q_proj rows then indexer.k_proj rows -- one fused
 *                                     projection: the head declares (heads+1)*head_dim, and
 *                                     llama.cpp stores 512 q rows apart from the 128 k rows
 *   *_hc_* mixing matrices          refused: the engine reads both of a connection as bf16 or both
 *                                     as E4M3 rows; mtp_gguf.py brings them in as bf16 data
 *   anything else                     the GGUF tensor of that name
 *
 * The delta net's value-head rows of attn_qkv and attn_gate are regrouped from llama.cpp's tiled
 * order to the grouped order Radiance's kernels pair with key heads (whole rows, so still exact).
 * ssm_out's columns are NOT moved: its 256-value blocks span heads, so the arch permutes the
 * activation in front of it instead.
 *
 * Float tensors are declined, which leaves the skeleton's (real) data in place. A name with no
 * source is an error, never a decline: the skeleton's block tensors are zero stubs. */
#include <algorithm>
#include <memory>
#include <mutex>
#include <regex>

#include "gguf_src.h"
#include "lq_ggml_planes.h"
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_quant.h"

namespace ggufimp {
namespace {

std::mutex g_mutex;
std::map<std::string, std::unique_ptr<Source>> g_sources;

const char* opt_str(const RadParam* o, int n, const char* key) {
    for (int i = 0; i < n; ++i)
        if (o[i].kind == RAD_P_STR && !std::strcmp(o[i].key, key)) return o[i].sval;
    return nullptr;
}

const Source* source_at(const char* path) {
    if (!path || !*path) return nullptr;
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_sources.find(path);
    if (it != g_sources.end()) return it->second.get();
    try {
        auto s = std::make_unique<Source>(path);
        return g_sources.emplace(path, std::move(s)).first->second.get();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ggufimport: %s\n", e.what());
        return nullptr;
    }
}

const Source* source(const RadParam* o, int n_o) {
    const char* path = opt_str(o, n_o, "src");
    if (!path || !*path) {
        std::fprintf(stderr, "ggufimport: src=<file.gguf> is required\n");
        return nullptr;
    }
    return source_at(path);
}

/* The second GGUF a head rule points at, or nullptr when the rule names none. */
const Source* head_source(const RadParam* o, int n_o) {
    return source_at(opt_str(o, n_o, "head"));
}

/* A run of rows of the engine weight taken from one GGUF tensor. */
struct Piece {
    const Tensor* t = nullptr;
    int64_t first = 0;       /* source row of this piece's row 0 (expert slices) */
    int64_t rows = 0;
    int64_t value_rows = 0;  /* trailing rows holding delta-net value heads to regroup; 0 = none */
};

struct Plan {
    std::vector<Piece> pieces;
    uint32_t type = 0;
    int64_t cols = 0, rows = 0;
    int64_t hk = 0, hv = 0;
};

bool add_whole(const Source& s, const std::string& name, Plan* p) {
    const Tensor* t = s.find(name);
    if (!t) return false;
    Piece pc;
    pc.t = t;
    pc.rows = t->ne[1] * t->ne[2] * t->ne[3];
    const bool qkv = name.ends_with(".attn_qkv.weight"), gate = name.ends_with(".attn_gate.weight");
    if (qkv || gate) {
        const int64_t inner = s.meta("qwen4exp.ssm.inner_size", 0);
        p->hk = s.meta("qwen4exp.ssm.group_count", 0);
        p->hv = s.meta("qwen4exp.ssm.time_step_rank", 0);
        if (p->hv > p->hk && p->hk > 0) pc.value_rows = inner;
    }
    p->pieces.push_back(pc);
    return true;
}


bool add_whole_suffix(const Source& s, const std::string& suffix, Plan* p) {
    const Tensor* t = s.find_suffix(suffix);
    return t && add_whole(s, t->name, p);
}

bool add_expert(const Source& s, const std::string& name, int64_t e, Plan* p) {
    const Tensor* t = s.find(name);
    if (!t || t->n_dims != 3 || e < 0 || e >= t->ne[2]) return false;
    Piece pc;
    pc.t = t;
    pc.rows = t->ne[1];
    pc.first = e * t->ne[1];
    p->pieces.push_back(pc);
    return true;
}

/* Engine names for hyper-connection mixing matrices, trunk (blk.N.attn_hc_down...) and head
 * (mtp.attn_hc_down..., output_hc_down... with no prefix on the trunk). */
bool is_hc(const std::string& n) {
    return n.find("attn_hc_") != std::string::npos || n.find("ffn_hc_") != std::string::npos ||
           n.find("output_hc_") != std::string::npos;
}

/* RAD_OK, RAD_E_UNSUPPORTED for a float tensor (decline), or an error. */
int make_plan(const Source& s, const RadQuantWeight* w, const RadParam* o, int n_o, Plan* p) {
    static const std::regex experts(R"(^(blk\.\d+\.)ffn_(gate_up|down)_exps\.(\d+)\.weight$)");
    static const std::regex joined(R"(^(blk\.\d+\.)(ffn_gate_up_shexp|ssm_inz)\.weight$)");
    /* The engine fuses dense gate+up into one weight; the GGUF stores them apart. */
    static const std::regex fused(R"(^(blk\.\d+\.)ffn_gate_up\.weight$)");
    /* The engine's fused dense gate+up splits into per-part weights when the halves carry
     * different block types (G4Linear's mixed-parts path); each part imports apart. */
    static const std::regex part(R"(^(blk\.\d+\.)ffn_gate_up\.part(\d+)\.weight$)");
    static const std::regex gated_q(R"(^(blk\.\d+\.)attn_qg\.weight$)");
    static const std::regex ple(R"(^blk\.\d+\.ple_ngram\.weight$)");
    static const std::regex shexp_gate(R"(^(blk\.\d+\.)ffn_(swiglu_)?gate_shexp\.weight$)");
    /* An MTP head lives in its own GGUF and spells its weights after its own layer; the engine
     * names them mtp.* / blk.<last>.qsa_qk, so a head rule points at that file with head= and the
     * importer resolves the tensor by its tail (indexer.q_proj.weight, ...). */
    static const std::regex qsa(R"(^(blk\.\d+\.)qsa_qk\.weight$)");
    const Source* hs = head_source(o, n_o);
    const std::string name = w->name;
    std::smatch m;
    bool found = false;
    if (std::regex_match(name, m, experts)) {
        const int64_t e = std::stoll(m[3]);
        if (m[2] == "down")
            found = add_expert(s, m[1].str() + "ffn_down_exps.weight", e, p);
        else
            found = add_expert(s, m[1].str() + "ffn_gate_exps.weight", e, p) &&
                    add_expert(s, m[1].str() + "ffn_up_exps.weight", e, p);
    } else if (std::regex_match(name, m, joined)) {
        const bool sh = m[2] == "ffn_gate_up_shexp";
        found = add_whole(s, m[1].str() + (sh ? "ffn_gate_shexp.weight" : "attn_qkv.weight"), p) &&
                add_whole(s, m[1].str() + (sh ? "ffn_up_shexp.weight" : "attn_gate.weight"), p);
    } else if (std::regex_match(name, m, fused)) {
        found = add_whole(s, m[1].str() + "ffn_gate.weight", p) &&
                add_whole(s, m[1].str() + "ffn_up.weight", p);
    } else if (std::regex_match(name, m, part)) {
        found = add_whole(s, m[1].str() + (m[2] == "0" ? "ffn_gate.weight" : "ffn_up.weight"), p);
    } else if (std::regex_match(name, m, gated_q)) {
        found = add_whole(s, m[1].str() + "attn_q.weight", p);
    } else if (std::regex_match(name, m, shexp_gate)) {
        found = add_whole(s, m[1].str() + (m[2].length() ? "ffn_gate_shexp.weight"
                                                         : "ffn_gate_inp_shexp.weight"), p);
    } else if (is_hc(name)) {
        /* Hyper-connection mixing matrices, trunk or head: rad_block_mtp_hc.h reads both of a
         * connection as bf16 or both as E4M3 rows, and what this plugin can hand over is i8 or
         * f16 planes. Importing one would be refused at declare, so refuse here instead. */
        std::fprintf(stderr, "ggufimport: '%s' is a mixing matrix; it must be bf16 or E4M3 rows, not imported\n", w->name);
        return RAD_E_INVAL;
    } else if (std::regex_match(name, m, qsa)) {
        if (!hs) {
            std::fprintf(stderr, "ggufimport: '%s' needs head=<the head's GGUF>\n", w->name);
            return RAD_E_INVAL;
        }
        /* One fused projection: the head declares q rows + k rows ((heads+1)*head_dim), llama.cpp
         * stores them apart, and the pieces fill the weight in the order the checkpoint stacked them. */
        found = add_whole_suffix(*hs, "indexer.q_proj.weight", p)
             && add_whole_suffix(*hs, "indexer.k_proj.weight", p);
    } else if (std::regex_match(name, ple)) {
        found = add_whole(s, "per_layer_token_embd.weight", p);
    } else {
        found = add_whole(s, name, p);
    }
    if (!found) {
        std::fprintf(stderr, "ggufimport: '%s' has no source tensor in the GGUF\n", w->name);
        return RAD_E_INVAL;
    }
    p->type = p->pieces[0].t->type;
    p->cols = p->pieces[0].t->ne[0];
    for (const Piece& pc : p->pieces) {
        if (pc.t->type != p->type) {
            std::fprintf(stderr, "ggufimport: '%s' joins GGUF tensors of different types; the "
                                 "architecture must declare them as separate weights\n", w->name);
            return RAD_E_INVAL;
        }
        if (pc.t->ne[0] != p->cols) return RAD_E_SHAPE;
        p->rows += pc.rows;
    }
    const TypeInfo* ti = type_info(p->type);
    if (!ti) {
        std::fprintf(stderr, "ggufimport: '%s' is GGUF type %u, which is not handled\n", w->name,
                     p->type);
        return RAD_E_INVAL;
    }
    if (ti->block == 1) return RAD_E_UNSUPPORTED;
    if (w->rows != p->rows || w->cols != p->cols) {
        std::fprintf(stderr, "ggufimport: '%s' is declared %lld x %lld and its source is "
                             "%lld x %lld\n", w->name, (long long)w->rows, (long long)w->cols,
                     (long long)p->rows, (long long)p->cols);
        return RAD_E_SHAPE;
    }
    for (const Piece& pc : p->pieces)
        if (pc.value_rows &&
            (p->hv % p->hk || pc.value_rows > pc.rows || pc.value_rows % p->hv))
            return RAD_E_SHAPE;
    return RAD_OK;
}

/* The row of the piece's tensor slice that lands at row `r` of the piece. */
int64_t source_row(const Plan& p, const Piece& pc, int64_t r) {
    const int64_t base = pc.rows - pc.value_rows;
    if (!pc.value_rows || r < base) return r;
    const int64_t unit = pc.value_rows / p.hv, ratio = p.hv / p.hk;
    const int64_t v = r - base, grouped = v / unit;
    const int64_t tiled = (grouped % ratio) * p.hk + grouped / ratio;
    return base + tiled * unit + v % unit;
}

int q_encoding(const RadParam* o, int n_o, const RadQuantWeight* w, RadEncoding* out) {
    const Source* s = source(o, n_o);
    if (!s) return RAD_E_INVAL;
    Plan p;
    const int rc = make_plan(*s, w, o, n_o, &p);
    if (rc != RAD_OK) return rc;
    *out = lq::ggml::encoding_of((lq::ggml::ggml_type)p.type);
    std::fprintf(stderr, "ggufimport: enc '%s' type=%u rows=%lld cols=%lld\n", w->name,
                 p.type, (long long)p.rows, (long long)p.cols);
    return RAD_OK;
}

int64_t q_row_block(const RadParam*, int, const RadQuantWeight*) { return 1; }

int q_quantize(const RadParam* o, int n_o, const RadQuantWeight* w, float*, int64_t row0,
               int64_t rows, void* const* planes) {
    const Source* s = source(o, n_o);
    if (!s) return RAD_E_INVAL;
    Plan p;
    const int rc = make_plan(*s, w, o, n_o, &p);
    if (rc != RAD_OK) return rc;
    const TypeInfo& ti = *type_info(p.type);
    const RadEncoding e = lq::ggml::encoding_of((lq::ggml::ggml_type)p.type);
    const lq::ggml::PlaneKind* kind = lq::ggml::plane_kind(p.type);
    if (!kind || kind->block != ti.block || (int64_t)kind->block_bytes != ti.bytes)
        return RAD_E_STATE;

    /* Planes shared by all rows (codebooks, levels, per-tensor constants). */
    lq::ggml::write_shared((lq::ggml::ggml_type)p.type, e, planes);

    int64_t row_bytes[RAD_ENC_MAX_PLANES] = {};
    for (int i = 0; i < e.n_planes; ++i) {
        if (e.plane[i].kind == RAD_PLANE_TABLE || e.plane[i].block[0] <= 0) continue;
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&e.plane[i], 1, p.cols, &pr, &pc);
        row_bytes[i] = rad_enc_row_bytes(e.plane[i].dtype, pc);
    }
    const int64_t nb = p.cols / ti.block, src_row_bytes = nb * ti.bytes;
    int64_t base = 0;
    for (const Piece& pc : p.pieces) {
        const int64_t lo = std::max(row0, base), hi = std::min(row0 + rows, base + pc.rows);
        for (int64_t r = lo; r < hi; ++r) {
            const int64_t sr = pc.first + source_row(p, pc, r - base);
            uint8_t* row[RAD_ENC_MAX_PLANES] = {};
            for (int i = 0; i < e.n_planes; ++i)
                if (row_bytes[i]) row[i] = (uint8_t*)planes[i] + (r - row0) * row_bytes[i];
            const uint8_t* blocks = pc.t->data + sr * src_row_bytes;
            kind->unpack(blocks, nb, row);
        }
        base += pc.rows;
    }
    return RAD_OK;
}

const RadQuantOption kOptions[] = {
    { "src", RAD_P_STR, nullptr, "the GGUF to import from (first shard of a split one)" },
    { "head", RAD_P_STR, nullptr, "the MTP head's own GGUF, for the mtp.* and qsa_qk names" },
};

const RadQuantizerInfo kQuant = {
    "ggufimport",
    "imports a GGUF's blocks as affine planes, bit for bit (no requantisation)",
    kOptions, 2, q_encoding, q_row_block, q_quantize, nullptr,
};

const RadPluginInfo kInfo = {
    RAD_PLUGIN_QUANT, "ggufimport", "0.1.0", "GGUF block import for the Flash-Next Coder", "host",
};

}  // namespace
}  // namespace ggufimp

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &ggufimp::kInfo; }
extern "C" int rad_quant_count(void) { return 1; }
extern "C" const RadQuantizerInfo* rad_quant_at(int i) { return i == 0 ? &ggufimp::kQuant : nullptr; }
