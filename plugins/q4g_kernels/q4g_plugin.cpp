/* q4g_kernels -- the device rows: GEMMs and the embedding gather over q4_K, iq4_xs, iq2_s, iq3_s
 * and Q2_0 blocks, and q4g_ssm_regroup. gfx1201. */
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"

#include "q4g_schema.h"
#include "q4g_shapes.h"

extern "C" {
int q4g_gemm_nt_ggml(const RadArgs*, RadStream);
int q4g_moe_gemm_ggml(const RadArgs*, RadStream);
int q4g_embed_lookup_ggml(const RadArgs*, RadStream);
int q4g_ssm_regroup(const RadArgs*, RadStream);
int q4g_ggml_layout(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int,
                    RadLayout*);
int q4g_ggml_relayout(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*,
                      int, void*, int64_t);
int q4g_ggml_unrelayout(const RadParam*, int, int, const RadEncoding*, const int*, const void*,
                        int64_t, const RadTensor*, int);
}

namespace {

#define T256 "q4_K iq4_xs iq2_s iq3_s"
#define T64  "q2_0"
#define GEMM_C(types, blk, ...)                                                            \
    { RAD_CGE("M", 1), __VA_ARGS__ RAD_CGE("N", 1), RAD_CGE("K", blk), RAD_CDIV("K", blk), \
      RAD_CIN("type", types), RAD_CIN("dtype", "bf16") }
#define MOE_C(types, blk, ...)                                                             \
    { RAD_CGE("M", 1), __VA_ARGS__ RAD_CGE("N", 1), RAD_CGE("K", blk), RAD_CDIV("K", blk), \
      RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 1024), RAD_CGE("top_k", 1),              \
      RAD_CIN("a_order", "token sorted"), RAD_CIN("type", types), RAD_CIN("dtype", "bf16") }
#define BAND RAD_CLE("M", 16),

const RadConstraint cGemv256[] = GEMM_C(T256, 256, BAND);
const RadConstraint cGemv64[] = GEMM_C(T64, 64, BAND);
const RadConstraint cTiled256[] = GEMM_C(T256, 256, );
const RadConstraint cTiled64[] = GEMM_C(T64, 64, );
const RadConstraint cMoeGemv256[] = MOE_C(T256, 256, BAND);
const RadConstraint cMoeGemv64[] = MOE_C(T64, 64, BAND);
const RadConstraint cMoeTiled256[] = MOE_C(T256, 256, );
const RadConstraint cMoeTiled64[] = MOE_C(T64, 64, );
/* iq4_nl is a stock type: these rows take only its prompt side (matrix cores), above stock's tiled
 * rows (30) and below its decode rows (58). Same stored blocks and layout tag as stock. */
const RadConstraint cTiledNl[] = GEMM_C("iq4_nl", 32, );
const RadConstraint cMoeTiledNl[] = MOE_C("iq4_nl", 32, );
const RadConstraint cEmbed[] = { RAD_CGE("M", 1), RAD_CGE("n_embd", 256), RAD_CDIV("n_embd", 256),
                                 RAD_CIN("type", T256), RAD_CIN("dtype", "bf16") };
const RadConstraint cRegroup[] = { RAD_CGE("M", 1), RAD_CIN("dtype", "bf16") };

#define N_OF(a) (int)(sizeof(a) / sizeof((a)[0]))
#define ROW(nm, opname, fam, prio, c, fn, shp)                                                  \
    { .name = nm, .op = opname, .family = fam, .computes = "libr4d's kernel over new blocks",   \
      .shape = "see constraints", .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE,                \
      .priority = prio, .constraints = c, .n_constraints = N_OF(c), .launch = fn,               \
      .layout = q4g_ggml_layout, .relayout = q4g_ggml_relayout, .opd_shape = shp,               \
      .unrelayout = q4g_ggml_unrelayout }

const RadKernelInfo kStandard[] = {
    ROW("q4g_gemm_gemv", "gemm_nt_ggml", "gemm", 58, cGemv256, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_gemm64_gemv", "gemm_nt_ggml", "gemm", 58, cGemv64, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_gemm_tiled", "gemm_nt_ggml", "gemm", 30, cTiled256, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_gemm64_tiled", "gemm_nt_ggml", "gemm", 30, cTiled64, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_moe_gemv", "moe_gemm_ggml", "moe", 58, cMoeGemv256, q4g_moe_gemm_ggml, q4g::shape_moe),
    ROW("q4g_moe64_gemv", "moe_gemm_ggml", "moe", 58, cMoeGemv64, q4g_moe_gemm_ggml, q4g::shape_moe),
    ROW("q4g_moe_tiled", "moe_gemm_ggml", "moe", 30, cMoeTiled256, q4g_moe_gemm_ggml, q4g::shape_moe),
    ROW("q4g_moe64_tiled", "moe_gemm_ggml", "moe", 30, cMoeTiled64, q4g_moe_gemm_ggml, q4g::shape_moe),
    ROW("q4g_gemm_nl_tiled", "gemm_nt_ggml", "gemm", 31, cTiledNl, q4g_gemm_nt_ggml, q4g::shape_gemm),
    ROW("q4g_moe_nl_tiled", "moe_gemm_ggml", "moe", 31, cMoeTiledNl, q4g_moe_gemm_ggml, q4g::shape_moe),
    ROW("q4g_embed", "embed_lookup_ggml", "vocab", 30, cEmbed, q4g_embed_lookup_ggml, q4g::shape_embed),
};
constexpr int kN = N_OF(kStandard);
const RadKernelInfo kRegroup = {
    .name = "q4g_ssm_regroup", .op = "q4g_ssm_regroup", .family = "gdn",
    .computes = "regroups the delta net's output heads", .shape = "any", .dtypes = "bf16",
    .domain = RAD_DOMAIN_DEVICE, .priority = 30, .constraints = cRegroup, .n_constraints = 2,
    .launch = q4g_ssm_regroup, .opd_shape = q4g::shape_regroup,
};
const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, "q4g_kernels", "0.1.0",
                              "GGUF q4_K, iq4_xs, iq2_s, iq3_s and Q2_0 blocks", "gfx1201" };
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_kernel_count(void) { return kN + 1; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i < 0 || i > kN ? nullptr : i < kN ? &kStandard[i] : &kRegroup;
}
static const RadKernelSchemaSubset& subset() {
    static const RadKernelSchemaSubset s = rad_build_kernel_schema_subset(kStandard, kN);
    return s;
}
extern "C" int rad_kernel_schema_count(void) { return subset().count + 1; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const int n = subset().count;
    return i < 0 || i > n ? nullptr : i < n ? subset().items[i] : &kQ4gRegroupSchema;
}
