/* claim_guard -- does this plugin take an op away from a model radiance already supports?
 *
 * The engine selects a kernel on the op plus the geometry the constraints allow, and a refusal at
 * issue is fatal (RAD_E_DTYPE: "the engine cannot continue"). RadKernelInfo carries no operand-type
 * field and the constraints are geometry-only, so a row whose op has no `type` param cannot prove
 * it owns the weight: it is selected for every geometry it matches, including models whose table is
 * plain bf16. q4g_embed_plain_* did exactly that to a bf16 wte.
 *
 * So: every row on a type-less op must be justified in tests/claim_manifest.txt (`name<TAB>reason`),
 * and every manifest entry must still exist. Rows on ops the engine does not know are the plugin's
 * own (an arch plugin declares them) and cannot hijack a stock model; they are counted, not checked.
 *
 *   tests/claim_guard.sh [PLUGIN.so]        Q4G_SO or the argument names the plugin; RADIANCE_SRC
 *                                           names the radiance checkout whose abi/ is read.
 * Exit 0 when every type-less row is justified.
 */
#include <dlfcn.h>

#include "rad_abi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::string read_file(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "claim_guard: cannot open %s\n", path); std::exit(2); }
    std::string s;
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    std::fclose(f);
    return s;
}

/* The engine's op table: does this op's param schema declare a `type`? -1 when the engine does not
 * know the op at all (the plugin's own), 0 when it knows it and it carries no type, 1 otherwise. */
int op_has_type(const std::string& schemas, const std::string& op) {
    const std::string hit = "\"" + op + "\", RAD_SCH_ARR(";
    size_t at = schemas.find(hit);
    if (at == std::string::npos) return -1;
    size_t sp = schemas.find("kRadSp_", at);
    if (sp == std::string::npos) return -1;
    size_t end = schemas.find(')', sp);
    const std::string spec = schemas.substr(sp, end - sp);          /* kRadSp_60 */
    size_t def = schemas.find(spec + "[]");
    if (def == std::string::npos) return -1;
    size_t close = schemas.find(';', def);
    const std::string body = schemas.substr(def, close - def);
    return body.find("\"type\"") == std::string::npos ? 0 : 1;
}

std::vector<std::string> manifest(const char* path) {
    std::vector<std::string> out;
    std::string s = read_file(path), cur;
    for (char c : s + "\n") {
        if (c == '\n') {
            if (!cur.empty() && cur[0] != '#') out.push_back(cur.substr(0, cur.find('\t')));
            cur.clear();
        } else cur += c;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const char* so = argc > 1 ? argv[1] : std::getenv("Q4G_SO");
    const char* src = std::getenv("RADIANCE_SRC");
    if (!so || !src) { std::fprintf(stderr, "usage: claim_guard PLUGIN.so   (Q4G_SO, RADIANCE_SRC)\n"); return 2; }

    /* The gated rows are published only with Q4G_GGML_ROWS set, so the two publication modes are
     * checked separately: default must be clean on its own, gated must justify every extra row. */
    const bool gated = argc > 3 && !std::strcmp(argv[3], "--gated");
    if (gated) setenv("Q4G_GGML_ROWS", "1", 1);
    std::printf("claim_guard: %s publication\n", gated ? "gated" : "default");
    void* h = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "claim_guard: %s\n", dlerror()); return 2; }
    auto count = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!count || !at) { std::fprintf(stderr, "claim_guard: not a rad plugin (%s)\n", dlerror()); return 2; }

    const std::string schemas = read_file((std::string(src) + "/abi/rad_op_schemas.h").c_str());
    const std::string self = argv[0];
    const std::string man = argc > 2 ? argv[2]
                                     : self.substr(0, self.rfind('/')) + "/claim_manifest.txt";
    const std::vector<std::string> listed = manifest(man.c_str());

    int rows = 0, private_ops = 0, typed = 0, bare = 0, bad = 0;
    std::vector<bool> seen(listed.size(), false);
    for (int i = 0; i < count(); ++i) {
        const RadKernelInfo* k = at(i);
        ++rows;
        const int has = op_has_type(schemas, k->op);
        if (has < 0) { ++private_ops; continue; }
        /* A typed op is safe only when the row says which type it reads: a row that leaves `type`
         * unconstrained matches every block type, the same hijack a type-less op allows. */
        bool pins = false;
        for (int c = 0; c < k->n_constraints; ++c)
            if (!std::strcmp(k->constraints[c].key, "type")) pins = true;
        if (has > 0 && pins) { ++typed; continue; }
        ++bare;
        bool found = false;
        for (size_t j = 0; j < listed.size(); ++j)
            if (listed[j] == k->name) { seen[j] = true; found = true; }
        std::printf("%s %s (op %s)\n", found ? "ok  " : "BAD ", k->name, k->op);
        if (!found) ++bad;
    }
    /* Gated rows are absent from the default publication, so only the gated pass can tell a stale
     * manifest entry from one that is merely switched off. */
    if (gated)
        for (size_t j = 0; j < listed.size(); ++j)
            if (!seen[j]) { std::printf("BAD  manifest entry with no such row: %s\n", listed[j].c_str()); ++bad; }

    /* Every row classified as "an op the engine does not know" means the parse stopped working, not
     * that the plugin is clean: it read green on its first run for exactly that reason. */
    if (rows && !typed && !bare) {
        std::fprintf(stderr, "claim_guard: no row matched an op in %s/abi/rad_op_schemas.h; "
                             "the schema parse is stale, fix it before trusting this run\n", src);
        return 2;
    }
    std::printf("\n%d rows: %d on ops the engine does not know, %d with a `type` param, "
                "%d type-less (%d unjustified)\n",
                rows, private_ops, typed, bare, bad);
    return bad ? 1 : 0;
}