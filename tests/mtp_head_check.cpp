/* tests/mtp_head_check.cpp -- the ggufimport plugin's MTP-head rules. The head lives in its own
 * GGUF and spells its weights after its own layer (blk.48.), so a rule points at that file with
 * `head=` and the plugin resolves the tensor by its tail (indexer.q_proj/k_proj for the fused
 * indexer). The hyper-connection mixing matrices must never come through here: the engine reads
 * both of a connection as bf16 or both as E4M3 rows, so an i8 import would be refused at declare
 * -- this check asserts the plugin refuses them instead. Built and run by tests/mtp_head_check.sh. */
#include <radiance/rad_quant.h>

#include <dlfcn.h>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <ggufimport.so> <head.gguf>\n", argv[0]);
        return 2;
    }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    auto rad_quant_at = (const RadQuantizerInfo* (*)(int)) dlsym(h, "rad_quant_at");
    if (!rad_quant_at) { std::fprintf(stderr, "rad_quant_at: %s\n", dlerror()); return 2; }
    const RadQuantizerInfo* q = rad_quant_at(0);
    if (!q || std::strcmp(q->name, "ggufimport") != 0) { std::fprintf(stderr, "no ggufimport quantizer\n"); return 2; }

    /* cols/rows exactly as the engine declares them; a mismatch makes_plan refuses. */
    struct Want { const char* name; int64_t cols, rows; int want; };
    const Want want[] = {
        {"blk.48.qsa_qk.weight",        2560, 640,   RAD_OK},        /* indexer q rows then k rows */
        {"mtp.attn_hc_down.weight",    10240, 320,   RAD_E_INVAL},   /* head spelling */
        {"mtp.ffn_hc_inject.weight",   10240,   4,   RAD_E_INVAL},
        {"mtp.output_hc_up.weight",      320, 10240,  RAD_E_INVAL},
        {"blk.0.attn_hc_down.weight",  10240, 320,   RAD_E_INVAL},   /* trunk spelling */
        {"output_hc_down.weight",      10240, 320,   RAD_E_INVAL},   /* trunk, no prefix */
    };

    RadParam o[2] = {};
    o[0].key = "src"; o[0].kind = RAD_P_STR; o[0].sval = argv[2];
    o[1].key = "head"; o[1].kind = RAD_P_STR; o[1].sval = argv[2];

    int failed = 0;
    for (const auto& w : want) {
        RadQuantWeight rw{};
        rw.name = w.name; rw.cols = w.cols; rw.rows = w.rows; rw.layer = rw.expert = -1;
        RadEncoding enc{};
        const int rc = q->encoding(o, 2, &rw, &enc);
        if (rc != w.want) {
            std::fprintf(stderr, "FAIL: encoding('%s') = %d, want %d\n", w.name, rc, w.want);
            failed = 1;
        }
    }

    /* A head rule that names no head file is the mistake this check exists for: qsa_qk.weight
     * would otherwise be looked up in whatever src points at, where it does not exist. */
    RadQuantWeight rw{};
    rw.name = "blk.48.qsa_qk.weight"; rw.cols = 2560; rw.rows = 640; rw.layer = rw.expert = -1;
    RadEncoding enc{};
    if (q->encoding(o, 1, &rw, &enc) != RAD_E_INVAL) {
        std::fprintf(stderr, "FAIL: a rule without head= did not refuse blk.48.qsa_qk.weight\n");
        failed = 1;
    }

    std::printf("%s\n", failed ? "FAIL" : "PASS: the head rule resolves qsa; mixing matrices refuse");
    return failed;
}
