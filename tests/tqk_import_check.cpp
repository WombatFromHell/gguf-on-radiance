/* tests/tqk_import_check.cpp -- Phase 7 T2 check: the ggufimport plugin must accept real Gyro-S
 * trellis tensors (types 145/146). q_encoding -> RAD_OK proves make_plan + type_info accept them
 * (pre-T2 they were RAD_E_INVAL unknowns); q_quantize must get past make_plan too -- RAD_E_STATE
 * is the known no-ggml-plane gap (trellis rides the IQR path, T5's job), anything else fails.
 * Built and run by tests/tqk_import_check.sh. */
#include <radiance/rad_quant.h>

#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <ggufimport.so> <gyro.gguf> <tensor_name> <ne0> [<ne1> ...]\n", argv[0]);
        return 2;
    }
    void * h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    auto rad_quant_at = (const RadQuantizerInfo *(*)(int)) dlsym(h, "rad_quant_at");
    if (!rad_quant_at) { fprintf(stderr, "rad_quant_at: %s\n", dlerror()); return 2; }
    const RadQuantizerInfo * q = rad_quant_at(0);
    if (!q || std::strcmp(q->name, "ggufimport") != 0) { fprintf(stderr, "no ggufimport quantizer\n"); return 2; }

    RadParam o{};
    o.key = "src";
    o.kind = RAD_P_STR;
    o.sval = argv[2];

    RadQuantWeight w{};
    w.name = argv[3];
    w.rank = argc - 4;
    for (int i = 0; i < w.rank; ++i) w.shape[i] = std::atoll(argv[4 + i]);
    /* GGUF ne[0] is the fast dim: make_plan takes cols = ne[0], rows = prod(ne[1:]). */
    w.cols = w.shape[0];
    w.rows = 1;
    for (int i = 1; i < w.rank; ++i) w.rows *= w.shape[i];
    w.layer = w.expert = -1;
    RadEncoding enc{};
    const int rc = q->encoding(&o, 1, &w, &enc);
    printf("encoding('%s' rank=%d rows=%lld cols=%lld) = %d\n", w.name, w.rank,
           (long long) w.rows, (long long) w.cols, rc);
    if (rc != RAD_OK) return 1;

    const int rcq = q->quantize(&o, 1, &w, nullptr, 0, 0, nullptr);
    printf("quantize(...) = %d\n", rcq);
    /* RAD_E_STATE = make_plan accepted, no ggml plane (trellis rides IQR -- T5). */
    if (rcq != RAD_OK && rcq != RAD_E_STATE) return 1;
    puts("PASS: trellis tensors accepted");
    return 0;
}