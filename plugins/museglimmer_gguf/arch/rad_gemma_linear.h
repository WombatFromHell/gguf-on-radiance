/* rad_gemma_linear.h -- shared G4Linear projection block for gemma3, gemma4, gemma4_bf16,
 * and museglimmer. Intentionally has no include guard: included inside each plugin's own namespace
 * (after rad_arch.h and rad_linear.h). */

struct G4Linear {
    rad_weight w = 0, ws = 0;   /* the codes + scale (w4a8), or the single bf16 weight */
    rad_op     op = 0, op_q = 0;   /* the quantised GEMM and, for w4a8, its activation quantiser */
    /* Mixed-part fused projection (series K7, vendored from ErikBAndersen's gguf-2.10.1
     * fork): a fused gate|up weight whose halves carry different ggml block types cannot be
     * one weight -- the encoding is per weight. Each part becomes its own weight
     * `<base>.part<i>.weight` with its own gemm_nt_ggml over its own column slice of `y`,
     * so the silu_mul downstream sees the identical fused intermediate: bit-exact, no
     * requantisation, no new kernel. Muse is tp=1, so parts are never spanned. */
    struct Part { rad_weight w = 0; rad_op op = 0; int64_t col = 0, n = 0; };
    static constexpr int kMaxParts = 2;   /* gate|up only */
    Part     part[kMaxParts];
    int      n_parts = 0;
    rad_buf    q8 = 0, s8 = 0;     /* the int8 pair (i8 codes + f32 row scale) the quantiser writes */
    int64_t    N = 0, K = 0;
    bool       quant = false;   /* true: w4a8 / w8a8 over a per-row int8 activation */
    /* true: i8a8 as arch/gemma3's G3Linear: int8 codes with a bf16 scale per [1 x 128] (libquant
     * `codes=i8 group=128 scale=bf16`) over quant_act_i8g, an activation scale per (row, 128).
     * Gemma 4 E4B's activations carry a few channels 40-200 times the row's median (the down
     * projection's input most), and one int8 scale a row spends its codes on them. Its junctions
     * are the `_i8g` twins (see "Residual junctions" above). */
    bool       i8g = false;
    /* true: asymmetric int4 as arch/gemma3's G3Linear: u4 codes, a u8 zero point and an f16 scale
     * per [1 x 128] (libquant `codes=u4 zero=u8 group=128 scale=f16`), gemm_nt_q at w4a8i8_asym
     * over the same per-(row, 128) int8 activation as i8g. */
    bool       a4 = false;
    /* true with a4: the same grid at five bits, u5 codes and a zero point 0..31 (libquant
     * `codes=u5 zero=u8 group=128 scale=f16`), ParoQuant int5's grid with no rotation. Read by
     * w5a8i8 and w5a16 where a4 reads w4a8i8_asym and w4a16_asym, over the same activations. */
    bool       w5 = false;
    bool       grouped() const { return i8g || a4; }
    /* reads an int8 pair a junction can write, at either grid */
    bool       pair() const { return quant || grouped(); }
    /* the pair's scales a row: one, or one per 128 columns */
    int64_t    scale_w() const { return grouped() ? K / RAD_SCALE_GROUP : 1; }
    rad_buf    in = 0;            /* the bf16 input row `a` given at declare */
    /* a4 at decode heights, as LinearQ's w4 (rad_linear.h): up to kA4Split rows the bf16 input is
     * cast to f16 (`a16`) for w4a16_asym's skinny kernel; w4a8i8_asym has only a prefill kernel,
     * which at one row does 16 times the matrix work and reads its weight a quarter as fast. */
    static constexpr int64_t kA4Split = 64;
    int64_t    a4_split = 0;      /* rows up to which op_dec serves; 0: no decode band */
    rad_buf    a16 = 0;
    rad_op     op_a16 = 0, op_dec = 0;
    /* Reads another linear's int8 pair. q, k and v quantise the same norm output on the same
     * per-row grid, so with `in_from` set at declare this linear reads that linear's pair and
     * declares no quantiser of its own: one dispatch instead of three. */
    bool       shared_in = false;

    int  declare(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                 std::initializer_list<const char*> src,
                 int64_t n_out, int64_t n_in, int shard, RadWeightGroup grp,
                 rad_buf a, rad_buf y,
                 std::initializer_list<int64_t> row_parts = {},
                 const G4Linear* in_from = nullptr);
    void step(RadCtx* c, rad_buf a, rad_buf y, int64_t T) const;
    /* the GEMM alone, for a caller that wrote the int8 pair itself (a fused norm + quantiser); an
     * a4 linear's decode band reads the bf16 input row instead, which that caller then wrote */
    void gemm(RadCtx* c, rad_buf y, int64_t T) const;
    /* The same two over rows [r0, r0 + n) of the step: a slice of the prefill overlap. The
     * quantiser and the GEMM are a row at a time above their bands, so a slice's rows are the
     * whole step's (see "the prefill overlap" below). */
    void step_rows(RadCtx* c, rad_buf a, rad_buf y, int64_t r0, int64_t n) const;
    void gemm_rows(RadCtx* c, rad_buf y, int64_t r0, int64_t n) const;
    /* This rank's rows of each row part where they are not an even share (a replicated KV head),
     * on the weight and on its scale plane: every grid here keeps one scale row a weight row. */
    int  span_parts(RadBuilder* b, const int64_t* lo, const int64_t* hi, const int64_t* total,
                    int n) const {
        for (rad_weight x : { w, ws }) {
            if (!x) continue;
            RAD_ARCH_TRY(n == 1 ? rad_weight_shard_span(b, x, lo[0], hi[0])
                                : rad_weight_shard_span_parts(b, x, lo, hi, total, n));
        }
        return RAD_OK;
    }
    /* True when `base`'s `src` parts carry different block types; fills each part's
     * encoding and rows. Probed before the fused name is mapped or asked about. */
    bool mixed_parts(RadBuilder* b, Names& nm, const char* base,
                     std::initializer_list<const char*> src, RadEncoding* enc, int64_t* rows);
    int  declare_parts(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                       int shard, RadWeightGroup grp, rad_buf a, rad_buf y,
                       const RadEncoding* enc, const int64_t* rows, int n);
};

inline bool G4Linear::mixed_parts(RadBuilder* b, Names& nm, const char* base,
                                  std::initializer_list<const char*> src, RadEncoding* enc,
                                  int64_t* rows) {
    if (src.size() < 2 || src.size() > (size_t)kMaxParts) return false;
    bool parts_mapped = false;   /* remap happens at most once per probe round */
    /* Each part is asked about by its own name first (a container holding the parts answers),
     * and only then mapped to its source and asked again (a checkpoint answers, in
     * rad-convert). The fused name itself is never asked about here: stock rad-convert counts
     * a weight a plugin asked about and it could not plan as an error, declared or not, and a
     * fused weight of mixed block types is one it cannot plan. */
    int i = 0;
    bool differ = false;
    const char* t0 = nullptr;
    for (const char* s : src) {
        const char* pn = nm.f("%s.part%d.weight", base, i);
        int64_t shape[RAD_MAX_RANK] = {};
        uint32_t rank = 0;
        int st = rad_weight_encoding(b, pn, &enc[i], shape, &rank);
        fprintf(stderr, "museglimmer: probe '%s' st=%d rank=%u\n", pn, st, rank);
        if (st != RAD_OK && !parts_mapped) {
            if (map_copy(b, pn, s) != RAD_OK) {
                parts_mapped = true;
                return false;
            }
            st = rad_weight_encoding(b, pn, &enc[i], shape, &rank);
            fprintf(stderr, "museglimmer: remap '%s' st=%d rank=%u\n", pn, st, rank);
        }
        if (st != RAD_OK || rank != 2) {
            parts_mapped = true;
            return false;
        }
        const char* t = ggml_type_of(enc[i]);
        fprintf(stderr, "museglimmer: '%s' type=%s\n", pn, t ? t : "?");
        if (!t) { parts_mapped = true; return false; }
        if (i == 0) t0 = t;
        else if (std::strcmp(t, t0) != 0) differ = true;
        rows[i++] = shape[0];
    }
    parts_mapped = true;
    return differ;
}

inline int G4Linear::declare_parts(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                                   int shard, RadWeightGroup grp, rad_buf a, rad_buf y,
                                   const RadEncoding* enc, const int64_t* rows, int n) {
    const char* wn = nm.f("%s.weight", base);
    if (g.world > 1) {
        fprintf(stderr, "radiance: '%s' is GGUF blocks of different types part by part, which "
                        "are served on one rank over a whole input row only\n", wn);
        return RAD_E_UNSUPPORTED;
    }
    if (!a) {
        fprintf(stderr, "radiance: '%s' is llama.cpp's blocks and its input has no bf16 plane in "
                        "this model\n", wn);
        return RAD_E_DTYPE;
    }
    std::string types;
    int64_t col = 0;
    for (int i = 0; i < n; ++i) {
        int64_t blk = 0;
        const char* t = ggml_type_of(enc[i], &blk);
        /* A part's columns of `y` start 16-byte aligned for the GEMM's stores. */
        if (!t || blk <= 0 || K % blk || col % 8) {
            fprintf(stderr, "radiance: '%s': part %d (%s) starts at column %lld and its blocks "
                            "cover %lld of K = %lld\n", wn, i, t ? t : "?", (long long)col,
                    (long long)blk, (long long)K);
            return RAD_E_INVAL;
        }
        Part& p = part[i];
        p.w = decl_w(b, nm.f("%s.part%d.weight", base, i), ggml_codes_dtype(enc[i]),
                     { rows[i], K }, RAD_ACCESS_PER_TOKEN, shard, grp, 0, {});
        if (!p.w) return RAD_E_INVAL;
        p.op = rw(b, RAD_OP(b, "gemm_nt_ggml",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", rows[i]),
                                RAD_INT("K", K), RAD_STR("type", t), RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(p.w)),
                  { a }, { y });
        if (!p.op) return RAD_E_INVAL;
        p.col = col;
        p.n = rows[i];
        col += rows[i];
        if (i) types += ", ";
        types += t;
    }
    if (col != N) {
        fprintf(stderr, "radiance: '%s': its parts hold %lld rows, and it is declared with %lld\n",
                wn, (long long)col, (long long)N);
        return RAD_E_SHAPE;
    }
    n_parts = n;
    w = part[0].w;
    op = part[0].op;
    fprintf(stderr, "radiance: '%s' is GGUF %s by part: a GEMM a part\n", wn, types.c_str());
    return RAD_OK;
}

/* An empty `src` means the caller made the weight's name map (a probe asked it first). */
inline int G4Linear::declare(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                            std::initializer_list<const char*> src,
                            int64_t n_out, int64_t n_in, int shard, RadWeightGroup grp,
                            rad_buf a, rad_buf y,
                            std::initializer_list<int64_t> row_parts,
                            const G4Linear* in_from) {
    N = n_out; K = n_in; in = a;
    if (N <= 0 || K <= 0) return RAD_E_INVAL;
    /* A fused weight whose parts carry different block types cannot be one weight: each part
     * becomes its own weight + GEMM over its own columns of y (see mixed_parts). Probed here,
     * before the fused name is mapped or asked about. */
    if (src.size() == 2) {
        RadEncoding enc[kMaxParts];
        int64_t rows[kMaxParts];
        if (mixed_parts(b, nm, base, src, enc, rows))
            return declare_parts(b, nm, g, base, shard, grp, a, y, enc, rows, kMaxParts);
    }
    const char* wn = nm.f("%s.weight", base);
    if (src.size() == 1)     RAD_ARCH_TRY(map_copy(b, wn, *src.begin()));
    else if (src.size() > 1) RAD_ARCH_TRY(map_concat(b, wn, src, 0));
    RadEncoding enc{};
    const bool known = weight_enc(b, wn, &enc);
    /* A builder with no model behind it (a test, a synthetic tool) answers RAD_E_NOTFOUND, and
     * the weight is read as plain bf16. */
    const bool plain = !known || (rad_enc_is(&enc, "plain") && enc.n_planes == 1 &&
                                  enc.plane[0].dtype == RAD_BF16);
    int64_t parts[RAD_MAX_ROW_PARTS] = {0};
    int np = 0;
    for (int64_t p : row_parts) if (np < RAD_MAX_ROW_PARTS) parts[np++] = p;

    if (plain) {
        w = decl_w(b, wn, RAD_BF16, { N, K }, RAD_ACCESS_PER_TOKEN, shard, grp, 0, row_parts);
        if (!w) return RAD_E_INVAL;
        op = decl_gemm_nt(b, g, N, K, w, a, y);
        return op ? RAD_OK : RAD_E_INVAL;
    }


    /* A GGUF weight in llama.cpp's blocks: gemm_nt_ggml over the bf16 plane `a`, the planes
     * relayouted into native blocks at load (docs/OPS.md). Mirrors LinearQ's branch in
     * rad_linear.h; a rank's K must be whole blocks. */
    int64_t ggml_block = 0;
    const char* gt = known ? ggml_type_of(enc, &ggml_block) : nullptr;
    fprintf(stderr, "museglimmer: '%s' known=%d gt=%s\n", wn, (int)known, gt ? gt : "-");
    if (gt) {
        if (!a) {
            fprintf(stderr, "radiance: '%s' is llama.cpp's %s blocks and its input has no bf16 "
                            "plane in this model\n", base, gt);
            return RAD_E_DTYPE;
        }
        if (K % ggml_block) {
            fprintf(stderr, "radiance: '%s' is %s, whose blocks cover %lld of K, and this rank "
                            "reads %lld columns\n", base, gt, (long long)ggml_block,
                    (long long)K);
            return RAD_E_INVAL;
        }
        /* shortcut: COL spans are not block-checked here; Muse runs tp=1, revisit if COL lands */
        w = decl_w(b, wn, ggml_codes_dtype(enc), { N, K }, RAD_ACCESS_PER_TOKEN, shard, grp, 0,
                   row_parts);
        if (!w) return RAD_E_INVAL;
        op = rw(b, RAD_OP(b, "gemm_nt_ggml",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", N),
                                     RAD_INT("K", K), RAD_STR("type", gt),
                                     RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(w)),
                { a }, { y });
        return op ? RAD_OK : RAD_E_INVAL;
    }
    /* Block fp8 and MXFP4 are forms this build does not serve, in any plugin. */
    if (known)
        if (const char* gone = linear_retired(enc)) return linear_refuse_retired(wn, gone);

    /* A w4 weight: i4 codes and an f16 scale per [1 x 128]. gemm_nt_q at w4a8 reads an int8
     * activation and an f32 per-row scale, so a quantiser over the bf16 plane `a` writes the int8
     * pair (q8, s8). The codes + scale layout is the same as w4a16's, so containers serve
     * unchanged. An 8-bit weight on the same grid (i8 codes, f16 scale per [1 x 128]): gemm_nt_q
     * at w8a8 reads the same int8 activation and per-row scale as w4a8, so the quantiser is
     * shared. A recipe uses it for linears int4 hurts (attention, down_proj). */
    const uint32_t cdt = known && enc.n_planes > 0 ? enc.plane[0].dtype : 0;
    i8g = known && linear_is_w8(enc);
    a4 = known && (linear_is_asym(enc, RAD_U4) || linear_is_asym(enc, RAD_U5));
    w5 = a4 && cdt == RAD_U5;
    if (i8g || a4) {
        if (N % 16 || K % RAD_SCALE_GROUP) {
            fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; it takes rows in 16s and K in "
                            "whole %d-column activation scale groups\n", base, (long long)N,
                    (long long)K, RAD_SCALE_GROUP);
            return RAD_E_INVAL;
        }
        if (a4) {
            w  = decl_view(b, wn, nullptr, "codes", w5 ? RAD_U5 : RAD_U4, { N, K }, RAD_ACCESS_PER_TOKEN,
                           shard, grp, parts, np);
            ws = decl_view(b, nm.f("%s.scale", base), wn, "scale,zero", RAD_F16, { N, K },
                           RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        } else {
            w  = decl_view(b, wn, nullptr, "codes", RAD_I8, { N, K }, RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
            ws = decl_view(b, nm.f("%s.scale", base), wn, "scale", RAD_BF16, { N, K / RAD_SCALE_GROUP },
                           RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        }
        if (!w || !ws) return RAD_E_INVAL;
        /* not an a4 linear's pair: below its decode band it writes none */
        if (in_from && in_from->grouped() && !in_from->a4 && in_from->q8 && in_from->K == K) {
            q8 = in_from->q8;
            s8 = in_from->s8;
            shared_in = true;
        } else {
            q8 = decl_b(b, nm.f("%s.q8", base), RAD_I8,  { g.max_tok, K });
            s8 = decl_b(b, nm.f("%s.s8", base), RAD_F32, { g.max_tok, K / RAD_SCALE_GROUP });
            if (!q8 || !s8) return RAD_E_INVAL;
            op_q = decl_quant_act(b, "quant_act_i8g", g.max_tok, K, RAD_SCALE_GROUP, a, q8, s8);
            if (!op_q) return RAD_E_INVAL;
        }
        op = decl_gemm_q(b, g.max_tok, N, K, RAD_SCALE_GROUP,
                         w5 ? "w5a8i8" : a4 ? "w4a8i8_asym" : "i8a8", w, ws, { q8, s8 }, y);
        if (!op) return RAD_E_INVAL;
        if (a4) {
            a4_split = std::min<int64_t>(kA4Split, g.max_tok);
            a16 = decl_b(b, nm.f("%s.a16", base), RAD_F16, { a4_split, K });
            if (!a16) return RAD_E_INVAL;
            op_a16 = cast_op(b, a4_split, K, g.dtype, "f16", a, a16);
            op_dec = decl_gemm_q(b, a4_split, N, K, RAD_SCALE_GROUP, w5 ? "w5a16" : "w4a16_asym", w,
                                 ws, { a16 }, y);
            if (!op_a16 || !op_dec) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    if (known && linear_is_grid_w4(enc)) {
        if (N % 16 || K % 128) {
            fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; a w4 weight takes rows in "
                            "16s and K in whole 128-column scale groups.\n", base,
                    (long long)N, (long long)K);
            return RAD_E_INVAL;
        }
        const char* sn = nm.f("%s.scale", base);
        w  = decl_view(b, wn, nullptr, "codes", cdt, { N, K }, RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        ws = decl_view(b, sn, wn, "scale", RAD_F16, { N, K / 128 }, RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        if (!w || !ws) return RAD_E_INVAL;
        if (in_from && in_from->quant && in_from->q8 && in_from->K == K) {
            q8 = in_from->q8;
            s8 = in_from->s8;
            shared_in = true;
        } else {
            q8 = decl_b(b, nm.f("%s.q8", base), RAD_I8,  { g.max_tok, K });
            s8 = decl_b(b, nm.f("%s.s8", base), RAD_F32, { g.max_tok, 1 });
        }
        if (!q8 || !s8) return RAD_E_INVAL;
        /* quant_act_i8, not quant_act_i8g: the w4a8 and w8a8 GEMMs read codes in the int8 WMMA's
         * step order with one f32 scale a row (docs/OPS.md). quant_act_i8g writes row-major codes
         * with a scale per (row, group) for i8a8; paired with these GEMMs it produces NaN logits.
         * `group` only sizes the optional code sums, which this symmetric grid does not take. */
        if (!shared_in)
            op_q = decl_quant_act(b, "quant_act_i8", g.max_tok, K, 128, a, q8, s8);
        op = decl_gemm_q(b, g.max_tok, N, K, 128, cdt == RAD_I8 ? "w8a8" : "w4a8", w, ws,
                         { q8, s8 }, y);
        quant = true;
        return ((op_q || shared_in) && op) ? RAD_OK : RAD_E_INVAL;
    }

    char en[256];
    rad_enc_format(&enc, en, sizeof en);
    /* Rotated i8a8h encodings are served only as a whole trunk, decided by layer 0's q. */
    if (known && linear_is_w8h(enc)) {
        fprintf(stderr, "radiance: '%s' is a rotated i8a8h weight (%s), but layer 0's attn_q "
                        "does not select a matching whole-trunk path\n", wn, en);
        return RAD_E_DTYPE;
    }
    fprintf(stderr, "radiance: '%s' is %s, and this model's linears are plain bf16, w4a8, w8a8, "
                    "int8 a 128 (i8a8) or asymmetric int4 or int5 a 128 -- none matches\n", wn, en);
    return RAD_E_DTYPE;
}

inline void G4Linear::step(RadCtx* c, rad_buf a, rad_buf y, int64_t T) const {
    if (n_parts) {
        /* Each part's GEMM writes its own column slice of the fused intermediate. */
        for (int i = 0; i < n_parts; i++)
            RAD_ISSUE_N(c, part[i].op, T, brows(a, T), RAD_W(part[i].w),
                        bcol_at(y, 0, N, part[i].col, part[i].n, T));
        return;
    }
    if (quant) {
        /* Quantise the bf16 activation into the int8 pair, then run the GEMM. quant_act_i8 takes
         * x, q, scale, asum; `asum` (the per-group row sums asymmetric grids subtract) is absent on
         * this symmetric grid and passed as a null tensor, since operands are positional. */
        if (!shared_in)
            RAD_ISSUE_N(c, op_q, T, brows(a, T), brows(q8, T), brows(s8, T), RAD_NONE);
        gemm(c, y, T);
    } else if (a4 && T <= a4_split) {
        /* the decode band: f16 copy of the input, the skinny kernel; operands as LinearQ's w4 */
        RAD_ISSUE_N(c, op_a16, T, brows(a, T), brows(a16, T));
        RAD_ISSUE_N(c, op_dec, T, brows(a16, T), RAD_NONE, RAD_W(w), RAD_W(ws), brows(y, T),
                    RAD_NONE, RAD_NONE);
    } else if (grouped()) {
        /* quant_act_i8g takes x, q, scale: no optional `asum`. */
        if (!shared_in)
            RAD_ISSUE_N(c, op_q, T, brows(a, T), brows(q8, T), brows(s8, T));
        gemm(c, y, T);
    } else
        RAD_ISSUE(c, op, brows(a, T), RAD_W(w), brows(y, T));
}

inline void G4Linear::gemm(RadCtx* c, rad_buf y, int64_t T) const {
    if (a4 && T <= a4_split) {
        /* the decode band reads no pair: the junction wrote the norm output into `in` instead */
        RAD_ISSUE_N(c, op_a16, T, brows(in, T), brows(a16, T));
        RAD_ISSUE_N(c, op_dec, T, brows(a16, T), RAD_NONE, RAD_W(w), RAD_W(ws), brows(y, T),
                    RAD_NONE, RAD_NONE);
        return;
    }
    RAD_ISSUE_N(c, op, T, brows(q8, T), brows(s8, T), RAD_W(w), RAD_W(ws),
                brows(y, T), RAD_NONE, RAD_NONE);
}

inline void G4Linear::step_rows(RadCtx* c, rad_buf a, rad_buf y, int64_t r0, int64_t n) const {
    if (n_parts) {
        for (int i = 0; i < n_parts; i++)
            RAD_ISSUE_N(c, part[i].op, n, brow_slice(a, r0, n, K), RAD_W(part[i].w),
                        bcol_at(y, r0, N, part[i].col, part[i].n, n));
        return;
    }
    if (a4 && n <= a4_split) {
        RAD_ISSUE_N(c, op_a16, n, brow_slice(a, r0, n, K), brows(a16, n));
        RAD_ISSUE_N(c, op_dec, n, brows(a16, n), RAD_NONE, RAD_W(w), RAD_W(ws),
                    brow_slice(y, r0, n, N), RAD_NONE, RAD_NONE);
        return;
    }
    if (!quant && !grouped()) {
        RAD_ISSUE_N(c, op, n, brow_slice(a, r0, n, K), RAD_W(w), brow_slice(y, r0, n, N));
        return;
    }
    if (!shared_in && grouped())
        RAD_ISSUE_N(c, op_q, n, brow_slice(a, r0, n, K), brow_slice(q8, r0, n, K),
                    brow_slice(s8, r0, n, scale_w()));
    else if (!shared_in)
        RAD_ISSUE_N(c, op_q, n, brow_slice(a, r0, n, K), brow_slice(q8, r0, n, K),
                    brow_slice(s8, r0, n, 1), RAD_NONE);
    gemm_rows(c, y, r0, n);
}

/* A slice of the prefill overlap only, which is above every decode band (kOverlapRows). */
inline void G4Linear::gemm_rows(RadCtx* c, rad_buf y, int64_t r0, int64_t n) const {
    RAD_ISSUE_N(c, op, n, brow_slice(q8, r0, n, K), brow_slice(s8, r0, n, scale_w()), RAD_W(w),
                RAD_W(ws), brow_slice(y, r0, n, N), RAD_NONE, RAD_NONE);
}
