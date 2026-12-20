/* gg_i8_kernel's body (q4g_kernels.hip), included in that kernel and in gg_i8_cu_kernel (C1, Q4G_I8_CU), the same
 * source built with the compute-unit mode. Kept in the kernel itself, as q4g_gemv_body.inc is, so the base kernel
 * compiles to the instructions it had. */
    using Q = Gg<TY>;
    constexpr bool kUp = gg_i8_up(TY);
    constexpr bool kEarly = kUp && (OPT & kI8Early) != 0, kPipe = kUp && (OPT & kI8Pipe) != 0;
    constexpr bool kWide = kUp && (OPT & kI8Wide) != 0, kHold = kEarly || kPipe;
    constexpr bool kTri = (TY == GG_Q2_0 || TY == GG_IQ4_NL) && (OPT & kI8Tri) != 0;
    constexpr bool kSilu = (OPT & kI8Silu) != 0;
    constexpr bool kNt = (OPT & kI8Nt) != 0;
    constexpr int kKeep = kUp && !kEarly && !kPipe ? (OPT >> kI8HoldShift) & 3 : 0;   /* B19 hold form */
    static_assert(!kSilu || TY == GG_Q2_0 || TY == GG_IQ4_NL, "B3: the down types");
    static_assert(((OPT >> kI8HoldShift) & 3) == 0 || kKeep != 0, "B19: gate_up types, without EARLY or PIPE");
    constexpr int NRW = Q::NR > 4 ? Q::NR : 4;
    /* kI8Quad (Q4G_I8_QUAD): token rows a pass, 4 in place of 2, so a depth-2 or depth-3 verify step reads each
     * weight row once. Each row keeps its own staging, dot, multiply-add order and wave sum: the same bits. */
    constexpr int RM = (OPT & kI8Quad) ? 4 : 2;
    if (CH::on) r4d_chain_wait();
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    __shared__ int s_nlive;
    constexpr bool kUni = (OPT & kI8Uni) != 0, kUniP = kUni && (OPT & kI8UniP) != 0;
    const int tid = (int)threadIdx.x, lane = tid & 31;
    /* G10: a wave32's tid >> 5 is the same in every lane; say so, and the row address stays scalar. */
    const int wave = kUni ? __builtin_amdgcn_readfirstlane(tid >> 5) : tid >> 5;
    if constexpr (!kEarly) gg_load_table<TY>(gg_smem);
    const uint32_t* grid = (const uint32_t*)gg_smem;
    int* live = (int*)(gg_smem + A.live_off);
    uint8_t* xq = gg_smem + A.x_off;
    float* sx = (float*)(gg_smem + A.x_off + RM * A.K);
    int* sq = (int*)(gg_smem + A.x_off + RM * A.K + 4 * RM * (A.K / 32));
    const int ng = A.K / 32, UK = A.K / 32, nrg = (A.N + 7) / 8;
    uint32_t held[3][NRW];                            /* kHold: the wave's next row, loaded ahead */
    bool have = false;                                /* wave-uniform: `held` holds the row the loop reaches next */
    if constexpr (!kEarly) {
        if (wave == 0) {
            int cnt = 0;
            for (int e0 = 0; e0 < A.n_expert; e0 += 32) {
                const int e = e0 + lane;
                int s0 = 0, t0 = 0;
                if (e < A.n_expert) gg_range(A.off, e, A.n_expert, A.M, &s0, &t0);
                const bool nz = e < A.n_expert && t0 > s0;
                const uint32_t bal = gg_ballot32(tid, nz);
                if (nz) live[cnt + __builtin_popcount(bal & ((1u << lane) - 1u))] = e;
                cnt += __builtin_popcount(bal);
            }
            if (lane == 0) s_nlive = cnt;
        }
    } else {
        /* Wave 0 writes the list as before; the others stop at the block's first expert, live[blockIdx.x / ipe]. */
        const int k0 = (int)blockIdx.x / A.ipe;
        int cnt = 0, ek = -1;
        for (int e0 = 0; e0 < A.n_expert && (wave == 0 || ek < 0); e0 += 32) {
            const int e = e0 + lane;
            int s0 = 0, t0 = 0;
            if (e < A.n_expert) gg_range(A.off, e, A.n_expert, A.M, &s0, &t0);
            const bool nz = e < A.n_expert && t0 > s0;
            const uint32_t bal = gg_ballot32(tid, nz);
            const int pre = __builtin_popcount(bal & ((1u << lane) - 1u));
            if (wave == 0 && nz) live[cnt + pre] = e;
            if (ek < 0) {
                const uint32_t hit = gg_ballot32(tid, nz && cnt + pre == k0);
                if (hit) ek = e0 + __builtin_ctz(hit);
            }
            cnt += __builtin_popcount(bal);
        }
        if (wave == 0 && lane == 0) s_nlive = cnt;
        if (ek >= 0) {
            /* The first row the wave decodes: item blockIdx.x, its first pass, row group rg0. */
            const int ri = (int)blockIdx.x - k0 * A.ipe, rg = ri * A.rgpi, n = rg * 8 + wave;
            if (rg < nrg && n < A.N) {
                const uint8_t* wr = (A.wtab ? A.wtab[ek] : A.w + (long long)ek * A.w_es) + (long long)n * A.w_ld;
#pragma unroll
                for (int F = 0; F < 3; ++F) {
                    const int V = lane + 32 * F, Vc = V < UK ? V : UK - 1;
                    Q::template load<kNt>(wr + (long long)(Vc / Q::UPB) * Q::BB, Vc % Q::UPB, held[F]);
                }
                have = true;
            }
        }
        gg_load_table<TY>(gg_smem);
    }
    __syncthreads();
    const int n_items = s_nlive * A.ipe;
    for (int it = (int)blockIdx.x; it < n_items; it += (int)gridDim.x) {
        const int e = kUni ? __builtin_amdgcn_readfirstlane(live[it / A.ipe]) : live[it / A.ipe];
        const int ri = it - (it / A.ipe) * A.ipe;
        int rs, re;
        gg_range(A.off, e, A.n_expert, A.M, &rs, &re);
        if constexpr (kUni) { rs = __builtin_amdgcn_readfirstlane(rs); re = __builtin_amdgcn_readfirstlane(re); }
        const uint8_t* wb = A.wtab ? A.wtab[e] : A.w + (long long)e * A.w_es;
        if constexpr (kUniP) wb = gg_uniform(wb);
        const int rg0 = ri * A.rgpi, rg1 = min(rg0 + A.rgpi, nrg);
        for (int p0 = rs; p0 < re; p0 += RM) {
            const int mc = min(RM, re - p0);
            lds_barrier();
            for (int idx = tid; idx < mc * ng; idx += kGgThreads) {
                const int m = idx / ng, g = idx - m * ng;
                const uint16_t* xr = gg_xrow<true>(A, p0 + m);
#ifdef Q4G_I8_SKIPQ
                /* TIMING ONLY, never in a served build (plan 0n, T5): the gate_up staging as a copy of rows already
                 * quantised elsewhere, 32 bytes a group from the activation row read as int8, one scale and no sum.
                 * The output is wrong; tests/quant_cost.sh times it against the kernel as it is. */
                if constexpr (kUp) {
                    uint32_t q8[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
                    if (xr) __builtin_memcpy(q8, xr + g * 16, 32);
                    uint32_t* dst = (uint32_t*)(xq + m * A.K + g * 32);
#pragma unroll
                    for (int c = 0; c < 8; ++c) dst[c] = q8[c];
                    sx[m * ng + g] = 1.0f / 127.0f;
                    sq[m * ng + g] = 0;
                    continue;
                }
#endif
                float v[32];
                if (xr) {
                    if constexpr (kSilu) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) gg_silu_x8(xr + g * 32 + 8 * c, A.K, A.x_al != 0, v + 8 * c);
                    } else {
#pragma unroll
                        for (int c = 0; c < 4; ++c) gg_x8(xr + g * 32 + 8 * c, A.x_al != 0, v + 8 * c);
                    }
                } else {
#pragma unroll
                    for (int c = 0; c < 32; ++c) v[c] = 0.0f;
                }
                float am = 0.0f;
#pragma unroll
                for (int c = 0; c < 32; ++c) am = fmaxf(am, fabsf(v[c]));
                const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                sx[m * ng + g] = am / 127.0f;
                int qv[32];
                int qs = 0;
#pragma unroll
                for (int c = 0; c < 32; ++c) {
                    const int q = (int)__builtin_rintf(v[c] * inv);
                    qv[c] = q > 127 ? 127 : q < -127 ? -127 : q;
                    qs += qv[c];
                }
                sq[m * ng + g] = qs;
                uint32_t* dst = (uint32_t*)(xq + m * A.K + g * 32);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint32_t w = 0;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int src = I8U<TY>::PERM ? (c >> 2) * 16 + 4 * t + (c & 3) : 4 * c + t;
                        w |= ((uint32_t)qv[src] & 0xffu) << (8 * t);
                    }
                    dst[c] = w;
                }
            }
            lds_barrier();
            uint32_t livem = 0;
            for (int m = 0; m < mc; ++m)
                if (gg_moe_tok(A.sorted, p0 + m, A.top_k, A.a_sorted, A.AR) >= 0) livem |= 1u << m;
            if constexpr (kTri) {   /* three rows a wave (see kI8Tri) */
                if (UK <= 32) {                       /* block-uniform */
                    for (int rg = rg0; rg < rg1; rg += 3) {
                        int nr[3];
                        bool ok[3];                   /* wave-uniform */
#pragma unroll
                        for (int j = 0; j < 3; ++j) {
                            nr[j] = (rg + j) * 8 + wave;
                            ok[j] = rg + j < rg1 && nr[j] < A.N;
                        }
                        if (!ok[0]) continue;
                        const int V = lane, Vc = V < UK ? V : UK - 1;   /* idle lanes load a unit they do not use */
                        uint32_t r3[3][Q::NR > 4 ? Q::NR : 4];
#pragma unroll
                        for (int j = 0; j < 3; ++j)
                            Q::template load<kNt>(wb + (long long)(ok[j] ? nr[j] : nr[0]) * A.w_ld + (long long)(Vc / Q::UPB) * Q::BB, Vc % Q::UPB, r3[j]);
                        float acc[3][RM] = {};
                        if (V < UK) {
                            const uint32_t* xp[RM];
                            int isum[RM];
#pragma unroll
                            for (int m = 0; m < RM; ++m) { xp[m] = (const uint32_t*)(xq + m * A.K + 32 * V); isum[m] = sq[m * ng + V]; }
#pragma unroll
                            for (int j = 0; j < 3; ++j) {
                                if (!ok[j]) continue;
                                float part[RM] = {};
                                I8U<TY>::template dot<RM>(r3[j], V % Q::UPB, grid, xp, isum, mc, part);
#pragma unroll
                                for (int m = 0; m < RM; ++m)
                                    if (m < mc) acc[j][m] += sx[m * ng + V] * part[m];
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 3; ++j) {
                            if (!ok[j]) continue;
#pragma unroll
                            for (int m = 0; m < RM; ++m) {
                                if (m >= mc) continue;
                                const float v = r4d_wave_sum(acc[j][m]);
                                if (lane == 0)
                                    gg_put((uint16_t*)A.y + (long long)(p0 + m) * A.y_ld + nr[j], ((livem >> m) & 1u) ? v : 0.0f);
                            }
                        }
                    }
                    continue;
                }
            }
            /* B19 (kKeep): the scales and activations this lane's units read, loaded once for the pass. */
            constexpr int KF = kKeep >= 3 ? 3 : kKeep >= 2 ? 1 : 0;   /* units whose activations are held */
            float hsx[3][RM];
            uint32_t hx[KF > 0 ? KF : 1][RM][8];
            int hsq[3][RM];                           /* q2_0 (PERM): the activation sums, held as the scales are */
            if constexpr (kKeep > 0 && I8U<TY>::PERM) {
#pragma unroll
                for (int F = 0; F < 3; ++F) {
                    const int V = lane + 32 * F;
#pragma unroll
                    for (int m = 0; m < RM; ++m) hsq[F][m] = V < UK && m < mc ? sq[m * ng + V] : 0;
                }
            }
            if constexpr (kKeep > 0) {
#pragma unroll
                for (int F = 0; F < 3; ++F) {
                    const int V = lane + 32 * F;
#pragma unroll
                    for (int m = 0; m < RM; ++m) hsx[F][m] = V < UK && m < mc ? sx[m * ng + V] : 0.0f;
                }
#pragma unroll
                for (int F = 0; F < KF; ++F) {
                    const int V = lane + 32 * F;
#pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        const uint32_t* xs = (const uint32_t*)(xq + m * A.K + 32 * V);
#pragma unroll
                        for (int i = 0; i < 8; ++i) hx[F][m][i] = V < UK && m < mc ? xs[i] : 0u;
                    }
                }
            }
            for (int rg = rg0; rg < rg1; ++rg) {
                const int n = rg * 8 + wave;
                if (n >= A.N) continue;
                const uint8_t* wr = wb + (long long)n * A.w_ld;
                uint32_t own[3][Q::NR > 4 ? Q::NR : 4];
                uint32_t (&raw)[3][NRW] = kHold ? held : own;
                if (!(kHold && have)) {
#pragma unroll
                    for (int F = 0; F < 3; ++F) {
                        const int V = lane + 32 * F, Vc = kWide && V >= UK ? UK - 1 : V;
                        if (kWide || V < UK) Q::template load<kNt>(wr + (long long)(Vc / Q::UPB) * Q::BB, Vc % Q::UPB, raw[F]);
                    }
                }
                uint32_t nxt[3][NRW];
                const bool pf = kPipe && rg + 1 < rg1 && n + 8 < A.N;   /* wave-uniform */
                if (kHold) have = false;
                if (pf) {
                    const uint8_t* wn = wr + 8 * A.w_ld;
#pragma unroll
                    for (int F = 0; F < 3; ++F) {
                        const int V = lane + 32 * F, Vc = kWide && V >= UK ? UK - 1 : V;
                        if (kWide || V < UK) Q::template load<kNt>(wn + (long long)(Vc / Q::UPB) * Q::BB, Vc % Q::UPB, nxt[F]);
                    }
                }
                float acc[RM] = {};
#pragma unroll
                for (int F = 0; F < 3; ++F) {
                    const int V = lane + 32 * F;
                    if (V >= UK) continue;
                    const uint32_t* xp[RM];
                    int isum[RM];
#pragma unroll
                    for (int m = 0; m < RM; ++m) { xp[m] = (const uint32_t*)(xq + m * A.K + 32 * V); isum[m] = sq[m * ng + V]; }
                    if constexpr (kKeep > 0 && I8U<TY>::PERM) {
#pragma unroll
                        for (int m = 0; m < RM; ++m) isum[m] = hsq[F][m];
                    }
                    if constexpr (KF > 0) {
                        if (F < KF) {
#pragma unroll
                            for (int m = 0; m < RM; ++m) xp[m] = hx[F < KF ? F : 0][m];
                        }
                    }
                    float part[RM] = {};
                    I8U<TY>::template dot<RM>(raw[F], V % Q::UPB, grid, xp, isum, mc, part);
#pragma unroll
                    for (int m = 0; m < RM; ++m)
                        if (m < mc) acc[m] += (kKeep > 0 ? hsx[F][m] : sx[m * ng + V]) * part[m];
                }
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    if (m >= mc) continue;
                    const float v = r4d_wave_sum(acc[m]);
                    if (lane == 0) gg_put((uint16_t*)A.y + (long long)(p0 + m) * A.y_ld + n, ((livem >> m) & 1u) ? v : 0.0f);
                }
                if (pf) {
#pragma unroll
                    for (int F = 0; F < 3; ++F)
#pragma unroll
                        for (int i = 0; i < NRW; ++i) held[F][i] = nxt[F][i];
                    have = true;
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
