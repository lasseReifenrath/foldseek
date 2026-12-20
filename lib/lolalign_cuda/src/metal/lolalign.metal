// Metal port of the LoL-align megakernel (src/lolalign_kernel.cu): one simdgroup per (query, target)
// pair runs LoLAlign::align() (seed forward-backward, candidate seeds, refinement, final scoring).
// The function names, the phase structure and the comments of the CUDA source apply; this port
// covers the fast modes (--fast, --turbo, --pre-score). Not ported: the exact / hybrid / serial
// forward-backward modes, the trace, profiling counters, refinement B, seed skipping and the target
// cutoff (experiments, off by default), and the batched pipeline.
//
// Scheduling: persistent simdgroups take jobs from an atomic counter; every simdgroup owns one
// scratch slot of the dispatch (no allocator, no waiting between simdgroups).

// ------------------------------------------------------------------ constants
constant float cW1[2][3] = {{-1.3584513e-04f, 7.6149112e-01f, -8.1348085e-01f},
                            {9.9329501e-01f, 5.7029408e-01f, 6.0702705e-01f}};
constant float cB1[3] = {0.7043129f, 0.374659f, 0.39905924f};
constant float cW2[3] = {-0.776632f, 0.61055756f, 0.5823986f};
constant constexpr float cB2 = 0.38799961f;

constant constexpr float kStartGo = -6.0f, kStartGe = -3.0f, kStartT = 2.0f;
constant constexpr float kLolGo = -1.5f, kLolGe = -0.0f, kLolT = 4.0f, kLolMinP = 0.7f;
constant constexpr int kLolBatch = 32;
#ifndef LM_MAXK
#define LM_MAXK 4
#endif
// max columns per lane of the multi-chunk fast FwBw (set by the host, LOLMETAL_MAXK; it also sizes the
// scratch). CUDA uses 2 (larger K raised the register ceiling of the whole kernel, docs/NOTES.md 13);
// on the M3 (dynamic register allocation) 4 is faster: rows up to 128 columns in one chunk.
constant constexpr int kMegaMaxK = LM_MAXK;
constant constexpr int kUMaxK = 2;     // widest single chunk of the row-scale FwBw: 32 * kUMaxK
constant constexpr float kCandMinP = 0.4f;
constant constexpr int kCandPerRow = 2;
#ifndef LM_WARPS
#define LM_WARPS 4
#endif

// LoL MLP, SIMD and scalar forms of LoLAlign::lolScore (identical up to FMA contraction)
inline float mlpScalar(float acc, float d, float s) {
    for (int k = 0; k < 3; ++k) {
        float h = fma(d, cW1[1][k], s * cW1[0][k]);
        h = h + cB1[k];
        h = fmax(h, 0.0f);
        acc = fma(h, cW2[k], acc);
    }
    return acc + cB2;
}
inline float mlpSimdSk(float acc, float d, float sk0, float sk1, float sk2) {
    const float sk[3] = {sk0, sk1, sk2};
    for (int k = 0; k < 3; ++k) {
        float h = sk[k] + fma(d, cW1[1][k], cB1[k]);
        h = fmax(h, 0.0f);
        acc = fma(h, cW2[k], acc);
    }
    return acc + cB2;
}
inline float mlpScalarSk(float acc, float d, float sk0, float sk1, float sk2) {
    const float sk[3] = {sk0, sk1, sk2};
    for (int k = 0; k < 3; ++k) {
        float h = fma(d, cW1[1][k], sk[k]);
        h = h + cB1[k];
        h = fmax(h, 0.0f);
        acc = fma(h, cW2[k], acc);
    }
    return acc + cB2;
}

inline float caDist2(device const float* x, device const float* y, device const float* z, int a, int b) {
    const float dx = x[a] - x[b];
    const float dy = y[a] - y[b];
    const float dz = z[a] - z[b];
    return fma(dz, dz, fma(dx, dx, dy * dy));
}

// smallest float above x (x finite)
inline float nextUp(float x) {
    if (x == 0.0f) return as_type<float>(1);
    const int b = as_type<int>(x);
    return as_type<float>(x > 0.0f ? b + 1 : b - 1);
}

// ------------------------------------------------------------------ score functors / sink
struct LolScore {
    device const float* S;
    int ld, r0, c0;
    bool glue;
    float operator()(int i, int j) const { return S[(r0 + i) * ld + c0 + j]; }
    bool zeroRow(int i) const { return glue && S[(r0 + i) * ld + c0] == 0.0f; }
};
struct S0Score {
    device const uchar *qaa, *qss, *taa, *tss;
    threadgroup const short *subAA, *m3;
    device const float* s0tab;
    int subMin, m3Min, nm;
    float operator()(int i, int j) const {
        const int sub = subAA[qaa[i] * 21 + taa[j]];
        const int m = m3[qss[i] * 21 + tss[j]];
        return s0tab[(sub - subMin) * nm + (m - m3Min)];
    }
    bool zeroRow(int) const { return false; }
};
// Posterior sink: dense matrix (cnt == nullptr) or the refinement candidates (P > 0.4, <= 2 per row)
struct ProbSink {
    device float* P;
    int ld, r0, c0;
    device int* cnt;
    device int* ccol;
    device float* cp;
    void operator()(int i, int j, float p) const {
        if (cnt == nullptr) {
            P[(r0 + i) * ld + c0 + j] = p;
        } else if (p > kCandMinP) {
            const int row = r0 + i;
            const int k = atomic_fetch_add_explicit((device atomic_int*)(cnt + row), 1, memory_order_relaxed);
            if (k < kCandPerRow) { ccol[row * kCandPerRow + k] = c0 + j; cp[row * kCandPerRow + k] = p; }
        }
    }
};

// ------------------------------------------------------------------ per-simdgroup context
struct Ctx {
    int lane, Q, T, sal;
    device const float *qx, *qy, *qz, *tx, *ty, *tz;
    device const uchar *qaa, *qss, *taa, *tss;
    device float *lol, *prob, *dq, *dt, *vec, *vec2, *fwd, *ascV, *descV, *scores, *candP, *zbuf, *rectP;
    device float4* bnd;
    device int *fwdScale, *ascJ, *descJ, *pairs, *rects, *contribAt, *fq, *ft, *idx, *anchorLen, *newAnchorLen;
    device int *candCnt, *candCol;
    device char *aqm, *atm;
    threadgroup int* sAt;
    threadgroup int* sPq;
    threadgroup float* stage;
    threadgroup const LmExConsts* exSeed;
    threadgroup const short* subAA;
    threadgroup const short* m3;
    device const float* s0tab;
    device const float* seqTab;
    device const float* selfQ;
    int subMin, m3Min, nm;
    int glue, ldFwd, nChMax, ldScale;
    device atomic_uint* stats;  // LOLMETAL_STATS counters or nullptr
    device float* dump;         // LOLMETAL_SEEDDUMP record of this pair or nullptr
    int nCalls, nFlagged;
    uint flagsOr;
};

inline float seqDist(thread const Ctx& c, int d) { return d >= 0 ? c.seqTab[d] : -c.seqTab[-d]; }
inline float dqAt(thread const Ctx& c, int i, int j) {
    if (c.dq != nullptr) return c.dq[(long)i * c.Q + j];
    if (i == j) return 0.0f;
    const float d2 = caDist2(c.qx, c.qy, c.qz, min(i, j), max(i, j));
    return (d2 > 400.0f) ? 0.0f : sqrt(d2);
}
inline float dtAt(thread const Ctx& c, int i, int j) {
    if (c.dt != nullptr) return c.dt[(long)i * c.T + j];
    return (i == j) ? 0.0f : sqrt(caDist2(c.tx, c.ty, c.tz, min(i, j), max(i, j)));
}
inline float s0v(thread const Ctx& c, int aq, int sq, int at, int st) {
    const int sub = c.subAA[aq * 21 + at];
    const int m = c.m3[sq * 21 + st];
    return c.s0tab[(sub - c.subMin) * c.nm + (m - c.m3Min)];
}
inline float s0qt(thread const Ctx& c, int i, int j) { return s0v(c, c.qaa[i], c.qss[i], c.taa[j], c.tss[j]); }

// ------------------------------------------------------------------ work counters (LOLMETAL_STATS)
// Forward-backward cost model (docs/NOTES.md 13): a row step of the single-chunk row-scale path
// (C <= 64) ~1,300 cycles, a row step per chunk of the segment path ~3,000-3,650: weights 4 and 10.
// Counters: refinement calls / cost / cost in the cheaper orientation (R x C or C x R) / calls where
// transposing would be cheaper (running transposed views was slower: strided score loads, NOTES); the same for the seed; per refinement shape class (R > 64, C > 64):
// calls, cost as run, cost in the cheaper orientation.
// Every counter is 64-bit: words 2k (low) and 2k + 1 (high) of the stats buffer.
enum : int { kStRefCalls = 0, kStRefCost, kStRefBest, kStRefTrans, kStSeedCalls, kStSeedCost, kStSeedBest,
             kStSeedTrans, kStClsCalls = 8, kStClsCost = 12, kStClsBest = 16, kStCount = 20 };
inline uint fwbwCost(int R, int C) { return C <= 64 ? 4u * (uint)R : 10u * (uint)R * (uint)((C + 63) / 64); }
inline void statAdd(device atomic_uint* s, int k, uint v) {
    const uint old = atomic_fetch_add_explicit(s + 2 * k, v, memory_order_relaxed);
    if (old + v < old) atomic_fetch_add_explicit(s + 2 * k + 1, 1u, memory_order_relaxed);  // carry
}
inline void statFwbw(thread const Ctx& c, int R, int C, bool seed) {
    if (c.stats == nullptr || c.lane != 0) return;
    const uint now = fwbwCost(R, C), tr = fwbwCost(C, R), best = min(now, tr);
    device atomic_uint* s = c.stats;
    const int b = seed ? kStSeedCalls : kStRefCalls;
    statAdd(s, b, 1u);
    statAdd(s, b + 1, now);
    statAdd(s, b + 2, best);
    if (tr < now) statAdd(s, b + 3, 1u);
    if (!seed) {
        const int cls = (R > 64 ? 2 : 0) + (C > 64 ? 1 : 0);
        statAdd(s, kStClsCalls + cls, 1u);
        statAdd(s, kStClsCost + cls, now);
        statAdd(s, kStClsBest + cls, best);
    }
}

// ------------------------------------------------------------------ forward-backward dispatch
template <class Score>
float runFwbwT(thread Ctx& c, thread const Score& sc, int r0, int r1, int c0, int c1, FwBwConsts kc, bool exact,
               float T, bool candidates) {
    const int R = r1 - r0, C = c1 - c0, lane = c.lane;
    if (exact) {
        const ProbSink sk{c.prob, c.T, r0, c0, nullptr, nullptr, nullptr};
        const ParScratch scr{c.fwd, ((C + 7) / 8) * 8, c.zbuf, c.stage};
        const float mp = runFwbwExactWarp(sc, sk, R, C, T, *c.exSeed, scr, lane);
        SYNCW();
        return mp;
    }
    int K, nCh;
    chooseLayout(C, kMegaMaxK, K, nCh);
    const ProbSink sk{c.prob, c.T, r0, c0, candidates ? c.candCnt : nullptr, c.candCol, c.candP};
    if (candidates) {
        for (int i = r0 + lane; i < r1; i += 32) c.candCnt[i] = 0;
        SYNCW();
    }
    const FwBwScratch scr{c.fwd, c.fwdScale, c.bnd};
    float mp = 0.0f;
    uint fl = 0;
    const int Ku = C <= 32 ? 1 : C <= 64 ? 2 : C <= 128 ? 4 : 8;
    const bool useU = Ku <= kUMaxK && 32 * Ku <= c.ldFwd;
    if (useU) {
        const bool ge0 = kc.log2Ge == 0.0f;
        if (Ku == 1) {
            if (ge0) fwbwWarpU<1, true>(sc, sk, R, C, kc, c.fwd, c.fwdScale, mp, fl, lane);
            else fwbwWarpU<1, false>(sc, sk, R, C, kc, c.fwd, c.fwdScale, mp, fl, lane);
        } else {
            if (ge0) fwbwWarpU<2, true>(sc, sk, R, C, kc, c.fwd, c.fwdScale, mp, fl, lane);
            else fwbwWarpU<2, false>(sc, sk, R, C, kc, c.fwd, c.fwdScale, mp, fl, lane);
        }
        if (fl != 0 && candidates) {
            for (int i = r0 + lane; i < r1; i += 32) c.candCnt[i] = 0;  // drop this attempt's candidates
            SYNCW();
        }
    }
    if (!useU || fl != 0) {
        fl = 0;
        const bool ge0 = kc.log2Ge == 0.0f;
#define LM_FWBW_K(KK)                                                                               \
        if (ge0) fwbwWarp<KK, Score, ProbSink, true>(sc, sk, R, C, nCh, kc, scr, mp, fl, lane);     \
        else fwbwWarp<KK, Score, ProbSink, false>(sc, sk, R, C, nCh, kc, scr, mp, fl, lane);
        switch (K) {
            case 1: LM_FWBW_K(1) break;
#if LM_MAXK >= 4
            case 3: LM_FWBW_K(3) break;
            case 4: LM_FWBW_K(4) break;
#endif
#if LM_MAXK >= 8
            case 5: LM_FWBW_K(5) break;
            case 6: LM_FWBW_K(6) break;
            case 7: LM_FWBW_K(7) break;
            case 8: LM_FWBW_K(8) break;
#endif
            default: LM_FWBW_K(2) break;
        }
#undef LM_FWBW_K
    }
    ++c.nCalls;
    if (fl) { ++c.nFlagged; c.flagsOr |= fl; }
    SYNCW();
    return mp;
}

inline float runFwbw(thread Ctx& c, int r0, int r1, int c0, int c1, FwBwConsts kc, float T, bool candidates) {
    const LolScore sc{c.lol, c.T, r0, c0, candidates && c.glue != 0};
    statFwbw(c, r1 - r0, c1 - c0, false);
    return runFwbwT(c, sc, r0, r1, c0, c1, kc, false, T, candidates);
}
inline float runSeedFwbw(thread Ctx& c, FwBwConsts kc, bool exact, float T) {
    const S0Score sc{c.qaa, c.qss, c.taa, c.tss, c.subAA, c.m3, c.s0tab, c.subMin, c.m3Min, c.nm};
    if (!exact) statFwbw(c, c.Q, c.T, true);
    return runFwbwT(c, sc, 0, c.Q, 0, c.T, kc, exact, T, false);
}

// ------------------------------------------------------------------ calcGap (exact port)
inline void calcGap(device const char* aq, device const char* at, thread int& g0, thread int& g1, thread int& g2,
                    thread int& g3, int Qb, int Tb) {
    g0 = -1;
    int iq = g1, it = g3;
    while (aq[iq] != 0 || at[it] != 0) {
        if (aq[iq] != 0 && at[it] != 0) { iq++; it++; }
        else if (aq[iq] == 0) { iq++; }
        else if (at[it] == 0) { it++; }
        if (iq == Qb || it == Tb) { g0 = -1; return; }
    }
    g0 = iq;
    g2 = it;
    while (aq[iq] == 0 || at[it] == 0) {
        if (aq[iq] == 0 && at[it] == 0) { iq++; it++; }
        else if (aq[iq] == 0) { iq++; }
        else if (at[it] == 0) { it++; }
        if (iq == Qb || it == Tb) { iq = Qb; it = Tb; break; }
    }
    g1 = iq;
    g3 = it;
}

inline int enumerateRects(thread const Ctx& c, device const char* aq, device const char* at, int Qb, int start0) {
    int n = 0;
    if (c.lane == 0) {
        int g0 = start0, g1 = 0, g2 = 0, g3 = 0;
        while (g1 < Qb && g3 < c.T) {
            calcGap(aq, at, g0, g1, g2, g3, Qb, c.T);
            if (g0 != -1) {
                c.rects[4 * n + 0] = g0; c.rects[4 * n + 1] = g1;
                c.rects[4 * n + 2] = g2; c.rects[4 * n + 3] = g3;
                ++n;
            } else {
                break;
            }
        }
    }
    n = shfl(n, 0);
    SYNCW();
    return n;
}

// ------------------------------------------------------------------ seed helpers
inline int fkey(float v) {
    const int b = as_type<int>(v);
    return b >= 0 ? b : b ^ 0x7fffffff;
}
inline float fkeyInv(int k) { return as_type<float>(k >= 0 ? k : k ^ 0x7fffffff); }

struct RowSeg { float m; int f, l; };
inline RowSeg rsElem(float p, int j) { return (p == p) ? RowSeg{p, j, j} : RowSeg{-kInf, kIntMax, -1}; }
inline RowSeg rsMerge(RowSeg a, RowSeg b) {
    if (b.m > a.m) return b;
    if (b.m == a.m) return RowSeg{a.m, a.f, b.l};
    return a;
}
inline void rsFold(thread float& m, thread int& jl, RowSeg sg) {
    if (sg.m > m) { m = sg.m; jl = sg.l; }
    else if (sg.m == m) jl = sg.l;
}
inline void rsQuad(thread float& m, thread int& jl, float4 v, int jj) {
    rsFold(m, jl, rsMerge(rsMerge(rsElem(v.x, jj), rsElem(v.y, jj + 1)), rsMerge(rsElem(v.z, jj + 2), rsElem(v.w, jj + 3))));
}
// Row summary (max, last column attaining it) over columns [sal, T - sal) of rows [i0, i1), one lane
// per row (see the CUDA source). c.prob is 16-byte aligned.
void rowSummaryRange(thread const Ctx& c, int i0, int i1) {
    const int T = c.T, sal = c.sal, j1 = T - sal;
    for (int i = i0 + c.lane; i < i1; i += 32) {
        device const float* row = c.prob + (long)i * T;
        const long rowOff = (long)i * T;
        float m = -1.0f;
        int jl = -1;
        int j = sal;
        for (; j < j1 && ((rowOff + j) & 3) != 0; ++j) rsFold(m, jl, rsElem(row[j], j));
        for (; j + 16 <= j1; j += 16) {
            device const float4* r4 = (device const float4*)(row + j);
            const float4 v0 = r4[0], v1 = r4[1], v2 = r4[2], v3 = r4[3];
            rsQuad(m, jl, v0, j); rsQuad(m, jl, v1, j + 4); rsQuad(m, jl, v2, j + 8); rsQuad(m, jl, v3, j + 12);
        }
        for (; j + 4 <= j1; j += 4) rsQuad(m, jl, *(device const float4*)(row + j), j);
        for (; j < j1; ++j) rsFold(m, jl, rsElem(row[j], j));
        c.ascV[i] = jl >= 0 ? m : -1.0f;
        c.ascJ[i] = jl;
    }
    SYNCW();
}

void rowSummaryWarp(thread const Ctx& c, int i) {
    const int T = c.T, sal = c.sal, lane = c.lane;
    device const float* row = c.prob + (long)i * T;
    float m = -1.0f;
    int jf = kIntMax, jl = -1;
    for (int j = sal + lane; j < T - sal; j += 32) {
        const float p = row[j];
        if (p > m) { m = p; jf = j; jl = j; }
        else if (p == m) jl = j;
    }
    const float M = fkeyInv(simd_max(fkey(m)));
    const bool top = m == M;
    const int J = simd_max(top ? jl : -1);
    const int F = simd_min(top ? jf : kIntMax);
    const float v = shfl(m, F == kIntMax ? 0 : (F - sal) & 31);
    if (lane == 0) {
        c.ascV[i] = J >= 0 ? (F == kIntMax ? M : v) : -1.0f;
        c.ascJ[i] = J;
    }
}

// Candidate seed scan of the CPU, simdgroup-parallel over 32 rows at a time (see the CUDA source).
void seedScan(thread const Ctx& c, bool asc, float seedMaxP, thread int& X, thread int& Y, thread float& maxScore) {
    const int lane = c.lane, Q = c.Q, sal = c.sal;
    float run = 0.0f;
    int x = 0, y = 0;
    const int n = Q - 2 * sal;
    for (int b = 0; b < n; b += 32) {
        const int i = asc ? sal + b + lane : Q - sal - 1 - b - lane;
        const bool inR = b + lane < n;
        const float v = inR ? c.ascV[i] : 0.0f;
        const int J = inR ? c.ascJ[i] : -1;
        const bool valid = inR && J >= 0 && v == v;
        const uint brk = ballotU(valid && v >= seedMaxP);
        const bool stop = run >= seedMaxP || brk != 0u;
        const int lim = (run >= seedMaxP) ? 0 : (brk ? ffs1(brk) - 1 : 31);
        const bool act = valid && lane <= lim;
        const int mk = simd_max(act ? fkey(v) : kIntMin);
        if (simd_any(act)) {
            const float M = fkeyInv(mk);
            if (asc ? (M >= run) : (M > run)) {
                const uint atb = ballotU(act && v == M);
                const int src = asc ? 31 - int(clz(atb)) : ffs1(atb) - 1;
                run = shfl(v, src);
                x = shfl(i, src);
                y = shfl(J, src);
            }
        }
        if (stop) break;
    }
    X = x; Y = y; maxScore = run;
}

// kadane with the bounds [s, e] of the maximal segment (same comparisons, same result)
inline float kadaneSeg(device const float* nums, int n, thread int& s, thread int& e) {
    float currentMax = nums[0];
    float globalMax = nums[0];
    int cs = 0;
    s = 0; e = 0;
    for (int i = 1; i < n; ++i) {
        const float a = nums[i], b = currentMax + nums[i];
        if (a < b) currentMax = b;
        else { currentMax = a; cs = i; }
        if (globalMax < currentMax) { globalMax = currentMax; s = cs; e = i; }
    }
    return globalMax;
}

// ------------------------------------------------------------------ candidate seed features (studies)
// LOLMETAL_SEEDDUMP: per pair kDumpFeat floats per candidate (in discovery order sa) followed by the
// candidate slots in rank order (best first, as floats). Features: X, Y, diagonal Kadane score,
// seed posterior, length of the Kadane segment, superposition score (raw, / min(Q, T)), diagonal length.
// Superposition score: the structures superposed on the Kadane segment of the seed diagonal (Horn's
// quaternion method), then sum over query residues of 1 / (1 + (d / d0)^2) with d the distance to the
// nearest target residue (alignment-free, TM-score-like d0 of min(Q, T)).
constant constexpr int kDumpFeat = 8;
inline int dumpStride(int nSA) { return nSA * (kDumpFeat + 1); }

void seedSuperposition(thread const Ctx& c, int qs, int ts, int n, thread float& tmSum, thread float& tmNorm) {
    const int lane = c.lane, Q = c.Q, T = c.T;
    tmSum = 0.0f; tmNorm = 0.0f;
    if (n < 3) return;
    float3 cq = float3(0.0f), ct = float3(0.0f);
    for (int k = lane; k < n; k += 32) {
        cq += float3(c.qx[qs + k], c.qy[qs + k], c.qz[qs + k]);
        ct += float3(c.tx[ts + k], c.ty[ts + k], c.tz[ts + k]);
    }
    cq = float3(simd_sum(cq.x), simd_sum(cq.y), simd_sum(cq.z)) / (float)n;
    ct = float3(simd_sum(ct.x), simd_sum(ct.y), simd_sum(ct.z)) / (float)n;
    float3 sx = float3(0.0f), sy = float3(0.0f), sz = float3(0.0f);  // S_ab = sum q_a t_b (centred)
    for (int k = lane; k < n; k += 32) {
        const float3 p = float3(c.qx[qs + k], c.qy[qs + k], c.qz[qs + k]) - cq;
        const float3 t = float3(c.tx[ts + k], c.ty[ts + k], c.tz[ts + k]) - ct;
        sx += p.x * t; sy += p.y * t; sz += p.z * t;
    }
    const float Sxx = simd_sum(sx.x), Sxy = simd_sum(sx.y), Sxz = simd_sum(sx.z);
    const float Syx = simd_sum(sy.x), Syy = simd_sum(sy.y), Syz = simd_sum(sy.z);
    const float Szx = simd_sum(sz.x), Szy = simd_sum(sz.y), Szz = simd_sum(sz.z);
    // Horn: the quaternion rotating q onto t is the top eigenvector of N (power iteration, shifted)
    float N[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
                     {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                     {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
                     {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
    const float shift = fabs(Sxx) + fabs(Sxy) + fabs(Sxz) + fabs(Syx) + fabs(Syy) + fabs(Syz) + fabs(Szx) +
                        fabs(Szy) + fabs(Szz) + 1e-6f;
    for (int a = 0; a < 4; ++a) N[a][a] += shift;
    float4 v = float4(1.0f, 0.1f, 0.1f, 0.1f);
    for (int it = 0; it < 64; ++it) {
        float4 w;
        for (int a = 0; a < 4; ++a) w[a] = N[a][0] * v[0] + N[a][1] * v[1] + N[a][2] * v[2] + N[a][3] * v[3];
        v = w / max(length(w), 1e-30f);
    }
    const float qw = v[0], qx = v[1], qy = v[2], qz = v[3];
    const float3x3 R = float3x3(  // columns
        float3(qw * qw + qx * qx - qy * qy - qz * qz, 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy)),
        float3(2 * (qx * qy - qw * qz), qw * qw - qx * qx + qy * qy - qz * qz, 2 * (qy * qz + qw * qx)),
        float3(2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), qw * qw - qx * qx - qy * qy + qz * qz));
    const int L = min(Q, T);
    const float d0 = L > 21 ? 1.24f * pow((float)(L - 15), 1.0f / 3.0f) - 1.8f : 0.5f;
    const float inv = 1.0f / (d0 * d0);
    float acc = 0.0f;
    for (int i = lane; i < Q; i += 32) {
        const float3 p = R * (float3(c.qx[i], c.qy[i], c.qz[i]) - cq) + ct;
        float dm = 3.0e38f;
        for (int j = 0; j < T; ++j) {
            const float3 d = p - float3(c.tx[j], c.ty[j], c.tz[j]);
            dm = min(dm, dot(d, d));
        }
        acc += 1.0f / (1.0f + dm * inv);
    }
    tmSum = simd_sum(acc);
    tmNorm = tmSum / (float)L;
}

inline float kadane(device const float* nums, int n) {
    float currentMax = nums[0];
    float globalMax = nums[0];
    for (int i = 1; i < n; ++i) {
        const float a = nums[i], b = currentMax + nums[i];
        currentMax = (a < b) ? b : a;
        globalMax = (globalMax < currentMax) ? currentMax : globalMax;
    }
    return globalMax;
}

// ------------------------------------------------------------------ per-pair state
constant constexpr int kStPrepare = 0, kStRetry = 1, kStDone = 2;
struct PairState {
    int si, slot, iteration, addSeq;
    int minLol, maxLol;
    int status, nRects;
    float temperature, maxPfloor, seedMaxP;
    float preScore;
    float qqLol, qqDi;
    int pairsStored;
    int iterCap;
    int seedsRefined;  // escalation: seeds refined when fewer than seedNumber (0: all)
};

// Forward buffer row of a pair (megakernel layouts, K <= kMegaMaxK); must match the host.
inline int scratchRow(int T, int nChMax) { return max(32 * kMegaMaxK * max(nChMax, 1), ((T + 7) / 8) * 8); }

// Scratch layout of one pair (must match ScratchSizes in lolalign_metal.mm).
Ctx makeCtx(LmJob jb, constant LmArgs& A, device char* slot, threadgroup const short* subAA,
            threadgroup const short* m3, threadgroup float* stage, threadgroup int* lolAt, threadgroup int* lolPq,
            threadgroup const LmExConsts* exSeed, int lane) {
    Ctx c;
    constant LmParams& kp = A.kp;
    const int Q = jb.Q, T = jb.T, nSA = kp.numStartAnchors;
    c.lane = lane; c.Q = Q; c.T = T; c.sal = jb.sal;
    const long qo = A.qs.offset[jb.q], to = A.ts.offset[jb.t];
    c.qx = A.qs.x + qo; c.qy = A.qs.y + qo; c.qz = A.qs.z + qo; c.qaa = A.qs.aa + qo; c.qss = A.qs.ss + qo;
    c.tx = A.ts.x + to; c.ty = A.ts.y + to; c.tz = A.ts.z + to; c.taa = A.ts.aa + to; c.tss = A.ts.ss + to;
    c.subAA = subAA; c.m3 = m3; c.s0tab = A.s0; c.subMin = kp.subMin; c.m3Min = kp.m3Min; c.nm = kp.nm;
    c.seqTab = A.seqTab;
    c.glue = kp.glue;
    c.stage = stage; c.sAt = lolAt; c.sPq = lolPq;
    c.exSeed = exSeed;
    c.nCalls = 0; c.nFlagged = 0; c.flagsOr = 0u;
    c.stats = A.stats;
    const int L = max(Q, T);
    const int nChMax = (T + 32 * kMegaMaxK - 1) / (32 * kMegaMaxK);
    const int CpMax = scratchRow(T, nChMax);
    device float* f = (device float*)slot + jb.fOff;
    c.lol = f; f += (long)Q * T;
    if (kp.aliasProb) c.prob = c.lol;
    else { c.prob = f; f += (long)Q * T; }
    if (A.qs.dist != nullptr && A.ts.dist != nullptr) {
        c.dq = (device float*)(A.qs.dist + A.qs.doff[jb.q]);
        c.dt = (device float*)(A.ts.dist + A.ts.doff[jb.t]);
        c.selfQ = A.qs.self + 2 * (long)jb.q;
    } else if (kp.flyDist) {
        c.dq = nullptr; c.dt = nullptr;
        c.selfQ = nullptr;
    } else {
        c.dq = f; f += (long)Q * Q;
        c.dt = f; f += (long)T * T;
        c.selfQ = nullptr;
    }
    c.vec = f; f += L + 8;
    c.vec2 = f; f += L + 8;
    c.ascV = f; f += Q + 8;
    c.descV = f; f += Q + 8;
    f += 2 * (Q + 8);  // (cDq, cS of the CUDA layout)
    c.scores = f; f += nSA + 8;
    c.candP = f; f += kCandPerRow * Q + 8;
    c.rectP = f; f += min(Q, T) + 8;
    f += 6 * (3 * Q + 4) + 8;  // (paux: serial exact fallback)
    c.zbuf = f; f += 3 * (long)Q * ((T + 15) / 16) + 8;
    c.fwd = f; f += (long)Q * CpMax;
    c.bnd = (device float4*)(((ulong)f + 15) & ~(ulong)15);
    device int* ip = (device int*)slot + jb.iOff;
    c.fwdScale = ip; ip += (long)Q * 32 * max(nChMax, 1);
    c.ascJ = ip; ip += Q + 8;
    c.descJ = ip; ip += Q + 8;
    c.pairs = ip; ip += 2 * Q + 8;
    c.rects = ip; ip += 4 * (min(Q, T) + 2);
    ip += min(Q, T) + 8;  // (rectFlags)
    c.candCnt = ip; ip += Q + 8;
    c.candCol = ip; ip += kCandPerRow * Q + 8;
    c.contribAt = ip; ip += Q + 8;
    c.fq = ip; ip += L + 8;
    c.ft = ip; ip += L + 8;
    c.idx = ip; ip += nSA + 8;
    c.anchorLen = ip; ip += kp.nSlots + 8;
    c.newAnchorLen = ip; ip += kp.nSlots + 8;
    device char* bp = slot + jb.bOff;
    c.aqm = bp; bp += (long)kp.nSlots * Q;
    c.atm = bp;
    c.ldFwd = CpMax;
    c.ldScale = 32 * max(nChMax, 1);
    c.nChMax = max(nChMax, 1);
    return c;
}

// ------------------------------------------------------------------ phases (one simdgroup per pair)
void phaseSetup(thread Ctx& c, constant LmParams& kp, thread PairState& ps) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors;
    if (c.selfQ != nullptr) {
        if (lane == 0) { ps.qqLol = c.selfQ[0]; ps.qqDi = c.selfQ[1]; }
    } else {
        if (c.dq != nullptr)
            for (int k = lane; k < Q * Q; k += 32) {
                const int i = k / Q, j = k % Q;
                float d = 0.0f;
                if (i != j) {
                    const float d2 = caDist2(c.qx, c.qy, c.qz, min(i, j), max(i, j));
                    d = (d2 > 400.0f) ? 0.0f : sqrt(d2);
                }
                c.dq[k] = d;
            }
        if (c.dt != nullptr)
            for (int k = lane; k < T * T; k += 32) {
                const int i = k / T, j = k % T;
                c.dt[k] = (i == j) ? 0.0f : sqrt(caDist2(c.tx, c.ty, c.tz, min(i, j), max(i, j)));
            }
        SYNCW();
        for (int j = lane; j < Q; j += 32) {
            float v = 0.0f;
            for (int i = 0; i < Q; ++i)
                if (dqAt(c, i, j) > 0.0f) v = mlpScalar(v, 0.0f, seqDist(c, i - j));
            c.vec[j] = v;
        }
        SYNCW();
        if (lane == 0) {
            float qqLol = 0.0f, qqDi = 0.0f;
            for (int i = 0; i < Q; ++i) qqDi = qqDi + s0v(c, c.qaa[i], c.qss[i], c.qaa[i], c.qss[i]);
            for (int i = 0; i < Q; ++i) qqLol = qqLol + c.vec[i];
            ps.qqLol = qqLol; ps.qqDi = qqDi;
        }
    }
    for (int k = lane; k < kp.nSlots * Q; k += 32) c.aqm[k] = 0;
    for (int k = lane; k < kp.nSlots * T; k += 32) c.atm[k] = 0;
    if (lane == 0) {
        for (int s = 0; s < kp.nSlots; ++s) { c.anchorLen[s] = 0; c.newAnchorLen[s] = 0; }
        for (int s = 0; s < nSA; ++s) { c.idx[s] = s; c.scores[s] = 0.0f; }
    }
    SYNCW();
}

// seed forward-backward, candidate seeds, seed ranking; initialises the refinement state
void phaseSeed(thread Ctx& c, constant LmParams& kp, thread PairState& ps) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors, sal = c.sal;
    float seedMaxP = runSeedFwbw(c, makeConsts(kStartGo, kStartGe, kStartT), false, kStartT);
    // a flagged fast seed FwBw (maxP 0 is not a real result) is recomputed with the CPU scheme
    if (seedMaxP == 0.0f) seedMaxP = runSeedFwbw(c, makeConsts(kStartGo, kStartGe, kStartT), true, kStartT);
    rowSummaryRange(c, 0, Q);
    for (int sa = 0; sa < nSA; ++sa) {
        int X, Y;
        float maxScore;
        seedScan(c, sa % 2 == 0, seedMaxP, X, Y, maxScore);
        const int mn = min(X, Y);
        const int startRow = X - mn, startCol = Y - mn;
        const int diagLength = min(Q - startRow, T - startCol);
        for (int k = lane; k < diagLength; k += 32) {
            const int dr = startRow + k, dc = startCol + k;
            bool anchored = false;
            for (int s2 = 0; s2 < sa; ++s2) anchored |= abs(dr - c.fq[s2]) <= sal && dc - dr == c.ft[s2] - c.fq[s2];
            float acc = anchored ? 0.0f : s0qt(c, dr, dc);
            if (k == mn) acc = acc + 200.0f;
            for (int i = -sal; i < sal; ++i) {
                const int r = X + i, rt = Y + i;
                if (r < 0 || r >= Q || rt < 0 || rt >= T) continue;
                const float dqv = dqAt(c, r, startRow + k);
                if (dqv > 0.0f) {
                    const float dd = fabs(dqv - dtAt(c, rt, startCol + k));
                    acc = mlpScalar(acc, dd, seqDist(c, X + i - (startRow + k)));
                }
            }
            c.vec[k] = acc;
        }
        SYNCW();
        uint redo = 0;
        int segS = 0, segE = 0;
        if (lane == 0) {
            const float sc = c.dump != nullptr ? kadaneSeg(c.vec, diagLength, segS, segE) : kadane(c.vec, diagLength);
            c.scores[sa] = sc;
            int cnt = 0;
            for (int i = X - sal; i <= X + sal; ++i) {
                const int mi = Y + i - X;
                if (i < 0 || i >= Q || mi < 0 || mi >= T) continue;
                c.aqm[(long)sa * Q + i] = 2;
                c.atm[(long)sa * T + mi] = 2;
                const float pOld = c.prob[(long)i * T + mi], mx = c.ascV[i];
                if (mi >= sal && mi < T - sal && !(pOld < mx && 0.0f < mx)) redo |= 1u << (i - (X - sal));
                c.prob[(long)i * T + mi] = 0.0f;
                ++cnt;
            }
            c.newAnchorLen[sa] += cnt;
            c.anchorLen[sa] = c.newAnchorLen[sa];
            c.fq[sa] = X; c.ft[sa] = Y;
        }
        SYNCW();
        redo = shfl(redo, 0);
        if (c.dump != nullptr) {  // candidate features (seed ranking studies)
            segS = shfl(segS, 0); segE = shfl(segE, 0);
            float tmSum, tmNorm;
            seedSuperposition(c, startRow + segS, startCol + segS, segE - segS + 1, tmSum, tmNorm);
            if (lane == 0) {
                device float* f = c.dump + sa * kDumpFeat;
                f[0] = X; f[1] = Y; f[2] = c.scores[sa]; f[3] = maxScore; f[4] = (float)(segE - segS + 1);
                f[5] = tmSum; f[6] = tmNorm; f[7] = (float)diagLength;
            }
        }
        while (redo) {
            const int b = ffs1(redo) - 1;
            redo &= redo - 1;
            rowSummaryWarp(c, X - sal + b);
        }
        SYNCW();
    }
    if (lane == 0) {
        for (int k = 1; k < nSA; ++k) {
            const int v = c.idx[k];
            int m = k;
            while (m > 0 && c.scores[v] < c.scores[c.idx[m - 1]]) { c.idx[m] = c.idx[m - 1]; --m; }
            c.idx[m] = v;
        }
        if (c.dump != nullptr)
            for (int r = 0; r < nSA; ++r) c.dump[nSA * kDumpFeat + r] = (float)c.idx[nSA - 1 - r];
        ps.seedMaxP = seedMaxP;
        ps.si = 0;
        ps.slot = c.idx[nSA - 1 - max(kp.forceSeed, 0)];
        ps.iteration = 0;
        ps.addSeq = 0;
        ps.minLol = Q;
        ps.maxLol = 0;
        ps.status = kp.seedNumber > 0 ? kStPrepare : kStDone;
        ps.preScore = c.scores[c.idx[nSA - 1]] - 200.0f;
        if (ps.preScore < kp.preScoreMin) ps.status = kStDone;
        ps.temperature = kLolT;
        ps.iterCap = kp.maxIter;
    }
    if (shfl(ps.status, 0) != kStDone)
        for (int k = lane; k < Q * T; k += 32) c.lol[k] = 0.0f;
    SYNCW();
}

// LoL contributions of one batch of new anchors to the cells of a rectangle's contributing rows.
// FLY: distances computed on the fly (no distance table).
template <bool FLY>
void lolCells(thread const Ctx& c, int na, int c0, int W, int simdEnd, int nb) {
    // the context fields of the inner loop as locals (read once instead of through the reference)
    const int lane = c.lane, Q = c.Q, T = c.T;
    device const uint* contribMask = (device const uint*)c.candCol;
    device const int* contribAt = c.contribAt;
    device float* lol = c.lol;
    device const float* dq = c.dq;
    device const float* dt = c.dt;
    device const float* seqTab = c.seqTab;
    threadgroup const int* sPq = c.sPq;
    threadgroup const int* sAt = c.sAt;
    const int nCells = na * W;
    for (int e0 = lane; e0 < nCells; e0 += 64) {
        const int e1 = e0 + 32;
        const bool has1 = e1 < nCells;
        const int r0i = e0 / W, r1i = e1 / W;
        const int j0 = contribAt[r0i], l0 = c0 + (e0 - r0i * W);
        const int j1 = has1 ? contribAt[r1i] : j0, l1 = has1 ? c0 + (e1 - r1i * W) : l0;
        device float* p0 = lol + j0 * T + l0;
        device float* p1 = lol + j1 * T + l1;
        float acc0 = *p0, acc1 = has1 ? *p1 : 0.0f;
        const uint m0 = contribMask[r0i], m1 = has1 ? contribMask[r1i] : 0u;
        for (uint mm = m0 | m1; mm != 0u; mm &= mm - 1u) {
            const int k = int(ctz(mm));
            const int pq = sPq[k], bt = sAt[k];
            if ((m0 >> k) & 1u) {
                const float dq0 = FLY ? dqAt(c, pq, j0) : dq[pq * Q + j0];
                const int sdi = pq - j0;
                const float sd = sdi >= 0 ? seqTab[sdi] : -seqTab[-sdi];
                const float s0 = sd * cW1[0][0], s1 = sd * cW1[0][1], s2 = sd * cW1[0][2];
                const float d = fabs(dq0 - (FLY ? dtAt(c, bt, l0) : dt[bt * T + l0]));
                acc0 = l0 < simdEnd ? mlpSimdSk(acc0, d, s0, s1, s2) : mlpScalarSk(acc0, d, s0, s1, s2);
            }
            if ((m1 >> k) & 1u) {
                const float dq1 = FLY ? dqAt(c, pq, j1) : dq[pq * Q + j1];
                const int sdi = pq - j1;
                const float sd = sdi >= 0 ? seqTab[sdi] : -seqTab[-sdi];
                const float s0 = sd * cW1[0][0], s1 = sd * cW1[0][1], s2 = sd * cW1[0][2];
                const float d = fabs(dq1 - (FLY ? dtAt(c, bt, l1) : dt[bt * T + l1]));
                acc1 = l1 < simdEnd ? mlpSimdSk(acc1, d, s0, s1, s2) : mlpScalarSk(acc1, d, s0, s1, s2);
            }
        }
        if (m0) *p0 = acc0;
        if (m1) *p1 = acc1;
    }
    (void)nb;
}

// LoL update for the new anchors (status 2), status 2 -> 1, FwBw rectangles (bounded by maxLol).
void phasePrepare(thread Ctx& c, constant LmParams& kp, thread PairState& ps) {
    const int lane = c.lane, Q = c.Q, T = c.T;
    if (ps.status == kStRetry) return;
    const int slot = ps.slot;
    device char* aq = c.aqm + (long)slot * Q;
    device char* at = c.atm + (long)slot * T;
    int minLol = ps.minLol, maxLol = ps.maxLol;
    const int nNew = c.newAnchorLen[slot];
    int nPairs = 0;
    if (lane == 0) {
        if (ps.pairsStored) {
            for (int n = 0; n < 2 * nNew; ++n) c.pairs[n] = c.fq[n];
            nPairs = nNew;
        } else {
            int iq = 0, it = 0;
            while (nPairs < nNew) {
                while (iq < Q && aq[iq] != 2) ++iq;
                while (it < T && at[it] != 2) ++it;
                if (iq == Q || it == T) break;
                c.pairs[2 * nPairs] = iq++;
                c.pairs[2 * nPairs + 1] = it++;
                ++nPairs;
            }
        }
        ps.pairsStored = 0;
    }
    nPairs = shfl(nPairs, 0);
    SYNCW();
    if (nPairs > 0) {
        const int nRects = enumerateRects(c, aq, at, Q, 0);
        int mn = minLol, mx = maxLol;
        for (int b0 = 0; b0 < nPairs; b0 += kLolBatch) {
            const int nb = min(kLolBatch, nPairs - b0);
            SYNCW();
            for (int k = lane; k < nb; k += 32) {
                c.sPq[k] = c.pairs[2 * (b0 + k)];
                c.sAt[k] = c.pairs[2 * (b0 + k) + 1];
            }
            SYNCW();
            for (int r = 0; r < nRects; ++r) {
                const int r0 = c.rects[4 * r], r1 = c.rects[4 * r + 1];
                const int c0 = c.rects[4 * r + 2], c1 = c.rects[4 * r + 3];
                const int W = c1 - c0;
                const int simdEnd = c0 + (W / 8) * 8;
                // rows with a contributing anchor, compacted with their anchor bit masks
                device uint* contribMask = (device uint*)c.candCol;  // [Q], free here
                int na = 0;
                for (int jb = r0; jb < r1; jb += 32) {
                    const int j = jb + lane;
                    uint msk = 0u;
                    if (j < r1) {
                        if (c.dq != nullptr)
                            for (int k = 0; k < nb; ++k) msk |= (c.dq[(long)c.sPq[k] * Q + j] > 0.0f ? 1u : 0u) << k;
                        else
                            for (int k = 0; k < nb; ++k) msk |= (dqAt(c, c.sPq[k], j) > 0.0f ? 1u : 0u) << k;
                    }
                    const bool any = msk != 0u;
                    const uint bal = ballotU(any);
                    if (any) {
                        const int slotR = na + popcount(bal & ((1u << lane) - 1u));
                        c.contribAt[slotR] = j;
                        contribMask[slotR] = msk;
                        mn = min(mn, j); mx = max(mx, j + 1);
                    }
                    na += popcount(bal);
                }
                SYNCW();
                if (c.dq != nullptr) lolCells<false>(c, na, c0, W, simdEnd, nb);
                else lolCells<true>(c, na, c0, W, simdEnd, nb);
                SYNCW();
            }
        }
        minLol = simd_min(mn);
        maxLol = simd_max(mx);
        SYNCW();
    }
    for (int k = lane; k < Q; k += 32) if (aq[k] == 2) aq[k] = 1;
    for (int k = lane; k < T; k += 32) if (at[k] == 2) at[k] = 1;
    if (lane == 0) c.newAnchorLen[slot] = 0;
    SYNCW();
    const int nRects = enumerateRects(c, aq, at, maxLol, minLol);
    if (lane == 0) {
        ps.minLol = minLol; ps.maxLol = maxLol;
        ps.nRects = nRects;
        ps.temperature = kLolT;
        ps.maxPfloor = (ps.iteration == 0) ? 0.5f : kLolMinP;
    }
    SYNCW();
}

// Sequential FwBw over the rectangles with the CPU's restart rule. Returns maxP.
float phaseFwbwSequential(thread Ctx& c, constant LmParams& kp, thread PairState& ps) {
    const int lane = c.lane;
    float maxP = ps.maxPfloor;
    float temperature = kLolT;
    const int nRects = ps.nRects;
    for (int r = lane; r < nRects; r += 32) c.rectP[r] = 0.0f;
    for (int r = 0; r < nRects; ++r)
        for (int i = c.rects[4 * r] + lane; i < c.rects[4 * r + 1]; i += 32) c.candCnt[i] = 0;
    SYNCW();
    for (int r = 0; r < nRects; ++r) {
        const int r0 = c.rects[4 * r], r1 = c.rects[4 * r + 1];
        const int c0 = c.rects[4 * r + 2], c1 = c.rects[4 * r + 3];
        if (c.glue) {
            // a rectangle of zero rows admits no match (P = 0 is its result, not a failed FwBw)
            bool nz = false;
            for (int i = r0 + lane; i < r1 && !nz; i += 32) nz = c.lol[(long)i * c.T + c0] != 0.0f;
            if (!simd_any(nz)) continue;
        }
        const float rp = runFwbw(c, r0, r1, c0, c1, makeConsts(kLolGo, kLolGe, temperature), temperature, true);
        if (lane == 0) c.rectP[r] = rp;
        maxP = (maxP < rp) ? rp : maxP;
        if (rp == 0.0f) {
            if (temperature > 30.0f) { temperature = kLolT; break; }
            temperature += 2.0f;
            r = -1;  // restart from the first rectangle at the new temperature
        }
    }
    SYNCW();
    return maxP;
}

// Exclusive prefix counts of anchored rows / columns.
inline void anchorPrefix(thread const Ctx& c, device const char* a, int n, device int* out) {
    int base = 0;
    for (int b0 = 0; b0 < n; b0 += 32) {
        const int k = b0 + c.lane;
        const bool on = k < n && a[k] != 0;
        const uint bal = ballotU(on);
        if (k < n) out[k] = base + popcount(bal & ((1u << c.lane) - 1u));
        base += popcount(bal);
    }
}
inline void anchorRanks(thread const Ctx& c, device const char* aq, device const char* at, device int* rowRank,
                        device int* colRank) {
    anchorPrefix(c, aq, c.Q, rowRank);
    anchorPrefix(c, at, c.T, colRank);
    SYNCW();
}

inline bool orderedCand(thread const Ctx& c, bool rankCheck, device const int* rowRank, device const int* colRank,
                        int added, int i, int col) {
    if (!rankCheck) return true;
    int below = 0;
    for (int a = 0; a < added; ++a) below += c.fq[2 * a + 1] < col;
    return rowRank[i] + added == colRank[col] + below;
}

// Anchor selection from the refinement candidates (fast modes). Returns the number of new anchors.
int phaseSelect(thread Ctx& c, constant LmParams& kp, thread PairState& ps, float maxP) {
    const int lane = c.lane, Q = c.Q, T = c.T, slot = ps.slot;
    device char* aq = c.aqm + (long)slot * Q;
    device char* at = c.atm + (long)slot * T;
    const int nRects = ps.nRects;
    if (lane == 0) c.newAnchorLen[slot] = 0;
    // P > maxP - margin (double compare in the CPU) <=> P >= thrF: exact difference via TwoSum
    float thrF;
    {
        const float a = maxP, b = -kp.selMargin;
        const float s = a + b;
        const float bb = s - a;
        const float err = (a - (s - bb)) + (b - bb);
        thrF = err < 0.0f ? s : nextUp(s);
        if (isinf(maxP) || isnan(maxP)) thrF = maxP > 0.0f ? NAN : thrF;  // +inf: select nothing
    }
    int added = 0;
    device int* rowRank = c.ascJ;
    device int* colRank = (device int*)c.vec2;
    const bool rankCheck = kp.rankFix && nRects > 0 &&
                           (c.rects[4 * (nRects - 1) + 1] == ps.maxLol || c.rects[4 * (nRects - 1) + 3] == T);
    if (rankCheck) anchorRanks(c, aq, at, rowRank, colRank);
    if (lane == 0) {
        const int mode = (kp.selSwitch > 0 && ps.iteration < kp.selSwitch) ? 1 : kp.selMode;
        const float absThr = kp.selAbs > 0.0f ? kp.selAbs : ps.maxPfloor - kp.selMargin;
        for (int r = 0; r < nRects; ++r) {
            const float thrR = mode == 1 ? fmax(c.rectP[r], ps.maxPfloor) - kp.selMargin
                             : mode == 2 ? absThr
                             : mode == 3 ? fmax(absThr, kp.selStart - kp.selStep * (float)ps.iteration)
                             : thrF;
            for (int i = c.rects[4 * r]; i < c.rects[4 * r + 1]; ++i) {
                if (aq[i] != 0) continue;
                const int n = min(c.candCnt[i], kCandPerRow);
                int col0 = n > 0 ? c.candCol[i * kCandPerRow] : 0;
                int col1 = n > 1 ? c.candCol[i * kCandPerRow + 1] : 0;
                float p0 = n > 0 ? c.candP[i * kCandPerRow] : 0.0f;
                float p1 = n > 1 ? c.candP[i * kCandPerRow + 1] : 0.0f;
                if (n > 1 && col1 < col0) {
                    const int tc = col0; col0 = col1; col1 = tc;
                    const float tp = p0; p0 = p1; p1 = tp;
                }
                if (n > 0 && p0 >= thrR && at[col0] == 0 && orderedCand(c, rankCheck, rowRank, colRank, added, i, col0)) {
                    aq[i] = 2; at[col0] = 2; c.fq[2 * added] = i; c.fq[2 * added + 1] = col0; ++added;
                } else if (n > 1 && p1 >= thrR && at[col1] == 0 &&
                           orderedCand(c, rankCheck, rowRank, colRank, added, i, col1)) {
                    aq[i] = 2; at[col1] = 2; c.fq[2 * added] = i; c.fq[2 * added + 1] = col1; ++added;
                }
            }
        }
        c.anchorLen[slot] += added;
        c.newAnchorLen[slot] = added;
        ps.pairsStored = added > 0;
    }
    added = shfl(added, 0);
    SYNCW();
    return added;
}

// After the selection: next iteration, multi-domain extension (addSeq), next seed or done.
void phaseAdvance(thread Ctx& c, constant LmParams& kp, thread PairState& ps, int added) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors;
    bool seedDone = false;
    if (added == 0) {
        if (!ps.addSeq && kp.multiDomain == 1) {
            const int slot = ps.slot, si = ps.si;
            for (int k = lane; k < Q * T; k += 32) c.lol[k] = c.lol[k] + s0qt(c, k / T, k % T);
            const int ti = nSA - si - 1 - kp.seedNumber - max(kp.forceSeed, 0);
            if (ti >= 0) {
                const int tmp = c.idx[ti];
                device char* aq = c.aqm + (long)slot * Q;
                device char* at = c.atm + (long)slot * T;
                if (lane == 0) c.anchorLen[tmp] = c.anchorLen[slot];
                device char* aq2 = c.aqm + (long)tmp * Q;
                device char* at2 = c.atm + (long)tmp * T;
                for (int k = lane; k < Q; k += 32) aq2[k] = aq[k] != 0 ? 1 : 0;
                for (int k = lane; k < T; k += 32) at2[k] = at[k] != 0 ? 1 : 0;
            }
            SYNCW();
            if (lane == 0) { ps.addSeq = 1; ps.minLol = 0; ps.maxLol = Q; }
        } else {
            seedDone = true;
        }
    }
    if (!seedDone && ps.iteration + 1 >= ps.iterCap) seedDone = true;
    if (seedDone) {
        if (lane == 0) ps.pairsStored = 0;
        for (int k = lane; k < Q * T; k += 32) c.lol[k] = 0.0f;
        SYNCW();
        if (lane == 0) {
            ps.si += 1;
            if (ps.si < kp.seedNumber) {
                ps.slot = c.idx[nSA - ps.si - 1 - max(kp.forceSeed, 0)];
                ps.iteration = 0;
                ps.addSeq = 0;
                ps.status = kStPrepare;
                ps.iterCap = kp.maxIter;
            } else {
                ps.status = kStDone;
            }
        }
    } else if (lane == 0) {
        ps.iteration += 1;
        ps.status = kStPrepare;
    }
    SYNCW();
}

// Anchor rows / columns of a slot into c.fq / c.ft; returns the number of complete pairs.
int buildLists(thread const Ctx& c, int slot) {
    const int lane = c.lane, Q = c.Q, T = c.T;
    int nq = 0, nt = 0;
    for (int base = 0; base < Q; base += 32) {
        const int i = base + lane;
        const bool on = i < Q && c.aqm[(long)slot * Q + i] != 0;
        const uint b = ballotU(on);
        if (on) c.fq[nq + popcount(b & ((1u << lane) - 1u))] = i;
        nq += popcount(b);
    }
    for (int base = 0; base < T; base += 32) {
        const int j = base + lane;
        const bool on = j < T && c.atm[(long)slot * T + j] != 0;
        const uint b = ballotU(on);
        if (on) c.ft[nt + popcount(b & ((1u << lane) - 1u))] = j;
        nt += popcount(b);
    }
    SYNCW();
    const int A = c.anchorLen[slot];
    return min(A, min(nq, nt));
}

// Selection score of a slot (S0 + LoL over its anchor pairs), as in phaseFinal's first loop.
float slotTotal(thread const Ctx& c, int slot) {
    const int lane = c.lane;
    const int A = buildLists(c, slot);
    for (int k = lane; k < A; k += 32) c.vec[k] = s0v(c, c.qaa[c.fq[k]], c.qss[c.fq[k]], c.taa[c.ft[k]], c.tss[c.ft[k]]);
    SYNCW();
    for (int i = 0; i < A; ++i) {
        const int fi = c.fq[i], ti = c.ft[i];
        for (int j = lane; j < A; j += 32) {
            const float dqv = dqAt(c, fi, c.fq[j]);
            if (dqv > 0.0f) {
                const float dd = fabs(dqv - dtAt(c, ti, c.ft[j]));
                c.vec[j] = mlpScalar(c.vec[j], dd, seqDist(c, fi - c.fq[j]));
            }
        }
    }
    SYNCW();
    float total = 0.0f;
    if (lane == 0) for (int i = 0; i < A; ++i) total = total + c.vec[i];
    SYNCW();
    return shfl(total, 0);
}

// The eval finalizeRecord computes for a slot (lane 0's value is exact; used for the escalation test).
float slotEval(thread const Ctx& c, constant LmParams& kp, thread const PairState& ps, int slot) {
    const int lane = c.lane, Q = c.Q, T = c.T;
    const int A = buildLists(c, slot);
    for (int j = lane; j < A; j += 32) {
        float vs = 0.0f, v = 0.0f;
        const int fj = c.fq[j], tj = c.ft[j];
        for (int i = 0; i < A; ++i) {
            const float dqv = dqAt(c, c.fq[i], fj);
            if (dqv > 0.0f) {
                const float s = seqDist(c, c.fq[i] - fj);
                vs = mlpScalar(vs, 0.0f, s);
                v = mlpScalar(v, fabs(dqv - dtAt(c, c.ft[i], tj)), s);
            }
        }
        c.vec[j] = v;
        c.vec2[j] = vs;
    }
    SYNCW();
    float eval = NAN;
    if (lane == 0 && A > 0) {
        float maxAA3Di = 0.0f, norm = 0.0f, lolSum = 0.0f;
        for (int i = 0; i < A; ++i) maxAA3Di = maxAA3Di + s0v(c, c.qaa[c.fq[i]], c.qss[c.fq[i]], c.taa[c.ft[i]], c.tss[c.ft[i]]);
        for (int i = 0; i < A; ++i) {
            lolSum = lolSum + c.vec[i];
            if (c.vec2[i] != 0.0f) {
                const float r = c.vec[i] / c.vec2[i];
                norm = norm + (r == r ? r : 0.0f);
            }
        }
        float qq = ps.qqLol + 3.0f * ps.qqDi;
        if (kp.multiDomain == 0) qq = qq / pow((float)Q * (float)Q, 0.25f);
        eval = ((lolSum + 3.0f * maxAA3Di) * norm / (float)A) / qq;
        if (kp.multiDomain == 0) eval = eval / pow((float)Q * (float)T, 0.25f);
    }
    SYNCW();
    return shfl(eval, 0);
}

// Escalation: after the first seed, are the other seeds worth refining? The first seed's result is its
// slot (multi-domain: the better of the slot and its extension copy, as phaseFinal would pick).
bool escalateAfterFirstSeed(thread Ctx& c, constant LmParams& kp, thread PairState& ps) {
    const int nSA = kp.numStartAnchors;
    int best = c.idx[nSA - 1];
    if (kp.multiDomain && nSA - 1 - kp.seedNumber >= 0) {
        const int copy = c.idx[nSA - 1 - kp.seedNumber];
        if (slotTotal(c, copy) > slotTotal(c, best)) best = copy;
    }
    const float e = slotEval(c, kp, ps, best);
    return !(e < kp.escalateTheta);  // NaN (no anchors): escalate
}

// final selection over the refined (and multi-domain copy) slots, result partial sums
void phaseFinal(thread Ctx& c, constant LmParams& kp, thread PairState& ps, device LmOut* out,
                device ushort* ol) {
    const int lane = c.lane, nSA = kp.numStartAnchors;
    const int seedIter = kp.multiDomain ? 2 * kp.seedNumber : kp.seedNumber;
    float maxLolScore = kFltMin;  // std::numeric_limits<float>::min(), sic
    int maxLolIdx = 0;
    for (int si = 0; si < seedIter; ++si) {
        const int ix = nSA - si - 1 - max(kp.forceSeed, 0);
        if (ix < 0) break;
        // escalation stopped early: only the refined seeds (and their extension copies) compete
        if (ps.seedsRefined > 0 && si % kp.seedNumber >= ps.seedsRefined) continue;
        const int slot = c.idx[ix];
        const int A = buildLists(c, slot);
        for (int k = lane; k < A; k += 32) c.vec[k] = s0v(c, c.qaa[c.fq[k]], c.qss[c.fq[k]], c.taa[c.ft[k]], c.tss[c.ft[k]]);
        SYNCW();
        for (int i = 0; i < A; ++i) {
            const int fi = c.fq[i], ti = c.ft[i];
            for (int j = lane; j < A; j += 32) {
                const float dqv = dqAt(c, fi, c.fq[j]);
                if (dqv > 0.0f) {
                    const float dd = fabs(dqv - dtAt(c, ti, c.ft[j]));
                    c.vec[j] = mlpScalar(c.vec[j], dd, seqDist(c, fi - c.fq[j]));
                }
            }
        }
        SYNCW();
        if (lane == 0) {
            float total = 0.0f;
            for (int i = 0; i < A; ++i) total = total + c.vec[i];
            if (total > maxLolScore) { maxLolScore = total; maxLolIdx = slot; }
        }
        SYNCW();
    }
    maxLolIdx = shfl(maxLolIdx, 0);
    maxLolScore = shfl(maxLolScore, 0);

    const int A = buildLists(c, maxLolIdx);
    for (int j = lane; j < A; j += 32) {
        float vs = 0.0f, v = 0.0f;
        const int fj = c.fq[j], tj = c.ft[j];
        for (int i = 0; i < A; ++i) {
            const float dqv = dqAt(c, c.fq[i], fj);
            if (dqv > 0.0f) {
                const float s = seqDist(c, c.fq[i] - fj);
                vs = mlpScalar(vs, 0.0f, s);
                v = mlpScalar(v, fabs(dqv - dtAt(c, c.ft[i], tj)), s);
            }
        }
        c.vec[j] = v;
        c.vec2[j] = vs;
    }
    SYNCW();
    if (lane == 0) {
        float maxAA3Di = 0.0f;
        for (int i = 0; i < A; ++i) maxAA3Di = maxAA3Di + s0v(c, c.qaa[c.fq[i]], c.qss[c.fq[i]], c.taa[c.ft[i]], c.tss[c.ft[i]]);
        float norm = 0.0f, lolSum = 0.0f;
        for (int i = 0; i < A; ++i) {
            lolSum = lolSum + c.vec[i];
            if (c.vec2[i] != 0.0f) {
                const float r = c.vec[i] / c.vec2[i];
                norm = norm + (r == r ? r : 0.0f);
            }
        }
        LmOut o;
        o.qqLol = ps.qqLol; o.qqDi = ps.qqDi; o.maxLol = lolSum; o.maxAA3Di = maxAA3Di; o.normSelf = norm;
        o.preScore = ps.preScore;
        o.A = A; o.best = maxLolIdx;
        o.fwbwCalls = c.nCalls; o.fwbwFlagged = c.nFlagged; o.fwbwFlags = c.flagsOr;
        o.selScore = maxLolScore;
        *out = o;
    }
    for (int k = lane; k < A; k += 32) { ol[k] = (ushort)c.fq[k]; ol[A + k] = (ushort)c.ft[k]; }
    SYNCW();
}

// ------------------------------------------------------------------ kernels
kernel void lolalignKernel(constant LmArgs& A [[buffer(0)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sgid [[simdgroup_index_in_threadgroup]],
                           uint laneU [[thread_index_in_simdgroup]],
                           uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup short sSubAA[21 * 21];
    threadgroup short sM3[21 * 21];
    threadgroup float sStage[LM_WARPS][32];
    threadgroup int sLolAt[LM_WARPS][kLolBatch];
    threadgroup int sLolPq[LM_WARPS][kLolBatch];
    threadgroup LmExConsts sEx[1];
    for (uint k = tid; k < 21 * 21; k += 32 * LM_WARPS) { sSubAA[k] = A.subAA[k]; sM3[k] = A.m3[k]; }
    if (tid == 0) sEx[0] = A.kp.exSeed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int lane = int(laneU);
    constant LmParams& kp = A.kp;
    const ulong gsg = (ulong)tgid * LM_WARPS + sgid;  // scratch slot of this simdgroup
    device char* slot = A.pool + gsg * (ulong)A.slotBytes;
    for (;;) {
        int job = 0;
        if (lane == 0) job = atomic_fetch_add_explicit(A.counter, 1, memory_order_relaxed);
        job = shfl(job, 0);
        if (job >= A.nJobs) break;
        const LmJob jb = A.jobs[job];
        PairState ps = {};
        Ctx c = makeCtx(jb, A, slot, sSubAA, sM3, sStage[sgid], sLolAt[sgid], sLolPq[sgid], &sEx[0], lane);
        c.dump = A.seedDump != nullptr ? A.seedDump + (long)job * dumpStride(kp.numStartAnchors) : nullptr;
        phaseSetup(c, kp, ps);
        phaseSeed(c, kp, ps);
        ps.status = shfl(ps.status, 0);
        ps.slot = shfl(ps.slot, 0);
        ps.iterCap = shfl(ps.iterCap, 0);
        while (ps.status != kStDone) {
            phasePrepare(c, kp, ps);
            ps.nRects = shfl(ps.nRects, 0);
            ps.maxPfloor = shfl(ps.maxPfloor, 0);
            ps.minLol = shfl(ps.minLol, 0);
            ps.maxLol = shfl(ps.maxLol, 0);
            const float maxP = phaseFwbwSequential(c, kp, ps);
            const int added = phaseSelect(c, kp, ps, maxP);
            const int siBefore = ps.si;
            phaseAdvance(c, kp, ps, added);
            ps.status = shfl(ps.status, 0);
            ps.slot = shfl(ps.slot, 0);
            ps.si = shfl(ps.si, 0);
            if (kp.escalateTheta > 0.0f && siBefore == 0 && ps.si == 1 && ps.status != kStDone &&
                !escalateAfterFirstSeed(c, kp, ps)) {
                ps.status = kStDone;
                ps.seedsRefined = 1;
            }
            ps.iteration = shfl(ps.iteration, 0);
            ps.addSeq = shfl(ps.addSeq, 0);
            ps.iterCap = shfl(ps.iterCap, 0);
            ps.minLol = shfl(ps.minLol, 0);
            ps.maxLol = shfl(ps.maxLol, 0);
        }
        phaseFinal(c, kp, ps, A.outs + job, A.outLists + jb.outOff);
    }
}

// Distance matrix of every structure (cut: query form with the 20 A cutoff) and, for cut tables, the
// query self scores (qqLol, qqDi). One simdgroup per structure.
kernel void distCacheKernel(constant LmCacheArgs& A [[buffer(0)]],
                            uint laneU [[thread_index_in_simdgroup]],
                            uint gid [[thread_position_in_grid]],
                            uint gsize [[threads_per_grid]]) {
    const int lane = int(laneU);
    const int w0 = int(gid >> 5), nw = int(gsize >> 5);
    for (int q = w0; q < A.n; q += nw) {
        const int L = A.s.length[q];
        const long o = A.s.offset[q];
        device const float *x = A.s.x + o, *y = A.s.y + o, *z = A.s.z + o;
        device float* d = A.out + A.doff[q];
        for (int k = lane; k < L * L; k += 32) {
            const int i = k / L, j = k % L;
            float v = 0.0f;
            if (i != j) {
                const float d2 = caDist2(x, y, z, min(i, j), max(i, j));
                v = A.cut ? ((d2 > 400.0f) ? 0.0f : sqrt(d2)) : sqrt(d2);
            }
            d[k] = v;
        }
        SYNCW();
        if (A.self != nullptr) {
            float qqLol = 0.0f;
            for (int base = 0; base < L; base += 32) {
                const int j = base + lane;
                float v = 0.0f;
                if (j < L)
                    for (int i = 0; i < L; ++i)
                        if (d[(long)i * L + j] > 0.0f) {
                            const int sd = i - j;
                            v = mlpScalar(v, 0.0f, sd >= 0 ? A.seqTab[sd] : -A.seqTab[-sd]);
                        }
                for (int k = 0; k < 32 && base + k < L; ++k) qqLol = qqLol + shfl(v, k);
            }
            if (lane == 0) {
                device const uchar *aa = A.s.aa + o, *ss = A.s.ss + o;
                float qqDi = 0.0f;
                for (int i = 0; i < L; ++i) {
                    const int sub = A.subAA[aa[i] * 21 + aa[i]];
                    const int m = A.m3[ss[i] * 21 + ss[i]];
                    qqDi = qqDi + A.s0[(sub - A.subMin) * A.nm + (m - A.m3Min)];
                }
                A.self[2 * (long)q] = qqLol;
                A.self[2 * (long)q + 1] = qqDi;
            }
        }
        SYNCW();
    }
}
