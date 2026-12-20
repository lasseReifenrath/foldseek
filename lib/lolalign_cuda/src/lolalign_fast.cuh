// Dedicated slim Fast/Turbo megakernel (lolalignFastKernel) + flagged-seed fallback kernel
// (lolalignFallbackKernel) for server GPUs (sm_80 A100 / sm_90 H100/H200).
//
// Included by src/lolalign_kernel.cu inside `namespace { ... }` right after Alloc / bfInitKernel.
// Keeps --fast / --turbo completely separate from cpuexact (IEEE div.rn / sqrt.rn ABI calls),
// phaseMutual/diagFwbw, trace recording, and printf, shrinking code size, register pressure,
// local spills, and static shared memory (1 KB/block).
#pragma once

// Requires "lolcuda/fwbw_fast.cuh" included at namespace lolcuda scope by src/lolalign_kernel.cu.

// 1-kink collapsed LoL MLP constants (exact to 3.4e-14 vs. 3-unit ReLU MLP across |delta| <= 1e6).
constexpr float kA0p  =  6.975855872e-02f, kAsp  =  4.650396619e-01f, kBp  = -4.232273282e-01f;
constexpr float kWdp  =  3.535317041e-01f, kWc0p =  2.324115427e-01f, kWcsp = -4.737701082e-01f;
constexpr float kA0m  =  7.341921654e-02f, kAsm  = -4.736646065e-01f, kBm  = -4.178929861e-01f;
constexpr float kWdm  =  3.481973620e-01f, kWc0m =  2.287508849e-01f, kWcsm =  4.649341602e-01f;

__device__ __forceinline__ float mlpKinkScalar(float acc, float d, float sd, bool pos) {
    const float a = pos ? fmaf(kAsp, sd, kA0p) : fmaf(kAsm, sd, kA0m);
    const float wc = pos ? fmaf(kWcsp, sd, kWc0p) : fmaf(kWcsm, sd, kWc0m);
    const float b = pos ? kBp : kBm;
    const float wd = pos ? kWdp : kWdm;
    return fmaf(b, d, acc + a) + fmaxf(fmaf(wd, d, wc), 0.0f);
}

__device__ __forceinline__ float caDist2Fast(const float* x, const float* y, const float* z, int a, int b) {
    const float dx = x[a] - x[b];
    const float dy = y[a] - y[b];
    const float dz = z[a] - z[b];
    return fmaf(dz, dz, fmaf(dx, dx, dy * dy));
}

__device__ __forceinline__ float caDist2Coords(float x0, float y0, float z0, float x1, float y1, float z1) {
    const float dx = x0 - x1;
    const float dy = y0 - y1;
    const float dz = z0 - z1;
    return fmaf(dz, dz, fmaf(dx, dx, dy * dy));
}

// Fast sqrt with zero IEEE sqrt.rn ABI call (rsqrtf accurate to ~2 ULPs; 0 maps cleanly to 0).
__device__ __forceinline__ float fastSqrt(float d2) {
    return d2 > 0.0f ? d2 * rsqrtf(d2) : 0.0f;
}

// Compact context for lolalignFastKernel (~240 B vs. Ctx's 560 B).
struct FastCtx {
    int lane, Q, T, sal;
    const float *qx, *qy, *qz, *tx, *ty, *tz;
    const unsigned char *qaa, *qss, *taa, *tss;
    float *lol, *dq, *dt, *vec, *vec2, *fwd, *ascV, *descV, *scores, *candP, *rectP;
    float4* bnd;
    int *fwdScale, *ascJ, *descJ, *pairs, *rects, *contribAt, *fq, *ft, *idx, *anchorLen, *newAnchorLen;
    int *candCnt, *candCol;
    int *sAt, *sPq;
    signed char *aqm, *atm;
    int glue, nChMax;
    int* fwbwCalls;
    int* fwbwFlagged;
    unsigned* fwbwFlags;
    long long* cyclesFwbw;
    const float* seqTab;
    const float* selfQ;
    const float* s0Exp;
    const float* s0Raw;
};

__device__ __forceinline__ float seqDistFast(const FastCtx& c, int d) {
    return d >= 0 ? __ldg(&c.seqTab[d]) : -__ldg(&c.seqTab[-d]);
}

__device__ __forceinline__ float dqFast(const FastCtx& c, int i, int j) {
    if (c.dq != nullptr) return c.dq[i * c.Q + j];
    if (i == j) return 0.0f;
    const float d2 = caDist2Fast(c.qx, c.qy, c.qz, min(i, j), max(i, j));
    return d2 > 400.0f ? 0.0f : fastSqrt(d2);
}

__device__ __forceinline__ float dtFast(const FastCtx& c, int i, int j) {
    if (c.dt != nullptr) return c.dt[i * c.T + j];
    return i == j ? 0.0f : fastSqrt(caDist2Fast(c.tx, c.ty, c.tz, min(i, j), max(i, j)));
}

__device__ __forceinline__ float s0Fast(const FastCtx& c, int aq, int sq, int at, int st) {
    return __ldg(&c.s0Raw[(aq * 21 + sq) * kResCls + at * 21 + st]);
}

__device__ __forceinline__ float s0qtFast(const FastCtx& c, int i, int j) {
    return s0Fast(c, c.qaa[i], c.qss[i], c.taa[j], c.tss[j]);
}

// Scratch layout matching makeCtx / ScratchSizes, with explicit 16-byte alignment before c.fwd
// so float2 and __nv_bfloat162 accesses in fwbw_fast.cuh are always aligned.
__device__ FastCtx makeFastCtx(const JobDesc& jb, const DevSet& qs, const DevSet& ts, const KParams& kp,
                               int* sLolAt, int* sLolPq, const float* seqTab,
                               float* fpool, int* ipool, signed char* bpool, PairState& ps) {
    FastCtx c;
    const int Q = jb.Q, T = jb.T, nSA = kp.numStartAnchors;
    c.lane = threadIdx.x & 31;
    c.Q = Q; c.T = T; c.sal = jb.sal;
    const long long qo = qs.offset[jb.q], to = ts.offset[jb.t];
    c.qx = qs.x + qo; c.qy = qs.y + qo; c.qz = qs.z + qo; c.qaa = qs.aa + qo; c.qss = qs.ss + qo;
    c.tx = ts.x + to; c.ty = ts.y + to; c.tz = ts.z + to; c.taa = ts.aa + to; c.tss = ts.ss + to;
    c.s0Exp = kp.s0Exp; c.s0Raw = kp.s0Raw;
    c.seqTab = seqTab;
    c.glue = kp.glue;
    c.sAt = sLolAt; c.sPq = sLolPq;
    const int L = max(Q, T);
    const int nChMax = max(1, (T + 32 * kMegaMaxK - 1) / (32 * kMegaMaxK));
    const int CpMax = scratchRow(T, nChMax, kp.tightRows != 0);
    float* f = fpool + jb.fOff;
    c.lol = f; f += (size_t)Q * T;
    if (!kp.aliasProb) f += (size_t)Q * T;
    if (qs.dist != nullptr && ts.dist != nullptr) {
        c.dq = const_cast<float*>(qs.dist + qs.doff[jb.q]);
        c.dt = const_cast<float*>(ts.dist + ts.doff[jb.t]);
        c.selfQ = qs.self + 2 * (size_t)jb.q;
    } else if (qs.dist != nullptr) {
        c.dq = const_cast<float*>(qs.dist + qs.doff[jb.q]);
        c.dt = nullptr;
        c.selfQ = qs.self + 2 * (size_t)jb.q;
    } else if (kp.flyDist) {
        c.dq = nullptr; c.dt = nullptr;
        c.selfQ = qs.self != nullptr ? qs.self + 2 * (size_t)jb.q : nullptr;
    } else {
        c.dq = f; f += (size_t)Q * Q;
        c.dt = f; f += (size_t)T * T;
        c.selfQ = nullptr;
    }
    c.vec = f; f += L + 8;
    c.vec2 = f; f += L + 8;
    c.ascV = f; f += Q + 8;
    c.descV = f; f += Q + 8;
    f += Q + 8;  // cDq (unused)
    f += Q + 8;  // cS (unused)
    c.scores = f; f += nSA + 8;
    c.candP = f; f += kCandPerRow * Q + 8;
    c.rectP = f; f += min(Q, T) + 8;
    f += 6 * (3 * Q + 4) + 8;                    // paux (unused in fast kernel)
    f += 3 * (size_t)Q * ((T + 15) / 16) + 8;    // zbuf (unused in fast kernel)
    // 16-byte align c.fwd for float2 / __nv_bfloat162 stores/loads (slack is +8 before c.fwd, +4 before c.bnd).
    f = (float*)(((uintptr_t)f + 15) & ~(uintptr_t)15);
    c.fwd = f;
    f += fwdFloats(Q, T, CpMax, nChMax, kp.fwdBf16 && kp.tightRows);
    f = (float*)(((uintptr_t)f + 15) & ~(uintptr_t)15);
    c.bnd = (float4*)f;

    int* ip = ipool + jb.iOff;
    c.fwdScale = ip; ip += (size_t)Q * 32 * nChMax;
    c.ascJ = ip; ip += Q + 8;
    c.descJ = ip; ip += Q + 8;
    c.pairs = ip; ip += 2 * Q + 8;
    c.rects = ip; ip += 4 * (min(Q, T) + 2);
    ip += min(Q, T) + 8;  // rectFlags (unused)
    c.candCnt = ip; ip += Q + 8;
    c.candCol = ip; ip += kCandPerRow * Q + 8;
    c.contribAt = ip; ip += Q + 8;
    c.fq = ip; ip += L + 8;
    c.ft = ip; ip += L + 8;
    c.idx = ip; ip += nSA + 8;
    c.anchorLen = ip; ip += kp.nSlots + 8;
    c.newAnchorLen = ip; ip += kp.nSlots + 8;
    signed char* bp = bpool + jb.bOff;
    c.aqm = bp; bp += (size_t)kp.nSlots * Q;
    c.atm = bp;
    c.nChMax = nChMax;
    c.fwbwCalls = &ps.nCalls;
    c.fwbwFlagged = &ps.nFlagged;
    c.fwbwFlags = &ps.flagsOr;
    c.cyclesFwbw = &ps.cycFwbw;
    return c;
}

// ------------------------------------------------------------------ warp helpers (FastCtx)
__device__ void runEndsFast(int lane, const signed char* a, int n, int* re) {
    bool nextSt = false;
    int nextRe = n;
    for (int base = ((n - 1) / 32) * 32; base >= 0; base -= 32) {
        const int i = base + lane;
        const bool in = i < n;
        const bool st = in && a[i] != 0;
        bool nst = __shfl_down_sync(0xffffffffu, st, 1);
        bool nin = __shfl_down_sync(0xffffffffu, in, 1);
        if (lane == 31) { nst = nextSt; nin = base + 32 < n; }
        const bool boundary = in && (!nin || nst != st);
        const unsigned bm = __ballot_sync(0xffffffffu, boundary);
        const unsigned ge = bm & (0xffffffffu << lane);
        const int r = ge ? base + __ffs(ge) : nextRe;
        if (in) re[i] = r;
        nextSt = __shfl_sync(0xffffffffu, st, 0);
        nextRe = __shfl_sync(0xffffffffu, r, 0);
    }
    __syncwarp();
}

__device__ int enumerateRectsFast(const FastCtx& c, const signed char* aq, const signed char* at,
                                  int Qb, int start0, const int* reQ, const int* reT) {
    int n = 0;
    if (c.lane == 0) {
        int g0 = start0, g1 = 0, g2 = 0, g3 = 0;
        while (g1 < Qb && g3 < c.T) {
            if (reQ != nullptr) calcGapRuns(aq, at, reQ, reT, g0, g1, g2, g3, Qb, c.T);
            else calcGap(aq, at, g0, g1, g2, g3, Qb, c.T);
            if (g0 != -1) {
                c.rects[4 * n + 0] = g0; c.rects[4 * n + 1] = g1;
                c.rects[4 * n + 2] = g2; c.rects[4 * n + 3] = g3;
                ++n;
            } else {
                break;
            }
        }
    }
    n = __shfl_sync(0xffffffffu, n, 0);
    __syncwarp();
    return n;
}

__device__ void rowSummaryRangeFast(const FastCtx& c, int i0, int i1) {
    const int T = c.T, sal = c.sal, j1 = T - sal;
    for (int i = i0 + c.lane; i < i1; i += 32) {
        const float* row = c.lol + i * T;  // aliasProb: seed prob shares c.lol
        float m = -1.0f;
        int jl = -1;
        int j = sal;
        for (; j < j1 && (reinterpret_cast<uintptr_t>(row + j) & 15) != 0; ++j) rsFold(m, jl, rsElem(row[j], j));
        auto quad = [&](const float4& v, int jj) {
            rsFold(m, jl, rsMerge(rsMerge(rsElem(v.x, jj), rsElem(v.y, jj + 1)),
                                  rsMerge(rsElem(v.z, jj + 2), rsElem(v.w, jj + 3))));
        };
        for (; j + 16 <= j1; j += 16) {
            const float4* r4 = reinterpret_cast<const float4*>(row + j);
            const float4 v0 = r4[0], v1 = r4[1], v2 = r4[2], v3 = r4[3];
            quad(v0, j); quad(v1, j + 4); quad(v2, j + 8); quad(v3, j + 12);
        }
        for (; j + 4 <= j1; j += 4) quad(*reinterpret_cast<const float4*>(row + j), j);
        for (; j < j1; ++j) rsFold(m, jl, rsElem(row[j], j));
        c.ascV[i] = jl >= 0 ? m : -1.0f;
        c.ascJ[i] = jl;
    }
    __syncwarp();
}

__device__ void rowSummaryWarpFast(const FastCtx& c, int i) {
    const int T = c.T, sal = c.sal, lane = c.lane;
    const float* row = c.lol + i * T;
    float m = -1.0f;
    int jf = INT_MAX, jl = -1;
    for (int j = sal + lane; j < T - sal; j += 32) {
        const float p = row[j];
        if (p > m) { m = p; jf = j; jl = j; }
        else if (p == m) jl = j;
    }
    const float M = fkeyInv(__reduce_max_sync(0xffffffffu, fkey(m)));
    const bool top = m == M;
    const int J = __reduce_max_sync(0xffffffffu, top ? jl : -1);
    const int F = __reduce_min_sync(0xffffffffu, top ? jf : INT_MAX);
    const float v = __shfl_sync(0xffffffffu, m, F == INT_MAX ? 0 : (F - sal) & 31);
    if (lane == 0) {
        c.ascV[i] = J >= 0 ? (F == INT_MAX ? M : v) : -1.0f;
        c.ascJ[i] = J;
    }
}

__device__ void seedScanFast(const FastCtx& c, bool asc, float seedMaxP, int& X, int& Y, float& maxScore) {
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
        const unsigned brk = __ballot_sync(0xffffffffu, valid && v >= seedMaxP);
        const bool stop = run >= seedMaxP || brk != 0;
        const int lim = (run >= seedMaxP) ? 0 : (brk ? __ffs(brk) - 1 : 31);
        const bool act = valid && lane <= lim;
        const int mk = __reduce_max_sync(0xffffffffu, act ? fkey(v) : INT_MIN);
        if (__any_sync(0xffffffffu, act)) {
            const float M = fkeyInv(mk);
            if (asc ? (M >= run) : (M > run)) {
                const unsigned at = __ballot_sync(0xffffffffu, act && v == M);
                const int src = asc ? 31 - __clz(at) : __ffs(at) - 1;
                run = __shfl_sync(0xffffffffu, v, src);
                x = __shfl_sync(0xffffffffu, i, src);
                y = __shfl_sync(0xffffffffu, J, src);
            }
        }
        if (stop) break;
    }
    X = x; Y = y; maxScore = run;
}

__device__ void anchorRanksFast(const FastCtx& c, const signed char* aq, const signed char* at,
                                int* rowRank, int* colRank) {
    const int lane = c.lane;
    auto prefix = [&](const signed char* a, int n, int* out) {
        int base = 0;
        for (int b0 = 0; b0 < n; b0 += 32) {
            const int k = b0 + lane;
            const bool on = k < n && a[k] != 0;
            const unsigned bal = __ballot_sync(0xffffffffu, on);
            if (k < n) out[k] = base + __popc(bal & ((1u << lane) - 1));
            base += __popc(bal);
        }
    };
    prefix(aq, c.Q, rowRank);
    prefix(at, c.T, colRank);
    __syncwarp();
}

__device__ float seedOverlapFast(const FastCtx& c, const KParams& kp, int slot, int si) {
    const int Q = c.Q, T = c.T, nSA = kp.numStartAnchors;
    const signed char* aq = c.aqm + (size_t)slot * Q;
    const signed char* at = c.atm + (size_t)slot * T;
    int* partner = c.ascJ;
    float best = 0.0f;
    for (int e = 0; e < si; ++e) {
        const int es = c.idx[nSA - e - 1];
        const signed char* eq = c.aqm + (size_t)es * Q;
        const signed char* et = c.atm + (size_t)es * T;
        int it = 0;
        for (int i = 0; i < Q; ++i) {
            partner[i] = -1;
            if (eq[i] == 0) continue;
            while (it < T && et[it] == 0) ++it;
            if (it < T) partner[i] = it++;
        }
        int n = 0, hit = 0, jt = 0;
        for (int i = 0; i < Q; ++i) {
            if (aq[i] != 2) continue;
            while (jt < T && at[jt] != 2) ++jt;
            if (jt >= T) break;
            ++n;
            hit += partner[i] == jt;
            ++jt;
        }
        if (n > 0) best = fmaxf(best, (float)hit / n);
    }
    return best;
}

// ------------------------------------------------------------------ phases (FastCtx)
__device__ void phaseSetupFast(FastCtx& c, const KParams& kp, PairState& ps) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors;
    if (c.selfQ != nullptr) {
        if (lane == 0) { ps.qqLol = c.selfQ[0]; ps.qqDi = c.selfQ[1]; }
    } else {
        if (c.dq != nullptr) {
            for (int k = lane; k < Q * Q; k += 32) {
                const int i = k / Q, j = k % Q;
                float d = 0.0f;
                if (i != j) {
                    const float d2 = caDist2Fast(c.qx, c.qy, c.qz, min(i, j), max(i, j));
                    d = d2 > 400.0f ? 0.0f : fastSqrt(d2);
                }
                c.dq[k] = d;
            }
        }
        if (c.dt != nullptr) {
            for (int k = lane; k < T * T; k += 32) {
                const int i = k / T, j = k % T;
                c.dt[k] = i == j ? 0.0f : fastSqrt(caDist2Fast(c.tx, c.ty, c.tz, min(i, j), max(i, j)));
            }
        }
        for (int j = lane; j < Q; j += 32) {
            float v = 0.0f;
            for (int i = 0; i < Q; ++i) {
                if (dqFast(c, i, j) > 0.0f) v = mlpKinkScalar(v, 0.0f, seqDistFast(c, i - j), i >= j);
            }
            c.vec[j] = v;
        }
        __syncwarp();
        if (lane == 0) {
            float qqLol = 0.0f, qqDi = 0.0f;
            for (int i = 0; i < Q; ++i) qqDi += s0Fast(c, c.qaa[i], c.qss[i], c.qaa[i], c.qss[i]);
            for (int i = 0; i < Q; ++i) qqLol += c.vec[i];
            ps.qqLol = qqLol; ps.qqDi = qqDi;
        }
    }
    for (int k = lane; k < kp.nSlots * Q; k += 32) c.aqm[k] = 0;
    for (int k = lane; k < kp.nSlots * T; k += 32) c.atm[k] = 0;
    if (lane == 0) {
        for (int s = 0; s < kp.nSlots; ++s) { c.anchorLen[s] = 0; c.newAnchorLen[s] = 0; }
        for (int s = 0; s < nSA; ++s) { c.idx[s] = s; c.scores[s] = 0.0f; }
    }
    __syncwarp();
}

// Returns false if the seed FwBw flagged (maxP == 0): caller pushes job to lolalignFallbackKernel.
template <class FT>
__device__ bool phaseSeedFast(FastCtx& c, const KParams& kp, PairState& ps) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors, sal = c.sal;
    const FastFwBwArgs fwa{true, false, 0, 0, T, nullptr, c.lol, c.s0Exp,
                           c.qaa, c.qss, c.taa, c.tss, nullptr, nullptr, nullptr};
#if LOL_TIMED
    const long long fw0 = clock64();
#endif
    unsigned fl = 0u;
    const float seedMaxP = fwbwFastWarp<FT>(fwa, Q, T, makeFastConsts(kStartGo, kStartGe, kStartT),
                                            c.fwd, c.fwdScale, c.bnd, kp.fastFallbackOnly != 0, &fl);
#if LOL_TIMED
    if (lane == 0) *c.cyclesFwbw += clock64() - fw0;
#endif
    if (lane == 0) {
        ++*c.fwbwCalls;
        if (fl) { ++*c.fwbwFlagged; *c.fwbwFlags |= fl; }
    }
    if (seedMaxP == 0.0f) return false;

    rowSummaryRangeFast(c, 0, Q);
    for (int sa = 0; sa < nSA; ++sa) {
        int X, Y;
        float maxScore;
        seedScanFast(c, sa % 2 == 0, seedMaxP, X, Y, maxScore);
        const int mn = min(X, Y);
        const int startRow = X - mn, startCol = Y - mn;
        const int diagLength = min(Q - startRow, T - startCol);
        for (int k = lane; k < diagLength; k += 32) {
            const int dr = startRow + k, dc = startCol + k;
            bool anchored = false;
            for (int s2 = 0; s2 < sa; ++s2)
                anchored |= abs(dr - c.fq[s2]) <= sal && dc - dr == c.ft[s2] - c.fq[s2];
            float acc = anchored ? 0.0f : s0qtFast(c, dr, dc);
            if (k == mn) acc += 200.0f;
            for (int i = -sal; i < sal; ++i) {
                const int r = X + i, rt = Y + i;
                if (r < 0 || r >= Q || rt < 0 || rt >= T) continue;
                const float dqv = dqFast(c, r, dr);
                if (dqv > 0.0f) {
                    const float dd = fabsf(dqv - dtFast(c, rt, dc));
                    acc = mlpKinkScalar(acc, dd, seqDistFast(c, r - dr), r >= dr);
                }
            }
            c.vec[k] = acc;
        }
        __syncwarp();
        unsigned redo = 0u;
        if (lane == 0) {
            const float sc = kadane(c.vec, diagLength);
            c.scores[sa] = sc;
            int cnt = 0;
            for (int i = X - sal; i <= X + sal; ++i) {
                const int mi = Y + i - X;
                if (i < 0 || i >= Q || mi < 0 || mi >= T) continue;
                c.aqm[(size_t)sa * Q + i] = 2;
                c.atm[(size_t)sa * T + mi] = 2;
                const float pOld = c.lol[i * T + mi], mx = c.ascV[i];
                if (mi >= sal && mi < T - sal && !(pOld < mx && 0.0f < mx)) redo |= 1u << (i - (X - sal));
                c.lol[i * T + mi] = 0.0f;
                ++cnt;
            }
            c.newAnchorLen[sa] += cnt;
            c.anchorLen[sa] = c.newAnchorLen[sa];
            c.fq[sa] = X; c.ft[sa] = Y;
        }
        __syncwarp();
        redo = __shfl_sync(0xffffffffu, redo, 0);
        while (redo) {
            const int b = __ffs(redo) - 1;
            redo &= redo - 1;
            rowSummaryWarpFast(c, X - sal + b);
        }
        __syncwarp();
    }
    if (lane == 0) {
        for (int k = 1; k < nSA; ++k) {
            const int v = c.idx[k];
            int m = k;
            while (m > 0 && c.scores[v] < c.scores[c.idx[m - 1]]) { c.idx[m] = c.idx[m - 1]; --m; }
            c.idx[m] = v;
        }
        ps.seedMaxP = seedMaxP;
        ps.si = 0;
        ps.slot = c.idx[nSA - 1];
        ps.iteration = 0;
        ps.addSeq = 0;
        ps.minLol = Q;
        ps.maxLol = 0;
        ps.status = kp.seedNumber > 0 ? kStPrepare : kStDone;
        ps.preScore = c.scores[c.idx[nSA - 1]] - 200.0f;
        if (ps.preScore < kp.preScoreMin) ps.status = kStDone;
        ps.nSeeds = (ps.preScore < kp.gradedMin) ? min(1, kp.seedNumber) : kp.seedNumber;
        ps.temperature = kLolT;
        ps.bLeft = 0;
        ps.iterCap = kp.maxIter;
    }
    if (__shfl_sync(0xffffffffu, ps.status, 0) != kStDone) {
        for (int k = lane; k < Q * T; k += 32) c.lol[k] = 0.0f;
    }
    __syncwarp();
    return true;
}

// Row-wise, division-free LoL update with hoisted (anchor, row) dq + 1-kink MLP constants.
__device__ void phasePrepareFast(FastCtx& c, const KParams& kp, PairState& ps) {
    const int lane = c.lane, Q = c.Q, T = c.T;
    if (ps.status == kStRetry) return;
    const int slot = ps.slot;
    signed char* aq = c.aqm + (size_t)slot * Q;
    signed char* at = c.atm + (size_t)slot * T;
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
    nPairs = __shfl_sync(0xffffffffu, nPairs, 0);
    __syncwarp();
    int* reQ = c.descJ;
    int* reT = reinterpret_cast<int*>(c.vec);
    if (kp.runWalk) { runEndsFast(lane, aq, Q, reQ); runEndsFast(lane, at, T, reT); }
    else { reQ = nullptr; reT = nullptr; }

    if (nPairs > 0) {
        const int nRects = enumerateRectsFast(c, aq, at, Q, 0, reQ, reT);
        int* sPq = c.sPq;
        int* sAt = c.sAt;
        int mn = minLol, mx = maxLol;
        unsigned* contribMask = reinterpret_cast<unsigned*>(c.candCol);
        unsigned* colMask = reinterpret_cast<unsigned*>(c.vec2);
        const bool qfly = c.dq == nullptr;
        const bool hasTCut = kp.tCut > 0.0f;

        for (int b0 = 0; b0 < nPairs; b0 += kLolBatch) {
            const int nb = min(kLolBatch, nPairs - b0);
            __syncwarp();
            if (lane < nb) {
                sPq[lane] = c.pairs[2 * (b0 + lane)];
                sAt[lane] = c.pairs[2 * (b0 + lane) + 1];
            }
            __syncwarp();
            const int aPq = lane < nb ? sPq[lane] : 0;
            const int aBt = lane < nb ? sAt[lane] : 0;
            const float aQx = (qfly && lane < nb) ? c.qx[aPq] : 0.0f;
            const float aQy = (qfly && lane < nb) ? c.qy[aPq] : 0.0f;
            const float aQz = (qfly && lane < nb) ? c.qz[aPq] : 0.0f;
            const float aTx = (c.dt == nullptr && lane < nb) ? c.tx[aBt] : 0.0f;
            const float aTy = (c.dt == nullptr && lane < nb) ? c.ty[aBt] : 0.0f;
            const float aTz = (c.dt == nullptr && lane < nb) ? c.tz[aBt] : 0.0f;

            for (int r = 0; r < nRects; ++r) {
                const int r0 = c.rects[4 * r], r1 = c.rects[4 * r + 1];
                const int c0 = c.rects[4 * r + 2], c1 = c.rects[4 * r + 3];
                const int W = c1 - c0;
                int na = 0;
                for (int jb = r0; jb < r1; jb += 32) {
                    const int j = jb + lane;
                    unsigned msk = 0u;
                    if (j < r1) {
                        if (!qfly) {
                            for (int k = 0; k < nb; ++k) msk |= (c.dq[sPq[k] * Q + j] > 0.0f ? 1u : 0u) << k;
                        } else {
                            const float qxj = c.qx[j], qyj = c.qy[j], qzj = c.qz[j];
                            for (int k = 0; k < nb; ++k) {
                                const int pk = sPq[k];
                                if (pk == j) continue;
                                const float d2 = caDist2Coords(c.qx[pk], c.qy[pk], c.qz[pk], qxj, qyj, qzj);
                                msk |= (d2 <= 400.0f && d2 > 0.0f ? 1u : 0u) << k;
                            }
                        }
                    }
                    const bool any = msk != 0u;
                    const unsigned bal = __ballot_sync(0xffffffffu, any);
                    if (any) {
                        const int slotR = na + __popc(bal & ((1u << lane) - 1));
                        c.contribAt[slotR] = j;
                        contribMask[slotR] = msk;
                        mn = min(mn, j);
                        mx = max(mx, j + 1);
                    }
                    na += __popc(bal);
                }
                if (hasTCut) {
                    for (int l = c0 + lane; l < c1; l += 32) {
                        unsigned msk = 0u;
                        for (int k = 0; k < nb; ++k) msk |= (dtFast(c, sAt[k], l) <= kp.tCut ? 1u : 0u) << k;
                        colMask[l] = msk;
                    }
                }
                __syncwarp();
                if (na == 0) continue;

                // Two compiled variants (target distances on the fly vs. table); plain conditional
                // (never `if constexpr ... else` inside a generic device lambda, NOTES 45).
                auto updateRect = [&](auto tflyTag) {
                    constexpr bool TFLY = decltype(tflyTag)::value;
                    if (W > 32) {
                        // Wide rectangles (~75%+ of work): row-wise, hoist per-anchor dq + 1-kink
                        // constants into warp registers, coalesce 2 cols/lane, load tx/ty/tz once.
                        for (int ri = 0; ri < na; ++ri) {
                            const int j = c.contribAt[ri];
                            const unsigned msk = contribMask[ri];
                            const bool active = ((msk >> lane) & 1u) != 0u;
                            float rDq = 0.0f, rA = 0.0f, rWc = 0.0f, rB = 0.0f, rWd = 0.0f;
                            if (active) {
                                rDq = qfly ? fastSqrt(caDist2Coords(aQx, aQy, aQz, c.qx[j], c.qy[j], c.qz[j]))
                                           : c.dq[aPq * Q + j];
                                const float sd = seqDistFast(c, aPq - j);
                                const bool pos = aPq >= j;
                                rA = pos ? fmaf(kAsp, sd, kA0p) : fmaf(kAsm, sd, kA0m);
                                rWc = pos ? fmaf(kWcsp, sd, kWc0p) : fmaf(kWcsm, sd, kWc0m);
                                rB = pos ? kBp : kBm;
                                rWd = pos ? kWdp : kWdm;
                            }
                            float sumA = 0.0f;
                            if (!hasTCut) {
                                sumA = rA;
#pragma unroll
                                for (int o = 16; o > 0; o >>= 1) sumA += __shfl_xor_sync(0xffffffffu, sumA, o);
                            }
                            float* rowPtr = c.lol + j * T;
                            // Warp-uniform loop bound so all 32 lanes stay converged at __shfl_sync inside.
                            for (int lb = c0; lb < c1; lb += 64) {
                                const int l0 = lb + lane;
                                const int l1 = l0 + 32;
                                const bool has0 = l0 < c1;
                                const bool has1 = l1 < c1;
                                float acc0 = has0 ? (rowPtr[l0] + sumA) : 0.0f;
                                float acc1 = has1 ? (rowPtr[l1] + sumA) : 0.0f;
                                const unsigned cm0 = (hasTCut && has0) ? colMask[l0] : (has0 ? msk : 0u);
                                const unsigned cm1 = (hasTCut && has1) ? colMask[l1] : (has1 ? msk : 0u);
                                const float tx0 = (TFLY && has0) ? c.tx[l0] : 0.0f;
                                const float ty0 = (TFLY && has0) ? c.ty[l0] : 0.0f;
                                const float tz0 = (TFLY && has0) ? c.tz[l0] : 0.0f;
                                const float tx1 = (TFLY && has1) ? c.tx[l1] : 0.0f;
                                const float ty1 = (TFLY && has1) ? c.ty[l1] : 0.0f;
                                const float tz1 = (TFLY && has1) ? c.tz[l1] : 0.0f;
                                for (unsigned mm = msk; mm != 0u; mm &= mm - 1u) {
                                    const int k = __ffs(mm) - 1;
                                    const float dqk = __shfl_sync(0xffffffffu, rDq, k);
                                    const float wck = __shfl_sync(0xffffffffu, rWc, k);
                                    const float bk  = __shfl_sync(0xffffffffu, rB, k);
                                    const float wdk = __shfl_sync(0xffffffffu, rWd, k);
                                    const float rAk = hasTCut ? __shfl_sync(0xffffffffu, rA, k) : 0.0f;
                                    const float ax  = TFLY ? __shfl_sync(0xffffffffu, aTx, k) : 0.0f;
                                    const float ay  = TFLY ? __shfl_sync(0xffffffffu, aTy, k) : 0.0f;
                                    const float az  = TFLY ? __shfl_sync(0xffffffffu, aTz, k) : 0.0f;
                                    const int bt    = TFLY ? 0 : __shfl_sync(0xffffffffu, aBt, k);
                                    const float* dtRow = TFLY ? nullptr : c.dt + bt * T;
                                    if (has0 && (!hasTCut || ((cm0 >> k) & 1u))) {
                                        const float dt0 = TFLY ? fastSqrt(caDist2Coords(ax, ay, az, tx0, ty0, tz0)) : dtRow[l0];
                                        const float d0 = fabsf(dqk - dt0);
                                        acc0 = fmaf(bk, d0, acc0 + rAk) + fmaxf(fmaf(wdk, d0, wck), 0.0f);
                                    }
                                    if (has1 && (!hasTCut || ((cm1 >> k) & 1u))) {
                                        const float dt1 = TFLY ? fastSqrt(caDist2Coords(ax, ay, az, tx1, ty1, tz1)) : dtRow[l1];
                                        const float d1 = fabsf(dqk - dt1);
                                        acc1 = fmaf(bk, d1, acc1 + rAk) + fmaxf(fmaf(wdk, d1, wck), 0.0f);
                                    }
                                }
                                if (has0) rowPtr[l0] = acc0;
                                if (has1) rowPtr[l1] = acc1;
                            }
                        }
                    } else {
                        // Narrow rectangles (W <= 32): incremental (ri, col) with zero integer division.
                        const int nCells = na * W;
                        if (lane < nCells) {
                            const int stride = 32;
                            const int stepR = stride / W;
                            const int stepC = stride % W;
                            int ri = lane / W;
                            int col = lane % W;
                            for (int e = lane; e < nCells; e += stride) {
                                const int j = c.contribAt[ri];
                                const int l = c0 + col;
                                unsigned m = contribMask[ri];
                                if (hasTCut) m &= colMask[l];
                                float* p = c.lol + j * T + l;
                                float acc = *p;
                                const float txl = TFLY ? c.tx[l] : 0.0f;
                                const float tyl = TFLY ? c.ty[l] : 0.0f;
                                const float tzl = TFLY ? c.tz[l] : 0.0f;
                                for (unsigned mm = m; mm != 0u; mm &= mm - 1u) {
                                    const int k = __ffs(mm) - 1;
                                    const int pq = sPq[k], bt = sAt[k];
                                    const float dqv = qfly ? dqFast(c, pq, j) : c.dq[pq * Q + j];
                                    const float dtv = TFLY ? fastSqrt(caDist2Coords(c.tx[bt], c.ty[bt], c.tz[bt], txl, tyl, tzl))
                                                           : c.dt[bt * T + l];
                                    acc = mlpKinkScalar(acc, fabsf(dqv - dtv), seqDistFast(c, pq - j), pq >= j);
                                }
                                if (m) *p = acc;
                                ri += stepR;
                                col += stepC;
                                if (col >= W) { col -= W; ++ri; }
                            }
                        }
                    }
                };
                if (c.dt == nullptr) updateRect(std::true_type{});
                else updateRect(std::false_type{});
                __syncwarp();
            }
        }
        minLol = __reduce_min_sync(0xffffffffu, mn);
        maxLol = __reduce_max_sync(0xffffffffu, mx);
        __syncwarp();
    }
    for (int k = lane; k < Q; k += 32) if (aq[k] == 2) aq[k] = 1;
    for (int k = lane; k < T; k += 32) if (at[k] == 2) at[k] = 1;
    if (lane == 0) c.newAnchorLen[slot] = 0;
    __syncwarp();
    const int nRects = enumerateRectsFast(c, aq, at, maxLol, minLol, reQ, reT);
    if (lane == 0) {
        ps.minLol = minLol; ps.maxLol = maxLol;
        ps.nRects = nRects;
        ps.temperature = kLolT;
        ps.maxPfloor = (ps.iteration == 0) ? 0.5f : kLolMinP;
    }
    __syncwarp();
}

template <class FT>
__device__ float phaseFwbwFast(FastCtx& c, const KParams& kp, PairState& ps) {
    const int lane = c.lane;
    float maxP = ps.maxPfloor;
    float temperature = kLolT;
    const int nRects = ps.nRects;
    for (int r = lane; r < nRects; r += 32) c.rectP[r] = 0.0f;
    for (int r = 0; r < nRects; ++r)
        for (int i = c.rects[4 * r] + lane; i < c.rects[4 * r + 1]; i += 32) c.candCnt[i] = 0;
    __syncwarp();
    for (int r = 0; r < nRects; ++r) {
        const int r0 = c.rects[4 * r], r1 = c.rects[4 * r + 1];
        const int c0 = c.rects[4 * r + 2], c1 = c.rects[4 * r + 3];
        if (c.glue) {
            bool nz = false;
            for (int i = r0 + lane; i < r1 && !nz; i += 32) nz = c.lol[i * c.T + c0] != 0.0f;
            if (!__any_sync(0xffffffffu, nz)) continue;
        }
        const FastFwBwArgs fwa{false, c.glue != 0, r0, c0, c.T, c.lol, nullptr, nullptr,
                               nullptr, nullptr, nullptr, nullptr, c.candCnt, c.candCol, c.candP};
#if LOL_TIMED
        const long long fw0 = clock64();
#endif
        unsigned fl = 0u;
        const float rp = fwbwFastWarp<FT>(fwa, r1 - r0, c1 - c0, makeFastConsts(kLolGo, kLolGe, temperature),
                                          c.fwd, c.fwdScale, c.bnd, kp.fastFallbackOnly != 0, &fl);
#if LOL_TIMED
        if (lane == 0) *c.cyclesFwbw += clock64() - fw0;
#endif
        if (lane == 0) {
            ++*c.fwbwCalls;
            if (fl) { ++*c.fwbwFlagged; *c.fwbwFlags |= fl; }
            c.rectP[r] = rp;
        }
        __syncwarp();
        maxP = (maxP < rp) ? rp : maxP;
        if (rp == 0.0f) {
            if (temperature > 30.0f) { temperature = kLolT; break; }
            temperature += 2.0f;
            r = -1;
        }
    }
    return maxP;
}

__device__ int phaseSelectFast(FastCtx& c, const KParams& kp, PairState& ps, float maxP) {
    const int lane = c.lane, Q = c.Q, T = c.T, slot = ps.slot;
    signed char* aq = c.aqm + (size_t)slot * Q;
    signed char* at = c.atm + (size_t)slot * T;
    const int nRects = ps.nRects;
    if (lane == 0) c.newAnchorLen[slot] = 0;
    const double thr = (double)maxP - (double)kp.selMargin;
    float thrF = (float)thr;
    if ((double)thrF <= thr) thrF = nextafterf(thrF, INFINITY);
    if (thr == (double)INFINITY) thrF = __int_as_float(0x7fc00000);
    int added = 0;
    int* rowRank = c.ascJ;
    int* colRank = reinterpret_cast<int*>(c.vec2);
    const bool rankCheck = kp.rankFix && nRects > 0 &&
                           (c.rects[4 * (nRects - 1) + 1] == ps.maxLol || c.rects[4 * (nRects - 1) + 3] == T);
    if (rankCheck) anchorRanksFast(c, aq, at, rowRank, colRank);
    const int mode = (kp.selSwitch > 0 && ps.iteration < kp.selSwitch) ? 1 : kp.selMode;
    const float absThr = kp.selAbs > 0.0f ? kp.selAbs : ps.maxPfloor - kp.selMargin;
    auto thrOf = [&](int r) {
        return mode == 1 ? fmaxf(c.rectP[r], ps.maxPfloor) - kp.selMargin
             : mode == 2 ? absThr
             : mode == 3 ? fmaxf(absThr, kp.selStart - kp.selStep * (float)ps.iteration)
             : thrF;
    };
    bool done = false;
    bool par = kp.parSelect != 0;
    for (int r = lane; r < nRects && par; r += 32) par = thrOf(r) > 0.51f;
    par = __all_sync(0xffffffffu, par);
    if (par) {
        int n = 0;
        for (int r = 0; r < nRects; ++r) {
            const float thrR = thrOf(r);
            for (int b0 = c.rects[4 * r]; b0 < c.rects[4 * r + 1]; b0 += 32) {
                const int i = b0 + lane;
                int pick = -1;
                if (i < c.rects[4 * r + 1] && aq[i] == 0) {
                    const int nc = min(c.candCnt[i], kCandPerRow);
                    for (int k = 0; k < nc; ++k) {
                        const int col = c.candCol[i * kCandPerRow + k];
                        if (c.candP[i * kCandPerRow + k] >= thrR && at[col] == 0 &&
                            (!rankCheck || rowRank[i] == colRank[col])) { pick = col; break; }
                    }
                }
                const unsigned bal = __ballot_sync(0xffffffffu, pick >= 0);
                if (pick >= 0) {
                    const int k = n + __popc(bal & ((1u << lane) - 1));
                    c.fq[2 * k] = i; c.fq[2 * k + 1] = pick;
                }
                n += __popc(bal);
            }
        }
        __syncwarp();
        bool ok = true;
        for (int k = lane; k + 1 < n; k += 32) ok = ok && c.fq[2 * k + 1] < c.fq[2 * k + 3];
        if (__all_sync(0xffffffffu, ok)) {
            for (int k = lane; k < n; k += 32) { aq[c.fq[2 * k]] = 2; at[c.fq[2 * k + 1]] = 2; }
            added = n;
            done = true;
        }
        __syncwarp();
    }
    if (lane == 0 && !done) {
        auto ordered = [&](int i, int col) {
            if (!rankCheck) return true;
            int below = 0;
            for (int a = 0; a < added; ++a) below += c.fq[2 * a + 1] < col;
            return rowRank[i] + added == colRank[col] + below;
        };
        for (int r = 0; r < nRects; ++r) {
            const float thrR = thrOf(r);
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
                if (n > 0 && p0 >= thrR && at[col0] == 0 && ordered(i, col0)) {
                    aq[i] = 2; at[col0] = 2; c.fq[2 * added] = i; c.fq[2 * added + 1] = col0; ++added;
                } else if (n > 1 && p1 >= thrR && at[col1] == 0 && ordered(i, col1)) {
                    aq[i] = 2; at[col1] = 2; c.fq[2 * added] = i; c.fq[2 * added + 1] = col1; ++added;
                }
            }
        }
    }
    added = __shfl_sync(0xffffffffu, added, 0);
    if (lane == 0) {
        c.anchorLen[slot] += added;
        c.newAnchorLen[slot] = added;
        ps.pairsStored = added > 0;
    }
    __syncwarp();
    return added;
}

__device__ void phaseAdvanceFast(FastCtx& c, const KParams& kp, PairState& ps, int added) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors;
    bool seedDone = false;
    if (added == 0) {
        if (!ps.addSeq && kp.multiDomain == 1) {
            const int slot = ps.slot, si = ps.si;
            for (int i = 0; i < Q; ++i) {
                const float* tab = c.s0Raw + (c.qaa[i] * 21 + c.qss[i]) * kResCls;
                float* lr = c.lol + i * T;
                for (int j = lane; j < T; j += 32) lr[j] += __ldg(&tab[c.taa[j] * 21 + c.tss[j]]);
            }
            const int ti = nSA - si - 1 - kp.seedNumber;
            if (ti >= 0) {
                const int tmp = c.idx[ti];
                signed char* aq = c.aqm + (size_t)slot * Q;
                signed char* at = c.atm + (size_t)slot * T;
                if (lane == 0) c.anchorLen[tmp] = c.anchorLen[slot];
                signed char* aq2 = c.aqm + (size_t)tmp * Q;
                signed char* at2 = c.atm + (size_t)tmp * T;
                for (int k = lane; k < Q; k += 32) aq2[k] = aq[k] != 0 ? 1 : 0;
                for (int k = lane; k < T; k += 32) at2[k] = at[k] != 0 ? 1 : 0;
            }
            __syncwarp();
            if (lane == 0) { ps.addSeq = 1; ps.minLol = 0; ps.maxLol = Q; }
        } else {
            seedDone = true;
        }
    }
    if (!seedDone && ps.iteration + 1 >= ps.iterCap) seedDone = true;
    if (seedDone) {
        if (lane == 0) ps.pairsStored = 0;
        for (int k = lane; k < Q * T; k += 32) c.lol[k] = 0.0f;
        __syncwarp();
        if (lane == 0) {
            ps.si += 1;
            while (kp.seedSkip <= 1.0f && ps.si < ps.nSeeds &&
                   seedOverlapFast(c, kp, c.idx[nSA - ps.si - 1], ps.si) >= kp.seedSkip)
                ps.si += 1;
            if (ps.si < ps.nSeeds) {
                ps.slot = c.idx[nSA - ps.si - 1];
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
    __syncwarp();
}

__device__ void phaseFinalFast(FastCtx& c, const KParams& kp, PairState& ps, JobOut* out, ListT* ol) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors;
    auto buildLists = [&](int slot) {
        int nq = 0, nt = 0;
        for (int base = 0; base < Q; base += 32) {
            const int i = base + lane;
            const bool on = i < Q && c.aqm[(size_t)slot * Q + i] != 0;
            const unsigned b = __ballot_sync(0xffffffffu, on);
            if (on) c.fq[nq + __popc(b & ((1u << lane) - 1))] = i;
            nq += __popc(b);
        }
        for (int base = 0; base < T; base += 32) {
            const int j = base + lane;
            const bool on = j < T && c.atm[(size_t)slot * T + j] != 0;
            const unsigned b = __ballot_sync(0xffffffffu, on);
            if (on) c.ft[nt + __popc(b & ((1u << lane) - 1))] = j;
            nt += __popc(b);
        }
        __syncwarp();
        const int A = c.anchorLen[slot];
        if (A != nq || A != nt) {
            if (lane == 0) atomicAdd(&gAnchorMismatch, 1ull);
        }
        return min(A, min(nq, nt));
    };
    const int seedIter = kp.multiDomain ? 2 * kp.seedNumber : kp.seedNumber;
    float maxLolScore = FLT_MIN;
    int maxLolIdx = 0;
    for (int si = 0; si < seedIter; ++si) {
        const int ix = nSA - si - 1;
        if (ix < 0) break;
        const int slot = c.idx[ix];
        const int A = buildLists(slot);
        for (int k = lane; k < A; k += 32)
            c.vec[k] = s0qtFast(c, c.fq[k], c.ft[k]);
        __syncwarp();
        for (int i = 0; i < A; ++i) {
            const int fi = c.fq[i], ti = c.ft[i];
            for (int j = lane; j < A; j += 32) {
                const int fj = c.fq[j];
                const float dqv = dqFast(c, fi, fj);
                if (dqv > 0.0f) {
                    const float dd = fabsf(dqv - dtFast(c, ti, c.ft[j]));
                    c.vec[j] = mlpKinkScalar(c.vec[j], dd, seqDistFast(c, fi - fj), fi >= fj);
                }
            }
        }
        __syncwarp();
        if (lane == 0) {
            float total = 0.0f;
            for (int i = 0; i < A; ++i) total += c.vec[i];
            if (total > maxLolScore) { maxLolScore = total; maxLolIdx = slot; }
        }
        __syncwarp();
    }
    maxLolIdx = __shfl_sync(0xffffffffu, maxLolIdx, 0);

    const int A = buildLists(maxLolIdx);
    for (int j = lane; j < A; j += 32) {
        float vs = 0.0f, v = 0.0f;
        const int fj = c.fq[j], tj = c.ft[j];
        for (int i = 0; i < A; ++i) {
            const int fi = c.fq[i];
            const float dqv = dqFast(c, fi, fj);
            if (dqv > 0.0f) {
                const float sd = seqDistFast(c, fi - fj);
                const bool pos = fi >= fj;
                vs = mlpKinkScalar(vs, 0.0f, sd, pos);
                v = mlpKinkScalar(v, fabsf(dqv - dtFast(c, c.ft[i], tj)), sd, pos);
            }
        }
        c.vec[j] = v;
        c.vec2[j] = vs;
    }
    __syncwarp();
    if (lane == 0) {
        float maxAA3Di = 0.0f;
        for (int i = 0; i < A; ++i) maxAA3Di += s0qtFast(c, c.fq[i], c.ft[i]);
        float norm = 0.0f, lolSum = 0.0f;
        for (int i = 0; i < A; ++i) {
            lolSum += c.vec[i];
            if (c.vec2[i] != 0.0f) {
                const float r = __fdividef(c.vec[i], c.vec2[i]);
                norm += (r == r ? r : 0.0f);
            }
        }
        JobOut o = {};
        o.qqLol = ps.qqLol; o.qqDi = ps.qqDi; o.maxLol = lolSum; o.maxAA3Di = maxAA3Di; o.normSelf = norm;
        o.preScore = ps.preScore;
        o.A = A; o.best = maxLolIdx; o.traceLen = 0;
        o.fwbwCalls = ps.nCalls; o.fwbwFlagged = ps.nFlagged; o.fwbwFlags = ps.flagsOr;
#if LOL_TIMED
        o.cyclesFwbw = ps.cycFwbw;
#endif
        *out = o;
    }
    for (int k = lane; k < A; k += 32) { ol[k] = (ListT)c.fq[k]; ol[A + k] = (ListT)c.ft[k]; }
    __syncwarp();
}

// ------------------------------------------------------------------ lolalignFastKernel
#ifndef LOL_FAST_BLOCKS
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
#define LOL_FAST_BLOCKS 8
#else
#define LOL_FAST_BLOCKS 6
#endif
#endif

template <class FT>
__global__ void __launch_bounds__(128, LOL_FAST_BLOCKS)
lolalignFastKernel(const JobDesc* __restrict__ jobs, int nJobs, DevSet qs, DevSet ts, KParams kp,
                   const float* __restrict__ seqTab, float* fpool, int* ipool, signed char* bpool,
                   ListT* outLists, JobOut* outs, int* jobCounter, int* done,
                   const int* __restrict__ depOff, const int* __restrict__ depList, Alloc al,
                   int* flaggedJobs, int* flaggedCount) {
    // Only 1 KB static shared memory per block (leaves maximum L1 cache on sm_80 / sm_90).
    __shared__ int sLolAt[4][kLolBatch];
    __shared__ int sLolPq[4][kLolBatch];
    const int wib = (threadIdx.x >> 5) & 3;
    const int lane = threadIdx.x & 31;

    long long blk = -1;
    int blkCls = -1;
    long long bfBlk = -1, bfBytes = 0;
    for (;;) {
        if (al.bestFit && bfBlk >= 0) { bfFree(al, bfBlk, bfBytes); bfBlk = -1; }
        int job = 0;
        if (lane == 0) job = atomicAdd(jobCounter, 1);
        job = __shfl_sync(0xffffffffu, job, 0);
        if (job >= nJobs) {
            if (lane == 0 && blk >= 0) allocPush(al, blkCls, blk, 1);
            break;
        }
        JobDesc jb = jobs[job];
        if (al.bestFit) {
            if (lane == 0) while (*(volatile int*)al.bfServe != job) __nanosleep(128);
            __syncwarp();
            const long long need = (long long)jb.cls << 10;
            long long o;
            for (unsigned spin = 0; (o = bfAlloc(al, need)) < 0; ++spin) __nanosleep(spin < 16 ? 256 : 2048);
            if (lane == 0) { __threadfence(); atomicExch(al.bfServe, job + 1); }
            bfBlk = o; bfBytes = need;
            jb.fOff += o / 4; jb.iOff += o / 4; jb.bOff += o;
        } else if (al.nCls > 0) {
            if (lane == 0) {
                if (jb.cls != blkCls) {
                    if (blk >= 0) allocPush(al, blkCls, blk, 1);
                    while (allocHead(al, done, nJobs) < job) __nanosleep(128);
                    blk = allocAcquire(al, jb.cls);
                }
                atomicExch(&done[job], 1);
                allocHead(al, done, nJobs);
            }
            blk = __shfl_sync(0xffffffffu, blk, 0);
            blkCls = jb.cls;
            jb.fOff += blk / 4; jb.iOff += blk / 4; jb.bOff += blk;
        } else if (lane == 0) {
            for (int d = depOff[job]; d < depOff[job + 1]; ++d) {
                const int dj = depList[d];
                while (atomicAdd(&done[dj], 0) == 0) __nanosleep(256);
            }
            __threadfence();
        }
        __syncwarp();

        PairState ps = {};
        FastCtx c = makeFastCtx(jb, qs, ts, kp, sLolAt[wib], sLolPq[wib], seqTab, fpool, ipool, bpool, ps);
        const long long t0 = lolClock();
        long long ph[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        long long tp = t0;
        auto lap = [&](int k) { const long long t = lolClock(); ph[k] += t - tp; tp = t; };

        phaseSetupFast(c, kp, ps);
        lap(0);
        const long long fw0 = lane == 0 ? *c.cyclesFwbw : 0;
        const bool seedOk = phaseSeedFast<FT>(c, kp, ps);
        if (!seedOk) {
            if (lane == 0) {
                const int slotF = atomicAdd(&flaggedCount[0], 1);
                flaggedJobs[slotF] = job;
            }
            __syncwarp();
            __threadfence();
            if (lane == 0 && al.nCls == 0) atomicExch(&done[job], 1);
            continue;
        }
        lap(2);
        if (lane == 0) { ph[1] = *c.cyclesFwbw - fw0; ph[2] -= ph[1]; }

        ps.status = __shfl_sync(0xffffffffu, ps.status, 0);
        ps.slot = __shfl_sync(0xffffffffu, ps.slot, 0);
        ps.iterCap = __shfl_sync(0xffffffffu, ps.iterCap, 0);
        while (ps.status != kStDone) {
            phasePrepareFast(c, kp, ps);
            ps.nRects = __shfl_sync(0xffffffffu, ps.nRects, 0);
            ps.maxPfloor = __shfl_sync(0xffffffffu, ps.maxPfloor, 0);
            ps.minLol = __shfl_sync(0xffffffffu, ps.minLol, 0);
            ps.maxLol = __shfl_sync(0xffffffffu, ps.maxLol, 0);
            lap(3);
            const float maxP = phaseFwbwFast<FT>(c, kp, ps);
            lap(4);
            const int added = phaseSelectFast(c, kp, ps, maxP);
            lap(5);
            phaseAdvanceFast(c, kp, ps, added);
            ps.status = __shfl_sync(0xffffffffu, ps.status, 0);
            ps.slot = __shfl_sync(0xffffffffu, ps.slot, 0);
            ps.si = __shfl_sync(0xffffffffu, ps.si, 0);
            ps.iteration = __shfl_sync(0xffffffffu, ps.iteration, 0);
            ps.addSeq = __shfl_sync(0xffffffffu, ps.addSeq, 0);
            ps.iterCap = __shfl_sync(0xffffffffu, ps.iterCap, 0);
            ps.minLol = __shfl_sync(0xffffffffu, ps.minLol, 0);
            ps.maxLol = __shfl_sync(0xffffffffu, ps.maxLol, 0);
        }
        lap(6);
        phaseFinalFast(c, kp, ps, &outs[job], outLists + jb.outOff);
        lap(7);
        if (lane == 0) {
#if LOL_TIMED
            outs[job].cyclesTotal = lolClock() - t0;
            for (int k = 0; k < 8; ++k) outs[job].phase[k] = ph[k];
#endif
            outs[job].screen = 0.0f;
            outs[job].screened = 0;
        }
        __syncwarp();
        __threadfence();
        if (lane == 0 && al.nCls == 0) atomicExch(&done[job], 1);
    }
}

// ------------------------------------------------------------------ flagged-seed fallback kernel
// Runs on the same stream immediately after lolalignFastKernel. Instant no-op when *flaggedCount == 0.
// Re-aligns flagged fast seeds (~0.3% of pairs) using the exact-seed + fast-refinement (Hybrid)
// path with full float scratch allocated dynamically from poolMem via fbAl (best-fit).
__global__ void __launch_bounds__(128, kMegaBlocksPerSm)
lolalignFallbackKernel(const JobDesc* __restrict__ jobs, DevSet qs, DevSet ts, KParams kp,
                       const short* __restrict__ gSubAA, const short* __restrict__ gM3,
                       const float* __restrict__ gS0, const float* __restrict__ seqTab,
                       float* fpool, int* ipool, signed char* bpool,
                       ListT* outLists, JobOut* outs, Alloc fbAl,
                       const int* __restrict__ flaggedJobs, int* flaggedCount) {
    const int nFlagged = *flaggedCount;
    if (nFlagged == 0) return;

    __shared__ short sSubAA[21 * 21];
    __shared__ short sM3[21 * 21];
    __shared__ float sStage[4][32];
    __shared__ int sLolAt[4][kLolBatch];
    __shared__ int sLolPq[4][kLolBatch];
    __shared__ cpuexact::Consts sEx[2];
    for (int k = threadIdx.x; k < 21 * 21; k += blockDim.x) { sSubAA[k] = gSubAA[k]; sM3[k] = gM3[k]; }
    if (threadIdx.x == 0) { sEx[0] = kp.exSeed; sEx[1] = kp.exLol; }
    __syncthreads();

    kp.fwbwMode = 3;  // Hybrid: exact seed, fast refinement
    kp.fwdBf16 = 0;   // full float forward buffer for exact seed emulation
    const int wib = (threadIdx.x >> 5) & 3;
    const SharedPtrs sh{&sEx[0], &sEx[1], sSubAA, sM3, gS0, sStage[wib], sLolAt[wib], sLolPq[wib]};
    const int lane = threadIdx.x & 31;
    const bool cached = (qs.dist != nullptr) || (kp.flyDist != 0);

    long long bfBlk = -1, bfBytes = 0;
    for (;;) {
        if (bfBlk >= 0) { bfFree(fbAl, bfBlk, bfBytes); bfBlk = -1; }
        int idx = 0;
        if (lane == 0) idx = atomicAdd(&flaggedCount[1], 1);
        idx = __shfl_sync(0xffffffffu, idx, 0);
        if (idx >= nFlagged) break;

        const int job = flaggedJobs[idx];
        JobDesc jb = jobs[job];
        const int Q = jb.Q, T = jb.T, L = max(Q, T);
        const int nSA = kp.numStartAnchors, nSlots = kp.nSlots;
        const int nChMax = max(1, (T + 32 * kMegaMaxK - 1) / (32 * kMegaMaxK));
        const size_t CpMax = (size_t)scratchRow(T, nChMax, kp.tightRows != 0);
        size_t sf = (kp.aliasProb ? 1 : 2) * (size_t)Q * T + (cached ? 0 : (size_t)Q * Q + (size_t)T * T) +
                    2 * (L + 8) + 4 * (Q + 8) + nSA + 8 + kCandPerRow * Q + 8 + min(Q, T) + 8 +
                    6 * (3 * Q + 4) + 8 + 3 * (size_t)Q * ((T + 15) / 16) + 8 + (size_t)Q * CpMax + 4 +
                    4 * (size_t)Q * nChMax;
        size_t si = (size_t)Q * 32 * nChMax + 2 * (Q + 8) + 2 * Q + 8 + 4 * (min(Q, T) + 2) + (Q + 8) +
                    2 * (L + 8) + nSA + 8 + 2 * (nSlots + 8) + (Q + 8) + kCandPerRow * Q + 8 + min(Q, T) + 8;
        size_t sb = (size_t)nSlots * (Q + T);
        sf = (sf + 255) & ~(size_t)255;
        si = (si + 255) & ~(size_t)255;
        sb = (sb + 255) & ~(size_t)255;
        const long long need = (long long)(((4 * (sf + si) + sb) + 1023) & ~(size_t)1023);

        if (lane == 0) while (*(volatile int*)fbAl.bfServe != idx) __nanosleep(128);
        __syncwarp();
        long long o;
        for (unsigned spin = 0; (o = bfAlloc(fbAl, need)) < 0; ++spin) __nanosleep(spin < 16 ? 256 : 2048);
        if (lane == 0) { __threadfence(); atomicExch(fbAl.bfServe, idx + 1); }
        bfBlk = o; bfBytes = need;
        jb.fOff = o / 4;
        jb.iOff = o / 4 + (long long)sf;
        jb.bOff = o + (long long)(4 * (sf + si));

        PairState ps = {};
        Ctx c = makeCtx(jb, qs, ts, kp, sh, seqTab, fpool, ipool, bpool, nullptr, ps);
        const long long t0 = lolClock();
        long long ph[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        long long tp = t0;
        auto lap = [&](int k) { const long long t = lolClock(); ph[k] += t - tp; tp = t; };
        phaseSetup(c, kp, ps);
        lap(0);
        const long long fw0 = lane == 0 ? *c.cyclesFwbw : 0;
        phaseSeed<float>(c, kp, ps);
        lap(2);
        if (lane == 0) { ph[1] = *c.cyclesFwbw - fw0; ph[2] -= ph[1]; }
        ps.status = __shfl_sync(0xffffffffu, ps.status, 0);
        ps.slot = __shfl_sync(0xffffffffu, ps.slot, 0);
        ps.bLeft = __shfl_sync(0xffffffffu, ps.bLeft, 0);
        ps.iterCap = __shfl_sync(0xffffffffu, ps.iterCap, 0);
        while (ps.status != kStDone) {
            phasePrepare(c, kp, ps);
            ps.nRects = __shfl_sync(0xffffffffu, ps.nRects, 0);
            ps.maxPfloor = __shfl_sync(0xffffffffu, ps.maxPfloor, 0);
            ps.minLol = __shfl_sync(0xffffffffu, ps.minLol, 0);
            ps.maxLol = __shfl_sync(0xffffffffu, ps.maxLol, 0);
            lap(3);
            const float maxP = phaseFwbwSequential<float>(c, kp, ps);
            lap(4);
            const int added = phaseSelect(c, kp, ps, maxP, true);
            lap(5);
            phaseAdvance(c, kp, ps, added);
            ps.status = __shfl_sync(0xffffffffu, ps.status, 0);
            ps.slot = __shfl_sync(0xffffffffu, ps.slot, 0);
            ps.si = __shfl_sync(0xffffffffu, ps.si, 0);
            ps.iteration = __shfl_sync(0xffffffffu, ps.iteration, 0);
            ps.addSeq = __shfl_sync(0xffffffffu, ps.addSeq, 0);
            ps.bLeft = __shfl_sync(0xffffffffu, ps.bLeft, 0);
            ps.iterCap = __shfl_sync(0xffffffffu, ps.iterCap, 0);
            ps.minLol = __shfl_sync(0xffffffffu, ps.minLol, 0);
            ps.maxLol = __shfl_sync(0xffffffffu, ps.maxLol, 0);
        }
        lap(6);
        phaseFinal(c, kp, ps, &outs[job], outLists + jb.outOff);
        lap(7);
        if (lane == 0) {
#if LOL_TIMED
            outs[job].cyclesTotal = lolClock() - t0;
            for (int k = 0; k < 8; ++k) outs[job].phase[k] = ph[k];
#endif
            outs[job].screen = 0.0f;
            outs[job].screened = 0;
        }
        __syncwarp();
        __threadfence();
    }
}
