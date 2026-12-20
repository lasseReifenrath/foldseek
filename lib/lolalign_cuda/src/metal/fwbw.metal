// Metal port of the device forward-backward used by LoL-align (include/lolcuda/fwbw_device.cuh and
// fwbw_cpuexact_par.cuh). One simdgroup (32 lanes, the CUDA warp) per rectangle; the comments of the
// CUDA sources apply. Differences:
//   - single-warp drivers only (the pipelined multi-warp CTA mode is not ported);
//   - score functor and posterior sink are passed by value and the indices are 32-bit (on Apple GPUs a
//     reference keeps them in thread memory, re-read on every use, and 64-bit index arithmetic is
//     several integer instructions; both showed in the counters, docs/NOTES.md 54);
//   - the bit-exact CPU emulation (fast mode: fallback of a failed seed forward-backward) uses
//     Metal's precise expf / logf instead of the glibc ports (Metal has no double precision), so it
//     is a robust reference-scheme forward-backward here, not a bit-exact one.
#include <metal_stdlib>
using namespace metal;

// ------------------------------------------------------------------ simdgroup primitives
#define SYNCW() simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)

inline uint ballotU(bool b) { return uint(static_cast<simd_vote::vote_t>(simd_ballot(b))); }
inline int ffs1(uint x) { return x == 0u ? 0 : int(ctz(x)) + 1; }
template <class T> inline T shfl(T v, int src) { return simd_shuffle(v, ushort(src)); }
template <class T> inline T shflUp(T v, int d) { return simd_shuffle_up(v, ushort(d)); }
template <class T> inline T shflXor(T v, int m) { return simd_shuffle_xor(v, ushort(m)); }
// CUDA __shfl_*_sync with a width w < 32 (segments of w lanes)
template <class T> inline T shflUpW(T v, int d, int w, int lane) {
    return simd_shuffle(v, ushort((lane & (w - 1)) >= d ? lane - d : lane));
}
template <class T> inline T shflDownW(T v, int d, int w, int lane) {
    return simd_shuffle(v, ushort((lane & (w - 1)) + d < w ? lane + d : lane));
}
template <class T> inline T shflW(T v, int src, int w, int lane) { return simd_shuffle(v, ushort((lane & ~(w - 1)) + src)); }

constant constexpr float kInf = INFINITY;
constant constexpr int kIntMax = 2147483647;
constant constexpr int kIntMin = -2147483647 - 1;
constant constexpr float kFltMax = 3.40282347e+38f;
constant constexpr float kFltMin = 1.17549435e-38f;
constant constexpr float kFltMinExp = -125.0f;  // FLT_MIN_EXP

// ------------------------------------------------------------------ fast forward-backward
// mmseqs simdf32_exp: |x| >= 87.3 saturates to +inf / 0, NaN passes through.
#ifndef LM_FAST_EXP
#define LM_FAST_EXP 0
#endif
inline float cpuLikeExp(float x) {
    if (fabs(x) >= 87.3f) return x > 0.0f ? kInf : 0.0f;
    return LM_FAST_EXP ? fast::exp(x) : precise::exp(x);
}
inline float pow2i(int e) {
    e = max(-127, min(e, 127));
    return as_type<float>((e + 127) << 23);
}
inline int floatExp(float x) { return ((as_type<int>(x) >> 23) & 0xff) - 127; }
inline void scaledAdd(thread float& v, thread int& s, float v2, int s2) {
    if (v2 == 0.0f) return;
    if (v == 0.0f) { v = v2; s = s2; return; }
    const int ns = max(s, s2);
    v = v * pow2i(s - ns) + v2 * pow2i(s2 - ns);
    s = ns;
}

struct FwBwConsts {
    float scoreT, expGo, expGe, log2Ge, invT;
};
inline float divT(float s, FwBwConsts kc) { return kc.invT != 0.0f ? s * kc.invT : s / kc.scoreT; }
inline FwBwConsts makeConsts(float go, float ge, float T) {
    FwBwConsts k;
    k.scoreT = T;
    int e;
    k.invT = (T > 0.0f && frexp(T, e) == 0.5f) ? 1.0f / T : 0.0f;
    k.expGo = exp(go / T);
    k.expGe = exp(ge / T);
    k.log2Ge = (ge / T) * 1.4426950408889634f;
    return k;
}

struct FwBwScratch {
    device float* fwd;
    device int* fwdScale;
    device float4* bnd;
};

constant constexpr uint kFlagNaN = 1u, kFlagHuge = 2u, kFlagZ = 4u, kFlagPNonFinite = 8u, kFlagPAboveOne = 16u,
                        kFlagPrecision = 32u;
constant constexpr float kPTolerance = 1e-3f;

struct PassResult {
    float zv;
    int zs;
    float maxP;
    uint flags;
};

// Score functors provide float operator()(int i, int j) and bool zeroRow(int i) ("glue" rows: only
// the vertical gap passes, see fwbw_device.cuh HasZeroRow); zeroRow is constant false where unused.

// One pass (forward if !BWD, backward + posterior if BWD) over all chunks, single simdgroup.
template <int K, bool BWD, class ScoreFn, class Sink, bool GE0>
void fwbwPass(ScoreFn score, Sink sink, int R, int C, int nChunks, FwBwConsts kc,
              FwBwScratch scr, int zExp, float zLog2Mant, thread PassResult& res, int lane) {
    const int Cp = nChunks * 32 * K;
    const int segPerRow = Cp / K;
    const float laK = GE0 ? 0.0f : K * kc.log2Ge;
    for (int c = 0; c < nChunks; ++c) {
        const int jl0 = c * 32 * K + lane * K;
        const int seg = BWD ? (Cp - jl0) / K - 1 : jl0 / K;
        float pM[K], pE[K], pF[K];
        for (int t = 0; t < K; ++t) { pM[t] = 0.0f; pE[t] = 0.0f; pF[t] = 0.0f; }
        int ps = 0;
        float bPrevD = 0.0f; int bPrevDs = 0;
        // the next row's loads are issued one row ahead
        float nS[K], nF[K];
        int nFs = 0;
        float4 nB = float4(0.0f);
#define LM_LOAD_ROW(IL)                                                                            \
        {                                                                                          \
            const int li_ = BWD ? (R - 1 - (IL)) : (IL);                                           \
            for (int t = 0; t < K; ++t) {                                                          \
                const int j_ = BWD ? (Cp - 1 - jl0 - t) : (jl0 + t);                               \
                nS[t] = (j_ < C) ? score(li_, j_) : 0.0f;                                          \
            }                                                                                      \
            if (lane == 0 && c > 0) nB = scr.bnd[(c - 1) * R + (IL)];                        \
            if (BWD) {                                                                             \
                nFs = scr.fwdScale[li_ * segPerRow + seg];                                   \
                device const float* fm_ = scr.fwd + li_ * Cp + (Cp - jl0 - K);              \
                for (int t = 0; t < K; ++t) nF[t] = fm_[K - 1 - t];                                \
            }                                                                                      \
        }
        LM_LOAD_ROW(0)
        for (int il = 0; il < R; ++il) {
            const int i = BWD ? (R - 1 - il) : il;
            float rawS[K], fwdM[K];
            for (int t = 0; t < K; ++t) { rawS[t] = nS[t]; fwdM[t] = nF[t]; }
            const int fwdS = nFs;
            const float4 bRow = nB;
            if (il + 1 < R) LM_LOAD_ROW(il + 1)

            // --- zero row: only the vertical gap passes ---
            if (score.zeroRow(i)) {
                if (lane == 0 && c > 0) { bPrevD = bRow.x; bPrevDs = as_type<int>(bRow.y); }
                for (int t = 0; t < K; ++t) {
                    const float f = pM[t] * kc.expGo + pF[t] * kc.expGe;
                    pM[t] = 0.0f; pE[t] = 0.0f; pF[t] = f;
                }
                if (c < nChunks - 1 && lane == 31) {
                    const float D = pF[K - 1];
                    scr.bnd[c * R + il] = float4(D, as_type<float>(D == 0.0f ? 0 : ps), 0.0f, as_type<float>(0));
                }
                if (!BWD) {
                    device float* fm = scr.fwd + i * Cp + jl0;
                    for (int t = 0; t < K; ++t) fm[t] = 0.0f;
                    scr.fwdScale[i * segPerRow + seg] = ps;
                }
                continue;
            }

            // --- scores ---
            float eS[K];
            for (int t = 0; t < K; ++t) {
                const int j = BWD ? (Cp - 1 - jl0 - t) : (jl0 + t);
                eS[t] = (j < C) ? cpuLikeExp(divT(rawS[t], kc)) : 0.0f;
            }

            // --- left neighbour values ---
            const float pDlast = pM[K - 1] + pE[K - 1] + pF[K - 1];
            float nbD = shflUp(pDlast, 1);
            int nbs = shflUp(ps, 1);
            float c0v = 0.0f; int c0s = 0;
            if (lane == 0) {
                nbD = bPrevD; nbs = bPrevDs;
                if (c > 0) {
                    c0v = bRow.z; c0s = as_type<int>(bRow.w);
                    bPrevD = bRow.x; bPrevDs = as_type<int>(bRow.y);
                }
            }

            int w = max(ps, nbs);
            const int wq = w;
            const float fL = pow2i(ps - w);
            const float fN = pow2i(nbs - w);
            const float one = pow2i(-w);

            float q[K], M[K], F[K], E[K];
            q[0] = nbD * fN + one;
            for (int t = 1; t < K; ++t) q[t] = (pM[t - 1] + pE[t - 1] + pF[t - 1]) * fL + one;
            for (int t = 0; t < K; ++t) {
                M[t] = q[t] * eS[t];
                F[t] = (pM[t] * kc.expGo + pF[t] * kc.expGe) * fL;
            }

            // --- posterior (needs q before any rescale) ---
            if (BWD) {
                const float fct = exp2((float)(fwdS + wq - zExp) - zLog2Mant);
                for (int t = 0; t < K; ++t) {
                    const int j = Cp - 1 - jl0 - t;
                    if (j < C) {
                        const float p = fwdM[t] * q[t] * fct;
                        if (!(p <= 3.0e38f)) res.flags |= kFlagPNonFinite;
                        else if (p > 1.0f + kPTolerance) res.flags |= kFlagPAboveOne;
                        res.maxP = fmax(res.maxP, p);
                        sink(i, j, p);
                    }
                }
            }

            // --- E: local affine segment, then simdgroup scan ---
            float x = 0.0f;
            for (int t = 0; t < K; ++t) x = x * kc.expGe + M[t] * kc.expGo;
            float B = x; int sB = (B == 0.0f) ? 0 : w;
            if (lane == 0 && c0v != 0.0f) {
                if (B == 0.0f) { B = GE0 ? c0v : c0v * exp2(laK); sB = c0s; }
                else {
                    const int ns = max(sB, c0s);
                    B = B * pow2i(sB - ns) + (GE0 ? c0v * pow2i(c0s - ns) : c0v * exp2((float)(c0s - ns) + laK));
                    sB = ns;
                }
            }
            float la = laK;
            for (int d = 1; d < 32; d <<= 1) {
                const float Bl = shflUp(B, d);
                const int sl = shflUp(sB, d);
                const float lal = GE0 ? 0.0f : shflUp(la, d);
                if (lane >= d && Bl != 0.0f) {
                    if (B == 0.0f) { B = GE0 ? Bl : Bl * exp2(la); sB = sl; }
                    else {
                        const int ns = max(sB, sl);
                        B = B * pow2i(sB - ns) + (GE0 ? Bl * pow2i(sl - ns) : Bl * exp2((float)(sl - ns) + la));
                        sB = ns;
                    }
                }
                if (!GE0 && lane >= d) la += lal;
            }
            float cv = shflUp(B, 1);
            int cs = shflUp(sB, 1);
            if (lane == 0) { cv = c0v; cs = c0s; }
            if (cv != 0.0f && cs > w) {
                const float f = pow2i(w - cs);
                for (int t = 0; t < K; ++t) { M[t] *= f; F[t] *= f; }
                w = cs;
            }
            x = (cv == 0.0f) ? 0.0f : cv * pow2i(cs - w);
            for (int t = 0; t < K; ++t) {
                E[t] = x;
                x = x * kc.expGe + M[t] * kc.expGo;
            }

            // --- publish chunk boundary (lane 31) ---
            if (c < nChunks - 1 && lane == 31) {
                const float D = M[K - 1] + E[K - 1] + F[K - 1];
                scr.bnd[c * R + il] = float4(D, as_type<float>(D == 0.0f ? 0 : w), x, as_type<float>(x == 0.0f ? 0 : w));
            }

            // --- renormalise segment ---
            float mx = 0.0f;
            bool nan = false;
            for (int t = 0; t < K; ++t) {
                mx = fmax(mx, fmax(M[t], fmax(E[t], F[t])));
                nan |= (M[t] != M[t]) | (E[t] != E[t]) | (F[t] != F[t]);
            }
            if (nan) res.flags |= kFlagNaN;
            int sn;
            float fac;
            if (!(mx > 0.0f)) {
                sn = 0; fac = 1.0f;
            } else if (mx >= 1.0e38f) {
                res.flags |= kFlagHuge;
                sn = w; fac = 1.0f;
            } else {
                sn = max(0, w + floatExp(mx));
                fac = pow2i(w - sn);
            }
            for (int t = 0; t < K; ++t) { pM[t] = M[t] * fac; pE[t] = E[t] * fac; pF[t] = F[t] * fac; }
            ps = sn;

            if (!BWD) {
                device float* fm = scr.fwd + i * Cp + jl0;
                float rs = 0.0f;
                for (int t = 0; t < K; ++t) { fm[t] = pM[t]; rs += pM[t]; }
                scr.fwdScale[i * segPerRow + seg] = sn;
                scaledAdd(res.zv, res.zs, rs, rs == 0.0f ? 0 : sn);
            }
        }
#undef LM_LOAD_ROW
        // order lane 31's boundary writes before lane 0 reads them in the next chunk
        SYNCW();
    }
}

inline void warpReduceScaled(thread float& v, thread int& s) {
    for (int d = 16; d > 0; d >>= 1) {
        const float v2 = shflXor(v, d);
        const int s2 = shflXor(s, d);
        scaledAdd(v, s, v2, s2);
    }
}
inline float warpReduceMax(float v) {
    for (int d = 16; d > 0; d >>= 1) v = fmax(v, shflXor(v, d));
    return v;
}

inline void chooseLayout(int C, int maxK, thread int& K, thread int& nChunks) {
    nChunks = (C + 32 * maxK - 1) / (32 * maxK);
    if (nChunks < 1) nChunks = 1;
    K = (C + 32 * nChunks - 1) / (32 * nChunks);
    if (K < 1) K = 1;
}

// Single-simdgroup driver: returns maxP (0 on any flag) and the flags.
template <int K, class ScoreFn, class Sink, bool GE0>
void fwbwWarp(ScoreFn score, Sink sink, int R, int C, int nChunks, FwBwConsts kc,
              FwBwScratch scr, thread float& outMaxP, thread uint& outFlags, int lane) {
    PassResult r{0.0f, 0, 0.0f, 0u};
    fwbwPass<K, false, ScoreFn, Sink, GE0>(score, sink, R, C, nChunks, kc, scr, 0, 0.0f, r, lane);
    warpReduceScaled(r.zv, r.zs);
    SYNCW();
    const float zl = log2(r.zv);
    fwbwPass<K, true, ScoreFn, Sink, GE0>(score, sink, R, C, nChunks, kc, scr, r.zs, zl, r, lane);
    const float mp = warpReduceMax(r.maxP);
    uint flags = simd_or(r.flags);
    if (!(zl > -3.0e38f && zl < 3.0e38f)) flags |= kFlagZ;
    outMaxP = flags ? 0.0f : mp;
    outFlags = flags;
}

// ------------------------------------------------------------------ one scale per row
constant constexpr int kURenormExp = 64;
constant constexpr float kUPrecision = 1e-5f;

template <int K, bool BWD, bool GE0, class ScoreFn, class Sink>
void fwbwPassU(ScoreFn score, Sink sink, int R, int C, FwBwConsts kc, device float* fwd,
               device int* rowScale, int zExp, float zLog2Mant, thread PassResult& res, int lane) {
    constexpr int Cp = 32 * K;
    const int jl0 = lane * K;
    const float laK = GE0 ? 0.0f : K * kc.log2Ge;
    float pM[K], pE[K], pF[K];
    for (int t = 0; t < K; ++t) { pM[t] = 0.0f; pE[t] = 0.0f; pF[t] = 0.0f; }
    int ws = 0;
    float nS[K], nF[K];
    int nFs = 0;
#define LM_LOAD_ROW_U(IL)                                                                          \
    {                                                                                              \
        const int li_ = BWD ? (R - 1 - (IL)) : (IL);                                               \
        for (int t = 0; t < K; ++t) {                                                              \
            const int j_ = BWD ? (Cp - 1 - jl0 - t) : (jl0 + t);                                   \
            nS[t] = (j_ < C) ? score(li_, j_) : 0.0f;                                              \
        }                                                                                          \
        if (BWD) {                                                                                 \
            nFs = rowScale[li_];                                                                   \
            device const float* fm_ = fwd + li_ * Cp + (Cp - jl0 - K);                       \
            for (int t = 0; t < K; ++t) nF[t] = fm_[K - 1 - t];                                    \
        }                                                                                          \
    }
    LM_LOAD_ROW_U(0)
    for (int il = 0; il < R; ++il) {
        const int i = BWD ? (R - 1 - il) : il;
        float rawS[K], fwdM[K];
        for (int t = 0; t < K; ++t) { rawS[t] = nS[t]; fwdM[t] = nF[t]; }
        const int fwdS = nFs;
        if (il + 1 < R) LM_LOAD_ROW_U(il + 1)
        if (score.zeroRow(i)) {
            for (int t = 0; t < K; ++t) {
                const float f = pM[t] * kc.expGo + pF[t] * kc.expGe;
                pM[t] = 0.0f; pE[t] = 0.0f; pF[t] = f;
            }
            if (!BWD) {
                device float* fm = fwd + i * Cp + jl0;
                for (int t = 0; t < K; ++t) fm[t] = 0.0f;
                if (lane == 0) rowScale[i] = ws;
            }
            continue;
        }
        float eS[K];
        for (int t = 0; t < K; ++t) {
            const int j = BWD ? (Cp - 1 - jl0 - t) : (jl0 + t);
            eS[t] = (j < C) ? cpuLikeExp(divT(rawS[t], kc)) : 0.0f;
        }
        float nbD = shflUp(pM[K - 1] + pE[K - 1] + pF[K - 1], 1);
        if (lane == 0) nbD = 0.0f;
        const float one = pow2i(-ws);
        float q[K], M[K], F[K], E[K];
        q[0] = nbD + one;
        for (int t = 1; t < K; ++t) q[t] = (pM[t - 1] + pE[t - 1] + pF[t - 1]) + one;
        for (int t = 0; t < K; ++t) {
            M[t] = q[t] * eS[t];
            F[t] = pM[t] * kc.expGo + pF[t] * kc.expGe;
        }
        if (BWD) {
            const float fct = exp2((float)(fwdS + ws - zExp) - zLog2Mant);
            for (int t = 0; t < K; ++t) {
                const int j = Cp - 1 - jl0 - t;
                if (j < C) {
                    const float f = fwdM[t];
                    const float p = f * q[t] * fct;
                    if (!(p <= 3.0e38f)) res.flags |= kFlagPNonFinite;
                    else if (p > 1.0f + kPTolerance) res.flags |= kFlagPAboveOne;
                    if ((f < 7.5e-37f && 7.5e-37f * q[t] * fct > kUPrecision) ||
                        (q[t] < 7.5e-37f && f * 7.5e-37f * fct > kUPrecision))
                        res.flags |= kFlagPrecision;
                    res.maxP = fmax(res.maxP, p);
                    sink(i, j, p);
                }
            }
        }
        float x = 0.0f;
        for (int t = 0; t < K; ++t) x = x * kc.expGe + M[t] * kc.expGo;
        float B = x, la = laK;
        for (int d = 1; d < 32; d <<= 1) {
            const float Bl = shflUp(B, d);
            if (GE0) {
                if (lane >= d) B += Bl;
            } else {
                const float lal = shflUp(la, d);
                if (lane >= d) { B += Bl * exp2(la); la += lal; }
            }
        }
        float cv = shflUp(B, 1);
        if (lane == 0) cv = 0.0f;
        x = cv;
        for (int t = 0; t < K; ++t) {
            E[t] = x;
            x = x * kc.expGe + M[t] * kc.expGo;
        }
        float mx = 0.0f;
        bool nan = false;
        for (int t = 0; t < K; ++t) {
            mx = fmax(mx, fmax(M[t], fmax(E[t], F[t])));
            nan |= (M[t] != M[t]) | (E[t] != E[t]) | (F[t] != F[t]);
        }
        if (nan) res.flags |= kFlagNaN;
        if (mx >= 1.0e38f) res.flags |= kFlagHuge;
        const bool hi = mx > pow2i(kURenormExp);
        const bool lo = ws > 0 && mx < pow2i(-kURenormExp);
        if (simd_any(hi) || simd_all(lo)) {
            const float wmx = warpReduceMax(mx);
            if (wmx > 0.0f && wmx < 1.0e38f) {
                const int ns = max(0, ws + floatExp(wmx));
                const float fac = pow2i(ws - ns);
                for (int t = 0; t < K; ++t) { M[t] *= fac; E[t] *= fac; F[t] *= fac; }
                ws = ns;
            }
        }
        for (int t = 0; t < K; ++t) { pM[t] = M[t]; pE[t] = E[t]; pF[t] = F[t]; }
        if (!BWD) {
            device float* fm = fwd + i * Cp + jl0;
            float rs = 0.0f;
            for (int t = 0; t < K; ++t) { fm[t] = pM[t]; rs += pM[t]; }
            if (lane == 0) rowScale[i] = ws;
            scaledAdd(res.zv, res.zs, rs, rs == 0.0f ? 0 : ws);
        }
    }
#undef LM_LOAD_ROW_U
}

template <int K, bool GE0, class ScoreFn, class Sink>
void fwbwWarpU(ScoreFn score, Sink sink, int R, int C, FwBwConsts kc, device float* fwd,
               device int* rowScale, thread float& outMaxP, thread uint& outFlags, int lane) {
    PassResult r{0.0f, 0, 0.0f, 0u};
    fwbwPassU<K, false, GE0>(score, sink, R, C, kc, fwd, rowScale, 0, 0.0f, r, lane);
    warpReduceScaled(r.zv, r.zs);
    SYNCW();
    const float zl = log2(r.zv);
    fwbwPassU<K, true, GE0>(score, sink, R, C, kc, fwd, rowScale, r.zs, zl, r, lane);
    const float mp = warpReduceMax(r.maxP);
    uint flags = simd_or(r.flags);
    if (!(zl > -3.0e38f && zl < 3.0e38f)) flags |= kFlagZ;
    outMaxP = flags ? 0.0f : mp;
    outFlags = flags;
}

// ------------------------------------------------------------------ CPU-scheme forward-backward
// Port of cpuexact::runFwbwExactWarp (mmseqs FwBwAligner block scheme, AVX2 lane order, blocklen 16).
constant constexpr int kV = 8;   // AVX2 float lanes
constant constexpr int kL = 16;  // block length

inline float ex_sexp(float x) { return precise::exp(x); }
inline float ex_slog(float x) { return precise::log(x); }
inline float ex_vmax(float a, float b) { return a > b ? a : b; }
inline float ex_smax(float a, float b) { return a < b ? b : a; }

inline float simdExp(float x_init) {
    const float P0 = 1.0f / 2.0f, P1 = 1.0f / 6.0f, P2 = 1.0f / 24.0f;
    const float P3 = 1.0f / 120.0f, P4 = 1.0f / 720.0f, P5 = 1.0f / 5040.0f;
    const float negLN2_HI = -0.693359375f, negLN2_LO = 2.12194440e-4f;
    const float LOG2E = 1.44269504088896340736f;
    float r = rint(x_init * LOG2E);
    float x = fma(r, negLN2_HI, x_init);
    x = fma(r, negLN2_LO, x);
    const float x2 = x * x;
    const float x4 = x2 * x2;
    float z = fma(fma(P3, x, P2), x2, fma(fma(P5, x, P4), x4, fma(P1, x, P0)));
    z = fma(z, x2, x);
    const float a = r + (127.0f + 8388608.0f);
    const float n2 = as_type<float>(as_type<uint>(a) << 23);
    z = fma(z, n2, n2);
    if (x_init != x_init) return x_init;
    if (!(fabs(x_init) < 87.3f)) return (as_type<uint>(x_init) >> 31) ? 0.0f : kInf;
    return z;
}

inline float simdLog(float x_init) {
    const float LN2f_HI = 0.693359375f, LN2f_LO = -2.12194440e-4f;
    const float P0 = 3.3333331174E-1f, P1 = -2.4999993993E-1f, P2 = 2.0000714765E-1f;
    const float P3 = -1.6668057665E-1f, P4 = 1.4249322787E-1f, P5 = -1.2420140846E-1f;
    const float P6 = 1.1676998740E-1f, P7 = -1.1514610310E-1f, P8 = 7.0376836292E-2f;
    const float SQRT2_threshold = 0.70710678118654752440f;
    const uint xi = as_type<uint>(x_init);
    float m = as_type<float>((xi & 0x007FFFFFu) | 0x3F000000u);
    const int ei = int((xi << 1) >> 24) - 0x7F;
    float e = (float)ei;
    const bool blend = m > SQRT2_threshold;
    if (!blend) m = m + m;
    m = m - 1.0f;
    if (blend) e = e + 1.0f;
    const float x2 = m * m, x4 = x2 * x2, x8 = x4 * x4;
    const float lo = fma(x8, P8, fma(P1, m, P0));
    float res = fma(fma(fma(P7, m, P6), x2, fma(P5, m, P4)), x4, fma(fma(P3, m, P2), x2, lo));
    const float m2 = m * m;
    res = res * (m2 * m);
    res = fma(e, LN2f_LO, res);
    const float t = fma(-m2, 0.5f, m);
    res = res + t;
    res = fma(e, LN2f_HI, res);
    const bool infOrNan = ((xi << 1) & 0xFF000000u) == 0xFF000000u;
    if (infOrNan) res = x_init;
    if (x_init < 1.17549435e-38f) res = -NAN;
    if ((xi & 0x7F800000u) == 0) res = -kInf;
    return res;
}
inline float hmax8(thread const float* v) {
    const float lo = ex_vmax(ex_vmax(v[0], v[1]), ex_vmax(v[2], v[3]));
    const float hi = ex_vmax(ex_vmax(v[4], v[5]), ex_vmax(v[6], v[7]));
    return ex_smax(lo, hi);
}
inline float hadd8(thread const float* x) {
    const float a0 = x[4] + x[0], a1 = x[5] + x[1], a2 = x[6] + x[2], a3 = x[7] + x[3];
    return (a0 + a2) + (a1 + a3);
}

struct ParScratch {
    device float* zm;     // R x ldZm
    int ldZm;
    device float* zbuf;   // 3 * R * nBlocks
    threadgroup float* stage;  // 32 floats per simdgroup
};

template <bool BWD, class ScoreFn>
void parPass(ScoreFn S, int R, int C, float T, threadgroup const LmExConsts& k, ParScratch scr,
             thread float& maxZmOut, thread float& sumExpOut, thread bool& bad, int lane) {
    const int g = lane >> 4;
    const int c = lane & 15;
    const int l8 = c & 7;
    const int nb = C / kL + (C % kL != 0);
    int blk = g, row = 1;
    int start = 0, mc = 0, cols = 0;
    float cm = 0.0f, logMax = 0.0f, zeI0 = 0.0f;
    float zmFadj = 0.0f, zeFadj = 0.0f, zfFraw = 0.0f;
    float bZmPrev0 = 0.0f, bZe0 = 0.0f, bZf0 = 0.0f, bZmCurr0 = 0.0f;
    float zmP = 0.0f, zeB = 0.0f, zfB = 0.0f;
    float vMaxZm = -kFltMax;
    bool fresh = true;
    while (simd_any(blk < nb)) {
        const int oblk = shfl(blk, (g ^ 1) * 16);
        const int orow = shfl(row, (g ^ 1) * 16);
        bool ready = blk < nb;
        if (ready && blk > 0) {
            const int prev = blk - 1;
            const int completed = (oblk > prev) ? R : (oblk == prev ? orow - 1 : 0);
            ready = completed >= min(row + 1, R);
        }
        if (ready && fresh) {
            start = blk * kL;
            mc = min((blk + 1) * kL, C) - start;
            cols = (mc != kL) ? ((mc + kV - 1) / kV) * kV : kL;
            zmP = 0.0f; zeB = 0.0f; zfB = 0.0f;
            bZmPrev0 = 0.0f; bZe0 = 0.0f; bZf0 = 0.0f;
            float zm1 = kFltMinExp, ze1 = kFltMinExp, zf1 = kFltMinExp;
            if (blk > 0) {
                device const float* zb = scr.zbuf + ((long)(blk - 1) * R) * 3;
                zm1 = zb[0]; ze1 = zb[1]; zf1 = zb[2];
            }
            bZmCurr0 = ex_sexp(zm1);
            zeI0 = ex_sexp(ze1);
            zmFadj = zm1; zeFadj = ze1; zfFraw = zf1;
            cm = 0.0f; logMax = 0.0f;
            fresh = false;
        }
        {
            const int i = row;
            const bool act = ready && c < cols;
            const float expMax = ex_sexp(-cm);
            float nZmP = shflUpW(zmP, 1, 16, lane);
            float nZe = shflUpW(zeB, 1, 16, lane);
            float nZf = shflUpW(zfB, 1, 16, lane);
            if (c == 0) { nZmP = bZmPrev0; nZe = bZe0; nZf = bZf0; }
            float sc;
            if (!BWD) {
                const int j = start + c;
                sc = simdExp(j < C ? S(i - 1, j) / T : kFltMinExp);
            } else {
                const int col = C - 1 - (start + c);
                sc = simdExp(col >= 0 ? S(R - i, col) / T : kFltMinExp);
            }
            float u = (nZmP + nZe) + (nZf + expMax);
            u = u * sc;
            const float uHi = shflDownW(u, 8, 16, lane);
            float t = ex_vmax(-kFltMax, u);
            if (cols == 16) t = ex_vmax(t, uHi);
            float tv[kV];
            for (int q = 0; q < kV; ++q) tv[q] = shflW(t, q, 16, lane);
            const float zmMax = hmax8(tv);
            const float zfNew = fma(zfB, k.expGe, zmP * k.expGo) / zmMax;
            float src = shflUpW(u, 1, 16, lane);
            if (c == 0) src = bZmCurr0;
            float cs = src * k.vj[c];
            float sh = shflUpW(cs, 1, 8, lane);
            const float t1 = cs + (l8 >= 1 ? sh : 0.0f);
            sh = shflUpW(t1, 2, 8, lane);
            const float t2 = t1 + (l8 >= 2 ? sh : 0.0f);
            sh = shflUpW(t2, 4, 8, lane);
            cs = t2 + (l8 >= 4 ? sh : 0.0f);
            const float carry = shflW(cs, 7, 16, lane);
            cs = cs + (c >= 8 ? carry : 0.0f);
            const float zeNew = fma(zeI0, k.expGeArr[c], cs / k.wj[c]) / zmMax;
            if (ready) {
                logMax = ex_slog(zmMax);
                cm = cm + logMax;
                const float zmC = u / zmMax;
                const float v = simdLog(zmC) + cm;
                if (!BWD) {
                    if (act) {
                        scr.zm[(long)(i - 1) * scr.ldZm + start + c] = v;
                        vMaxZm = ex_vmax(vMaxZm, v);
                        if (v != v || v == kInf) bad = true;
                    }
                } else {
                    if (act && c < mc) {
                        device float* z = scr.zm + (long)(R - i) * scr.ldZm + (C - 1 - (start + c));
                        const float nv = *z + v;
                        *z = nv;
                        if (nv != nv || nv == kInf) bad = true;
                    }
                }
                if (c == mc - 1) {
                    device float* zb = scr.zbuf + ((long)blk * R + (i - 1)) * 3;
                    zb[0] = simdLog(zmC) + cm;
                    zb[1] = simdLog(zeNew) + cm;
                    zb[2] = simdLog(zfNew) + cm;
                }
                if (act) { zmP = zmC; zeB = zeNew; zfB = zfNew; }
                if (i < R) {
                    float zmN = kFltMinExp, zeN = kFltMinExp, zfN = kFltMinExp;
                    if (blk > 0) {
                        device const float* zb = scr.zbuf + ((long)(blk - 1) * R + i) * 3;
                        zmN = zb[0]; zeN = zb[1]; zfN = zb[2];
                    }
                    zmN = zmN - cm;
                    zeN = zeN - cm;
                    const float e0 = simdExp(zmN);
                    const float e1 = simdExp(zeN);
                    const float e2 = simdExp(zmFadj - logMax);
                    const float e3 = simdExp(zeFadj - logMax);
                    const float e4 = simdExp(zfFraw - cm);
                    bZmCurr0 = e0; zeI0 = e1; bZmPrev0 = e2; bZe0 = e3; bZf0 = e4;
                    zmFadj = zmN; zeFadj = zeN; zfFraw = zfN;
                    ++row;
                } else {
                    blk += 2;
                    row = 1;
                    fresh = true;
                }
            }
        }
        SYNCW();
    }
    if (!BWD) {
        float m = vMaxZm;
        for (int d = 16; d > 0; d >>= 1) m = fmax(m, shflXor(m, d));
        const float maxZm = ex_smax(-kFltMax, m);
        const int Cpad = ((C + kV - 1) / kV) * kV;
        float vs = 0.0f;
        for (int i = 0; i < R; ++i) {
            for (int base = 0; base < Cpad; base += 32) {
                const int j = base + lane;
                float e = 0.0f;
                if (j < Cpad) e = simdExp(scr.zm[(long)i * scr.ldZm + j] - maxZm);
                scr.stage[lane] = e;
                SYNCW();
                if (lane < kV) {
                    const int nv = min(4, (Cpad - base) / kV);
                    for (int q = 0; q < nv; ++q) vs = vs + scr.stage[q * kV + lane];
                }
                SYNCW();
            }
        }
        float lanes[kV];
        for (int q = 0; q < kV; ++q) lanes[q] = shfl(vs, q);
        maxZmOut = maxZm;
        sumExpOut = 0.0f + hadd8(lanes);
    }
}

// FwBwAligner::runFwBw<false,0>() scheme by one simdgroup. Posteriors go to sink(i, j, p). Returns
// maxP; a NaN / +inf in the log matrix (the CUDA port then reruns serially for NaN parity) gives 0.
template <class ScoreFn, class Sink>
float runFwbwExactWarp(ScoreFn S, Sink sink, int R, int C, float T,
                       threadgroup const LmExConsts& k, ParScratch scr, int lane) {
    bool bad = false;
    float maxZm = 0.0f, sumExp = 0.0f, d0, d1;
    parPass<false>(S, R, C, T, k, scr, maxZm, sumExp, bad, lane);
    SYNCW();
    parPass<true>(S, R, C, T, k, scr, d0, d1, bad, lane);
    SYNCW();
    if (simd_any(bad)) return 0.0f;
    const float lse = maxZm + ex_slog(sumExp);
    const int endPos = (C / kV) * kV;
    float mp = 0.0f;
    for (int i = 0; i < R; ++i) {
        for (int j = lane; j < C; j += 32) {
            const float z = scr.zm[(long)i * scr.ldZm + j];
            const float s = S(i, j) / T;
            const float pv = (j < endPos) ? simdExp(z - (s + lse)) : ex_sexp((z - s) - lse);
            if (pv != pv) bad = true;
            mp = fmax(mp, pv);
            sink(i, j, pv);
        }
    }
    for (int d = 16; d > 0; d >>= 1) mp = fmax(mp, shflXor(mp, d));
    return simd_any(bad) ? 0.0f : mp;
}
