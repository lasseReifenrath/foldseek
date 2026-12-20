// Fast forward-backward with a systolic (skewed) wavefront, after CUDASW++4.0 / gpuPairHMM.
//
// Same model and the same power-of-two block scaling as fwbw_device.cuh, but instead of all lanes
// working on the same row (which needs a warp scan for the horizontal E recurrence every row),
// lane t of a group works on row (step - t). Each lane owns K consecutive columns; at every step it
// receives from its left neighbour, for the row it is about to compute:
//   - the E carry into its first column (ge*E + go*M of the neighbour's last column, row i),
//   - the neighbour's last-column M+E+F of row i, kept as the diagonal input of row i+1,
// each with its power-of-two scale. That is 4 shuffles per step and no scan.
//
// A group has G in {4, 8, 16, 32} lanes (width-G shuffles with the group's mask), so several small
// rectangles run in one warp. Rectangles wider than G*K are processed in chunks of G*K columns;
// the last lane hands the chunk boundary of every row to the next chunk through a per-row buffer.
#pragma once

#include "lolcuda/fwbw_device.cuh"

namespace lolcuda {

// Forward values are stored in production order ("skewed"): chunk c, step s, lane gl, column t at
// fwd[((c * (R + G - 1) + s) * G + gl) * K + t], so every step writes G*K contiguous floats, and the
// backward pass, whose lanes are mirrored, reads one contiguous block per step as well.
// Needs nChunks * (R + G - 1) * G * K floats (and the same number of ints for the scales / K).
struct SysScratch {
    float* fwd;     // forward mantissas, skewed layout
    int* fwdScale;  // per (chunk, step, lane)
    int ld;         // unused (kept for layout compatibility)
    float4* bnd;    // chunk boundaries: bnd[(c - 1) * bndLd + row]
    int bndLd;      // >= R
};
__host__ __device__ inline size_t sysFwdElems(int R, int G, int K, int nChunks) {
    return (size_t)nChunks * (R + G - 1) * G * K;
}

// Choose group size and layout for a C-column rectangle: G = 4..32, K <= kMaxK, chunks of G*K.
__host__ __device__ inline void chooseSysLayout(int C, int& G, int& K, int& nChunks) {
    G = C <= 4 * kMaxK ? 4 : (C <= 8 * kMaxK ? 8 : (C <= 16 * kMaxK ? 16 : 32));
    nChunks = (C + G * kMaxK - 1) / (G * kMaxK);
    K = (C + G * nChunks - 1) / (G * nChunks);
    if (K < 1) K = 1;
}

namespace sysdetail {

__device__ __forceinline__ float shUp(unsigned m, float v, int G) { return __shfl_up_sync(m, v, 1, G); }
__device__ __forceinline__ int shUp(unsigned m, int v, int G) { return __shfl_up_sync(m, v, 1, G); }

// v1 * 2^s1 + v2 * 2^s2 -> (v, s); zero values carry scale 0
__device__ __forceinline__ void addScaled(float& v, int& s, float v2, int s2) { scaledAdd(v, s, v2, s2); }

}  // namespace sysdetail

// Steps per prefetch block: the loads of the next U steps (scores; in the backward pass also the
// forward mantissas and scales) are issued into registers before the current U steps are computed,
// like CUDASW++4.0 streams its query residues ahead (their addresses do not depend on the recurrence).
#ifndef LOL_SYS_PREFETCH
#define LOL_SYS_PREFETCH 1
#endif
template <int K>
constexpr int sysPrefetchSteps() { return LOL_SYS_PREFETCH ? (K <= 2 ? 4 : (K <= 4 ? 2 : 1)) : 1; }

// One pass (forward if !BWD, backward + posterior if BWD) of one group over one rectangle.
template <int K, bool BWD, class ScoreFn, class Sink>
__device__ void sysPass(const ScoreFn& score, Sink& sink, int R, int C, int G, int gl, unsigned gmask, int nChunks,
                        const FwBwConsts& kc, const SysScratch& scr, int zExp, float zLog2Mant, PassResult& res) {
    using namespace sysdetail;
    const int Cp = nChunks * G * K;
    const float laK = K * kc.log2Ge;  // log2 of e^{ge/T * K}
    for (int c = 0; c < nChunks; ++c) {
        const int jl0 = c * G * K + gl * K;
        float pM[K], pE[K], pF[K];
#pragma unroll
        for (int t = 0; t < K; ++t) { pM[t] = 0.0f; pE[t] = 0.0f; pF[t] = 0.0f; }
        int ps = 0;
        // values published to the right neighbour after my last step
        float outD = 0.0f, outC = 0.0f;
        int outDs = 0, outCs = 0;
        // diagonal input (left neighbour's last column M+E+F of the previous row)
        float diagD = 0.0f;
        int diagDs = 0;
        const int steps = R + G - 1;
        constexpr int U = sysPrefetchSteps<K>();
        float nRaw[U][K], nFw[U][K];
        int nFs[U];
        auto loadBlock = [&](int s0) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int ilu = s0 + u - gl;
                const bool act = ilu >= 0 && ilu < R;
                const int iu = BWD ? (R - 1 - ilu) : ilu;
#pragma unroll
                for (int t = 0; t < K; ++t) {
                    const int j = BWD ? (Cp - 1 - jl0 - t) : (jl0 + t);
                    nRaw[u][t] = (act && j < C) ? score(iu, j) : 0.0f;
                }
                if (BWD) {
                    nFs[u] = 0;
#pragma unroll
                    for (int t = 0; t < K; ++t) nFw[u][t] = 0.0f;
                    if (act) {
                        const int fc = nChunks - 1 - c, fgl = G - 1 - gl, fstep = iu + fgl;
                        const size_t fidx = ((size_t)fc * (R + G - 1) + fstep) * G + fgl;
                        nFs[u] = scr.fwdScale[fidx];
                        const float* fm = scr.fwd + fidx * K;
#pragma unroll
                        for (int t = 0; t < K; ++t)
                            if (Cp - 1 - jl0 - t < C) nFw[u][t] = fm[K - 1 - t];
                    }
                }
            }
        };
        loadBlock(0);
        for (int s0 = 0; s0 < steps; s0 += U) {
          float raw[U][K], fwv[U][K];
          int fsv[U];
#pragma unroll
          for (int u = 0; u < U; ++u) {
              fsv[u] = nFs[u];
#pragma unroll
              for (int t = 0; t < K; ++t) { raw[u][t] = nRaw[u][t]; fwv[u][t] = nFw[u][t]; }
          }
          if (s0 + U < steps) loadBlock(s0 + U);
#pragma unroll
          for (int u = 0; u < U; ++u) {
            const int s = s0 + u;
            if (s >= steps) break;
            // receive what the left neighbour produced in the previous step (= my current row)
            float inD = shUp(gmask, outD, G);
            int inDs = shUp(gmask, outDs, G);
            float inC = shUp(gmask, outC, G);
            int inCs = shUp(gmask, outCs, G);
            const int il = s - gl;
            const bool active = il >= 0 && il < R;
            if (gl == 0) {
                inD = 0.0f; inDs = 0; inC = 0.0f; inCs = 0;
                if (c > 0 && active) {
                    const float4 b = scr.bnd[(size_t)(c - 1) * scr.bndLd + il];
                    inD = b.x; inDs = __float_as_int(b.y);
                    inC = b.z; inCs = __float_as_int(b.w);
                }
            }
            if (!active) {
                // publish zeros so that row -1 / rows >= R look empty to the right neighbour
                outD = 0.0f; outDs = 0; outC = 0.0f; outCs = 0;
                diagD = inD; diagDs = inDs;
                continue;
            }
            const int i = BWD ? (R - 1 - il) : il;

            float eS[K];
#pragma unroll
            for (int t = 0; t < K; ++t) {
                const int j = BWD ? (Cp - 1 - jl0 - t) : (jl0 + t);
                eS[t] = (j < C) ? cpuLikeExp(divT(raw[u][t], kc)) : 0.0f;
            }

            // diagonal input of my first column: neighbour's previous-row last column
            const float nbD = diagD;
            const int nbs = diagDs;
            diagD = inD; diagDs = inDs;  // becomes the diagonal of the next row

            int w = max(ps, nbs);
            const int wq = w;
            const float fL = pow2i(ps - w);
            const float fN = pow2i(nbs - w);
            const float one = pow2i(-w);

            float q[K], M[K], F[K], E[K];
            q[0] = nbD * fN + one;
#pragma unroll
            for (int t = 1; t < K; ++t) q[t] = (pM[t - 1] + pE[t - 1] + pF[t - 1]) * fL + one;
#pragma unroll
            for (int t = 0; t < K; ++t) {
                M[t] = q[t] * eS[t];
                F[t] = (pM[t] * kc.expGo + pF[t] * kc.expGe) * fL;
            }

            if (BWD) {
                // forward produced row i, chunk nChunks-1-c, at step i + (G-1-gl) in lane G-1-gl
                // (prefetched in loadBlock)
                const float fct = exp2f((float)(fsv[u] + wq - zExp) - zLog2Mant);
#pragma unroll
                for (int t = 0; t < K; ++t) {
                    const int j = Cp - 1 - jl0 - t;
                    if (j < C) {
                        const float p = fwv[u][t] * q[t] * fct;
                        if (!(p <= 3.0e38f)) res.flags |= kFlagPNonFinite;
                        else if (p > 1.0f + kPTolerance) res.flags |= kFlagPAboveOne;
                        res.maxP = fmaxf(res.maxP, p);
                        sink(i, j, p);
                    }
                }
            }

            // E: carry from the left neighbour (row i), then the serial chain over my columns
            float cv = inC;
            int cs = inCs;
            if (cv != 0.0f && cs > w) {
                const float f = pow2i(w - cs);
#pragma unroll
                for (int t = 0; t < K; ++t) { M[t] *= f; F[t] *= f; }
                w = cs;
            }
            float x = (cv == 0.0f) ? 0.0f : cv * pow2i(cs - w);
#pragma unroll
            for (int t = 0; t < K; ++t) {
                E[t] = x;
                x = x * kc.expGe + M[t] * kc.expGo;
            }
            (void)laK;
            outC = x;
            outCs = (x == 0.0f) ? 0 : w;

            if (gl == G - 1 && c < nChunks - 1) {
                const float D = M[K - 1] + E[K - 1] + F[K - 1];
                scr.bnd[(size_t)c * scr.bndLd + il] =
                    make_float4(D, __int_as_float(D == 0.0f ? 0 : w), x, __int_as_float(x == 0.0f ? 0 : w));
            }

            // renormalise my segment
            float mx = 0.0f;
            bool nan = false;
#pragma unroll
            for (int t = 0; t < K; ++t) {
                mx = fmaxf(mx, fmaxf(M[t], fmaxf(E[t], F[t])));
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
#pragma unroll
            for (int t = 0; t < K; ++t) { pM[t] = M[t] * fac; pE[t] = E[t] * fac; pF[t] = F[t] * fac; }
            ps = sn;
            outD = pM[K - 1] + pE[K - 1] + pF[K - 1];
            outDs = (outD == 0.0f) ? 0 : sn;

            if (!BWD) {
                const size_t fidx = ((size_t)c * (R + G - 1) + s) * G + gl;
                float* fm = scr.fwd + fidx * K;
                float rs = 0.0f;
#pragma unroll
                for (int t = 0; t < K; ++t) { fm[t] = pM[t]; rs += pM[t]; }
                scr.fwdScale[fidx] = sn;
                scaledAdd(res.zv, res.zs, rs, rs == 0.0f ? 0 : sn);
            }
          }
        }
        __syncwarp(gmask);  // chunk boundary writes (last lane) before the next chunk reads (lane 0)
    }
}

// Group-level forward-backward of one rectangle. Returns maxP (0 if any FwBwFlag) in all lanes of
// the group and the flags.
template <int K, class ScoreFn, class Sink>
__device__ float fwbwGroup(const ScoreFn& score, Sink& sink, int R, int C, int G, int gl, unsigned gmask,
                           int nChunks, const FwBwConsts& kc, const SysScratch& scr, unsigned& flags) {
    PassResult r{0.0f, 0, 0.0f, 0u};
    sysPass<K, false>(score, sink, R, C, G, gl, gmask, nChunks, kc, scr, 0, 0.0f, r);
    for (int d = G / 2; d > 0; d >>= 1) {
        const float v2 = __shfl_xor_sync(gmask, r.zv, d, G);
        const int s2 = __shfl_xor_sync(gmask, r.zs, d, G);
        scaledAdd(r.zv, r.zs, v2, s2);
    }
    __syncwarp(gmask);
    const float zl = log2f(r.zv);
    sysPass<K, true>(score, sink, R, C, G, gl, gmask, nChunks, kc, scr, r.zs, zl, r);
    float mp = r.maxP;
    unsigned fl = r.flags;
    for (int d = G / 2; d > 0; d >>= 1) {
        mp = fmaxf(mp, __shfl_xor_sync(gmask, mp, d, G));
        fl |= __shfl_xor_sync(gmask, fl, d, G);
    }
    if (!(zl > -3.0e38f && zl < 3.0e38f)) fl |= kFlagZ;
    flags = fl;
    __syncwarp(gmask);
    return fl ? 0.0f : mp;
}

// Dispatch on K (runtime) to the templates.
template <class ScoreFn, class Sink>
__device__ float fwbwGroupDispatch(const ScoreFn& score, Sink& sink, int R, int C, int G, int K, int gl,
                                   unsigned gmask, int nChunks, const FwBwConsts& kc, const SysScratch& scr,
                                   unsigned& flags) {
    switch (K) {
        case 1: return fwbwGroup<1>(score, sink, R, C, G, gl, gmask, nChunks, kc, scr, flags);
        case 2: return fwbwGroup<2>(score, sink, R, C, G, gl, gmask, nChunks, kc, scr, flags);
        case 3: return fwbwGroup<3>(score, sink, R, C, G, gl, gmask, nChunks, kc, scr, flags);
        case 4: return fwbwGroup<4>(score, sink, R, C, G, gl, gmask, nChunks, kc, scr, flags);
        case 5: return fwbwGroup<5>(score, sink, R, C, G, gl, gmask, nChunks, kc, scr, flags);
        case 6: return fwbwGroup<6>(score, sink, R, C, G, gl, gmask, nChunks, kc, scr, flags);
        case 7: return fwbwGroup<7>(score, sink, R, C, G, gl, gmask, nChunks, kc, scr, flags);
        default: return fwbwGroup<8>(score, sink, R, C, G, gl, gmask, nChunks, kc, scr, flags);
    }
}

}  // namespace lolcuda
