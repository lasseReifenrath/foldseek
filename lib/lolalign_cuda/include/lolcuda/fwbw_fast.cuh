// Unified, ABI-free, chunk-scaled forward-backward (fixed K = 2) for server GPUs (sm_80 / sm_90).
//
// Designed for lolalignFastKernel (fast / turbo modes only; exact / hybrid stay on fwbw_device.cuh):
//   - Zero IEEE slow-path ABI calls: __expf (with +/-87.3 saturation) and always-reciprocal invT.
//   - Single code copy for forward and backward (runtime bool bwd) and for ge == 0 / ge != 0
//     (precomputed 5-stage affine-scan decays a1..a16: zero exp2f calls in the row loop).
//   - One warp-uniform power-of-two scale per 64-column chunk per row (32x less scale traffic than
//     per-lane-segment fwdScale), with lazy renormalization outside [2^-E, 2^E].
//   - Vectorized forward-buffer loads/stores (float2 / __nv_bfloat162), raw during prefetch.
//   - All 32-bit FwIdx offsets (host guards Q * CpMax < 2^31) and value-passed FastFwBwArgs.
//   - Any numerical/precision flag (incl. kFlagPrecision) triggers a cold __noinline__ per-lane-scale
//     fallback (fwbwFallbackWarp) that also uses zero IEEE ABI calls.
#pragma once

#include "lolcuda/fwbw_device.cuh"

namespace lolcuda {

// Fast exp matching mmseqs simdf32_exp saturation (|x| >= 87.3 -> +inf / 0), zero ABI calls.
__device__ __forceinline__ float cpuLikeExpFast(float x) {
    if (x >= 87.3f) return __int_as_float(0x7f800000);
    if (x <= -87.3f) return 0.0f;
    return __expf(x);
}

// Always populates invT = 1/T so s * kc.invT is a single FMUL (never IEEE div.rn).
__device__ __forceinline__ FwBwConsts makeFastConsts(float go, float ge, float T) {
    FwBwConsts k;
    k.scoreT = T;
    k.invT = 1.0f / T;
    k.expGo = __expf(go * k.invT);
    k.expGe = __expf(ge * k.invT);
    k.log2Ge = (ge * k.invT) * 1.4426950408889634f;
    return k;
}

// Vectorized K = 2 forward-buffer accessors.
// Callers guarantee fwd is 16-byte aligned and idxEven is even (Cp = 64 * nChunks, jl0 = c*64 + lane*2).
template <class FT> struct FwdVec2;

template <> struct FwdVec2<float> {
    using Raw = float2;
    __device__ static __forceinline__ void store(float* fwdBase, int idxEven, float v0, float v1) {
        *reinterpret_cast<float2*>(fwdBase + idxEven) = make_float2(v0, v1);
    }
    __device__ static __forceinline__ Raw loadRev(const float* fwdBase, int idxEven) {
        return *reinterpret_cast<const float2*>(fwdBase + idxEven);
    }
    __device__ static __forceinline__ void unpackRev(Raw raw, float& f0, float& f1) {
        // Physical [j1, j0] stored as (raw.x, raw.y); backward t=0 is j0, t=1 is j1.
        f0 = raw.y;
        f1 = raw.x;
    }
    __device__ static __forceinline__ Raw zeroRaw() { return make_float2(0.0f, 0.0f); }
    static constexpr float kTol = kPTolerance;
};

template <> struct FwdVec2<__nv_bfloat16> {
    using Raw = uint32_t;
    __device__ static __forceinline__ void store(float* fwdBase, int idxEven, float v0, float v1) {
        __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(fwdBase) + idxEven;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(v0, v1);
#else
        p[0] = __float2bfloat16_rn(v0);
        p[1] = __float2bfloat16_rn(v1);
#endif
    }
    __device__ static __forceinline__ Raw loadRev(const float* fwdBase, int idxEven) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(fwdBase) + idxEven;
        return *reinterpret_cast<const uint32_t*>(p);
    }
    __device__ static __forceinline__ void unpackRev(Raw raw, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        union { uint32_t u; __nv_bfloat162 b2; } cvt;
        cvt.u = raw;
        const float2 f2 = __bfloat1622float2(cvt.b2);
        f0 = f2.y;
        f1 = f2.x;
#else
        union { uint32_t u; __nv_bfloat16 b[2]; } cvt;
        cvt.u = raw;
        f0 = __bfloat162float(cvt.b[1]);
        f1 = __bfloat162float(cvt.b[0]);
#endif
    }
    __device__ static __forceinline__ Raw zeroRaw() { return 0u; }
    static constexpr float kTol = 5e-3f;
};

// Unified score + sink descriptor passed by value (all 32-bit offsets; host guards Q * CpMax < 2^31).
struct FastFwBwArgs {
    bool isSeed;
    bool glue;
    int r0, c0, ld;  // matrix row stride (T)
    const float* lol;
    float* prob;
    const float* s0Exp;
    const unsigned char *qaa, *qss, *taa, *tss;
    int* candCnt;
    int* candCol;
    float* candP;
};

// Helper: posterior sink matching ProbSink in lolalign_kernel.cu (kCandMinP = 0.4, kCandPerRow = 2).
__device__ __forceinline__ void fastSinkWrite(const FastFwBwArgs& args, int i, int j, float p) {
    if (args.isSeed) {
        args.prob[i * args.ld + j] = p;
    } else if (p > 0.4f) {
        const int row = args.r0 + i;
        const int k = atomicAdd(&args.candCnt[row], 1);
        if (k < 2) {
            args.candCol[row * 2 + k] = args.c0 + j;
            args.candP[row * 2 + k] = p;
        }
    }
}

// Single-copy chunk-scaled forward-backward pass (fixed K = 2, Cp = 64 * nChunks).
// One warp-uniform scale per (row, 64-column chunk). Any underflow risk (kFlagPrecision) or overflow
// sets res.flags so the driver reruns with fwbwFallbackWarp.
template <class FT>
__device__ void fwbwFastPass(const FastFwBwArgs args, const bool bwd, int R, int C, int nChunks,
                             const FwBwConsts kc, float* fwd, int* chunkScale, float4* bnd,
                             int zExp, float zLog2Mant, PassResult& res) {
    const int lane = threadIdx.x & 31;
    const int Cp = nChunks * 64;
    // Constant 5-stage Hillis-Steele affine-scan decays for uniform K = 2 lanes (a_d = expGe^(2*d)).
    const float a1 = kc.expGe * kc.expGe;
    const float a2 = a1 * a1;
    const float a4 = a2 * a2;
    const float a8 = a4 * a4;
    const float a16 = a8 * a8;
    const bool useGlue = !args.isSeed && args.glue;

    for (int c = 0; c < nChunks; ++c) {
        const int jl0 = c * 64 + lane * 2;
        const int j0 = bwd ? (Cp - 1 - jl0) : jl0;
        const int j1 = bwd ? (Cp - 2 - jl0) : (jl0 + 1);
        const bool v0 = j0 < C;
        const bool v1 = j1 < C;
        unsigned colPacked = 0u;
        if (args.isSeed) {
            const unsigned cc0 = v0 ? (unsigned)(args.taa[j0] * 21 + args.tss[j0]) : 0u;
            const unsigned cc1 = v1 ? (unsigned)(args.taa[j1] * 21 + args.tss[j1]) : 0u;
            colPacked = cc0 | (cc1 << 16);
        }
        const int fwdChunk = bwd ? (nChunks - 1 - c) : c;
        const int bwdFwdOff = Cp - jl0 - 2;

        float pM0 = 0.0f, pM1 = 0.0f, pE0 = 0.0f, pE1 = 0.0f, pF0 = 0.0f, pF1 = 0.0f;
        int ws = 0;
        float bPrevD = 0.0f;
        int bPrevDs = 0;

        float nS0 = 0.0f, nS1 = 0.0f;
        typename FwdVec2<FT>::Raw nF = FwdVec2<FT>::zeroRaw();
        int nFs = 0;
        float nZ = 1.0f;
        float4 nB = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        auto loadRow = [&](int il) {
            const int i = bwd ? (R - 1 - il) : il;
            if (args.isSeed) {
                const int rb = (args.qaa[i] * 21 + args.qss[i]) * 441;
                nS0 = v0 ? __ldg(&args.s0Exp[rb + (int)(colPacked & 0xffffu)]) : 0.0f;
                nS1 = v1 ? __ldg(&args.s0Exp[rb + (int)(colPacked >> 16)]) : 0.0f;
            } else {
                const float* lr = args.lol + (args.r0 + i) * args.ld + args.c0;
                nS0 = v0 ? lr[j0] : 0.0f;
                nS1 = v1 ? lr[j1] : 0.0f;
            }
            if (useGlue) nZ = args.lol[(args.r0 + i) * args.ld + args.c0];
            if (lane == 0 && c > 0) nB = bnd[(c - 1) * R + il];
            if (bwd) {
                nFs = chunkScale[i * nChunks + fwdChunk];
                nF = FwdVec2<FT>::loadRev(fwd, i * Cp + bwdFwdOff);
            }
        };

        if (R > 0) loadRow(0);

        for (int il = 0; il < R; ++il) {
            const int i = bwd ? (R - 1 - il) : il;
            const float rawS0 = nS0, rawS1 = nS1;
            const typename FwdVec2<FT>::Raw rawF = nF;
            const int fwdS = nFs;
            const float zRaw = nZ;
            const float4 bRow = nB;
            if (il + 1 < R) loadRow(il + 1);

            // --- zero row (glue): only the vertical gap passes ---
            if (useGlue && zRaw == 0.0f) {
                if (lane == 0 && c > 0) {
                    bPrevD = bRow.x;
                    bPrevDs = __float_as_int(bRow.y);
                }
                pF0 = fmaf(pF0, kc.expGe, pM0 * kc.expGo);
                pF1 = fmaf(pF1, kc.expGe, pM1 * kc.expGo);
                pM0 = 0.0f; pM1 = 0.0f;
                pE0 = 0.0f; pE1 = 0.0f;
                if (c < nChunks - 1 && lane == 31) {
                    bnd[c * R + il] = make_float4(pF1, __int_as_float(pF1 == 0.0f ? 0 : ws), 0.0f, __int_as_float(0));
                }
                if (!bwd) {
                    FwdVec2<FT>::store(fwd, i * Cp + jl0, 0.0f, 0.0f);
                    if (lane == 0) chunkScale[i * nChunks + c] = ws;
                }
                continue;
            }

            // --- scores (table exp in seed mode, fast exp in refinement) ---
            const float eS0 = v0 ? (args.isSeed ? rawS0 : cpuLikeExpFast(rawS0 * kc.invT)) : 0.0f;
            const float eS1 = v1 ? (args.isSeed ? rawS1 : cpuLikeExpFast(rawS1 * kc.invT)) : 0.0f;

            // --- left neighbour and chunk-boundary scale alignment ---
            float nbD = __shfl_up_sync(0xffffffffu, pM1 + pE1 + pF1, 1);
            float c0v = 0.0f;
            int c0s = 0;
            int prevDs = 0;
            int reqS = ws;
            if (lane == 0) {
                nbD = bPrevD;
                prevDs = bPrevDs;
                if (nbD != 0.0f && prevDs > reqS) reqS = prevDs;
                if (c > 0) {
                    c0v = bRow.z;
                    c0s = __float_as_int(bRow.w);
                    if (c0v != 0.0f && c0s > reqS) reqS = c0s;
                    bPrevD = bRow.x;
                    bPrevDs = __float_as_int(bRow.y);
                }
            }
            const int w = __shfl_sync(0xffffffffu, reqS, 0);
            if (w > ws) {
                const float fac = pow2i(ws - w);
                pM0 *= fac; pM1 *= fac;
                pE0 *= fac; pE1 *= fac;
                pF0 *= fac; pF1 *= fac;
                if (lane > 0) nbD *= fac;
                ws = w;
            }
            if (lane == 0) {
                if (c > 0) {
                    nbD = (nbD == 0.0f) ? 0.0f : nbD * pow2i(prevDs - ws);
                    c0v = (c0v == 0.0f) ? 0.0f : c0v * pow2i(c0s - ws);
                } else {
                    nbD = 0.0f;
                    c0v = 0.0f;
                }
            }

            // --- M / F recurrence ---
            const float one = pow2i(-ws);
            const float q0 = nbD + one;
            const float q1 = (pM0 + pE0 + pF0) + one;
            const float M0 = q0 * eS0;
            const float M1 = q1 * eS1;
            const float F0 = fmaf(pF0, kc.expGe, pM0 * kc.expGo);
            const float F1 = fmaf(pF1, kc.expGe, pM1 * kc.expGo);

            // --- backward posteriors ---
            if (bwd) {
                float fwdM0, fwdM1;
                FwdVec2<FT>::unpackRev(rawF, fwdM0, fwdM1);
                const float fct = exp2f((float)(fwdS + ws - zExp) - zLog2Mant);
                if (v0) {
                    const float p = fwdM0 * q0 * fct;
                    if (!(p <= 3.0e38f)) res.flags |= kFlagPNonFinite;
                    else if (p > 1.0f + FwdVec2<FT>::kTol) res.flags |= kFlagPAboveOne;
                    if ((eS0 > 0.0f && fwdM0 < 7.5e-37f && 7.5e-37f * q0 * fct > kUPrecision) ||
                        (ws > 0 && q0 < 7.5e-37f && fwdM0 * 7.5e-37f * fct > kUPrecision))
                        res.flags |= kFlagPrecision;
                    res.maxP = fmaxf(res.maxP, p);
                    fastSinkWrite(args, i, j0, p);
                }
                if (v1) {
                    const float p = fwdM1 * q1 * fct;
                    if (!(p <= 3.0e38f)) res.flags |= kFlagPNonFinite;
                    else if (p > 1.0f + FwdVec2<FT>::kTol) res.flags |= kFlagPAboveOne;
                    if ((eS1 > 0.0f && fwdM1 < 7.5e-37f && 7.5e-37f * q1 * fct > kUPrecision) ||
                        (ws > 0 && q1 < 7.5e-37f && fwdM1 * 7.5e-37f * fct > kUPrecision))
                        res.flags |= kFlagPrecision;
                    res.maxP = fmaxf(res.maxP, p);
                    fastSinkWrite(args, i, j1, p);
                }
            }

            // --- branchless 5-stage E scan (zero pow2i, zero exp2f) ---
            float B = fmaf(M0 * kc.expGo, kc.expGe, M1 * kc.expGo);
            if (lane == 0 && c0v != 0.0f) B = fmaf(c0v, a1, B);
            {
                const float bl1 = __shfl_up_sync(0xffffffffu, B, 1);
                if (lane >= 1) B = fmaf(bl1, a1, B);
                const float bl2 = __shfl_up_sync(0xffffffffu, B, 2);
                if (lane >= 2) B = fmaf(bl2, a2, B);
                const float bl4 = __shfl_up_sync(0xffffffffu, B, 4);
                if (lane >= 4) B = fmaf(bl4, a4, B);
                const float bl8 = __shfl_up_sync(0xffffffffu, B, 8);
                if (lane >= 8) B = fmaf(bl8, a8, B);
                const float bl16 = __shfl_up_sync(0xffffffffu, B, 16);
                if (lane >= 16) B = fmaf(bl16, a16, B);
            }
            float cv = __shfl_up_sync(0xffffffffu, B, 1);
            if (lane == 0) cv = c0v;
            const float E0 = cv;
            float x = fmaf(cv, kc.expGe, M0 * kc.expGo);
            const float E1 = x;
            x = fmaf(x, kc.expGe, M1 * kc.expGo);

            // --- lazy renormalization ---
            float nM0 = M0, nM1 = M1, nE0 = E0, nE1 = E1, nF0 = F0, nF1 = F1;
            const float mx = fmaxf(fmaxf(nM0, nM1), fmaxf(fmaxf(nE0, nE1), fmaxf(nF0, nF1)));
            if ((nM0 != nM0) | (nM1 != nM1) | (nE0 != nE0) | (nE1 != nE1) | (nF0 != nF0) | (nF1 != nF1))
                res.flags |= kFlagNaN;
            if (mx >= 1.0e38f) res.flags |= kFlagHuge;

            const bool hi = mx > pow2i(LOL_U_RENORM_EXP);
            const bool lo = ws > 0 && mx < pow2i(-LOL_U_RENORM_EXP);
            if (__any_sync(0xffffffffu, hi) || __all_sync(0xffffffffu, lo)) {
                const float wmx = warpReduceMax(mx);
                if (!(wmx > 0.0f)) {
                    ws = 0;
                } else if (wmx < 1.0e38f) {
                    const int ns = max(0, ws + floatExp(wmx));
                    const float fac = pow2i(ws - ns);
                    nM0 *= fac; nM1 *= fac;
                    nE0 *= fac; nE1 *= fac;
                    nF0 *= fac; nF1 *= fac;
                    x *= fac;
                    ws = ns;
                }
            }

            // --- publish chunk boundary ---
            if (c < nChunks - 1 && lane == 31) {
                const float D = nM1 + nE1 + nF1;
                bnd[c * R + il] = make_float4(D, __int_as_float(D == 0.0f ? 0 : ws),
                                              x, __int_as_float(x == 0.0f ? 0 : ws));
            }

            pM0 = nM0; pM1 = nM1;
            pE0 = nE0; pE1 = nE1;
            pF0 = nF0; pF1 = nF1;

            if (!bwd) {
                FwdVec2<FT>::store(fwd, i * Cp + jl0, pM0, pM1);
                if (lane == 0) chunkScale[i * nChunks + c] = ws;
                const float rs = pM0 + pM1;
                scaledAdd(res.zv, res.zs, rs, rs == 0.0f ? 0 : ws);
            }
        }
        __syncwarp();
    }
}

// Cold per-(row, lane-segment) fallback pass (fixed K = 2, runtime bwd, 32-bit FwIdx, zero ABI calls).
// Used only when fwbwFastPass sets any flag (typically < 1% of calls).
template <class FT>
__device__ __noinline__ void fwbwFallbackPass(const FastFwBwArgs args, const bool bwd, int R, int C, int nChunks,
                                              const FwBwConsts kc, float* fwd, int* segScale, float4* bnd,
                                              int zExp, float zLog2Mant, PassResult& res) {
    const int lane = threadIdx.x & 31;
    const int Cp = nChunks * 64;
    const int segPerRow = Cp / 2;
    const float a1 = kc.expGe * kc.expGe;
    const float a2 = a1 * a1;
    const float a4 = a2 * a2;
    const float a8 = a4 * a4;
    const float a16 = a8 * a8;
    const bool useGlue = !args.isSeed && args.glue;

    for (int c = 0; c < nChunks; ++c) {
        const int jl0 = c * 64 + lane * 2;
        const int seg = bwd ? (Cp - jl0) / 2 - 1 : jl0 / 2;
        const int j0 = bwd ? (Cp - 1 - jl0) : jl0;
        const int j1 = bwd ? (Cp - 2 - jl0) : (jl0 + 1);
        const bool v0 = j0 < C;
        const bool v1 = j1 < C;
        unsigned colPacked = 0u;
        if (args.isSeed) {
            const unsigned cc0 = v0 ? (unsigned)(args.taa[j0] * 21 + args.tss[j0]) : 0u;
            const unsigned cc1 = v1 ? (unsigned)(args.taa[j1] * 21 + args.tss[j1]) : 0u;
            colPacked = cc0 | (cc1 << 16);
        }
        const int bwdFwdOff = Cp - jl0 - 2;

        float pM0 = 0.0f, pM1 = 0.0f, pE0 = 0.0f, pE1 = 0.0f, pF0 = 0.0f, pF1 = 0.0f;
        int ps = 0;
        float bPrevD = 0.0f;
        int bPrevDs = 0;

        float nS0 = 0.0f, nS1 = 0.0f;
        typename FwdVec2<FT>::Raw nF = FwdVec2<FT>::zeroRaw();
        int nFs = 0;
        float nZ = 1.0f;
        float4 nB = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        auto loadRow = [&](int il) {
            const int i = bwd ? (R - 1 - il) : il;
            if (args.isSeed) {
                const int rb = (args.qaa[i] * 21 + args.qss[i]) * 441;
                nS0 = v0 ? __ldg(&args.s0Exp[rb + (int)(colPacked & 0xffffu)]) : 0.0f;
                nS1 = v1 ? __ldg(&args.s0Exp[rb + (int)(colPacked >> 16)]) : 0.0f;
            } else {
                const float* lr = args.lol + (args.r0 + i) * args.ld + args.c0;
                nS0 = v0 ? lr[j0] : 0.0f;
                nS1 = v1 ? lr[j1] : 0.0f;
            }
            if (useGlue) nZ = args.lol[(args.r0 + i) * args.ld + args.c0];
            if (lane == 0 && c > 0) nB = bnd[(c - 1) * R + il];
            if (bwd) {
                nFs = segScale[i * segPerRow + seg];
                nF = FwdVec2<FT>::loadRev(fwd, i * Cp + bwdFwdOff);
            }
        };

        if (R > 0) loadRow(0);

        for (int il = 0; il < R; ++il) {
            const int i = bwd ? (R - 1 - il) : il;
            const float rawS0 = nS0, rawS1 = nS1;
            const typename FwdVec2<FT>::Raw rawF = nF;
            const int fwdS = nFs;
            const float zRaw = nZ;
            const float4 bRow = nB;
            if (il + 1 < R) loadRow(il + 1);

            if (useGlue && zRaw == 0.0f) {
                if (lane == 0 && c > 0) {
                    bPrevD = bRow.x;
                    bPrevDs = __float_as_int(bRow.y);
                }
                pF0 = fmaf(pF0, kc.expGe, pM0 * kc.expGo);
                pF1 = fmaf(pF1, kc.expGe, pM1 * kc.expGo);
                pM0 = 0.0f; pM1 = 0.0f;
                pE0 = 0.0f; pE1 = 0.0f;
                if (c < nChunks - 1 && lane == 31) {
                    bnd[c * R + il] = make_float4(pF1, __int_as_float(pF1 == 0.0f ? 0 : ps), 0.0f, __int_as_float(0));
                }
                if (!bwd) {
                    FwdVec2<FT>::store(fwd, i * Cp + jl0, 0.0f, 0.0f);
                    segScale[i * segPerRow + seg] = ps;
                }
                continue;
            }

            const float eS0 = v0 ? (args.isSeed ? rawS0 : cpuLikeExpFast(rawS0 * kc.invT)) : 0.0f;
            const float eS1 = v1 ? (args.isSeed ? rawS1 : cpuLikeExpFast(rawS1 * kc.invT)) : 0.0f;

            const float pDlast = pM1 + pE1 + pF1;
            float nbD = __shfl_up_sync(0xffffffffu, pDlast, 1);
            int nbs = __shfl_up_sync(0xffffffffu, ps, 1);
            float c0v = 0.0f;
            int c0s = 0;
            if (lane == 0) {
                nbD = bPrevD;
                nbs = bPrevDs;
                if (c > 0) {
                    c0v = bRow.z;
                    c0s = __float_as_int(bRow.w);
                    bPrevD = bRow.x;
                    bPrevDs = __float_as_int(bRow.y);
                }
            }

            int w = max(ps, nbs);
            const int wq = w;
            const float fL = pow2i(ps - w);
            const float fN = pow2i(nbs - w);
            const float one = pow2i(-w);

            const float q0 = nbD * fN + one;
            const float q1 = (pM0 + pE0 + pF0) * fL + one;
            float M0 = q0 * eS0;
            float M1 = q1 * eS1;
            float F0 = fmaf(pF0, kc.expGe, pM0 * kc.expGo) * fL;
            float F1 = fmaf(pF1, kc.expGe, pM1 * kc.expGo) * fL;

            if (bwd) {
                float fwdM0, fwdM1;
                FwdVec2<FT>::unpackRev(rawF, fwdM0, fwdM1);
                const float fct = exp2f((float)(fwdS + wq - zExp) - zLog2Mant);
                if (v0) {
                    const float p = fwdM0 * q0 * fct;
                    if (!(p <= 3.0e38f)) res.flags |= kFlagPNonFinite;
                    else if (p > 1.0f + FwdVec2<FT>::kTol) res.flags |= kFlagPAboveOne;
                    res.maxP = fmaxf(res.maxP, p);
                    fastSinkWrite(args, i, j0, p);
                }
                if (v1) {
                    const float p = fwdM1 * q1 * fct;
                    if (!(p <= 3.0e38f)) res.flags |= kFlagPNonFinite;
                    else if (p > 1.0f + FwdVec2<FT>::kTol) res.flags |= kFlagPAboveOne;
                    res.maxP = fmaxf(res.maxP, p);
                    fastSinkWrite(args, i, j1, p);
                }
            }

            // Scaled 5-stage affine scan with constant decay factors a1..a16.
            float B = fmaf(M0 * kc.expGo, kc.expGe, M1 * kc.expGo);
            int sB = (B == 0.0f) ? 0 : w;
            if (lane == 0 && c0v != 0.0f) {
                if (B == 0.0f) { B = c0v * a1; sB = c0s; }
                else {
                    const int ns = max(sB, c0s);
                    B = fmaf(c0v * a1, pow2i(c0s - ns), B * pow2i(sB - ns));
                    sB = ns;
                }
            }
            auto scanStep = [&](int d, float ad) {
                const float Bl = __shfl_up_sync(0xffffffffu, B, d);
                const int sl = __shfl_up_sync(0xffffffffu, sB, d);
                if (lane >= d && Bl != 0.0f) {
                    if (B == 0.0f) { B = Bl * ad; sB = sl; }
                    else {
                        const int ns = max(sB, sl);
                        B = fmaf(Bl * ad, pow2i(sl - ns), B * pow2i(sB - ns));
                        sB = ns;
                    }
                }
            };
            scanStep(1, a1);
            scanStep(2, a2);
            scanStep(4, a4);
            scanStep(8, a8);
            scanStep(16, a16);

            float cv = __shfl_up_sync(0xffffffffu, B, 1);
            int cs = __shfl_up_sync(0xffffffffu, sB, 1);
            if (lane == 0) { cv = c0v; cs = c0s; }
            if (cv != 0.0f && cs > w) {
                const float f = pow2i(w - cs);
                M0 *= f; M1 *= f;
                F0 *= f; F1 *= f;
                w = cs;
            }
            float x = (cv == 0.0f) ? 0.0f : cv * pow2i(cs - w);
            const float E0 = x;
            x = fmaf(x, kc.expGe, M0 * kc.expGo);
            const float E1 = x;
            x = fmaf(x, kc.expGe, M1 * kc.expGo);

            if (c < nChunks - 1 && lane == 31) {
                const float D = M1 + E1 + F1;
                bnd[c * R + il] = make_float4(D, __int_as_float(D == 0.0f ? 0 : w),
                                              x, __int_as_float(x == 0.0f ? 0 : w));
            }

            const float mx = fmaxf(fmaxf(M0, M1), fmaxf(fmaxf(E0, E1), fmaxf(F0, F1)));
            if ((M0 != M0) | (M1 != M1) | (E0 != E0) | (E1 != E1) | (F0 != F0) | (F1 != F1))
                res.flags |= kFlagNaN;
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
            pM0 = M0 * fac; pM1 = M1 * fac;
            pE0 = E0 * fac; pE1 = E1 * fac;
            pF0 = F0 * fac; pF1 = F1 * fac;
            ps = sn;

            if (!bwd) {
                FwdVec2<FT>::store(fwd, i * Cp + jl0, pM0, pM1);
                segScale[i * segPerRow + seg] = sn;
                const float rs = pM0 + pM1;
                scaledAdd(res.zv, res.zs, rs, rs == 0.0f ? 0 : sn);
            }
        }
        __syncwarp();
    }
}

template <class FT>
__device__ __noinline__ void fwbwFallbackWarp(const FastFwBwArgs args, int R, int C, int nChunks,
                                              const FwBwConsts kc, float* fwd, int* segScale, float4* bnd,
                                              float& outMaxP, unsigned& outFlags) {
    const int lane = threadIdx.x & 31;
    if (!args.isSeed) {
        for (int i = args.r0 + lane; i < args.r0 + R; i += 32) args.candCnt[i] = 0;
        __syncwarp();
    }
    PassResult r{0.0f, 0, 0.0f, 0u};
    float zl = 0.0f;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const bool bwd = pass != 0;
        fwbwFallbackPass<FT>(args, bwd, R, C, nChunks, kc, fwd, segScale, bnd,
                             bwd ? r.zs : 0, bwd ? zl : 0.0f, r);
        if (!bwd) {
            warpReduceScaled(r.zv, r.zs);
            __syncwarp();
            zl = log2f(r.zv);
        }
    }
    const float mp = warpReduceMax(r.maxP);
    unsigned flags = __reduce_or_sync(0xffffffffu, r.flags);
    if (!(zl > -3.0e38f && zl < 3.0e38f)) flags |= kFlagZ;
    outMaxP = flags ? 0.0f : mp;
    outFlags = flags;
}

// Fast-mode driver: runs multi-chunk chunk-scaled fwbwFastPass, falling back to per-lane-scale
// fwbwFallbackWarp only when a numerical or precision flag fires (or forceFallback is set).
template <class FT>
__device__ float fwbwFastWarp(const FastFwBwArgs args, int R, int C, const FwBwConsts kc,
                              float* fwd, int* scaleBuf, float4* bnd, bool forceFallback,
                              unsigned* outFlags = nullptr) {
    const int nChunks = max(1, (C + 63) / 64);
    const int lane = threadIdx.x & 31;
    if (!args.isSeed) {
        for (int i = args.r0 + lane; i < args.r0 + R; i += 32) args.candCnt[i] = 0;
        __syncwarp();
    }
    float mp = 0.0f;
    unsigned flags = 0u;
    if (!forceFallback) {
        PassResult r{0.0f, 0, 0.0f, 0u};
        float zl = 0.0f;
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const bool bwd = pass != 0;
            fwbwFastPass<FT>(args, bwd, R, C, nChunks, kc, fwd, scaleBuf, bnd,
                             bwd ? r.zs : 0, bwd ? zl : 0.0f, r);
            if (!bwd) {
                warpReduceScaled(r.zv, r.zs);
                __syncwarp();
                zl = log2f(r.zv);
            }
        }
        mp = warpReduceMax(r.maxP);
        flags = __reduce_or_sync(0xffffffffu, r.flags);
        if (!(zl > -3.0e38f && zl < 3.0e38f)) flags |= kFlagZ;
    }
    if (forceFallback || flags != 0u) {
        fwbwFallbackWarp<FT>(args, R, C, nChunks, kc, fwd, scaleBuf, bnd, mp, flags);
    }
    if (outFlags) *outFlags = flags;
    return flags ? 0.0f : mp;
}

}  // namespace lolcuda
