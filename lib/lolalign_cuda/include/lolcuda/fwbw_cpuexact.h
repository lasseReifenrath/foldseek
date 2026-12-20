// Bit-exact emulation of mmseqs FwBwAligner::runFwBw<false, 0>() (AVX2 build, blocklen 16):
// forward(), backward(), computeProbabilityMatrix() with the same block rescaling, the same
// 8-lane SIMD operation order, the vectorclass-style exp/log polynomials of simd.h and the FMA
// contractions g++ -O3 -mfma applies to that code. Usable on host (tests) and device (parity
// mode of the GPU pipeline, executed by a single thread).
//
// It is slow by design: it exists to make the GPU pipeline comparable to the CPU bit by bit, so
// that port bugs can be told apart from forward-backward rounding (docs/NOTES.md).
#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "lolcuda/glibc_mathf.h"

#ifdef __CUDACC__
#define LX_HD __host__ __device__ __forceinline__
#else
#define LX_HD inline
#endif

namespace lolcuda {
namespace cpuexact {

constexpr int V = 8;    // AVX2 float lanes
constexpr int L = 16;   // FwBw block length (--blocklen default)

// g++ fusion decisions for the sites where simd.h / Fwbw.cpp write mul and add separately.
// Defaults = g++ 13 -O3 -mavx2 -mfma (-ffp-contract=fast), determined with
// `test_fwbw_exact --sweep` (0 bit mismatches over 910k cells; poly8/logSub are numerically
// indistinguishable and set as g++ would contract them).
struct Fusion {
    int zf = 2;          // ZF = a*go + b*ge: 0 none, 1 fma(a,go,b*ge), 2 fma(b,ge,a*go)
    bool ze = true;      // ZE = cs/wj + zeI0*expGeArr -> fma(zeI0, expGeArr, cs/wj)
    bool poly8 = true;   // polynomial_8: fma(c1,x,c0) + x8*c8 -> fma(x8, c8, fma(c1,x,c0))
    bool logSub = true;  // log: m - m2*0.5 -> fma(-m2, 0.5, m)
    bool scalarExpF = true;  // scalar exp() on floats resolves to expf (else double exp)
    bool scalarLogF = true;  // scalar log() on floats resolves to logf (else double log)
};

// ---------------------------------------------------------------- strict float ops
#ifdef __CUDA_ARCH__
LX_HD float fmul(float a, float b) { return __fmul_rn(a, b); }
LX_HD float fadd(float a, float b) { return __fadd_rn(a, b); }
LX_HD float fsub(float a, float b) { return __fsub_rn(a, b); }
LX_HD float fdiv(float a, float b) { return __fdiv_rn(a, b); }
LX_HD float ffma(float a, float b, float c) { return fmaf(a, b, c); }
LX_HD float fround(float a) { return rintf(a); }
LX_HD uint32_t f2u(float a) { return __float_as_uint(a); }
LX_HD float u2f(uint32_t a) { return __uint_as_float(a); }
// glibc expf/logf ported bit-exactly (the double versions are not used by the CPU code)
LX_HD float sexp(float x, bool asFloat) { return asFloat ? glibcmath::expf(x) : (float)::exp((double)x); }
LX_HD float slog(float x, bool asFloat) { return asFloat ? glibcmath::logf(x) : (float)::log((double)x); }
#else
// host: this header must be compiled with -ffp-contract=off (see CMakeLists.txt)
LX_HD float fmul(float a, float b) { return a * b; }
LX_HD float fadd(float a, float b) { return a + b; }
LX_HD float fsub(float a, float b) { return a - b; }
LX_HD float fdiv(float a, float b) { return a / b; }
LX_HD float ffma(float a, float b, float c) { return std::fma(a, b, c); }
LX_HD float fround(float a) { return std::nearbyint(a); }
LX_HD uint32_t f2u(float a) { uint32_t u; std::memcpy(&u, &a, 4); return u; }
LX_HD float u2f(uint32_t a) { float f; std::memcpy(&f, &a, 4); return f; }
LX_HD float sexp(float x, bool asFloat) { return asFloat ? ::expf(x) : (float)::exp((double)x); }
LX_HD float slog(float x, bool asFloat) { return asFloat ? ::logf(x) : (float)::log((double)x); }
#endif

// _mm256_max_ps(a, b): a > b ? a : b (second operand on NaN)
LX_HD float vmax(float a, float b) { return a > b ? a : b; }
// std::max(a, b): a < b ? b : a
LX_HD float smax(float a, float b) { return a < b ? b : a; }

// ---------------------------------------------------------------- simd.h exp / log
LX_HD float simdExp(float x_init) {
    const float P0 = 1.0f / 2.0f, P1 = 1.0f / 6.0f, P2 = 1.0f / 24.0f;
    const float P3 = 1.0f / 120.0f, P4 = 1.0f / 720.0f, P5 = 1.0f / 5040.0f;
    const float negLN2_HI = -0.693359375f, negLN2_LO = 2.12194440e-4f;
    const float LOG2E = (float)1.44269504088896340736;
    float r = fround(fmul(x_init, LOG2E));
    float x = ffma(r, negLN2_HI, x_init);
    x = ffma(r, negLN2_LO, x);
    const float x2 = fmul(x, x);
    // polynomial_5(x, P0..P5)
    const float x4 = fmul(x2, x2);
    float z = ffma(ffma(P3, x, P2), x2, ffma(ffma(P5, x, P4), x4, ffma(P1, x, P0)));
    z = ffma(z, x2, x);
    // pow2n(r)
    const float a = fadd(r, 127.0f + 8388608.0f);
    const float n2 = u2f(f2u(a) << 23);
    z = ffma(z, n2, n2);
    if (x_init != x_init) return x_init;
    if (!(fabsf(x_init) < 87.3f)) return (f2u(x_init) >> 31) ? 0.0f : INFINITY;
    return z;
}

LX_HD float simdLog(float x_init, const Fusion& fu) {
    const float LN2f_HI = 0.693359375f, LN2f_LO = -2.12194440e-4f;
    const float P0 = 3.3333331174E-1f, P1 = -2.4999993993E-1f, P2 = 2.0000714765E-1f;
    const float P3 = -1.6668057665E-1f, P4 = 1.4249322787E-1f, P5 = -1.2420140846E-1f;
    const float P6 = 1.1676998740E-1f, P7 = -1.1514610310E-1f, P8 = 7.0376836292E-2f;
    const float SQRT2_threshold = (float)(1.41421356237309504880 * 0.5);
    const uint32_t xi = f2u(x_init);
    float m = u2f((xi & 0x007FFFFFu) | 0x3F000000u);
    const int32_t ei = (int32_t)(((xi << 1) >> 24)) - 0x7F;
    float e = (float)ei;
    const bool blend = m > SQRT2_threshold;
    if (!blend) m = fadd(m, m);
    m = fsub(m, 1.0f);
    if (blend) e = fadd(e, 1.0f);
    // polynomial_8(m, P0..P8)
    const float x2 = fmul(m, m), x4 = fmul(x2, x2), x8 = fmul(x4, x4);
    const float lo = fu.poly8 ? ffma(x8, P8, ffma(P1, m, P0)) : fadd(ffma(P1, m, P0), fmul(x8, P8));
    float res = ffma(ffma(ffma(P7, m, P6), x2, ffma(P5, m, P4)), x4, ffma(ffma(P3, m, P2), x2, lo));
    const float m2 = fmul(m, m);
    res = fmul(res, fmul(m2, m));
    res = ffma(e, LN2f_LO, res);
    const float t = fu.logSub ? ffma(-m2, 0.5f, m) : fsub(m, fmul(m2, 0.5f));
    res = fadd(res, t);
    res = ffma(e, LN2f_HI, res);
    // special cases (same priority as the blends in simd.h)
    const bool infOrNan = ((xi << 1) & 0xFF000000u) == 0xFF000000u;
    if (infOrNan) res = x_init;
    if (x_init < 1.17549435e-38f) res = -NAN;
    if ((xi & 0x7F800000u) == 0) res = -INFINITY;
    return res;
}

// hmax over 8 lanes: std::max(hmax_sse(lo), hmax_sse(hi))
LX_HD float hmax8(const float* v) {
    const float lo = vmax(vmax(v[0], v[1]), vmax(v[2], v[3]));
    const float hi = vmax(vmax(v[4], v[5]), vmax(v[6], v[7]));
    return smax(lo, hi);
}
// simdf32_hadd (AVX)
LX_HD float hadd8(const float* x) {
    const float a0 = fadd(x[4], x[0]), a1 = fadd(x[5], x[1]), a2 = fadd(x[6], x[2]), a3 = fadd(x[7], x[3]);
    const float b0 = fadd(a0, a2), b1 = fadd(a1, a3);
    return fadd(b0, b1);
}

// Constants of FwBwAligner::resetParams for (go, ge, gapT), computed like the CPU.
struct Consts {
    float expGo, expGe;
    float vj[L], wj[L], expGeArr[L];
};

// FwBwAligner::resetParams(go, ge, gapT) for blocklen L.
LX_HD Consts makeConsts(float gapOpen, float gapExtend, float temperature, bool scalarExpF) {
    Consts k;
    k.expGo = sexp(fdiv(gapOpen, temperature), scalarExpF);
    k.expGe = sexp(fdiv(gapExtend, temperature), scalarExpF);
    for (int i = 0; i < L; ++i) {
        // all terms are small integers times ge / go: exact in float whatever the contraction
        k.vj[i] = sexp(fdiv(fsub(fadd(fmul((float)(L - 1), gapExtend), gapOpen), fmul((float)i, gapExtend)), temperature), scalarExpF);
        k.wj[i] = sexp(fdiv(fsub(fmul((float)(L - 1), gapExtend), fmul((float)i, gapExtend)), temperature), scalarExpF);
        k.expGeArr[i] = sexp(fdiv(fadd(fmul((float)i, gapExtend), gapExtend), temperature), scalarExpF);
    }
    return k;
}

// Scratch: zm (R x ldZm, ldZm >= ceil(C/8)*8), first/zInit arrays (6 * (R + 1) floats).
struct Scratch {
    float* zm;
    int ldZm;
    float* aux;  // 6 * (R + 2)
};

// ScoreFn(i, j) returns the raw score; the emulation divides by T like initScoreMatrix.
template <class ScoreFn>
struct Pass {
    const ScoreFn& S;
    int R, C;
    float T;
    const Consts& k;
    const Fusion& fu;
    Scratch scr;

    LX_HD float scoreF(int i, int j) const {  // scoreForward[i][j] incl. padding
        return j < C ? fdiv(S(i, j), T) : (float)FLT_MIN_EXP;
    }

    // forward() or backward(); returns max_zm via out param (forward only)
    template <bool BWD>
    LX_HD void run(float& maxZmOut, float& sumExpOut) {
        const int Cpad = ((C + V - 1) / V) * V;
        const int blocks = C / L + (C % L != 0);
        float* zmFirst = scr.aux;
        float* zeFirst = zmFirst + (R + 2);
        float* zfFirst = zeFirst + (R + 2);
        float* zInit0 = zfFirst + (R + 2);
        float* zInit1 = zInit0 + (R + 2);
        float* zInit2 = zInit1 + (R + 2);
        for (int i = 0; i < R; ++i) { zInit0[i] = FLT_MIN_EXP; zInit1[i] = FLT_MIN_EXP; zInit2[i] = FLT_MIN_EXP; }
        float vMaxZm[V];
        for (int l = 0; l < V; ++l) vMaxZm[l] = -FLT_MAX;
        float bufA[L + 1 + V], bufB[L + 1 + V], zeBlock[L + 1 + V], zfBlock[L + 1 + V];
        for (int b = 0; b < blocks; ++b) {
            const int start = b * L;
            const int end = (b + 1) * L;
            const int mc = (end < C ? end : C) - start;
            int cols = L;
            if (mc != L) cols = ((mc + V - 1) / V) * V;
            float* zmPrev = bufA;
            float* zmCurr = bufB;
            for (int t = 0; t < L + 1 + V; ++t) { zmPrev[t] = 0; zeBlock[t] = 0; zfBlock[t] = 0; zmCurr[t] = 0; }
            for (int i = 0; i < R; ++i) { zmFirst[i + 1] = zInit0[i]; zeFirst[i + 1] = zInit1[i]; zfFirst[i + 1] = zInit2[i]; }
            zmPrev[0] = 0; zfBlock[0] = 0; zeBlock[0] = 0;
            zmCurr[0] = sexp(zmFirst[1], fu.scalarExpF);
            float ze_i0 = sexp(zeFirst[1], true);  // explicit expf() in Fwbw.cpp
            float current_max = 0;
            float log_zmMax = 0;
            for (int i = 1; i <= R; ++i) {
                const float expMax = sexp(-current_max, fu.scalarExpF);
                float vZmaxTmp[V];
                for (int l = 0; l < V; ++l) vZmaxTmp[l] = -FLT_MAX;
                // ZM
                for (int j = 1; j <= cols; j += V) {
                    for (int l = 0; l < V; ++l) {
                        const int jj = j + l;
                        float sc;
                        if (!BWD) {
                            sc = simdExp(scoreF(i - 1, start + jj - 1));
                        } else {
                            const int ri = R - i;
                            const int rj = C - start - j + 1;  // >= 1
                            const int col = rj - 1 - l;
                            sc = simdExp(col >= 0 ? scoreF(ri, col) : (float)FLT_MIN_EXP);
                        }
                        float u = fadd(fadd(zmPrev[jj - 1], zeBlock[jj - 1]), fadd(zfBlock[jj - 1], expMax));
                        u = fmul(u, sc);
                        vZmaxTmp[l] = vmax(vZmaxTmp[l], u);
                        zmCurr[jj] = u;
                    }
                }
                const float zmMax = hmax8(vZmaxTmp);
                // ZF
                for (int j = 1; j <= cols; j += V) {
                    for (int l = 0; l < V; ++l) {
                        const int jj = j + l;
                        const float a = zmPrev[jj], bb = zfBlock[jj];
                        float u;
                        if (fu.zf == 1) u = ffma(a, k.expGo, fmul(bb, k.expGe));
                        else if (fu.zf == 2) u = ffma(bb, k.expGe, fmul(a, k.expGo));
                        else u = fadd(fmul(a, k.expGo), fmul(bb, k.expGe));
                        zfBlock[jj] = fdiv(u, zmMax);
                    }
                }
                // ZE (prefix sums over 8 lanes: shifts by 1, 2, 4 lanes)
                float last = 0.0f;
                for (int j = 0; j < cols; j += V) {
                    float cs[V];
                    for (int l = 0; l < V; ++l) cs[l] = fmul(zmCurr[j + l], k.vj[j + l]);
                    float t1[V], t2[V];
                    for (int l = 0; l < V; ++l) t1[l] = fadd(cs[l], l >= 1 ? cs[l - 1] : 0.0f);
                    for (int l = 0; l < V; ++l) t2[l] = fadd(t1[l], l >= 2 ? t1[l - 2] : 0.0f);
                    for (int l = 0; l < V; ++l) cs[l] = fadd(t2[l], l >= 4 ? t2[l - 4] : 0.0f);
                    for (int l = 0; l < V; ++l) cs[l] = fadd(cs[l], last);
                    last = cs[V - 1];
                    for (int l = 0; l < V; ++l) {
                        const float d = fdiv(cs[l], k.wj[j + l]);
                        float u = fu.ze ? ffma(ze_i0, k.expGeArr[j + l], d) : fadd(d, fmul(ze_i0, k.expGeArr[j + l]));
                        zeBlock[j + l + 1] = fdiv(u, zmMax);
                    }
                }
                log_zmMax = slog(zmMax, fu.scalarLogF);
                current_max = fadd(current_max, log_zmMax);
                if (!BWD) {
                    for (int j = 1; j <= cols; j += V) {
                        for (int l = 0; l < V; ++l) {
                            const int jj = j + l;
                            float v = fdiv(zmCurr[jj], zmMax);
                            zmCurr[jj] = v;
                            v = fadd(simdLog(v, fu), current_max);
                            vMaxZm[l] = vmax(vMaxZm[l], v);
                            scr.zm[(size_t)(i - 1) * scr.ldZm + start + jj - 1] = v;
                        }
                    }
                } else {
                    const int adj = mc - mc % V;
                    int fbs = C - start;
                    for (int j = 1; j <= adj; j += V) {
                        fbs -= V;
                        float v[V];
                        for (int l = 0; l < V; ++l) {
                            float x = fdiv(zmCurr[j + l], zmMax);
                            zmCurr[j + l] = x;
                            v[l] = fadd(simdLog(x, fu), current_max);
                        }
                        float* zr = scr.zm + (size_t)(R - i) * scr.ldZm + fbs;
                        for (int l = 0; l < V; ++l) zr[l] = fadd(zr[l], v[V - 1 - l]);
                    }
                    if (mc != L) {
                        const int rem = mc % V;
                        float v[V];
                        for (int l = 0; l < V; ++l) {
                            float x = fdiv(zmCurr[adj + 1 + l], zmMax);
                            zmCurr[adj + 1 + l] = x;
                            v[l] = fadd(simdLog(x, fu), current_max);
                        }
                        float* zr = scr.zm + (size_t)(R - i) * scr.ldZm;
                        for (int q = 0; q < rem; ++q) zr[rem - q - 1] = fadd(zr[rem - q - 1], v[q]);
                    }
                }
                // next zInit: log of the block's last column values + current_max
                zInit0[i - 1] = fadd(simdLog(zmCurr[mc], fu), current_max);
                zInit1[i - 1] = fadd(simdLog(zeBlock[mc], fu), current_max);
                zInit2[i - 1] = fadd(simdLog(zfBlock[mc], fu), current_max);
                float* tmp = zmCurr; zmCurr = zmPrev; zmPrev = tmp;
                if (i < R) {
                    zmFirst[i + 1] = fsub(zmFirst[i + 1], current_max);
                    zeFirst[i + 1] = fsub(zeFirst[i + 1], current_max);
                    const float e0 = simdExp(zmFirst[i + 1]);
                    const float e1 = simdExp(zeFirst[i + 1]);
                    const float e2 = simdExp(fsub(zmFirst[i], log_zmMax));
                    const float e3 = simdExp(fsub(zeFirst[i], log_zmMax));
                    const float e4 = simdExp(fsub(zfFirst[i], current_max));
                    zmCurr[0] = e0; ze_i0 = e1; zmPrev[0] = e2; zeBlock[0] = e3; zfBlock[0] = e4;
                } else {
                    zmPrev[0] = sexp(fsub(zmFirst[i], log_zmMax), fu.scalarExpF);
                    zeBlock[0] = sexp(fsub(zeFirst[i], log_zmMax), fu.scalarExpF);
                    zfBlock[0] = sexp(fsub(zfFirst[i], current_max), fu.scalarExpF);
                }
            }
        }
        if (!BWD) {
            float maxZm = -FLT_MAX;
            for (int l = 0; l < V; ++l) maxZm = smax(maxZm, vMaxZm[l]);
            float vSum[V] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < R; ++i)
                for (int j = 0; j < Cpad; j += V)
                    for (int l = 0; l < V; ++l)
                        vSum[l] = fadd(vSum[l], simdExp(fsub(scr.zm[(size_t)i * scr.ldZm + j + l], maxZm)));
            maxZmOut = maxZm;
            sumExpOut = fadd(0.0f, hadd8(vSum));
        }
    }
};

// Full runFwBw<false,0>: writes P via sink(i, j, p) and returns maxP.
template <class ScoreFn, class Sink>
LX_HD float runFwbwExact(const ScoreFn& S, Sink& sink, int R, int C, float T, const Consts& k, const Fusion& fu,
                         Scratch scr) {
    Pass<ScoreFn> p{S, R, C, T, k, fu, scr};
    float maxZm = 0, sumExp = 0, dummy0, dummy1;
    p.template run<false>(maxZm, sumExp);
    p.template run<true>(dummy0, dummy1);
    // computeProbabilityMatrix: logsumexp = max_zm + log(sum_exp) (double log, float add)
    const float lse = fu.scalarLogF ? fadd(maxZm, slog(sumExp, true)) : (float)((double)maxZm + ::log((double)sumExp));
    const int endPos = (C / V) * V;
    float vMaxP[V] = {0, 0, 0, 0, 0, 0, 0, 0};
    float maxP = 0.0f;
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < endPos; j += V) {
            for (int l = 0; l < V; ++l) {
                const float pv = simdExp(fsub(scr.zm[(size_t)i * scr.ldZm + j + l], fadd(p.scoreF(i, j + l), lse)));
                vMaxP[l] = vmax(vMaxP[l], pv);
                sink(i, j + l, pv);
            }
        }
        for (int j = endPos; j < C; ++j) {
            const float pv = sexp(fsub(fsub(scr.zm[(size_t)i * scr.ldZm + j], p.scoreF(i, j)), lse), fu.scalarExpF);
            maxP = smax(maxP, pv);
            sink(i, j, pv);
        }
    }
    for (int l = 0; l < V; ++l) maxP = smax(maxP, vMaxP[l]);
    return maxP;
}

}  // namespace cpuexact
}  // namespace lolcuda
