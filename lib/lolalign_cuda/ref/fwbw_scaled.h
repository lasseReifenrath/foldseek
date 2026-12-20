// Scaled-mantissa forward-backward for the CPU (AVX2): the arithmetic of the GPU fast mode
// (include/lolcuda/fwbw_device.cuh) in place of FwBwAligner's log-space blocks.
//
// Same model as FwBwAligner (non-profile):
//   ZM_ij = (ZM_{i-1,j-1} + ZE_{i-1,j-1} + ZF_{i-1,j-1} + 1) * exp(S_ij)      (S already divided by T)
//   ZE_ij = ZM_{i,j-1} * eGo + ZE_{i,j-1} * eGe
//   ZF_ij = ZM_{i-1,j} * eGo + ZF_{i-1,j} * eGe
//   Z = sum ZM,  P_ij = ZM_ij * ZMb_ij / (exp(S_ij) * Z) = ZM_ij * qb_ij / Z
// where ZMb is the recurrence on the reversed matrix and qb_ij = ZMb_ij / exp(S_ij) its
// "predecessor + 1" term, so the posterior needs no division and no second exp.
//
// Numerics: every value is a float mantissa times 2^s with one integer scale s >= 0 per
// (row, 16-column block). The local-start term 1 (= 2^-s in block units) bounds the values from
// below, so scales never go negative. A block is renormalised (exponent arithmetic only) when its
// values leave [2^-32, 2^32]; that test is a branch that is almost never taken, so it stays off the
// row-to-row dependency chain. One exp per cell (computed in the forward pass and kept for the
// backward pass), no log, no division (FwBwAligner: two exp and one log per cell and pass, one exp
// per posterior, three divisions per cell and pass).
//
// Anything non-finite (exp saturation, NaN, Z = 0, P > 1 + 1e-3) is reported as flags; the caller
// then reruns the original FwBwAligner code, which keeps its overflow semantics (maxP = 0 ->
// LoLAlign's temperature retry).
//
// Written with 256-bit intrinsics through SIMDe: native on AVX2, two 128-bit halves on SSE4.1 and
// ARM NEON builds.
#pragma once

#ifndef SIMDE_ENABLE_NATIVE_ALIASES
#define SIMDE_ENABLE_NATIVE_ALIASES
#endif
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace lolscaled {

constexpr int kB = 16;  // columns per block (two AVX2 vectors), one scale per (row, block)

enum : unsigned { kFlagNonFinite = 1u, kFlagZ = 2u, kFlagP = 4u, kFlagPrecision = 8u };

struct Workspace {
    std::vector<float> pM, pE, pF;  // previous row, mantissas [Cp]
    std::vector<int> ps;            // previous row, scale per block [nb]
    std::vector<int> fs;            // forward ZM scale per (row, block) [R * nb]
    std::vector<float> eS;          // exp(S) of the forward pass, reused by the backward pass [R * Cp]
    std::vector<float> acc;         // per block partial Z (16 lanes) [nb * 16]
    std::vector<int> accS;          // its scale [nb]
    double zv = 0;                  // Z = zv * 2^zs
    int zs = 0;
};

namespace detail {

// Flush-to-zero / denormals-are-zero for the duration of a call (x86): values decaying below 2^-126
// of their scale (gap chains in low-scoring regions; scales never go below 0) are negligible next to
// the local-start term, but denormal arithmetic costs 10-27% of the time.
struct FlushDenormals {
#if defined(SIMDE_X86_SSE_NATIVE)
    unsigned csr;
    FlushDenormals() : csr(_mm_getcsr()) { _mm_setcsr(csr | 0x8040u); }
    ~FlushDenormals() { _mm_setcsr(csr); }
#endif
};

// exp as mmseqs' simdf32_exp (AVX2 build): same constants and operation order, |x| >= 87.3
// saturates to inf / 0, NaN passes through
inline __m256 exp8(__m256 x0) {
    const __m256 L2E = _mm256_set1_ps(1.44269504088896340736f);
    const __m256 r = _mm256_round_ps(_mm256_mul_ps(x0, L2E), SIMDE_MM_FROUND_TO_NEAREST_INT | SIMDE_MM_FROUND_NO_EXC);
    __m256 x = _mm256_fmadd_ps(r, _mm256_set1_ps(-0.693359375f), x0);
    x = _mm256_fmadd_ps(r, _mm256_set1_ps(2.12194440e-4f), x);
    const __m256 x2 = _mm256_mul_ps(x, x), x4 = _mm256_mul_ps(x2, x2);
    const __m256 p01 = _mm256_fmadd_ps(_mm256_set1_ps(1.0f / 6.0f), x, _mm256_set1_ps(1.0f / 2.0f));
    const __m256 p23 = _mm256_fmadd_ps(_mm256_set1_ps(1.0f / 120.0f), x, _mm256_set1_ps(1.0f / 24.0f));
    const __m256 p45 = _mm256_fmadd_ps(_mm256_set1_ps(1.0f / 5040.0f), x, _mm256_set1_ps(1.0f / 720.0f));
    __m256 z = _mm256_fmadd_ps(p23, x2, _mm256_fmadd_ps(p45, x4, p01));
    z = _mm256_fmadd_ps(z, x2, x);
    const __m256 n2 = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_castps_si256(_mm256_add_ps(r, _mm256_set1_ps(127.0f + 8388608.0f))), 23));
    z = _mm256_fmadd_ps(z, n2, n2);
    const __m256 absx = _mm256_and_ps(x0, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
    const __m256 inrange = _mm256_cmp_ps(absx, _mm256_set1_ps(87.3f), SIMDE_CMP_LT_OS);
    const __m256 signBit = _mm256_castsi256_ps(_mm256_srai_epi32(_mm256_castps_si256(x0), 31));
    const __m256 isNan = _mm256_cmp_ps(x0, x0, SIMDE_CMP_UNORD_Q);
    const __m256 sat = _mm256_blendv_ps(_mm256_set1_ps(std::numeric_limits<float>::infinity()), _mm256_setzero_ps(), signBit);
    z = _mm256_blendv_ps(sat, z, inrange);
    return _mm256_blendv_ps(z, x0, isNan);
}

// 2^e for integer e, 0 below 2^-126, clamped at 2^127
inline float pow2f(int e) {
    e = std::max(-127, std::min(e, 127));
    const uint32_t b = (uint32_t)(e + 127) << 23;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
inline int fexp(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    return (int)((b >> 23) & 0xff) - 127;
}
inline float lane7(__m256 v) {
    const __m128 h = _mm256_extractf128_ps(v, 1);
    return _mm_cvtss_f32(_mm_permute_ps(h, 0xFF));
}
inline float hmax(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
inline double hsum(__m256 v) {
    alignas(32) float t[8];
    _mm256_store_ps(t, v);
    double s = 0;
    for (int k = 0; k < 8; ++k) s += t[k];
    return s;
}
// lanes shifted towards higher indices by one, zero shifted in
inline __m256 shr1(__m256 v) {
    return _mm256_blend_ps(_mm256_permutevar8x32_ps(v, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6)), _mm256_setzero_ps(), 0x01);
}
inline __m256 rev(__m256 v) { return _mm256_permutevar8x32_ps(v, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)); }
inline __m256 bcast7(__m256 v) { return _mm256_permutevar8x32_ps(v, _mm256_set1_epi32(7)); }
// y_t = sum_{k<t} x_k g^{t-1-k} (exclusive decayed prefix sum within 8 lanes): two steps inside the
// 128-bit halves (byte shifts, zeros shifted in), then the lower half's last lane into the upper
// half (gHi = 0, 0, 0, 0, g, g^2, g^3, g^4)
inline __m256 exclScan(__m256 x, __m256 g1, __m256 g2, __m256 gHi) {
    __m256 z = shr1(x);
    z = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(z), 4)), g1, z);
    z = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(z), 8)), g2, z);
    return _mm256_fmadd_ps(_mm256_permutevar8x32_ps(z, _mm256_set1_epi32(3)), gHi, z);
}
// lanes t with p + t < C
inline __m256i colMask(int p, int C) {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(C - p), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}
inline __m256 load8(const float* row, int p, int C) {
    if (p + 8 <= C) return _mm256_loadu_ps(row + p);
    return _mm256_maskload_ps(row + p, colMask(p, C));
}
inline void store8(float* row, int p, int C, __m256 v) {
    if (p + 8 <= C) _mm256_storeu_ps(row + p, v);
    else _mm256_maskstore_ps(row + p, colMask(p, C), v);
}
inline __m256 maskCols(__m256 v, int p, int C) {
    if (p + 8 <= C) return v;
    return _mm256_and_ps(v, _mm256_castsi256_ps(colMask(p, C)));
}
inline void zAdd(Workspace& w, double v, int s) {
    if (v == 0) return;
    if (w.zv == 0) { w.zv = v; w.zs = s; return; }
    if (s > w.zs) { w.zv = std::ldexp(w.zv, w.zs - s) + v; w.zs = s; }
    else w.zv += std::ldexp(v, s - w.zs);
}

// One pass. Forward (!BWD): rows 0..R-1, columns 0..Cp-1; stores the ZM mantissas in fwd and their
// scales in ws.fs, accumulates Z. Backward: the same recurrence on the reversed matrix (row R-1-i,
// column Cp-1-j, so backward block b covers forward block nb-1-b); overwrites fwd with P.
template <bool BWD>
unsigned pass(float* const* S, int R, int C, float eGo, float eGe, float* const* fwd, Workspace& ws,
              int zExp, float zInvMant, float& maxPOut) {
    const int nb = (C + kB - 1) / kB, Cp = nb * kB;
    std::fill(ws.pM.begin(), ws.pM.begin() + Cp, 0.0f);
    std::fill(ws.pE.begin(), ws.pE.begin() + Cp, 0.0f);
    std::fill(ws.pF.begin(), ws.pF.begin() + Cp, 0.0f);
    std::fill(ws.ps.begin(), ws.ps.begin() + nb, 0);
    if (!BWD) {
        std::fill(ws.acc.begin(), ws.acc.begin() + (size_t)nb * kB, 0.0f);
        std::fill(ws.accS.begin(), ws.accS.begin() + nb, 0);
        ws.zv = 0; ws.zs = 0;
    }
    const float g = eGe, g2s = g * g, g4s = g2s * g2s, g8s = g4s * g4s, g16s = g8s * g8s, g7s = g4s * g2s * g;
    const __m256 vGo = _mm256_set1_ps(eGo), vGe = _mm256_set1_ps(eGe);
    const __m256 g1 = vGe, g2 = _mm256_set1_ps(g2s);
    const __m256 gHi = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, g, g2s, g2s * g, g4s);
    const __m256 vg7 = _mm256_set1_ps(g7s), vg8 = _mm256_set1_ps(g8s);
    const __m256 powv = _mm256_setr_ps(1.0f, g, g2s, g2s * g, g4s, g4s * g, g4s * g2s, g7s);
    const __m256 hi = _mm256_set1_ps(4294967296.0f), lo = _mm256_set1_ps(1.0f / 4294967296.0f);
    const __m256i rot = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    __m256 bad = _mm256_setzero_ps(), vMaxP = _mm256_setzero_ps();
    unsigned flags = 0;
    float* pM = ws.pM.data(); float* pE = ws.pE.data(); float* pF = ws.pF.data();
    int* ps = ws.ps.data();

    for (int il = 0; il < R; ++il) {
        const int i = BWD ? R - 1 - il : il;
        const float* Si = S[i];
        float* Fi = fwd[i];
        float* eSi = ws.eS.data() + (size_t)i * Cp;
        int* fsi = ws.fs.data() + (size_t)i * nb;
        float cv = 0.0f; int cs = 0;    // E entering the block (this row) and its scale
        float nbD = 0.0f; int nbs = 0;  // D = M + E + F of the previous row left of the block
        for (int b = 0; b < nb; ++b) {
            const int j0 = b * kB;
            // physical columns of the two vectors (logical lanes 0-7, 8-15)
            const int pA = BWD ? Cp - 8 - j0 : j0, pB = BWD ? Cp - 16 - j0 : j0 + 8;
            __m256 eA, eB;
            if (!BWD) {  // exp once; the backward pass reads it back (padding columns hold 0)
                eA = maskCols(exp8(load8(Si, pA, C)), pA, C);
                eB = maskCols(exp8(load8(Si, pB, C)), pB, C);
                _mm256_storeu_ps(eSi + pA, eA);
                _mm256_storeu_ps(eSi + pB, eB);
            } else {
                eA = rev(_mm256_loadu_ps(eSi + pA));
                eB = rev(_mm256_loadu_ps(eSi + pB));
            }

            const __m256 pMa = _mm256_loadu_ps(pM + j0), pMb = _mm256_loadu_ps(pM + j0 + 8);
            const __m256 pFa = _mm256_loadu_ps(pF + j0), pFb = _mm256_loadu_ps(pF + j0 + 8);
            const __m256 Da = _mm256_add_ps(_mm256_add_ps(pMa, _mm256_loadu_ps(pE + j0)), pFa);
            const __m256 Db = _mm256_add_ps(_mm256_add_ps(pMb, _mm256_loadu_ps(pE + j0 + 8)), pFb);
            const float dLast = lane7(Db);
            const int sPrev = ps[b];
            int w = std::max(sPrev, nbs);
            const float fL = detail::pow2f(sPrev - w), fN = detail::pow2f(nbs - w);
            const __m256 one = _mm256_set1_ps(detail::pow2f(-w)), vfL = _mm256_set1_ps(fL);
            // predecessor + 1: D shifted right by one column (lane 0: left neighbour)
            const __m256 rA = _mm256_permutevar8x32_ps(_mm256_mul_ps(Da, vfL), rot);
            const __m256 rB = _mm256_permutevar8x32_ps(_mm256_mul_ps(Db, vfL), rot);
            const __m256 qA = _mm256_add_ps(_mm256_blend_ps(rA, _mm256_set1_ps(nbD * fN), 0x01), one);
            const __m256 qB = _mm256_add_ps(_mm256_blend_ps(rB, rA, 0x01), one);
            __m256 Ma = _mm256_mul_ps(qA, eA), Mb = _mm256_mul_ps(qB, eB);
            __m256 Fa = _mm256_mul_ps(_mm256_fmadd_ps(pMa, vGo, _mm256_mul_ps(pFa, vGe)), vfL);
            __m256 Fb = _mm256_mul_ps(_mm256_fmadd_ps(pMb, vGo, _mm256_mul_ps(pFb, vGe)), vfL);
            const int wq = w;
            if (cv != 0.0f && cs > w) {  // carry on a larger scale: lift the block to it
                const __m256 f = _mm256_set1_ps(detail::pow2f(w - cs));
                Ma = _mm256_mul_ps(Ma, f); Mb = _mm256_mul_ps(Mb, f);
                Fa = _mm256_mul_ps(Fa, f); Fb = _mm256_mul_ps(Fb, f);
                w = cs;
            }
            const float c = (cv == 0.0f) ? 0.0f : cv * detail::pow2f(cs - w);
            // E along the row: decayed prefix sums of M * eGo, plus the carry
            const __m256 xA = _mm256_mul_ps(Ma, vGo), xB = _mm256_mul_ps(Mb, vGo);
            const __m256 yA = exclScan(xA, g1, g2, gHi), yB = exclScan(xB, g1, g2, gHi);
            // carries as broadcast vectors: E into lane 8 and out of the block, without the carry c
            const __m256 tA = _mm256_fmadd_ps(bcast7(yA), g1, bcast7(xA));
            const __m256 tOut = _mm256_fmadd_ps(_mm256_fmadd_ps(tA, vg7, bcast7(yB)), g1, bcast7(xB));
            const __m256 vc = _mm256_set1_ps(c);
            const __m256 Ea = _mm256_fmadd_ps(vc, powv, yA);
            const __m256 Eb = _mm256_fmadd_ps(_mm256_fmadd_ps(vc, vg8, tA), powv, yB);
            const float cOut = _mm256_cvtss_f32(tOut) + c * g16s;
            nbD = dLast; nbs = sPrev;

            if (BWD) {  // posterior P = fwdM * qb / Z
                const int k = fsi[nb - 1 - b] + wq - zExp;
                const __m256 fct = _mm256_set1_ps(detail::pow2f(k / 2) * detail::pow2f(k - k / 2) * zInvMant);
                const __m256 fA = rev(load8(Fi, pA, C)), fB = rev(load8(Fi, pB, C));
                const __m256 PA = _mm256_mul_ps(_mm256_mul_ps(fA, qA), fct);
                const __m256 PB = _mm256_mul_ps(_mm256_mul_ps(fB, qB), fct);
                store8(Fi, pA, C, rev(PA));
                store8(Fi, pB, C, rev(PB));
                vMaxP = _mm256_max_ps(vMaxP, _mm256_max_ps(PA, PB));
                bad = _mm256_or_ps(bad, _mm256_or_ps(_mm256_cmp_ps(PA, PA, SIMDE_CMP_UNORD_Q), _mm256_cmp_ps(PB, PB, SIMDE_CMP_UNORD_Q)));
            }

            // lazy renormalisation: only when some value leaves [2^-32, 2^32]
            const __m256 DA = _mm256_add_ps(_mm256_add_ps(Ma, Ea), Fa), DB = _mm256_add_ps(_mm256_add_ps(Mb, Eb), Fb);
            const __m256 mx = _mm256_max_ps(DA, DB);
            bad = _mm256_or_ps(bad, _mm256_or_ps(_mm256_cmp_ps(DA, DA, SIMDE_CMP_UNORD_Q), _mm256_cmp_ps(DB, DB, SIMDE_CMP_UNORD_Q)));
            int sn = w;
            if (_mm256_movemask_ps(_mm256_cmp_ps(mx, hi, SIMDE_CMP_GT_OQ)) != 0 ||
                (w > 0 && _mm256_movemask_ps(_mm256_cmp_ps(mx, lo, SIMDE_CMP_LT_OQ)) == 0xff)) {
                const float m = hmax(mx);
                if (!(m < 1.0e38f)) flags |= kFlagNonFinite;
                else sn = (m > 0.0f) ? std::max(0, w + detail::fexp(m)) : 0;
                if (sn != w) {
                    const __m256 f = _mm256_set1_ps(detail::pow2f(w - sn));
                    Ma = _mm256_mul_ps(Ma, f); Mb = _mm256_mul_ps(Mb, f);
                    _mm256_storeu_ps(pE + j0, _mm256_mul_ps(Ea, f)); _mm256_storeu_ps(pE + j0 + 8, _mm256_mul_ps(Eb, f));
                    Fa = _mm256_mul_ps(Fa, f); Fb = _mm256_mul_ps(Fb, f);
                } else {
                    _mm256_storeu_ps(pE + j0, Ea); _mm256_storeu_ps(pE + j0 + 8, Eb);
                }
            } else {
                _mm256_storeu_ps(pE + j0, Ea); _mm256_storeu_ps(pE + j0 + 8, Eb);
            }
            _mm256_storeu_ps(pM + j0, Ma); _mm256_storeu_ps(pM + j0 + 8, Mb);
            _mm256_storeu_ps(pF + j0, Fa); _mm256_storeu_ps(pF + j0 + 8, Fb);
            ps[b] = sn;
            cv = cOut; cs = (cOut == 0.0f) ? 0 : w;

            if (!BWD) {
                store8(Fi, pA, C, Ma);
                store8(Fi, pB, C, Mb);
                fsi[b] = sn;
                float* acc = ws.acc.data() + (size_t)b * kB;
                if (sn != ws.accS[b]) {
                    zAdd(ws, hsum(_mm256_loadu_ps(acc)), ws.accS[b]);
                    _mm256_storeu_ps(acc, _mm256_setzero_ps());
                    ws.accS[b] = sn;
                }
                _mm256_storeu_ps(acc, _mm256_add_ps(_mm256_loadu_ps(acc), _mm256_add_ps(Ma, Mb)));
            }
        }
    }
    if (_mm256_movemask_ps(bad) != 0) flags |= kFlagNonFinite;
    if (!BWD) {
        for (int b = 0; b < nb; ++b) zAdd(ws, hsum(_mm256_loadu_ps(ws.acc.data() + (size_t)b * kB)), ws.accS[b]);
        if (!(ws.zv > 0) || !std::isfinite(ws.zv)) flags |= kFlagZ;
    } else {
        maxPOut = hmax(vMaxP);
        if (!(maxPOut <= 1.0f + 1e-3f)) flags |= kFlagP;
    }
    return flags;
}

}  // namespace detail

// Row blocks of 16 columns (any size).
inline unsigned fwbwRows(float* const* S, int R, int C, float eGo, float eGe, float* const* P, float& maxP,
                         Workspace& ws) {
    detail::FlushDenormals ftz;
    const int nb = (C + kB - 1) / kB, Cp = nb * kB;
    if (ws.pM.size() < (size_t)Cp) { ws.pM.resize(Cp); ws.pE.resize(Cp); ws.pF.resize(Cp); }
    if (ws.ps.size() < (size_t)nb) { ws.ps.resize(nb); ws.accS.resize(nb); ws.acc.resize((size_t)nb * kB); }
    if (ws.fs.size() < (size_t)R * nb) ws.fs.resize((size_t)R * nb);
    if (ws.eS.size() < (size_t)R * Cp) ws.eS.resize((size_t)R * Cp);
    float unused = 0.0f;
    unsigned fl = detail::pass<false>(S, R, C, eGo, eGe, P, ws, 0, 1.0f, unused);
    if (fl) return fl;
    int e = 0;
    const double m = std::frexp(ws.zv, &e);  // Z = m * 2^(zs + e), m in [0.5, 1)
    return detail::pass<true>(S, R, C, eGo, eGe, P, ws, ws.zs + e, (float)(1.0 / m), maxP);
}

// S: R row pointers of C scores already divided by T (FwBwAligner::scoreForward); P: R row
// pointers (>= C floats each), receives the posteriors. Returns 0 on success, else flags (P and
// maxP are then invalid).
inline unsigned fwbw(float* const* S, int R, int C, float eGo, float eGe, float* const* P, float& maxP,
                     Workspace& ws) {
    return fwbwRows(S, R, C, eGo, eGe, P, maxP, ws);
}

}  // namespace lolscaled
