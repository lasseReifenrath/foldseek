// EXPERIMENT (not used by LoL-align): the scaled forward-backward of fwbw_scaled.h on anti-diagonal
// bands of 8 rows instead of row blocks, which needs no prefix sum (docs/NOTES.md 36). Correct
// (errors ~1e-6 vs. long double) but 0.8-0.9x the speed of the row blocks: the per-step overhead
// (row-above fill, scales, stores; ~70 instructions per 8 cells) outweighs the saved scan.
#pragma once

#include "fwbw_scaled.h"

namespace lolscaled {

struct BandWorkspace {
    Workspace z;                    // Z accumulator (zv, zs)
    std::vector<float> bE, bF;      // exp(S) and ZM / P, band-skewed [nBands * nSteps8 * 8]
    std::vector<int> bS;            // forward scale per (band, step)
    std::vector<float> tM, tF, tD, uM, uF, uD;  // previous / current band, per step (lane 7: row above)
    std::vector<int> tS, uS;
};

namespace detail {

// ---------------------------------------------------------------- anti-diagonal bands
// Lane t holds row i0 + t of a band of 8 rows; step s computes column s - t in every lane, i.e. one
// anti-diagonal. M(i,j) needs D(i-1,j-1) = lane t-1 two steps earlier, F(i,j) needs (i-1,j) = lane
// t-1 one step earlier, E(i,j) needs (i,j-1) = the same lane one step earlier: elementwise updates
// plus one lane shift, no prefix sum. Lane 0 takes the row above from lane 7 of the previous band.
// One power-of-two scale per (band, step), so a row's scale follows it along its columns.
// exp(S) is written band-skewed (8x8 transposes) in the forward pass and reused by the backward
// pass; the forward mantissas stay skewed, are overwritten with the posteriors and transposed back
// into the row-major P matrix at the end.

inline void transpose8(__m256* r) {
    const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
    const __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
    const __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
    const __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    r[0] = _mm256_permute2f128_ps(u0, u4, 0x20); r[1] = _mm256_permute2f128_ps(u1, u5, 0x20);
    r[2] = _mm256_permute2f128_ps(u2, u6, 0x20); r[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
    r[4] = _mm256_permute2f128_ps(u0, u4, 0x31); r[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
    r[6] = _mm256_permute2f128_ps(u2, u6, 0x31); r[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}
// exp of row[p .. p+7], 0 outside columns [0, C)
inline __m256 expCols(const float* row, int p, int C) {
    if (p >= 0 && p + 8 <= C) return exp8(_mm256_loadu_ps(row + p));
    alignas(32) float v[8], m[8];
    for (int k = 0; k < 8; ++k) {
        const bool in = p + k >= 0 && p + k < C;
        v[k] = in ? row[p + k] : 0.0f;
        m[k] = in ? 1.0f : 0.0f;
    }
    return _mm256_mul_ps(exp8(_mm256_load_ps(v)), _mm256_load_ps(m));
}
inline void storeCols(float* row, int p, int C, __m256 x) {
    if (p >= 0 && p + 8 <= C) { _mm256_storeu_ps(row + p, x); return; }
    alignas(32) float v[8];
    _mm256_store_ps(v, x);
    for (int k = 0; k < 8; ++k)
        if (p + k >= 0 && p + k < C) row[p + k] = v[k];
}

template <bool BWD>
unsigned bandPass(float* const* S, int R, int C, float eGo, float eGe, BandWorkspace& ws, int zExp, float zInvMant,
                  float& maxPOut) {
    const int nbd = (R + 7) / 8, nSt = C + 7, nSt8 = (nSt + 7) & ~7;
    float* eSk = ws.bE.data(); float* fwk = ws.bF.data(); int* fsk = ws.bS.data();
    float *tM = ws.tM.data(), *tF = ws.tF.data(), *tD = ws.tD.data();
    float *uM = ws.uM.data(), *uF = ws.uF.data(), *uD = ws.uD.data();
    int *tS = ws.tS.data(), *uS = ws.uS.data();
    if (!BWD) { ws.z.zv = 0; ws.z.zs = 0; }
    const __m256 vGo = _mm256_set1_ps(eGo), vGe = _mm256_set1_ps(eGe);
    const __m256 hi = _mm256_set1_ps(4294967296.0f), lo = _mm256_set1_ps(1.0f / 4294967296.0f);
    const __m256 tiny = _mm256_set1_ps(7.888609e-31f), big = _mm256_set1_ps(1.2676506e23f);  // 2^-100, 1e-7 * 2^100
    const __m256i sh = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
    __m256 bad = _mm256_setzero_ps(), prec = _mm256_setzero_ps(), vMaxP = _mm256_setzero_ps();
    unsigned flags = 0;
    for (int kb = 0; kb < nbd; ++kb) {
        const int kf = BWD ? nbd - 1 - kb : kb;  // forward band of this band's cells
        const size_t base = (size_t)kf * nSt8;
        if (!BWD) {  // exp(S), skewed: step s, lane t = column s - t of row 8 kf + t
            for (int s0 = 0; s0 < nSt8; s0 += 8) {
                __m256 r[8];
                for (int t = 0; t < 8; ++t) {
                    const int i = 8 * kf + t;
                    r[t] = (i < R) ? expCols(S[i], s0 - t, C) : _mm256_setzero_ps();
                }
                transpose8(r);
                for (int e = 0; e < 8; ++e) _mm256_storeu_ps(eSk + (base + s0 + e) * 8, r[e]);
            }
        }
        __m256 Mp = _mm256_setzero_ps(), Ep = Mp, Fp = Mp, Dp = Mp, Dpp = Mp, acc = Mp;
        int w = 0;
        for (int s = 0; s < nSt; ++s) {
            const int sf = BWD ? nSt - 1 - s : s;  // forward step of this step's cells
            // row above (lane 0): column s = step s + 7 of the previous band, D at column s - 1
            float fM = 0.0f, fF = 0.0f, fD = 0.0f;
            int sF = 0, sD = 0;
            if (kb > 0) {
                if (s < C) { const size_t o = (size_t)(s + 7) * 8 + 7; fM = tM[o]; fF = tF[o]; sF = tS[s + 7]; }
                if (s >= 1 && s <= C) { fD = tD[(size_t)(s + 6) * 8 + 7]; sD = tS[s + 6]; }
            }
            const int need = std::max((fM != 0.0f || fF != 0.0f) ? sF : 0, fD != 0.0f ? sD : 0);
            if (need > w + 32) {  // row above far above this band's scale: lift the band
                const __m256 f = _mm256_set1_ps(pow2f(w - need));
                Mp = _mm256_mul_ps(Mp, f); Ep = _mm256_mul_ps(Ep, f); Fp = _mm256_mul_ps(Fp, f);
                Dp = _mm256_mul_ps(Dp, f); Dpp = _mm256_mul_ps(Dpp, f);
                if (!BWD) acc = _mm256_mul_ps(acc, f);
                w = need;
            }  // else the fill (at most 2^32 above) enters as is; the renormalisation catches the growth
            const float a = pow2f(sF - w), d = pow2f(sD - w);
            const __m256 eS = BWD ? rev(_mm256_loadu_ps(eSk + (base + sf) * 8)) : _mm256_loadu_ps(eSk + (base + sf) * 8);
            const __m256 q = _mm256_add_ps(_mm256_blend_ps(_mm256_permutevar8x32_ps(Dpp, sh), _mm256_set1_ps(fD * d), 0x01),
                                           _mm256_set1_ps(pow2f(-w)));
            __m256 M = _mm256_mul_ps(q, eS);
            const __m256 Msh = _mm256_blend_ps(_mm256_permutevar8x32_ps(Mp, sh), _mm256_set1_ps(fM * a), 0x01);
            const __m256 Fsh = _mm256_blend_ps(_mm256_permutevar8x32_ps(Fp, sh), _mm256_set1_ps(fF * a), 0x01);
            __m256 F = _mm256_fmadd_ps(Msh, vGo, _mm256_mul_ps(Fsh, vGe));
            __m256 E = _mm256_fmadd_ps(Mp, vGo, _mm256_mul_ps(Ep, vGe));
            if (BWD) {  // posterior P = fwdM * qb / Z
                const int k = fsk[base + sf] + w - zExp;
                const __m256 fct = _mm256_set1_ps(pow2f(k / 2) * pow2f(k - k / 2) * zInvMant);
                float* fp = fwk + (base + sf) * 8;
                const __m256 fw = rev(_mm256_loadu_ps(fp));
                const __m256 P = _mm256_mul_ps(_mm256_mul_ps(fw, q), fct);
                _mm256_storeu_ps(fp, rev(P));
                vMaxP = _mm256_max_ps(vMaxP, P);
                bad = _mm256_or_ps(bad, _mm256_cmp_ps(P, P, SIMDE_CMP_UNORD_Q));
                // a factor below 2^-100 of its scale that could still hide a posterior above 1e-7
                const __m256 lowF = _mm256_and_ps(_mm256_cmp_ps(fw, tiny, SIMDE_CMP_LT_OQ),
                                                  _mm256_cmp_ps(_mm256_mul_ps(q, fct), big, SIMDE_CMP_GT_OQ));
                const __m256 lowQ = _mm256_and_ps(_mm256_cmp_ps(q, tiny, SIMDE_CMP_LT_OQ),
                                                  _mm256_cmp_ps(_mm256_mul_ps(fw, fct), big, SIMDE_CMP_GT_OQ));
                prec = _mm256_or_ps(prec, _mm256_and_ps(_mm256_or_ps(lowF, lowQ),
                                                        _mm256_cmp_ps(eS, _mm256_setzero_ps(), SIMDE_CMP_GT_OQ)));
            }
            __m256 D = _mm256_add_ps(_mm256_add_ps(M, E), F);
            bad = _mm256_or_ps(bad, _mm256_cmp_ps(D, D, SIMDE_CMP_UNORD_Q));
            if (_mm256_movemask_ps(_mm256_cmp_ps(D, hi, SIMDE_CMP_GT_OQ)) != 0 ||
                (w > 0 && _mm256_movemask_ps(_mm256_cmp_ps(D, lo, SIMDE_CMP_LT_OQ)) == 0xff)) {
                const float m = hmax(D);
                int sn = w;
                if (!(m < 1.0e38f)) flags |= kFlagNonFinite;
                else sn = (m > 0.0f) ? std::max(0, w + fexp(m) + 16) : 0;  // maximum to ~2^-16: headroom
                if (sn != w) {
                    const __m256 f = _mm256_set1_ps(pow2f(w - sn));
                    M = _mm256_mul_ps(M, f); E = _mm256_mul_ps(E, f); F = _mm256_mul_ps(F, f);
                    D = _mm256_mul_ps(D, f); Dp = _mm256_mul_ps(Dp, f);
                    if (!BWD) {
                        if (sn > w) acc = _mm256_mul_ps(acc, f);  // partial Z follows the scale down
                        else { zAdd(ws.z, hsum(acc), w); acc = _mm256_setzero_ps(); }
                    }
                    w = sn;
                }
            }
            if (!BWD) {
                _mm256_storeu_ps(fwk + (base + sf) * 8, M);
                fsk[base + sf] = w;
                acc = _mm256_add_ps(acc, M);
            }
            _mm256_storeu_ps(uM + (size_t)s * 8, M);
            _mm256_storeu_ps(uF + (size_t)s * 8, F);
            _mm256_storeu_ps(uD + (size_t)s * 8, D);
            uS[s] = w;
            Dpp = Dp; Dp = D; Mp = M; Ep = E; Fp = F;
        }
        if (!BWD) zAdd(ws.z, hsum(acc), w);
        std::swap(tM, uM); std::swap(tF, uF); std::swap(tD, uD); std::swap(tS, uS);
    }
    if (_mm256_movemask_ps(bad) != 0) flags |= kFlagNonFinite;
    if (_mm256_movemask_ps(prec) != 0) flags |= kFlagPrecision;
    if (!BWD) {
        if (!(ws.z.zv > 0) || !std::isfinite(ws.z.zv)) flags |= kFlagZ;
    } else {
        maxPOut = hmax(vMaxP);
        if (!(maxPOut <= 1.0f + 1e-3f)) flags |= kFlagP;
    }
    return flags;
}

}  // namespace detail

// Anti-diagonal bands of 8 rows.
inline unsigned fwbwBand(float* const* S, int R, int C, float eGo, float eGe, float* const* P, float& maxP,
                         BandWorkspace& ws) {
    detail::FlushDenormals ftz;
    const int nbd = (R + 7) / 8, nSt = C + 7, nSt8 = (nSt + 7) & ~7;
    const size_t n = (size_t)nbd * nSt8 * 8;
    if (ws.bE.size() < n) { ws.bE.resize(n); ws.bF.resize(n); }
    if (ws.bS.size() < (size_t)nbd * nSt8) ws.bS.resize((size_t)nbd * nSt8);
    if (ws.tM.size() < (size_t)nSt * 8) {
        for (auto* v : {&ws.tM, &ws.tF, &ws.tD, &ws.uM, &ws.uF, &ws.uD}) v->resize((size_t)nSt * 8);
        ws.tS.resize(nSt); ws.uS.resize(nSt);
    }
    float unused = 0.0f;
    unsigned fl = detail::bandPass<false>(S, R, C, eGo, eGe, ws, 0, 1.0f, unused);
    if (fl) return fl;
    int e = 0;
    const double m = std::frexp(ws.z.zv, &e);
    fl = detail::bandPass<true>(S, R, C, eGo, eGe, ws, ws.z.zs + e, (float)(1.0 / m), maxP);
    if (fl) return fl;
    // posteriors back to rows: 8 steps x 8 lanes -> 8 rows x 8 steps (row t: columns s0 - t ..)
    const float* fwk = ws.bF.data();
    for (int kf = 0; kf < nbd; ++kf) {
        const size_t base = (size_t)kf * nSt8;
        for (int s0 = 0; s0 < nSt8; s0 += 8) {
            __m256 r[8];
            for (int e2 = 0; e2 < 8; ++e2) r[e2] = _mm256_loadu_ps(fwk + (base + s0 + e2) * 8);
            detail::transpose8(r);
            for (int t = 0; t < 8; ++t) {
                const int i = 8 * kf + t;
                if (i < R) detail::storeCols(P[i], s0 - t, C, r[t]);
            }
        }
    }
    return 0;
}

}  // namespace lolscaled
