// Warp-parallel, bit-exact emulation of mmseqs FwBwAligner::runFwBw<false, 0>() (AVX2, blocklen 16).
//
// Same arithmetic as the serial emulation in fwbw_cpuexact.h, distributed over one warp:
//   - a 16-lane group owns one 16-column block of the CPU code; lane c is column c+1 of the block
//     (= SIMD lane c%8 of vector c/8), so every per-column operation is executed by one thread in
//     exactly the CPU's order;
//   - cross-column steps are reproduced with shuffles in the CPU's order: the ZM row maximum
//     (vmax per SIMD lane, then hmax8), the ZE prefix sums (shifts by 1, 2, 4 within each 8-lane
//     vector, then the carry from vector 0 to vector 1);
//   - the two groups of a warp process blocks g, g+2, ... in a wavefront: block b may process row i
//     once block b-1 has finished row i+1 (it reads b-1's zInit of rows i and i+1);
//   - sum_exp keeps the CPU's eight sequential per-lane sums (staged through shared memory);
//   - max reductions are order-independent for non-NaN values. If a NaN or +inf appears in the log
//     matrix or the posteriors, the result of the parallel pass is discarded and the rectangle is
//     recomputed with the serial emulation, so NaN propagation also matches the CPU.
#pragma once

#include "lolcuda/fwbw_cpuexact.h"

namespace lolcuda {
namespace cpuexact {

struct ParScratch {
    float* zm;     // R x ldZm, ldZm >= ceil(C/8)*8
    int ldZm;
    float* zbuf;   // 3 * R * nBlocks (zInit per block boundary)
    float* aux;    // 6 * (R + 2), for the serial fallback
    float* stage;  // 32 floats of shared memory per warp
};

namespace detail {

constexpr unsigned kFull = 0xffffffffu;

// One forward() or backward() pass. Returns (forward only) max_zm and sum_exp.
// bad is set if a NaN / +inf log value was produced.
template <bool BWD, class ScoreFn>
__device__ void parPass(const ScoreFn& S, int R, int C, float T, const Consts& k, const ParScratch& scr,
                        float& maxZmOut, float& sumExpOut, bool& bad) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 4;  // group
    const int c = lane & 15;  // column c+1 of the block
    const int l8 = c & 7;
    const int nb = C / L + (C % L != 0);
    const unsigned gmask = 0xffffu << (16 * g);
    auto scoreF = [&](int i, int j) -> float { return j < C ? fdiv(S(i, j), T) : (float)FLT_MIN_EXP; };

    // per-group block state (uniform within the group)
    int blk = g, row = 1;
    int start = 0, mc = 0, cols = 0;
    float cm = 0.0f, logMax = 0.0f, zeI0 = 0.0f;
    float zmFadj = 0.0f, zeFadj = 0.0f, zfFraw = 0.0f;
    float bZmPrev0 = 0.0f, bZe0 = 0.0f, bZf0 = 0.0f, bZmCurr0 = 0.0f;
    // per-column state (own column)
    float zmP = 0.0f, zeB = 0.0f, zfB = 0.0f;
    float vMaxZm = -FLT_MAX;
    bool fresh = true;  // block not started yet

    while (__any_sync(kFull, blk < nb)) {
        // progress of the other group (lock-step, exchanged via shuffles)
        const int oblk = __shfl_sync(kFull, blk, (g ^ 1) * 16);
        const int orow = __shfl_sync(kFull, row, (g ^ 1) * 16);
        bool ready = blk < nb;
        if (ready && blk > 0) {
            const int prev = blk - 1;
            const int completed = (oblk > prev) ? R : (oblk == prev ? orow - 1 : 0);
            ready = completed >= min(row + 1, R);
        }
        if (ready && fresh) {
            // block start (forward()/backward() block initialisation)
            start = blk * L;
            mc = min((blk + 1) * L, C) - start;
            cols = (mc != L) ? ((mc + V - 1) / V) * V : L;
            zmP = 0.0f; zeB = 0.0f; zfB = 0.0f;
            bZmPrev0 = 0.0f; bZe0 = 0.0f; bZf0 = 0.0f;
            float zm1 = (float)FLT_MIN_EXP, ze1 = (float)FLT_MIN_EXP, zf1 = (float)FLT_MIN_EXP;
            if (blk > 0) {
                const float* zb = scr.zbuf + ((size_t)(blk - 1) * R) * 3;
                zm1 = zb[0]; ze1 = zb[1]; zf1 = zb[2];
            }
            bZmCurr0 = sexp(zm1, true);
            zeI0 = sexp(ze1, true);
            zmFadj = zm1; zeFadj = ze1; zfFraw = zf1;
            cm = 0.0f; logMax = 0.0f;
            fresh = false;
        }
        {
            // all lanes execute the step (the shuffles need the full warp); only a ready group
            // commits state and memory writes
            const int i = row;
            const bool act = ready && c < cols;
            const float expMax = sexp(-cm, true);
            // ---- ZM
            float nZmP = __shfl_up_sync(kFull, zmP, 1, 16);
            float nZe = __shfl_up_sync(kFull, zeB, 1, 16);
            float nZf = __shfl_up_sync(kFull, zfB, 1, 16);
            if (c == 0) { nZmP = bZmPrev0; nZe = bZe0; nZf = bZf0; }
            float sc;
            if (!BWD) {
                sc = simdExp(scoreF(i - 1, start + c));
            } else {
                const int col = C - 1 - (start + c);
                sc = simdExp(col >= 0 ? scoreF(R - i, col) : (float)FLT_MIN_EXP);
            }
            float u = fadd(fadd(nZmP, nZe), fadd(nZf, expMax));
            u = fmul(u, sc);
            // ---- row maximum: vZmaxTmp[l] = vmax(vmax(-FLT_MAX, u_l), u_{l+8}) ; hmax8
            const float uHi = __shfl_down_sync(kFull, u, 8, 16);
            float t = vmax(-FLT_MAX, u);
            if (cols == 16) t = vmax(t, uHi);
            float tv[V];
#pragma unroll
            for (int q = 0; q < V; ++q) tv[q] = __shfl_sync(kFull, t, q, 16);
            const float zmMax = hmax8(tv);
            // ---- ZF (own column)
            const float zfNew = fdiv(ffma(zfB, k.expGe, fmul(zmP, k.expGo)), zmMax);
            // ---- ZE: cs over indices 0..cols-1 (index c uses zmCurr[c], before the division)
            float src = __shfl_up_sync(kFull, u, 1, 16);
            if (c == 0) src = bZmCurr0;
            float cs = fmul(src, k.vj[c]);
            float sh = __shfl_up_sync(kFull, cs, 1, 8);
            const float t1 = fadd(cs, l8 >= 1 ? sh : 0.0f);
            sh = __shfl_up_sync(kFull, t1, 2, 8);
            const float t2 = fadd(t1, l8 >= 2 ? sh : 0.0f);
            sh = __shfl_up_sync(kFull, t2, 4, 8);
            cs = fadd(t2, l8 >= 4 ? sh : 0.0f);
            const float carry = __shfl_sync(kFull, cs, 7, 16);  // vector 0, lane 7
            cs = fadd(cs, c >= 8 ? carry : 0.0f);
            const float zeNew = fdiv(ffma(zeI0, k.expGeArr[c], fdiv(cs, k.wj[c])), zmMax);
            if (!ready) { __syncwarp(); continue; }
            // ---- scale bookkeeping (ready groups only from here; no more shuffles)
            logMax = slog(zmMax, true);
            cm = fadd(cm, logMax);
            const float zmC = fdiv(u, zmMax);
            const float v = fadd(simdLog(zmC, Fusion{}), cm);
            if (!BWD) {
                if (act) {
                    scr.zm[(size_t)(i - 1) * scr.ldZm + start + c] = v;
                    vMaxZm = vmax(vMaxZm, v);
                    if (v != v || v == INFINITY) bad = true;
                }
            } else {
                if (act && c < mc) {
                    float* z = scr.zm + (size_t)(R - i) * scr.ldZm + (C - 1 - (start + c));
                    const float nv = fadd(*z, v);
                    *z = nv;
                    if (nv != nv || nv == INFINITY) bad = true;
                }
            }
            // ---- zInit of this block for the next one (column mc)
            if (c == mc - 1) {
                float* zb = scr.zbuf + ((size_t)blk * R + (i - 1)) * 3;
                zb[0] = fadd(simdLog(zmC, Fusion{}), cm);
                zb[1] = fadd(simdLog(zeNew, Fusion{}), cm);
                zb[2] = fadd(simdLog(zfNew, Fusion{}), cm);
            }
            // ---- swap and boundary values of the next row
            if (act) { zmP = zmC; zeB = zeNew; zfB = zfNew; }
            if (i < R) {
                float zmN = (float)FLT_MIN_EXP, zeN = (float)FLT_MIN_EXP, zfN = (float)FLT_MIN_EXP;
                if (blk > 0) {
                    const float* zb = scr.zbuf + ((size_t)(blk - 1) * R + i) * 3;
                    zmN = zb[0]; zeN = zb[1]; zfN = zb[2];
                }
                zmN = fsub(zmN, cm);
                zeN = fsub(zeN, cm);
                const float e0 = simdExp(zmN);
                const float e1 = simdExp(zeN);
                const float e2 = simdExp(fsub(zmFadj, logMax));
                const float e3 = simdExp(fsub(zeFadj, logMax));
                const float e4 = simdExp(fsub(zfFraw, cm));
                bZmCurr0 = e0; zeI0 = e1; bZmPrev0 = e2; bZe0 = e3; bZf0 = e4;
                zmFadj = zmN; zeFadj = zeN; zfFraw = zfN;
                ++row;
            } else {
                // last row of the block: move on
                blk += 2;
                row = 1;
                fresh = true;
            }
        }
        __syncwarp();
    }
    (void)gmask;

    if (!BWD) {
        // max_zm: max over all lanes (order irrelevant without NaN; NaN -> serial fallback)
        float m = vMaxZm;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(kFull, m, d));
        const float maxZm = smax(-FLT_MAX, m);
        // sum_exp: 8 sequential lane sums over (row, vector), as the CPU
        const int Cpad = ((C + V - 1) / V) * V;
        float vs = 0.0f;  // lanes 0..7
        for (int i = 0; i < R; ++i) {
            for (int base = 0; base < Cpad; base += 32) {
                const int j = base + lane;
                float e = 0.0f;
                if (j < Cpad) e = simdExp(fsub(scr.zm[(size_t)i * scr.ldZm + j], maxZm));
                scr.stage[lane] = e;
                __syncwarp();
                if (lane < V) {
                    const int nv = min(4, (Cpad - base) / V);
                    for (int q = 0; q < nv; ++q) vs = fadd(vs, scr.stage[q * V + lane]);
                }
                __syncwarp();
            }
        }
        float lanes[V];
#pragma unroll
        for (int q = 0; q < V; ++q) lanes[q] = __shfl_sync(kFull, vs, q);
        maxZmOut = maxZm;
        sumExpOut = fadd(0.0f, hadd8(lanes));
    }
}

}  // namespace detail

// Bit-exact FwBwAligner::runFwBw<false,0>() by one warp. Posteriors go to sink(i, j, p) (called by
// several lanes; P for a cell is written once). Returns maxP (all lanes).
template <class ScoreFn, class Sink>
__device__ float runFwbwExactWarp(const ScoreFn& S, Sink& sink, int R, int C, float T, const Consts& k,
                                  const ParScratch& scr) {
    const int lane = threadIdx.x & 31;
    bool bad = false;
    float maxZm = 0.0f, sumExp = 0.0f, d0, d1;
    detail::parPass<false>(S, R, C, T, k, scr, maxZm, sumExp, bad);
    __syncwarp();
    detail::parPass<true>(S, R, C, T, k, scr, d0, d1, bad);
    __syncwarp();
    bool anyBad = __any_sync(detail::kFull, bad);
    float maxP = 0.0f;
    if (!anyBad) {
        const float lse = fadd(maxZm, slog(sumExp, true));
        const int endPos = (C / V) * V;
        float mp = 0.0f;
        for (int i = 0; i < R; ++i) {
            for (int j = lane; j < C; j += 32) {
                const float z = scr.zm[(size_t)i * scr.ldZm + j];
                float s = j < C ? fdiv(S(i, j), T) : (float)FLT_MIN_EXP;
                const float pv = (j < endPos) ? simdExp(fsub(z, fadd(s, lse))) : sexp(fsub(fsub(z, s), lse), true);
                if (pv != pv) bad = true;
                mp = fmaxf(mp, pv);
                sink(i, j, pv);
            }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) mp = fmaxf(mp, __shfl_xor_sync(detail::kFull, mp, d));
        maxP = mp;
        anyBad = __any_sync(detail::kFull, bad);
    }
    if (anyBad) {
        // NaN / +inf: reproduce the CPU's order-dependent NaN handling serially
        __syncwarp();
        if (lane == 0) {
            const Fusion fu;
            maxP = runFwbwExact(S, sink, R, C, T, k, fu, Scratch{scr.zm, scr.ldZm, scr.aux});
        }
        maxP = __shfl_sync(detail::kFull, maxP, 0);
        __syncwarp();
    }
    return maxP;
}

}  // namespace cpuexact
}  // namespace lolcuda
