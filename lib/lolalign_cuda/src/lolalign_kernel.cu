// GPU LoL-align megakernel: one warp per (query, target) pair runs the complete
// LoLAlign::align() (seed forward-backward, candidate seeds, refinement, final scoring).
// Every step mirrors the CPU code of the Foldseek tree; see docs/NOTES.md for the quirks that
// are reproduced on purpose (Q1-Q6) and the known divergences.
#include "lolcuda/cuda_check.h"
#include "lolcuda/fwbw_cpuexact_par.cuh"
#include "lolcuda/fwbw_device.cuh"
#include "lolcuda/fwbw_fast.cuh"
#include "lolcuda/fwbw_systolic.cuh"
#include "lolcuda/lolalign_gpu.h"

#include <algorithm>
#include <map>
#include <type_traits>
#include <memory>
#include <mutex>
#include <cfloat>
#include <climits>
#include <cstring>

namespace lolcuda {

namespace {

// ------------------------------------------------------------------ constants
__constant__ float cW1[2][3] = {{-1.3584513e-04f, 7.6149112e-01f, -8.1348085e-01f},
                                {9.9329501e-01f, 5.7029408e-01f, 6.0702705e-01f}};
__constant__ float cB1[3] = {0.7043129f, 0.374659f, 0.39905924f};
__constant__ float cW2[3] = {-0.776632f, 0.61055756f, 0.5823986f};
__constant__ float cB2 = 0.38799961f;

constexpr float kStartGo = -6.0f, kStartGe = -3.0f, kStartT = 2.0f;
constexpr float kLolGo = -1.5f, kLolGe = -0.0f, kLolT = 4.0f, kLolMinP = 0.7f;
constexpr int kMaxS0 = 1024;  // (sub range) x (3Di range) of the combined S0 table, ~700 used
constexpr int kTraceHeader = 2;
constexpr int kLolBatch = 32;  // new anchors staged per LoL update batch
constexpr int kBfCap = 1 << 16;  // best-fit allocator: free-list capacity (fragments <= pairs in flight + 1)
#ifndef LOL_MAXK
#define LOL_MAXK 2
#endif
// max columns per lane of the fast FwBw in the megakernel: K = 8 instantiations set the register
// ceiling of the whole kernel, while refinement rectangles are mostly narrow
constexpr int kMegaMaxK = LOL_MAXK;
#ifndef LOL_U_MAXK
#define LOL_U_MAXK 2  // widest single chunk of the row-scale FwBw: 32 * LOL_U_MAXK columns
#endif
#ifndef LOL_ROW_SCALE
#define LOL_ROW_SCALE 1  // single-chunk fast FwBw with one scale per row (fwbwWarpU), fallback on flags
#endif
#ifndef LOL_MEGA_BLOCKS
#define LOL_MEGA_BLOCKS 6
#endif
constexpr int kMegaBlocksPerSm = LOL_MEGA_BLOCKS;  // occupancy target of the megakernel (register cap via launch bounds)
#ifndef LOL_STATS
#define LOL_STATS 0
#endif
// Per-pair cycle counters (JobOut cyclesTotal / cyclesFwbw / phase, reported by LOLGPU_PROFILE): only
// in LOL_PROFILE (or LOL_STATS) builds; clock64() is volatile and its bookkeeping costs registers.
#ifndef LOL_PROFILE
#define LOL_PROFILE 0
#endif
#define LOL_TIMED (LOL_PROFILE || LOL_STATS)
__device__ __forceinline__ long long lolClock() {
#if LOL_TIMED
    return clock64();
#else
    return 0;
#endif
}
// work counters (LOL_STATS): 0 refine FwBw calls, 1 refine cells, 2 seed FwBw calls, 3 seed cells,
// 4 LoL MLP evaluations, 5 LoL row batches, 6 refinement iterations (prepare calls), 7 pairs
__device__ unsigned long long gStats[64];
// slots whose anchor count disagreed with the marked rows / columns in phaseFinal (clamped there)
__device__ unsigned long long gAnchorMismatch;
#if LOL_STATS
#define LOL_STAT(k, v) do { if ((threadIdx.x & 31) == 0) atomicAdd(&gStats[k], (unsigned long long)(v)); } while (0)
#else
#define LOL_STAT(k, v) do { } while (0)
#endif  // contributing anchors staged per LoL row batch

// LoL MLP, SIMD body of LoLAlign::lolScore(float*, float, ...) (AVX2 FMA, no contraction):
//   h_k = s*w1[0][k] + fma(d, w1[1][k], b1[k]); acc = fma(h_k, w2[k], acc) ...; acc + b2
__device__ __forceinline__ float mlpSimd(float acc, float d, float s) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float h = __fadd_rn(__fmul_rn(s, cW1[0][k]), fmaf(d, cW1[1][k], cB1[k]));
        h = fmaxf(h, 0.0f);
        acc = fmaf(h, cW2[k], acc);
    }
    return __fadd_rn(acc, cB2);
}
// Scalar loops of lolScore as compiled by g++ -O3 -mfma (contracted; verified bit-exact).
__device__ __forceinline__ float mlpScalar(float acc, float d, float s) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float h = fmaf(d, cW1[1][k], __fmul_rn(s, cW1[0][k]));
        h = __fadd_rn(h, cB1[k]);
        h = fmaxf(h, 0.0f);
        acc = fmaf(h, cW2[k], acc);
    }
    return __fadd_rn(acc, cB2);
}

// Same two MLP forms with sk[k] = s * w1[0][k] precomputed (the CPU computes it once per call too;
// bit-identical to the forms above).
__device__ __forceinline__ float mlpSimdSk(float acc, float d, float sk0, float sk1, float sk2) {
    const float sk[3] = {sk0, sk1, sk2};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float h = __fadd_rn(sk[k], fmaf(d, cW1[1][k], cB1[k]));
        h = fmaxf(h, 0.0f);
        acc = fmaf(h, cW2[k], acc);
    }
    return __fadd_rn(acc, cB2);
}
__device__ __forceinline__ float mlpScalarSk(float acc, float d, float sk0, float sk1, float sk2) {
    const float sk[3] = {sk0, sk1, sk2};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float h = fmaf(d, cW1[1][k], sk[k]);
        h = __fadd_rn(h, cB1[k]);
        h = fmaxf(h, 0.0f);
        acc = fmaf(h, cW2[k], acc);
    }
    return __fadd_rn(acc, cB2);
}

// calcDistMatrix as compiled by g++ (fma(dz,dz,fma(dx,dx,dy*dy)); verified bit-exact)
__device__ __forceinline__ float caDist2(const float* x, const float* y, const float* z, int a, int b) {
    const float dx = __fsub_rn(x[a], x[b]);
    const float dy = __fsub_rn(y[a], y[b]);
    const float dz = __fsub_rn(z[a], z[b]);
    return fmaf(dz, dz, fmaf(dx, dx, __fmul_rn(dy, dy)));
}

// ------------------------------------------------------------------ job layout
struct JobDesc {
    int q, t, Q, T, sal;
    int cls;  // scratch size class (Alloc); offsets below are relative to the block (ring: absolute)
    long long fOff, iOff, bOff, trOff, outOff;
};

// anchor list entries (residue positions; proteins up to 65,536 residues)
typedef unsigned short ListT;

struct JobOut {
    float qqLol, qqDi, maxLol, maxAA3Di, normSelf;
    float preScore;
    float screen;   // best ungapped S0 diagonal segment (pre-screen)
    int screened;   // 1: removed by the pre-screen
    int A, best, traceLen;
    int fwbwCalls, fwbwFlagged;  // fast FwBw calls / calls with FwBwFlag set (maxP forced to 0)
    unsigned fwbwFlags;          // OR of all FwBwFlag bits
#if LOL_TIMED  // per-batch device memory: 56 instead of 136 bytes per pair without the counters
    long long cyclesTotal, cyclesFwbw;  // profiling: whole pair / inside forward-backward
    long long phase[8];                 // profiling: cycles per pipeline phase (see kPhaseNames)
#endif
};

struct DevSet {
    const long long* offset;
    const int* length;
    const float *x, *y, *z;
    const unsigned char *aa, *ss;
    // per-structure cache (nullptr: computed per pair): distance matrices (queries: with the 20 A
    // cutoff of LoLAlign::initQuery, targets: full), their offsets, query self scores (qqLol, qqDi)
    const float* dist;
    const long long* doff;
    const float* self;
};

struct KParams {
    int multiDomain, numStartAnchors, seedNumber, nSlots;
    int subMin, m3Min, nm, nS0;
    const float* s0Exp;  // fast seed: e^{S0 / kStartT} per (query, target) residue class (S0ExpScore), or nullptr
    const float* s0Raw;  // S0 per (query, target) residue class (phaseAdvance), or nullptr
    int exactWarp;       // fast modes: a flagged seed's exact rerun by the whole warp (else lane 0 alone)
    bool trace;
    int traceCap;
    int maxSeqTab;
    int fwdBf16;  // megakernel fast modes: forward mantissas as bfloat16 (lolalignKernel<__nv_bfloat16>)
    int fwbwMode;                    // 0 exact (warp), 1 fast, 2 serial exact, 3 hybrid
    int forceWarp;                   // batched: no packed systolic groups (experiments)
    int selMode;                     // fast modes, anchor selection: 0 global maxP - margin (CPU), 1 per rectangle,
                                     // 2 bulk: every cell above an absolute threshold (selAbs, default floor - margin)
    float selAbs;                    // selMode 2 threshold (<= 0: maxPfloor - selMargin, i.e. 0.4 / 0.6)
    float selStart, selStep;         // selMode 3: bulk with threshold max(selMode-2 threshold, selStart - selStep * iteration)
    int selSwitch;                   // fast modes: iterations < selSwitch of a seed use selMode 1 (per rectangle)
    int rankFix;                     // fast modes: new anchors must be ordered against the whole chain (the last
                                     // rectangle of enumerateRects(maxLol) reaches past anchors below maxLol)
    int bRounds;                     // fast modes, refinement B: rounds of DP-free anchoring per seed (0: off)
    int bPolish;                     // refinement B: FwBw refinement iterations after the B rounds
    float tCut;                      // fast modes: LoL update ignores anchors whose target residue is farther than
                                     // tCut from the cell's target residue (0: off, CPU: no target cutoff)
    float preScoreMin;               // fast modes: skip the refinement when the best seed scores below (-inf: off)
    float gradedMin;                 // fast modes: refine only the best seed when it scores below (-inf: off)
    float screenMin;                 // fast modes: drop the pair before the seed when its best ungapped S0 segment is below
    int screenCalc;                  // compute the pre-screen score (screenMin finite or LOLGPU_SCREEN_OUT)
    int flyDist;                     // no distance cache: distances on the fly instead of per-pair scratch
    int tightRows;                   // megakernel: forward rows sized for K <= kMegaMaxK (batched: any K)
    int aliasProb;                   // megakernel fast / hybrid: the seed posteriors use the LoL matrix's memory
    int runWalk;                     // enumerateRects jumps over runs of (un)anchored residues (same rectangles)
    int parSelect;                   // fast selection warp-parallel when the threshold is > 0.5 (same anchors)
    float bTheta;                    // refinement B: minimum LoL score of a new anchor
    int bSmooth;                     // refinement B: candidates by the LoL score summed over the diagonal +-bSmooth
    int bGrow;                       // refinement B: round r only admits cells within bGrow * 2^r of a gap's
                                     // bounding anchor (0: off)
    int bDiag;                       // refinement B: candidates from the ungapped diagonal FwBw posterior (diagFwbw)
    float bPmin;                     // refinement B with bDiag: minimum posterior of a new anchor
    int maxIter;                     // refinement iterations per seed (CPU: 1000; fast modes may cap it)
    int glue;                        // fast modes: refinement FwBw treats LoL rows without contributions as zero rows
    float seedSkip;                  // fast modes: skip a seed whose start anchors lie on an earlier seed's
                                     // final alignment to at least this fraction (> 1: off)
    float selMargin;                 // the "- 0.1" of the selection threshold
    int fastFallbackOnly;            // fast split: force per-lane-scale fallback (LOLGPU_FAST_FALLBACK_ONLY)
    cpuexact::Consts exSeed, exLol;  // FwBwAligner::resetParams constants (exact modes)
};

// LolScore / ProbSink: FwIdx offsets (fwbw_device.cuh; 32-bit with LOL_A100_TUNING: no 64-bit
// sign-extension words to keep alive in the FwBw row loop); ScratchSizes rejects pairs whose Q * T or
// forward buffer reaches 2^31 elements
struct LolScore {
    const float* S;
    int ld, r0, c0;
    bool glue = false;  // fast refinement: rows without LoL contributions are zero rows (see HasZeroRow)
    __device__ __forceinline__ float operator()(int i, int j) const { return S[(FwIdx)(r0 + i) * ld + c0 + j]; }
    // a LoL row is either untouched (all 0) or received contributions in all its columns
    __device__ __forceinline__ bool zeroRow(int i) const { return glue && S[(FwIdx)(r0 + i) * ld + c0] == 0.0f; }
    // the same test split in a load (issued a row ahead) and the comparison: zeroRow(i) == (zeroRowRaw(i) == 0)
    __device__ __forceinline__ float zeroRowRaw(int i) const { return glue ? S[(FwIdx)(r0 + i) * ld + c0] : 1.0f; }
};
// Posterior sink. Full mode writes the dense matrix; candidate mode (cnt != nullptr, refinement in
// fast/hybrid mode) keeps only cells with P > 0.4 per row: the selection threshold maxP - 0.1 is
// always >= 0.4 and a row's posteriors sum to <= 1, so at most two cells per row can qualify.
constexpr float kCandMinP = 0.4f;
constexpr int kCandPerRow = 2;
struct ProbSink {
    float* P;
    int ld, r0, c0;
    int* cnt;     // per row (absolute index), nullptr = full matrix
    int* ccol;    // [row * kCandPerRow + k]
    float* cp;
    __device__ __forceinline__ void operator()(int i, int j, float p) const {
        if (cnt == nullptr) {
            P[(FwIdx)(r0 + i) * ld + c0 + j] = p;
        } else if (p > kCandMinP) {
            const int row = r0 + i;
            const int k = atomicAdd(&cnt[row], 1);
            if (k < kCandPerRow) { ccol[row * kCandPerRow + k] = c0 + j; cp[row * kCandPerRow + k] = p; }
        }
    }
};

// per-warp context
struct Ctx {
    int lane, Q, T, sal;
    const float *qx, *qy, *qz, *tx, *ty, *tz;
    const unsigned char *qaa, *qss, *taa, *tss;
    float *lol, *prob, *dq, *dt, *vec, *vec2, *fwd, *ascV, *descV, *cDq, *cS, *scores, *paux, *zbuf, *stage;
    int fwbwMode, glue;
    float4* bnd;
    int *fwdScale, *ascJ, *descJ, *pairs, *rects, *contribAt, *fq, *ft, *idx, *anchorLen, *newAnchorLen;
    signed char *aqm, *atm;  // [nSlots][Q], [nSlots][T]
    int *candCnt, *candCol;  // refinement posterior candidates (see ProbSink)
    int* sAt;                // shared: new anchors of one LoL update batch (target row offsets)
    int* sPq;                // shared: their query positions
    float* candP;
    float* rectP;            // per FwBw rectangle maxP (batched pipeline)
    const cpuexact::Consts *exSeed, *exLol;
    int* rectFlags;          // per FwBw rectangle FwBwFlag bits (batched pipeline)
    int ldFwd, nChMax;       // forward buffer row stride / max chunk count
    int ldScale;             // fwdScale row stride: 32 * nChMax segments (fwbwWarp), >= 1 (fwbwWarpU)
    uint32_t* trace;
    int* traceLen;
    int traceCap;
    int* fwbwCalls;
    int* fwbwFlagged;
    long long* cyclesFwbw;
    unsigned* fwbwFlags;
    const float* seqTab;
    const float* selfQ;      // cached (qqLol, qqDi) of the query, nullptr: computed in phaseSetup
    // shared tables
    const short* subAA;
    const short* m3;
    const float* s0tab;
    int subMin, m3Min, nm;
    const float* s0Exp;  // KParams::s0Exp
    const float* s0Raw;  // KParams::s0Raw
    int exactWarp;       // KParams::exactWarp
};

__device__ __forceinline__ float seqDist(const Ctx& c, int d) {
    return d >= 0 ? __ldg(&c.seqTab[d]) : -__ldg(&c.seqTab[-d]);
}

// Distances: from the per-structure cache or the pair's scratch matrices, or (c.dq / c.dt == nullptr,
// no cache: saves Q^2 + T^2 floats of scratch per pair) computed like phaseSetup / distCacheKernel,
// bit for bit (caDist2 is symmetric, sqrtf(0) = 0). Query distances carry the 20 A cutoff.
__device__ __forceinline__ float dqAt(const Ctx& c, int i, int j) {
    if (c.dq != nullptr) return c.dq[(size_t)i * c.Q + j];
    if (i == j) return 0.0f;
    const float d2 = caDist2(c.qx, c.qy, c.qz, min(i, j), max(i, j));
    return (d2 > 400.0f) ? 0.0f : sqrtf(d2);
}
__device__ __forceinline__ float dtAt(const Ctx& c, int i, int j) {
    if (c.dt != nullptr) return c.dt[(size_t)i * c.T + j];
    return (i == j) ? 0.0f : sqrtf(caDist2(c.tx, c.ty, c.tz, min(i, j), max(i, j)));
}

__device__ __forceinline__ float s0(const Ctx& c, int aq, int sq, int at, int st) {
    const int sub = c.subAA[aq * 21 + at];
    const int m = c.m3[sq * 21 + st];
    return c.s0tab[(sub - c.subMin) * c.nm + (m - c.m3Min)];
}
__device__ __forceinline__ float s0qt(const Ctx& c, int i, int j) {
    return s0(c, c.qaa[i], c.qss[i], c.taa[j], c.tss[j]);
}
// S0 as a forward-backward score (s0qt without the context)
struct S0Score {
    const unsigned char *qaa, *qss, *taa, *tss;
    const short *subAA, *m3;
    const float* s0tab;
    int subMin, m3Min, nm;
    __device__ __forceinline__ float operator()(int i, int j) const {
        const int sub = subAA[qaa[i] * 21 + taa[j]];
        const int m = m3[qss[i] * 21 + tss[j]];
        return s0tab[(sub - subMin) * nm + (m - m3Min)];
    }
};

// The fast seed's e^{S0 / kStartT} from one table of the 441 x 441 (aa, 3Di) classes of the query and
// target residue (built by s0ExpKernel with the same divT / cpuLikeExp): one load per cell instead of the
// two class lookups, the S0 lookup, the division and the exp (IsTableScore)
constexpr int kResCls = 21 * 21;
struct S0ExpScore {
    const unsigned char *qaa, *qss, *taa, *tss;
    const float* tab;
    __device__ __forceinline__ int col(int j) const { return taa[j] * 21 + tss[j]; }
    __device__ __forceinline__ int row(int i) const { return (qaa[i] * 21 + qss[i]) * kResCls; }
    __device__ __forceinline__ float at(int r, int c) const { return __ldg(&tab[r + c]); }
    __device__ __forceinline__ float operator()(int i, int j) const { return at(row(i), col(j)); }
};
// out[0, 441^2): e^{S0 / T}; out[441^2, 2 * 441^2): S0 (KParams::s0Raw)
__global__ void s0ExpKernel(const short* subAA, const short* m3, const float* s0, int nS0, int subMin, int m3Min,
                            int nm, FwBwConsts kc, float* out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= kResCls * kResCls) return;
    const int qc = k / kResCls, tc = k % kResCls;  // class = aa * 21 + 3Di
    const int sub = subAA[(qc / 21) * 21 + tc / 21];
    const int m = m3[(qc % 21) * 21 + tc % 21];
    const int idx = (sub - subMin) * nm + (m - m3Min);
    const float v = (idx >= 0 && idx < nS0) ? s0[idx] : 0.0f;
    out[k] = cpuLikeExp(divT(v, kc));
    out[kResCls * kResCls + k] = v;
}

// ------------------------------------------------------------------ trace (lane 0 only)
__device__ void trRec(Ctx& c, char type, const uint32_t* w, int n) {
    if (c.trace == nullptr) return;
    int len = *c.traceLen;
    if (len < 0) return;
    if (len + kTraceHeader + n + kTraceHeader > c.traceCap) {
        c.trace[len] = 'X'; c.trace[len + 1] = 0; *c.traceLen = -(len + 2);
        return;
    }
    c.trace[len] = (uint32_t)type;
    c.trace[len + 1] = (uint32_t)n;
    for (int k = 0; k < n; ++k) c.trace[len + 2 + k] = w[k];
    *c.traceLen = len + 2 + n;
}
__device__ __forceinline__ uint32_t fb(float v) { return __float_as_uint(v); }

// ------------------------------------------------------------------ forward-backward dispatch
// exact: bit-exact CPU emulation (parity mode) with the given resetParams constants, score
// temperature T; otherwise the fast warp-parallel forward-backward with kc.
// LOL_A100_TUNING (fwbw_device.cuh): sc by value (like the fwbw drivers): fields in registers, not
// reloaded from the caller's frame. LOL_A100_NOINLINE: one standalone copy per (Score, FT), as the
// other instantiations already were. Inlined into runSeedFwbw (S0ExpScore), the bf16 copy shared
// M[t] * kc.expGo between the two E recurrences of fwbwPassU differently (FMA contraction flip, changed
// --turbo outputs) once sc became by value.
#if LOL_A100_TUNING
#define LOL_A100_NOINLINE __noinline__
#else
#define LOL_A100_NOINLINE
#endif
template <class Score, class FT = float>
__device__ LOL_A100_NOINLINE float runFwbwT(const Ctx& c, LOL_SCORE_PARAM(Score) sc, int r0, int r1, int c0, int c1, const FwBwConsts& kc,
                          const cpuexact::Consts* exact, float T, bool candidates) {
    const int R = r1 - r0, C = c1 - c0;
#if LOL_TIMED
    const long long t0 = clock64();
    struct Acc { const Ctx& c; long long t0; __device__ ~Acc() { if (c.lane == 0) *c.cyclesFwbw += clock64() - t0; } } acc{c, t0};
#endif
    if constexpr (!IsTableScore<Score>::value) {  // table scores: fast mode only
    if (exact != nullptr) {
        ProbSink sk{c.prob, c.T, r0, c0, nullptr, nullptr, nullptr};
        if (c.fwbwMode == 0 || c.fwbwMode == 3 || (c.fwbwMode == 1 && c.exactWarp)) {
            const cpuexact::ParScratch scr{c.fwd, ((C + 7) / 8) * 8, c.zbuf, c.paux, c.stage};
            const float mp = cpuexact::runFwbwExactWarp(sc, sk, R, C, T, *exact, scr);
            if (exact == c.exSeed) { LOL_STAT(2, 1); LOL_STAT(3, (long long)R * C); }
            else { LOL_STAT(0, 1); LOL_STAT(1, (long long)R * C); }
            __syncwarp();
            return mp;
        }
        float mp = 0.0f;
        if (c.lane == 0) {
            const cpuexact::Fusion fu;
            mp = cpuexact::runFwbwExact(sc, sk, R, C, T, *exact, fu,
                                        cpuexact::Scratch{c.fwd, ((C + 7) / 8) * 8, c.paux});
        }
        mp = __shfl_sync(0xffffffffu, mp, 0);
        __syncwarp();
        return mp;
    }
    }
    int K, nCh;
    chooseLayout(C, kMegaMaxK, K, nCh);
    LOL_STAT(0, 1); LOL_STAT(1, (long long)R * C); LOL_STAT(7, R);
    ProbSink sk{c.prob, c.T, r0, c0, candidates ? c.candCnt : nullptr, c.candCol, c.candP};
    if (candidates) {
        for (int i = r0 + c.lane; i < r1; i += 32) c.candCnt[i] = 0;
        __syncwarp();
    }
    FwBwScratch scr{c.fwd, c.fwdScale, c.bnd};
    float mp = 0.0f, lz = 0.0f;
    unsigned fl = 0;
    // one scale per row (fwbwWarpU) in a single chunk of 32 * Ku columns, Ku in {1, 2, 4, 8} up to
    // LOL_U_MAXK; any flag (incl. possible underflow loss) -> rerun with fwbwWarp below
    const int Ku = C <= 32 ? 1 : C <= 64 ? 2 : C <= 128 ? 4 : 8;
    const bool useU = LOL_ROW_SCALE && Ku <= LOL_U_MAXK && 32 * Ku <= c.ldFwd;
    if (useU) {
        const bool ge0 = kc.log2Ge == 0.0f;
#define LOL_U(KK) (ge0 ? fwbwWarpU<KK, true, Score, ProbSink, FT>(sc, sk, R, C, kc, c.fwd, c.fwdScale, mp, lz, &fl) \
                       : fwbwWarpU<KK, false, Score, ProbSink, FT>(sc, sk, R, C, kc, c.fwd, c.fwdScale, mp, lz, &fl))
        switch (Ku) {
            case 1: LOL_U(1); break;
            case 2: LOL_U(2); break;
#if LOL_U_MAXK >= 4
            case 4: LOL_U(4); break;
#endif
#if LOL_U_MAXK >= 8
            case 8: LOL_U(8); break;
#endif
            default: break;
        }
#undef LOL_U
        LOL_STAT(12, 1); LOL_STAT(13, fl != 0);
        if (fl != 0 && candidates) {
            for (int i = r0 + c.lane; i < r1; i += 32) c.candCnt[i] = 0;  // drop this attempt's candidates
            __syncwarp();
        }
    }
    if (!useU || fl != 0) {
    fl = 0;
    // LoL refinement uses ge = 0 (exact log2Ge == 0): specialised scan
#define LOL_FWBW(KK) (kc.log2Ge == 0.0f ? fwbwWarp<KK, Score, ProbSink, true, FT>(sc, sk, R, C, nCh, kc, scr, mp, lz, &fl) \
                                       : fwbwWarp<KK, Score, ProbSink, false, FT>(sc, sk, R, C, nCh, kc, scr, mp, lz, &fl))
    switch (K) {
        case 1: LOL_FWBW(1); break;
        case 2: LOL_FWBW(2); break;
        case 3: LOL_FWBW(3); break;
        case 4: LOL_FWBW(4); break;
#if LOL_MAXK > 4
        case 5: LOL_FWBW(5); break;
        case 6: LOL_FWBW(6); break;
        case 7: LOL_FWBW(7); break;
        default: LOL_FWBW(8); break;
#else
        default: LOL_FWBW(4); break;
#endif
    }
#undef LOL_FWBW
    }
    if (c.lane == 0) {
        ++*c.fwbwCalls;
        if (fl) { ++*c.fwbwFlagged; *c.fwbwFlags |= fl; }
    }
    __syncwarp();
    return mp;
}

template <class FT = float>
__device__ float runFwbw(const Ctx& c, int r0, int r1, int c0, int c1, const FwBwConsts& kc,
                         const cpuexact::Consts* exact, float T, bool candidates = false) {
    // zero rows (glue): fast refinement only
    return runFwbwT<LolScore, FT>(c, LolScore{c.lol, c.T, r0, c0, candidates && c.glue != 0 && exact == nullptr}, r0, r1, c0, c1, kc,
                    exact, T, candidates);
}
// seed forward-backward over the whole matrix with the S0 scores computed on the fly (the same
// values setup used to store in c.lol)
// LOL_A100_NOINLINE: one generic copy (FwBwConsts at run time). Inlined at a call site, the copy
// specialised on the constant makeConsts(kStartGo, ...) contracts FMAs differently depending on
// unrelated code (the 32-bit index change flipped some, changing --fast outputs); the generic copy
// matches the old outputs
template <class FT = float>
__device__ LOL_A100_NOINLINE float runSeedFwbw(const Ctx& c, const FwBwConsts& kc, const cpuexact::Consts* exact, float T) {
    if (exact == nullptr && c.s0Exp != nullptr)  // kc: kStartGo / kStartGe / kStartT, like the table
        return runFwbwT<S0ExpScore, FT>(c, S0ExpScore{c.qaa, c.qss, c.taa, c.tss, c.s0Exp}, 0, c.Q, 0, c.T, kc, nullptr, T, false);
    const S0Score sc{c.qaa, c.qss, c.taa, c.tss, c.subAA, c.m3, c.s0tab, c.subMin, c.m3Min, c.nm};
    return runFwbwT<S0Score, FT>(c, sc, 0, c.Q, 0, c.T, kc, exact, T, false);
}

// ------------------------------------------------------------------ calcGap (exact port)
// g0..g3 = {start row, end row, start col, end col}; scalars (an int[4] by pointer lives in local memory)
__device__ __forceinline__ void calcGap(const signed char* aq, const signed char* at, int& g0, int& g1, int& g2,
                                        int& g3, int Qb, int Tb) {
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

// Run ends of the anchor masks: re[i] = first index > i whose anchored state (a != 0) differs from
// a[i]'s, n at the end; warp-parallel, chunks from the back.
__device__ void runEnds(const Ctx& c, const signed char* a, int n, int* re) {
    const int lane = c.lane;
    bool nextSt = false;  // state of the first element of the chunk behind the current one
    int nextRe = n;       // its run end
    for (int base = ((n - 1) / 32) * 32; base >= 0; base -= 32) {
        const int i = base + lane;
        const bool in = i < n;
        const bool st = in && a[i] != 0;
        bool nst = __shfl_down_sync(0xffffffffu, st, 1);
        bool nin = __shfl_down_sync(0xffffffffu, in, 1);
        if (lane == 31) { nst = nextSt; nin = base + 32 < n; }
        const bool boundary = in && (!nin || nst != st);  // the run of i ends at i
        const unsigned bm = __ballot_sync(0xffffffffu, boundary);
        const unsigned ge = bm & (0xffffffffu << lane);  // boundaries at lanes >= this one
        const int r = ge ? base + __ffs(ge) : nextRe;     // __ffs is 1-based: base + j + 1
        if (in) re[i] = r;
        nextSt = __shfl_sync(0xffffffffu, st, 0);
        nextRe = __shfl_sync(0xffffffffu, r, 0);
    }
    __syncwarp();
}

// calcGap with whole runs per step (reQ / reT from runEnds): the same walk as the residue-by-residue
// version, bounds hit at the same point.
__device__ __forceinline__ void calcGapRuns(const signed char* aq, const signed char* at, const int* reQ, const int* reT,
                                            int& g0, int& g1, int& g2, int& g3, int Qb, int Tb) {
    g0 = -1;
    int iq = g1, it = g3;
    for (;;) {
        const bool qa = aq[iq] != 0, ta = at[it] != 0;
        if (!qa && !ta) break;
        if (qa && ta) { const int d = min(reQ[iq] - iq, reT[it] - it); iq += d; it += d; }
        else if (!qa) iq = reQ[iq];
        else it = reT[it];
        if (iq >= Qb || it >= Tb) { g0 = -1; return; }
    }
    g0 = iq;
    g2 = it;
    for (;;) {
        const bool qa = aq[iq] != 0, ta = at[it] != 0;
        if (qa && ta) break;
        if (!qa && !ta) { const int d = min(reQ[iq] - iq, reT[it] - it); iq += d; it += d; }
        else if (!qa) iq = reQ[iq];
        else it = reT[it];
        if (iq >= Qb || it >= Tb) { iq = Qb; it = Tb; break; }
    }
    g1 = iq;
    g3 = it;
}

// Enumerates rectangles like the CPU while-loops; returns count (lane 0 computes, broadcast).
// reQ / reT: run ends of aq / at (runEnds), or nullptr for the residue-by-residue walk.
__device__ int enumerateRects(const Ctx& c, const signed char* aq, const signed char* at, int Qb, int start0,
                              const int* reQ = nullptr, const int* reT = nullptr) {
#if LOL_STATS
    const long long tE0 = clock64();
    struct T_ { long long t0; __device__ ~T_() { LOL_STAT(54, clock64() - t0); } } tE_{tE0};
#endif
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

// ------------------------------------------------------------------ seed helpers
// Signed int with the order of the (non-NaN) floats, -0 below +0: integer warp reductions on floats.
__device__ __forceinline__ int fkey(float v) {
    const int b = __float_as_int(v);
    return b >= 0 ? b : b ^ 0x7fffffff;
}
__device__ __forceinline__ float fkeyInv(int k) { return __int_as_float(k >= 0 ? k : k ^ 0x7fffffff); }

// Row summary for the candidate scans: (max, highest column attaining it) over columns [sal, T-sal)
// of rows [i0, i1), like the CPU's per-row loop: max starts at -1, `p > max` takes the value and the
// column, `p == max` the column; NaN never matches. One lane per row, four columns per step: a
// segment (M, F, L) = (max, first and last column attaining it; NaN-only: -inf) folds into the
// running state like its elements one by one would (M > max: value and columns of the segment,
// M == max: only the last column).
struct RowSeg { float m; int f, l; };
__device__ __forceinline__ RowSeg rsElem(float p, int j) {
    return (p == p) ? RowSeg{p, j, j} : RowSeg{-INFINITY, INT_MAX, -1};
}
__device__ __forceinline__ RowSeg rsMerge(const RowSeg& a, const RowSeg& b) {  // a before b
    if (b.m > a.m) return b;
    if (b.m == a.m) return RowSeg{a.m, a.f, b.l};
    return a;
}
__device__ __forceinline__ void rsFold(float& m, int& jl, const RowSeg& sg) {
    if (sg.m > m) { m = sg.m; jl = sg.l; }
    else if (sg.m == m) jl = sg.l;
}
__device__ void rowSummaryRange(const Ctx& c, int i0, int i1) {
    const int T = c.T, sal = c.sal, j1 = T - sal;
    for (int i = i0 + c.lane; i < i1; i += 32) {
        const float* row = c.prob + (size_t)i * T;
        float m = -1.0f;
        int jl = -1;
        int j = sal;
        // scalar steps up to a 16-byte boundary, then float4 steps, then the tail
        for (; j < j1 && (reinterpret_cast<uintptr_t>(row + j) & 15) != 0; ++j) rsFold(m, jl, rsElem(row[j], j));
        auto quad = [&](const float4& v, int jj) {
            rsFold(m, jl, rsMerge(rsMerge(rsElem(v.x, jj), rsElem(v.y, jj + 1)),
                                  rsMerge(rsElem(v.z, jj + 2), rsElem(v.w, jj + 3))));
        };
        for (; j + 16 <= j1; j += 16) {  // four loads in flight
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

// The same summary for one row with the lanes over the columns (re-summary of a few rows).
__device__ void rowSummaryWarp(const Ctx& c, int i) {
    const int T = c.T, sal = c.sal, lane = c.lane;
    const float* row = c.prob + (size_t)i * T;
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
    // value bits of the lowest column attaining the maximum (the one the sequential loop keeps)
    const float v = __shfl_sync(0xffffffffu, m, F == INT_MAX ? 0 : (F - sal) & 31);
    if (lane == 0) {
        c.ascV[i] = J >= 0 ? (F == INT_MAX ? M : v) : -1.0f;
        c.ascJ[i] = J;
    }
}

// Candidate seed scan of the CPU (lane-sequential over the row summaries, stops once the running
// maximum reaches seedMaxP), warp-parallel over 32 rows at a time with the same result:
// ascending rows [sal, Q-sal), `v >= max` (last row attaining the maximum), descending `v > max`
// (first row in scan order); the maximum starts at 0, no candidate gives X = Y = 0.
__device__ void seedScan(const Ctx& c, bool asc, float seedMaxP, int& X, int& Y, float& maxScore) {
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
        // the CPU loop breaks after the first row at which the running maximum reaches seedMaxP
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

__device__ float kadane(const float* nums, int n) {
    float currentMax = nums[0];
    float globalMax = nums[0];
    for (int i = 1; i < n; ++i) {
        const float a = nums[i], b = __fadd_rn(currentMax, nums[i]);
        currentMax = (a < b) ? b : a;  // std::max(a, b)
        globalMax = (globalMax < currentMax) ? currentMax : globalMax;
    }
    return globalMax;
}

// ------------------------------------------------------------------ per-pair state
// Everything that has to survive between pipeline phases (kept in registers by the megakernel, in
// global memory by the batched pipeline).
enum : int { kStPrepare = 0, kStRetry = 1, kStDone = 2 };
struct PairState {
    int si, slot, iteration, addSeq;
    int minLol, maxLol;
    int status, nRects;
    float temperature, maxPfloor, seedMaxP;
    float preScore;   // best seed's Kadane LoL score along its diagonal (without the anchor bonus)
    float qqLol, qqDi;
    int traceLen, nCalls, nFlagged;
    unsigned flagsOr;
    long long cycFwbw;
    int pairsStored;  // c.fq holds the (q, t) pairs of the anchors the last selection added
    int bLeft;        // refinement B rounds left for this seed
    int iterCap;      // iteration bound of this seed (kp.maxIter, or B rounds + polish)
    int nSeeds;       // seeds refined for this pair (kp.seedNumber, 1 below kp.gradedMin)
};

struct SharedPtrs {
    const cpuexact::Consts* exSeed;  // resetParams constants in shared memory: the exact emulation
    const cpuexact::Consts* exLol;   // indexes them per lane (kernel-parameter copies end up in local memory)
    const short* subAA;
    const short* m3;
    const float* s0;
    float* stage;
    int* lolAt;
    int* lolPq;
};

// Forward buffer row of a pair: every layout's row fits (segment path Cp = 32 * K * nChunks, row-scale
// path 32 * Ku, exact paths ceil8(C)); tight: K <= kMegaMaxK (megakernel), otherwise any K (batched).
__host__ __device__ inline int scratchRow(int T, int nChMax, bool tight) {
    return tight ? max(32 * kMegaMaxK * max(nChMax, 1), ((T + 7) / 8) * 8) : T + 32 * nChMax + 32;
}

// Forward buffer floats of a pair (float, or bf16 with bf16Tight: half the size). The exact emulation
// of a flagged seed uses the contiguous span fwd + bnd (4 * Q * nCh) + fwdScale (32 * Q * nCh) as a
// Q * ceil8(T) float buffer; for kMegaMaxK > 2 the halved bf16 buffer alone no longer covers it.
__host__ __device__ inline size_t fwdFloats(int Q, int T, int CpMax, int nChMax, bool bf16Tight) {
    if (!bf16Tight) return (size_t)Q * CpMax;
    const long long half = ((long long)Q * CpMax + 1) / 2;
    const long long need = (long long)Q * (((T + 7) / 8) * 8) - 36LL * Q * max(nChMax, 1);
    return (size_t)(half > need ? half : need);
}

// Scratch layout of one pair (must match pairScratchSizes on the host).
__device__ Ctx makeCtx(const JobDesc& jb, const DevSet& qs, const DevSet& ts, const KParams& kp,
                       const SharedPtrs& sh, const float* seqTab, float* fpool, int* ipool, signed char* bpool,
                       uint32_t* tpool, PairState& ps) {
    Ctx c;
    const int Q = jb.Q, T = jb.T, nSA = kp.numStartAnchors;
    c.lane = threadIdx.x & 31; c.Q = Q; c.T = T; c.sal = jb.sal;
    const long long qo = qs.offset[jb.q], to = ts.offset[jb.t];
    c.qx = qs.x + qo; c.qy = qs.y + qo; c.qz = qs.z + qo; c.qaa = qs.aa + qo; c.qss = qs.ss + qo;
    c.tx = ts.x + to; c.ty = ts.y + to; c.tz = ts.z + to; c.taa = ts.aa + to; c.tss = ts.ss + to;
    c.subAA = sh.subAA; c.m3 = sh.m3; c.s0tab = sh.s0; c.subMin = kp.subMin; c.m3Min = kp.m3Min; c.nm = kp.nm;
    c.s0Exp = kp.s0Exp; c.s0Raw = kp.s0Raw; c.exactWarp = kp.exactWarp;
    c.seqTab = seqTab;
    c.fwbwMode = kp.fwbwMode;
    c.glue = kp.glue;
    c.stage = sh.stage; c.sAt = sh.lolAt; c.sPq = sh.lolPq;
    c.exSeed = sh.exSeed; c.exLol = sh.exLol;
    const int L = max(Q, T);
    const int nChMax = (T + 32 * kMegaMaxK - 1) / (32 * kMegaMaxK);
    const int CpMax = scratchRow(T, nChMax, kp.tightRows != 0);
    float* f = fpool + jb.fOff;
    c.lol = f; f += (size_t)Q * T;
    // fast / hybrid megakernel: the full posterior matrix is only needed in the seed phase, where the
    // LoL matrix is unused (S0 on the fly); the refinement keeps candidates only (ProbSink)
    if (kp.aliasProb) c.prob = c.lol;
    else { c.prob = f; f += (size_t)Q * T; }
    if (qs.dist != nullptr && ts.dist != nullptr) {  // per-structure cache (no scratch)
        c.dq = const_cast<float*>(qs.dist + qs.doff[jb.q]);
        c.dt = const_cast<float*>(ts.dist + ts.doff[jb.t]);
        c.selfQ = qs.self + 2 * (size_t)jb.q;
    } else if (qs.dist != nullptr) {  // query-only cache: target distances on the fly (dtAt), no scratch
        c.dq = const_cast<float*>(qs.dist + qs.doff[jb.q]);
        c.dt = nullptr;
        c.selfQ = qs.self + 2 * (size_t)jb.q;
    } else if (kp.flyDist) {  // no cache: distances on the fly (dqAt / dtAt), no scratch
        c.dq = nullptr; c.dt = nullptr;
        c.selfQ = qs.self != nullptr ? qs.self + 2 * (size_t)jb.q : nullptr;  // self-score cache
    } else {
        c.dq = f; f += (size_t)Q * Q;
        c.dt = f; f += (size_t)T * T;
        c.selfQ = nullptr;
    }
    c.vec = f; f += L + 8;
    c.vec2 = f; f += L + 8;
    c.ascV = f; f += Q + 8;
    c.descV = f; f += Q + 8;
    c.cDq = f; f += Q + 8;
    c.cS = f; f += Q + 8;
    c.scores = f; f += nSA + 8;
    c.candP = f; f += kCandPerRow * Q + 8;
    c.rectP = f; f += min(Q, T) + 8;
    c.paux = f; f += 6 * (3 * Q + 4) + 8;
    c.zbuf = f; f += 3 * (size_t)Q * ((T + 15) / 16) + 8;
    // forward buffer: Q x CpMax mantissas (float, or bf16 with kp.fwdBf16: half the size; the exact
    // emulation of a flagged seed then uses the contiguous span fwd + bnd + fwdScale, >= Q * ceil8(T)
    // floats (fwdFloats), as its float buffer: the int region follows the float region of a job)
    c.fwd = f; f += fwdFloats(Q, T, CpMax, nChMax, kp.fwdBf16 && kp.tightRows);
    f = (float*)(((uintptr_t)f + 15) & ~(uintptr_t)15);
    c.bnd = (float4*)f;
    int* ip = ipool + jb.iOff;
    c.fwdScale = ip; ip += (size_t)Q * 32 * max(nChMax, 1);
    c.ascJ = ip; ip += Q + 8;
    c.descJ = ip; ip += Q + 8;
    c.pairs = ip; ip += 2 * Q + 8;
    c.rects = ip; ip += 4 * (min(Q, T) + 2);
    c.rectFlags = ip; ip += min(Q, T) + 8;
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
    c.ldFwd = CpMax;
    c.ldScale = 32 * max(nChMax, 1);
    c.nChMax = max(nChMax, 1);
    c.traceLen = &ps.traceLen;
    c.fwbwCalls = &ps.nCalls; c.fwbwFlagged = &ps.nFlagged; c.fwbwFlags = &ps.flagsOr;
    c.cyclesFwbw = &ps.cycFwbw;
    c.trace = kp.trace ? tpool + jb.trOff : nullptr;
    c.traceCap = kp.traceCap;
    return c;
}

// ------------------------------------------------------------------ pre-screen
// Best ungapped local segment of S0 over all diagonals (Kadane with reset at 0); one lane per diagonal.
__device__ float preScreen(const Ctx& c) {
    const int Q = c.Q, T = c.T, nd = Q + T - 1;
    float best = 0.0f;
    for (int d = c.lane; d < nd; d += 32) {
        const int i0 = d < Q ? Q - 1 - d : 0, j0 = d < Q ? 0 : d - (Q - 1);
        const int len = min(Q - i0, T - j0);
        float cur = 0.0f;
        for (int k = 0; k < len; ++k) {
            cur = fmaxf(cur, 0.0f) + s0qt(c, i0 + k, j0 + k);
            best = fmaxf(best, cur);
        }
    }
    for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
    return best;
}

// ------------------------------------------------------------------ phases (one warp per pair)
// distances, S0, query self score (LoLAlign::initQuery / calcDistMatrix), slot initialisation
__device__ void phaseSetup(Ctx& c, const KParams& kp, PairState& ps) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors;
    // (S0 is not stored: the seed phase computes it on the fly, the refinement starts from c.lol = 0)
    if (c.selfQ != nullptr) {  // distances and query self scores from the per-structure cache
        if (lane == 0) { ps.qqLol = c.selfQ[0]; ps.qqDi = c.selfQ[1]; }
    } else {
    if (c.dq != nullptr)
    for (int k = lane; k < Q * Q; k += 32) {
        const int i = k / Q, j = k % Q;
        float d = 0.0f;
        if (i != j) {
            const float d2 = caDist2(c.qx, c.qy, c.qz, min(i, j), max(i, j));
            d = (d2 > 400.0f) ? 0.0f : sqrtf(d2);
        }
        c.dq[k] = d;
    }
    if (c.dt != nullptr)
    for (int k = lane; k < T * T; k += 32) {
        const int i = k / T, j = k % T;
        c.dt[k] = (i == j) ? 0.0f : sqrtf(caDist2(c.tx, c.ty, c.tz, min(i, j), max(i, j)));
    }
    for (int j = lane; j < Q; j += 32) {
        float v = 0.0f;
        for (int i = 0; i < Q; ++i) {
            if (dqAt(c, i, j) > 0.0f) v = mlpScalar(v, 0.0f, seqDist(c, i - j));
        }
        c.vec[j] = v;
    }
    __syncwarp();
    if (lane == 0) {
        float qqLol = 0.0f, qqDi = 0.0f;
        for (int i = 0; i < Q; ++i) qqDi = __fadd_rn(qqDi, s0(c, c.qaa[i], c.qss[i], c.qaa[i], c.qss[i]));
        for (int i = 0; i < Q; ++i) qqLol = __fadd_rn(qqLol, c.vec[i]);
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

// seed forward-backward, candidate seeds, seed ranking; initialises the refinement state
template <class FT = float>
__device__ void phaseSeed(Ctx& c, const KParams& kp, PairState& ps) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors, sal = c.sal;
    float seedMaxP = runSeedFwbw<FT>(c, makeConsts(kStartGo, kStartGe, kStartT), kp.fwbwMode != 1 ? c.exSeed : nullptr,
                                 kStartT);  // hybrid: exact seed
    // fast mode: a flagged fast seed FwBw (overflow on steep seed scores; maxP 0 is not a real result)
    // is recomputed with the exact emulation
    if (kp.fwbwMode == 1 && seedMaxP == 0.0f) seedMaxP = runSeedFwbw<FT>(c, makeConsts(kStartGo, kStartGe, kStartT), c.exSeed,
                                                                      kStartT);
    if (lane == 0) { uint32_t w[2] = {fb(seedMaxP), fb(kStartT)}; trRec(c, 'S', w, 2); }
#if LOL_STATS
    long long sc0 = clock64();
    auto scLap = [&](int k) { __syncwarp(); const long long t = clock64(); LOL_STAT(k, t - sc0); sc0 = t; };
#else
    auto scLap = [](int) {};
#endif
    rowSummaryRange(c, 0, Q);
    scLap(48);
    for (int sa = 0; sa < nSA; ++sa) {
        int X, Y;
        float maxScore;
        seedScan(c, sa % 2 == 0, seedMaxP, X, Y, maxScore);
        scLap(49);
        const int mn = min(X, Y);
        const int startRow = X - mn, startCol = Y - mn;
        const int diagLength = min(Q - startRow, T - startCol);
        // LoL score along the seed diagonal (+200 at the seed centre) plus the contributions of the
        // seed rows X-sal .. X+sal-1, accumulated per cell in the CPU's row order
        for (int k = lane; k < diagLength; k += 32) {
            // S0, 0 on the anchor cells of the earlier seeds (seed s: rows X_s - sal .. X_s + sal of
            // its diagonal; c.fq / c.ft hold X_s / Y_s during the seed phase)
            const int dr = startRow + k, dc = startCol + k;
            bool anchored = false;
            for (int s2 = 0; s2 < sa; ++s2)
                anchored |= abs(dr - c.fq[s2]) <= sal && dc - dr == c.ft[s2] - c.fq[s2];
            float acc = anchored ? 0.0f : s0qt(c, dr, dc);
            if (k == mn) acc = __fadd_rn(acc, 200.0f);
            for (int i = -sal; i < sal; ++i) {
                const int r = X + i, rt = Y + i;
                if (r < 0 || r >= Q || rt < 0 || rt >= T) continue;  // no candidate found (X = Y = 0)
                const float dqv = dqAt(c, r, startRow + k);
                if (dqv > 0.0f) {
                    const float dd = fabsf(__fsub_rn(dqv, dtAt(c, rt, startCol + k)));
                    // sequence separation of residues X+i and startRow+k
                    acc = mlpScalar(acc, dd, seqDist(c, X + i - (startRow + k)));
                }
            }
            c.vec[k] = acc;
        }
        __syncwarp();
        scLap(50);
        unsigned redo = 0;  // rows X-sal+b whose summary has to be recomputed
        if (lane == 0) {
            const float sc = kadane(c.vec, diagLength);
            c.scores[sa] = sc;
            uint32_t w[5] = {(uint32_t)sa, (uint32_t)X, (uint32_t)Y, fb(maxScore), fb(sc)};
            trRec(c, 'C', w, 5);
            int cnt = 0;  // alignStartAnchors
            for (int i = X - sal; i <= X + sal; ++i) {
                const int mi = Y + i - X;
                if (i < 0 || i >= Q || mi < 0 || mi >= T) continue;  // no candidate found (X = Y = 0)
                c.aqm[(size_t)sa * Q + i] = 2;
                c.atm[(size_t)sa * T + mi] = 2;
                // the row summary stays valid unless the zeroed cell is inside the scanned columns
                // and could be (or become) the row maximum
                const float pOld = c.prob[(size_t)i * T + mi], mx = c.ascV[i];
                if (mi >= sal && mi < T - sal && !(pOld < mx && 0.0f < mx)) redo |= 1u << (i - (X - sal));
                c.prob[(size_t)i * T + mi] = 0.0f;
                ++cnt;
            }
            c.newAnchorLen[sa] += cnt;
            c.anchorLen[sa] = c.newAnchorLen[sa];
            c.fq[sa] = X; c.ft[sa] = Y;
        }
        __syncwarp();
        scLap(51);
        redo = __shfl_sync(0xffffffffu, redo, 0);
        while (redo) {
            const int b = __ffs(redo) - 1;
            redo &= redo - 1;
            rowSummaryWarp(c, X - sal + b);
        }
        __syncwarp();
        scLap(52);
    }
    scLap(53);
    if (lane == 0) {
        // indexSort: std::sort of <= 16 elements is a (stable) insertion sort
        for (int k = 1; k < nSA; ++k) {
            const int v = c.idx[k];
            int m = k;
            while (m > 0 && c.scores[v] < c.scores[c.idx[m - 1]]) { c.idx[m] = c.idx[m - 1]; --m; }
            c.idx[m] = v;
        }
        trRec(c, 'O', reinterpret_cast<const uint32_t*>(c.idx), nSA);
        ps.seedMaxP = seedMaxP;
        ps.si = 0;
        ps.slot = c.idx[nSA - 1];
        ps.iteration = 0;
        ps.addSeq = 0;
        ps.minLol = Q;
        ps.maxLol = 0;
        ps.status = kp.seedNumber > 0 ? kStPrepare : kStDone;
        // pre-score (fast modes, like GTalign's --pre-score): the seeds' Kadane LoL score (the +200 of
        // the seed centre removed); pairs below kp.preScoreMin keep their seed anchors, no refinement
        ps.preScore = c.scores[c.idx[nSA - 1]] - 200.0f;
        if (ps.preScore < kp.preScoreMin) ps.status = kStDone;
        // graded refinement: weak pairs refine their best seed only
        ps.nSeeds = (ps.preScore < kp.gradedMin) ? min(1, kp.seedNumber) : kp.seedNumber;
        ps.temperature = kLolT;
        ps.bLeft = kp.bRounds;
        ps.iterCap = kp.maxIter;
    }
    // the refinement's LoL matrix starts at 0 (pairs cut by the pre-score do not need it)
    if (__shfl_sync(0xffffffffu, ps.status, 0) != kStDone)
        for (int k = lane; k < Q * T; k += 32) c.lol[k] = 0.0f;
    __syncwarp();
}

// LoL update for the new anchors (status 2), status 2 -> 1, FwBw rectangles (bounded by maxLol).
// Retry state: rectangles stay, only the temperature changed.
__device__ void phasePrepare(Ctx& c, const KParams& kp, PairState& ps) {
    const int lane = c.lane, Q = c.Q, T = c.T;
    if (ps.status == kStRetry) return;
    const int slot = ps.slot;
    signed char* aq = c.aqm + (size_t)slot * Q;
    signed char* at = c.atm + (size_t)slot * T;
    int minLol = ps.minLol, maxLol = ps.maxLol;
    const int nNew = c.newAnchorLen[slot];
    int nPairs = 0;
    if (lane == 0) {
        // new anchors as (query, target) pairs in query order: after a selection the pairs it recorded
        // (c.fq), otherwise (seed anchors, one diagonal) the k-th new query with the k-th new target position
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
    LOL_STAT(8, nPairs); LOL_STAT(9, nPairs * nPairs);
    // run ends of the anchor masks for enumerateRects (the anchored set does not change in this phase);
    // c.descJ / c.vec are free during the refinement preparation
    int* reQ = c.descJ;
    int* reT = reinterpret_cast<int*>(c.vec);
    if (kp.runWalk) { runEnds(c, aq, Q, reQ); runEnds(c, at, T, reT); }
    else { reQ = nullptr; reT = nullptr; }
    if (nPairs > 0) {
        const int nRects = enumerateRects(c, aq, at, Q, 0, reQ, reT);
        for (int r = 0; r < nRects; ++r) {
            LOL_STAT(10, c.rects[4 * r + 1] - c.rects[4 * r]);
            LOL_STAT(11, (long long)(c.rects[4 * r + 1] - c.rects[4 * r]) * (c.rects[4 * r + 3] - c.rects[4 * r + 2]));
        }
        // Lanes run over all cells of the rectangles (rows are independent); each cell accumulates the
        // contributing anchors (dq > 0) in anchor order, like the CPU's per-row loop. Anchors are
        // staged in shared memory in batches; a batch completes its read-modify-write before the next.
        int* sPq = c.sPq;
        int mn = minLol, mx = maxLol;  // LoL rows that received a contribution
        for (int b0 = 0; b0 < nPairs; b0 += kLolBatch) {
            const int nb = min(kLolBatch, nPairs - b0);
            __syncwarp();
            for (int k = lane; k < nb; k += 32) {
                sPq[k] = c.pairs[2 * (b0 + k)];
                c.sAt[k] = c.pairs[2 * (b0 + k) + 1];  // target position b
            }
            __syncwarp();
            for (int r = 0; r < nRects; ++r) {
                const int r0 = c.rects[4 * r], r1 = c.rects[4 * r + 1];
                const int c0 = c.rects[4 * r + 2], c1 = c.rects[4 * r + 3];
                const int W = c1 - c0;
                const int simdEnd = c0 + (W / 8) * 8;
                // rows with a contributing anchor (dq > 0 depends on anchor and row only), compacted
                // into c.contribAt with the bit mask of their contributing anchors (contribMask); the
                // other rows are left untouched (no loads at all), the cells visit only set bits
                unsigned* contribMask = reinterpret_cast<unsigned*>(c.candCol);  // [Q], free here
                int na = 0;
                for (int jb = r0; jb < r1; jb += 32) {
                    const int j = jb + lane;
                    unsigned msk = 0u;
                    if (j < r1)
                        if (c.dq != nullptr)
                            for (int k = 0; k < nb; ++k) msk |= (c.dq[(size_t)sPq[k] * Q + j] > 0.0f ? 1u : 0u) << k;
                        else
                            for (int k = 0; k < nb; ++k) msk |= (dqAt(c, sPq[k], j) > 0.0f ? 1u : 0u) << k;
                    const bool any = msk != 0u;
                    const unsigned bal = __ballot_sync(0xffffffffu, any);
#if LOL_STATS
                    if (j < r1) {  // (anchor, cell) iterations of the update vs contributing ones
                        int cnt = 0;
                        for (int k = 0; k < nb; ++k) cnt += dqAt(c, sPq[k], j) > 0.0f;
                        if (cnt > 0) { atomicAdd(&gStats[23], (unsigned long long)nb * W); atomicAdd(&gStats[24], (unsigned long long)cnt * W); }
                        atomicAdd(&gStats[25], (unsigned long long)W);
                    }
#endif
                    if (any) {
                        const int slotR = na + __popc(bal & ((1u << lane) - 1));
                        c.contribAt[slotR] = j;
                        contribMask[slotR] = msk;
                        mn = min(mn, j); mx = max(mx, j + 1);
#if LOL_STATS
                        reinterpret_cast<int*>(c.cDq)[j] = 1;  // reuse study: row's LoL changed
#endif
                    }
                    na += __popc(bal);
                }
                // optional target cutoff: per column the anchors within tCut in the target (c.vec2 is free)
                unsigned* colMask = reinterpret_cast<unsigned*>(c.vec2);
                if (kp.tCut > 0.0f) {
                    for (int l = c0 + lane; l < c1; l += 32) {
                        unsigned msk = 0u;
                        for (int k = 0; k < nb; ++k) msk |= (dtAt(c, c.sAt[k], l) <= kp.tCut ? 1u : 0u) << k;
                        colMask[l] = msk;
                    }
                }
                __syncwarp();
                const int nCells = na * W;
                // two cells per lane per pass: independent accumulation chains. Two compiled variants:
                // target distances from a table (cache / scratch) or on the fly (query-only cache, no
                // cache); query distances from a table unless there is no cache (warp-uniform branch).
                // Note: plain conditionals on TFLY, no if constexpr ... else (NOTES 45)
                const bool qfly = c.dq == nullptr;
                auto cells = [&](auto tflyTag) {
                    constexpr bool TFLY = decltype(tflyTag)::value;
#if LOL_A100_TUNING  // fewer instructions per cell and anchor (fwbw_device.cuh)
                    if (lane >= nCells) return;  // also W >= 1 below
                    // context fields as locals: loaded once, not per anchor (the stores through p0/p1
                    // may alias Ctx, so c.* would be reloaded / spilled)
                    // Ql/Tl unsigned: row offsets as one u32 x u32 -> 64 wide multiply (all indices >= 0, same
                    // values as the (size_t) widening of int, no sign-extension high words to keep live)
                    const unsigned Ql = Q, Tl = T;
                    const float* const dqB = c.dq;
                    const float* const dtB = c.dt;
                    float* const lolB = c.lol;
                    const float* const sTab = c.seqTab;
                    const int* const cAt = c.contribAt;
                    const int* const sAt = c.sAt;
                    const bool tCut = kp.tCut > 0.0f;
                    // cell e = row index * W + column, maintained incrementally (no divide / modulo per
                    // cell): e advances by 64 = sQ * W + sR per pass (sR < W, at most one carry)
                    const int sQ = 64 / W, sR = 64 % W;
                    int q0 = lane / W, w0 = lane % W, q1 = (lane + 32) / W, w1 = (lane + 32) % W;
#endif
                    for (int e0 = lane; e0 < nCells; e0 += 64) {
                        const int e1 = e0 + 32;
                        const bool has1 = e1 < nCells;
#if LOL_A100_TUNING
                        const int j0 = cAt[q0], l0 = c0 + w0;
                        const int j1 = has1 ? cAt[q1] : j0, l1 = has1 ? c0 + w1 : l0;
                        float* p0 = lolB + (size_t)(unsigned)j0 * Tl + l0;
                        float* p1 = lolB + (size_t)(unsigned)j1 * Tl + l1;
                        float acc0 = *p0, acc1 = has1 ? *p1 : 0.0f;
                        unsigned m0 = contribMask[q0], m1 = has1 ? contribMask[q1] : 0u;
                        if (tCut) { m0 &= colMask[l0]; m1 &= has1 ? colMask[l1] : 0u; }
                        q0 += sQ; w0 += sR; if (w0 >= W) { w0 -= W; ++q0; }
                        q1 += sQ; w1 += sR; if (w1 >= W) { w1 -= W; ++q1; }
#else
                        const int j0 = c.contribAt[e0 / W], l0 = c0 + e0 % W;
                        const int j1 = has1 ? c.contribAt[e1 / W] : j0, l1 = has1 ? c0 + e1 % W : l0;
                        float* p0 = c.lol + (size_t)j0 * T + l0;
                        float* p1 = c.lol + (size_t)j1 * T + l1;
                        float acc0 = *p0, acc1 = has1 ? *p1 : 0.0f;
                        unsigned m0 = contribMask[e0 / W], m1 = has1 ? contribMask[e1 / W] : 0u;
                        if (kp.tCut > 0.0f) { m0 &= colMask[l0]; m1 &= has1 ? colMask[l1] : 0u; }
#endif
                        // contributing anchors only, in anchor order (same sums as testing every anchor)
                        for (unsigned mm = m0 | m1; mm != 0u; mm &= mm - 1u) {
                            const int k = __ffs(mm) - 1;
#if LOL_A100_TUNING
                            const int pq = sPq[k], bt = sAt[k];
                            const float* dqRow = qfly ? nullptr : dqB + (size_t)(unsigned)pq * Ql;
                            const float* dtRow = TFLY ? nullptr : dtB + (size_t)(unsigned)bt * Tl;
#else
                            const int pq = sPq[k], bt = c.sAt[k];
                            const float* dqRow = qfly ? nullptr : c.dq + (size_t)pq * Q;
                            const float* dtRow = TFLY ? nullptr : c.dt + (size_t)bt * T;
#endif
                            if ((m0 >> k) & 1u) {
                                const float dq0 = qfly ? dqAt(c, pq, j0) : dqRow[j0];
#if LOL_A100_TUNING
                                const int sd0i = pq - j0;
                                const float sd = sd0i >= 0 ? __ldg(&sTab[sd0i]) : -__ldg(&sTab[-sd0i]);  // seqDist
#else
                                const float sd = seqDist(c, pq - j0);
#endif
                                const float s0v = __fmul_rn(sd, cW1[0][0]), s1v = __fmul_rn(sd, cW1[0][1]),
                                            s2v = __fmul_rn(sd, cW1[0][2]);
                                const float d = fabsf(__fsub_rn(dq0, TFLY ? dtAt(c, bt, l0) : dtRow[l0]));
                                acc0 = l0 < simdEnd ? mlpSimdSk(acc0, d, s0v, s1v, s2v) : mlpScalarSk(acc0, d, s0v, s1v, s2v);
                            }
                            if ((m1 >> k) & 1u) {
                                const float dq1 = qfly ? dqAt(c, pq, j1) : dqRow[j1];
#if LOL_A100_TUNING
                                const int sd1i = pq - j1;
                                const float sd = sd1i >= 0 ? __ldg(&sTab[sd1i]) : -__ldg(&sTab[-sd1i]);  // seqDist
#else
                                const float sd = seqDist(c, pq - j1);
#endif
                                const float s0v = __fmul_rn(sd, cW1[0][0]), s1v = __fmul_rn(sd, cW1[0][1]),
                                            s2v = __fmul_rn(sd, cW1[0][2]);
                                const float d = fabsf(__fsub_rn(dq1, TFLY ? dtAt(c, bt, l1) : dtRow[l1]));
                                acc1 = l1 < simdEnd ? mlpSimdSk(acc1, d, s0v, s1v, s2v) : mlpScalarSk(acc1, d, s0v, s1v, s2v);
                            }
                        }
                        if (m0) *p0 = acc0;
                        if (m1) *p1 = acc1;
                    }
                };
                if (c.dt == nullptr) cells(std::true_type{});
                else cells(std::false_type{});
                __syncwarp();  // contribAt is rewritten by the next rectangle
            }
        }
        minLol = __reduce_min_sync(0xffffffffu, mn);
        maxLol = __reduce_max_sync(0xffffffffu, mx);
        __syncwarp();
    }
    // status 2 -> 1
    for (int k = lane; k < Q; k += 32) if (aq[k] == 2) aq[k] = 1;
    for (int k = lane; k < T; k += 32) if (at[k] == 2) at[k] = 1;
    if (lane == 0) c.newAnchorLen[slot] = 0;
    __syncwarp();
    const int nRects = enumerateRects(c, aq, at, maxLol, minLol, reQ, reT);
    LOL_STAT(6, 1);
    if (lane == 0) {
        ps.minLol = minLol; ps.maxLol = maxLol;
        ps.nRects = nRects;
        ps.temperature = kLolT;
        ps.maxPfloor = (ps.iteration == 0) ? 0.5f : kLolMinP;
    }
    __syncwarp();
}

// Sequential FwBw over the rectangles with the CPU's restart rule (megakernel). Returns maxP.
// Exact-emulation constants of the refinement at temperature T (tmp is used for retry temperatures).
__device__ const cpuexact::Consts* lolExactConsts(const Ctx& c, float T, cpuexact::Consts& tmp) {
    if (T == kLolT) return c.exLol;
    tmp = cpuexact::makeConsts(kLolGo, kLolGe, T, true);
    return &tmp;
}

template <class FT = float>
__device__ float phaseFwbwSequential(Ctx& c, const KParams& kp, PairState& ps) {
    const int lane = c.lane;
    const bool useCand = kp.fwbwMode == 1 || kp.fwbwMode == 3;  // fast refinement FwBw
    float maxP = ps.maxPfloor;
    float temperature = kLolT;
    const int nRects = ps.nRects;
    for (int r = lane; r < nRects; r += 32) c.rectP[r] = 0.0f;
    if (useCand) {
        // candidates of rectangles this iteration does not compute (after the retry break) must not
        // survive from an earlier iteration or an earlier pair of this scratch region
        for (int r = 0; r < nRects; ++r)
            for (int i = c.rects[4 * r] + lane; i < c.rects[4 * r + 1]; i += 32) c.candCnt[i] = 0;
    }
    __syncwarp();
    for (int r = 0; r < nRects; ++r) {
        const int r0 = c.rects[4 * r], r1 = c.rects[4 * r + 1];
        const int c0 = c.rects[4 * r + 2], c1 = c.rects[4 * r + 3];
        if (useCand && c.glue) {
            // glue: a rectangle of zero rows admits no match (P = 0 is its result, not a failed
            // FwBw that needs a temperature retry)
            bool nz = false;
            for (int i = r0 + lane; i < r1 && !nz; i += 32) nz = c.lol[(size_t)i * c.T + c0] != 0.0f;
            if (!__any_sync(0xffffffffu, nz)) { LOL_STAT(20, 1); continue; }
        }
        // a temperature retry resets all FwBw parameters (FwBwAligner::resetParams)
        cpuexact::Consts exT;
#if LOL_STATS
        // reuse study: same rectangle as in the previous iteration and none of its rows changed
        bool clean = false;
        if (lane == 0 && ps.iteration > 0) {
            const int* prev = reinterpret_cast<const int*>(c.ascV);
            bool found = false;
            for (int k = 0; k < prev[0] && !found; ++k)
                found = prev[1 + 4 * k] == r0 && prev[2 + 4 * k] == r1 && prev[3 + 4 * k] == c0 && prev[4 + 4 * k] == c1;
            bool dirty = false;
            for (int i = r0; i < r1 && !dirty; ++i) dirty = reinterpret_cast<const int*>(c.cDq)[i] != 0;
            clean = found && !dirty;
        }
        clean = __shfl_sync(0xffffffffu, clean, 0);
        const long long tr0 = clock64();
#endif
        const float rp = runFwbw<FT>(c, r0, r1, c0, c1, makeConsts(kLolGo, kLolGe, temperature),
                                 useCand ? nullptr : lolExactConsts(c, temperature, exT), temperature, useCand);
#if LOL_STATS
        {
            const long long cyc = clock64() - tr0;
            const long long cells = (long long)(r1 - r0) * (c1 - c0);
            LOL_STAT(32, 1); LOL_STAT(34, cells); LOL_STAT(36, cyc);
            {   // orientation study: row steps x chunk cost (single chunk ~1300 cycles/row, else ~3300/row/chunk)
                const int R_ = r1 - r0, C_ = c1 - c0;
                auto cost = [](int rows, int cols) { return cols <= 64 ? 1300.0 * rows : 3300.0 * rows * ((cols + 63) / 64); };
                const double eo = cost(R_, C_), et = cost(C_, R_);
                if (et < 0.8 * eo) { LOL_STAT(60, cyc); LOL_STAT(61, (long long)(cyc * (1.0 - et / eo))); LOL_STAT(62, 1); }
                if (R_ <= 64 && C_ <= 64 && C_ < R_) LOL_STAT(63, (long long)(cyc * (1.0 - (double)C_ / R_)));  // single-chunk subset
            }
            if (clean) { LOL_STAT(33, 1); LOL_STAT(35, cells); LOL_STAT(37, cyc); }
        }
#endif
        if (lane == 0) {
            uint32_t w[9] = {(uint32_t)ps.si, (uint32_t)ps.slot, (uint32_t)ps.iteration, (uint32_t)r0, (uint32_t)r1,
                             (uint32_t)c0, (uint32_t)c1, fb(temperature), fb(rp)};
            trRec(c, 'R', w, 9);
        }
        if (lane == 0) c.rectP[r] = rp;
        maxP = (maxP < rp) ? rp : maxP;
        if (rp == 0.0f) {
            LOL_STAT(21, 1);
            if (temperature > 30.0f) { LOL_STAT(22, 1); temperature = kLolT; break; }
            temperature += 2.0f;
            r = -1;  // restart from the first rectangle with all parameters at the new temperature
        }
    }
#if LOL_STATS
    {   // reuse study: remember this iteration's rectangles, reset the changed-row flags
        int* prev = reinterpret_cast<int*>(c.ascV);
        const int cap = (2 * (c.Q + 8) - 1) / 4;
        if (lane == 0) {
            const int n = min(nRects, cap);
            prev[0] = n;
            for (int k = 0; k < 4 * n; ++k) prev[1 + k] = c.rects[k];
        }
        for (int i = lane; i < c.Q; i += 32) reinterpret_cast<int*>(c.cDq)[i] = 0;
        __syncwarp();
    }
#endif
    return maxP;
}

// Exclusive prefix counts of anchored rows / columns. A free cell (i, j) keeps the anchor chain
// increasing iff rowRank[i] == colRank[j].
__device__ void anchorRanks(const Ctx& c, const signed char* aq, const signed char* at, int* rowRank, int* colRank) {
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

// Anchor selection (first column with P > maxP - 0.1, both free, <= 1 per row) and the I trace
// record. Returns the number of new anchors.
__device__ int phaseSelect(Ctx& c, const KParams& kp, PairState& ps, float maxP, bool useCand) {
    const int lane = c.lane, Q = c.Q, T = c.T, slot = ps.slot;
    signed char* aq = c.aqm + (size_t)slot * Q;
    signed char* at = c.atm + (size_t)slot * T;
    const int nRects = ps.nRects;
    if (lane == 0) c.newAnchorLen[slot] = 0;
    const double thr = (double)maxP - (double)kp.selMargin;
    // P > thr (double compare in the CPU) <=> P >= thrF for finite thr. thr = +inf (maxP inf after an
    // overflow) must select nothing: P > inf is false even for P = inf.
    float thrF = (float)thr;
    if ((double)thrF <= thr) thrF = nextafterf(thrF, INFINITY);
    if (thr == (double)INFINITY) thrF = __int_as_float(0x7fc00000);  // NaN: every compare false
    int added = 0;
    if (useCand) {
        int* rowRank = c.ascJ;                           // seed buffers, free during the refinement
        int* colRank = reinterpret_cast<int*>(c.vec2);
        // only the last rectangle can reach past anchors: when calcGap's walk hit maxLol or column T it
        // extends the rectangle to (maxLol, T)
        const bool rankCheck = kp.rankFix && nRects > 0 &&
                               (c.rects[4 * (nRects - 1) + 1] == ps.maxLol || c.rects[4 * (nRects - 1) + 3] == T);
        if (rankCheck) anchorRanks(c, aq, at, rowRank, colRank);
        // Warp-parallel selection, same anchors as the sequential loop below: with every threshold above
        // 0.5 at most one cell per row and per column qualifies and qualifying cells never cross (their
        // posteriors would sum to more than 1), so each row decides alone and the order check reduces to
        // rowRank == colRank. The picks are verified (columns strictly increasing in row order); any
        // violation (rounding) falls back to the sequential loop, which then sees the unchanged masks.
        bool done = false;
        {
            const int mode = (kp.selSwitch > 0 && ps.iteration < kp.selSwitch) ? 1 : kp.selMode;
            const float absThr = kp.selAbs > 0.0f ? kp.selAbs : ps.maxPfloor - kp.selMargin;
            auto thrOf = [&](int r) {
                return mode == 1 ? fmaxf(c.rectP[r], ps.maxPfloor) - kp.selMargin
                     : mode == 2 ? absThr
                     : mode == 3 ? fmaxf(absThr, kp.selStart - kp.selStep * (float)ps.iteration)
                     : thrF;
            };
            bool par = kp.parSelect != 0;
            for (int r = lane; r < nRects && par; r += 32) par = thrOf(r) > 0.51f;  // NaN: false
            par = __all_sync(0xffffffffu, par);
            if (par) {
                int n = 0;  // picks so far (in row order, c.fq)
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
        }
        // candidates: <= 2 per row; in column order, the first free one above the threshold
        if (lane == 0 && !done) {
            const int mode = (kp.selSwitch > 0 && ps.iteration < kp.selSwitch) ? 1 : kp.selMode;
            const float absThr = kp.selAbs > 0.0f ? kp.selAbs : ps.maxPfloor - kp.selMargin;
            // ordered against the chain incl. the anchors added so far (rows ascending: all added rows < i)
            auto ordered = [&](int i, int col) {
                if (!rankCheck) return true;
                int below = 0;
                for (int a = 0; a < added; ++a) below += c.fq[2 * a + 1] < col;
                return rowRank[i] + added == colRank[col] + below;
            };
            for (int r = 0; r < nRects; ++r) {
                // selMode 1: threshold from this rectangle's own maximum (same floors as the global one)
                // selMode 2: absolute threshold, all qualifying cells at once (few large rounds)
                // selMode 3: like 2, starting higher and falling per iteration
                const float thrR = mode == 1 ? fmaxf(c.rectP[r], ps.maxPfloor) - kp.selMargin
                                 : mode == 2 ? absThr
                                 : mode == 3 ? fmaxf(absThr, kp.selStart - kp.selStep * (float)ps.iteration)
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
                    if (n > 0 && p0 >= thrR && at[col0] == 0 && ordered(i, col0)) {
                        aq[i] = 2; at[col0] = 2; c.fq[2 * added] = i; c.fq[2 * added + 1] = col0; ++added;
                    } else if (n > 1 && p1 >= thrR && at[col1] == 0 && ordered(i, col1)) {
                        aq[i] = 2; at[col1] = 2; c.fq[2 * added] = i; c.fq[2 * added + 1] = col1; ++added;
                    }
                }
            }
        }
        added = __shfl_sync(0xffffffffu, added, 0);
        __syncwarp();
    } else {
        for (int r = 0; r < nRects; ++r) {
            const int r0 = c.rects[4 * r], r1 = c.rects[4 * r + 1];
            const int c0 = c.rects[4 * r + 2], c1 = c.rects[4 * r + 3];
            for (int i = r0; i < r1; ++i) {
                if (aq[i] != 0) continue;
                for (int base = c0; base < c1; base += 32) {
                    const int j = base + lane;
                    const bool on = j < c1 && c.prob[(size_t)i * T + j] >= thrF && at[j] == 0;
                    const unsigned b = __ballot_sync(0xffffffffu, on);
                    if (b) {
                        if (lane == 0) {
                            const int jj = base + __ffs(b) - 1;
                            aq[i] = 2;
                            at[jj] = 2;
                            c.fq[2 * added] = i; c.fq[2 * added + 1] = jj;
                        }
                        ++added;
                        break;
                    }
                }
                __syncwarp();
            }
        }
    }
    if (lane == 0) {
        c.anchorLen[slot] += added;
        c.newAnchorLen[slot] = added;
        ps.pairsStored = added > 0;
        if (c.trace) {
            // I record: header + anchor pairs of the slot
            const int len0 = *c.traceLen;
            int np = 0;
            for (int i = 0; i < Q; ++i) np += aq[i] != 0;
            const int n = 9 + 2 * np;
            if (len0 >= 0 && len0 + kTraceHeader + n + kTraceHeader <= c.traceCap) {
                uint32_t* w = c.trace + len0;
                w[0] = 'I'; w[1] = (uint32_t)n;
                w[2] = ps.si; w[3] = slot; w[4] = ps.iteration; w[5] = fb(maxP); w[6] = added;
                w[7] = c.anchorLen[slot]; w[8] = ps.maxLol; w[9] = ps.addSeq ? 1 : 0; w[10] = np;
                int jt = 0, k = 11;
                for (int i = 0; i < Q; ++i) {
                    if (aq[i] == 0) continue;
                    while (jt < T && at[jt] == 0) ++jt;
                    w[k++] = i; w[k++] = jt < T ? jt : (uint32_t)-1;
                    ++jt;
                }
                *c.traceLen = len0 + 2 + n;
            } else {
                trRec(c, 'X', nullptr, 1 << 28);  // forces truncation marker
            }
        }
    }
    __syncwarp();
    return added;
}

// log(1 + e^x), softplus(-inf) = 0
__device__ __forceinline__ float softplus(float x) {
    return fmaxf(x, 0.0f) + __logf(1.0f + __expf(-fabsf(x)));
}

// Ungapped local forward-backward over the gap rectangle [r0, r1) x [c0, c1) at the refinement
// temperature: an alignment is one diagonal segment, weight prod exp(L / T) over its cells. One lane
// per diagonal (diagonals are independent), log space. Forward F(i,j) = e(i,j) (1 + F(i-1,j-1)),
// Z = sum F, backward B(i,j) = e(i,j) (1 + B(i+1,j+1)), P(i,j) = F(i,j) (1 + B(i+1,j+1)) / Z.
// Writes P into out (row stride c.T). Two cells with P > 0.5 always lie on one diagonal segment.
// Cells in rows / columns that already hold an anchor are blocked (the last rectangle of
// enumerateRects can extend over anchored columns or rows when calcGap stops at its bound).
__device__ void diagFwbw(const Ctx& c, const signed char* aq, const signed char* at, float* out,
                         int r0, int r1, int c0, int c1) {
    const int lane = c.lane, T = c.T;
    const int R = r1 - r0, W = c1 - c0, nD = R + W - 1;
    const float invT = 1.0f / kLolT;
    float zMax = -INFINITY, zSum = 0.0f;  // per-lane log-sum-exp of the forward values
    for (int d = lane; d < nD; d += 32) {
        int i = d < R ? r0 + (R - 1 - d) : r0;
        int j = d < R ? c0 : c0 + (d - R + 1);
        float lf = -INFINITY;
        for (; i < r1 && j < c1; ++i, ++j) {
            const size_t o = (size_t)i * T + j;
            lf = (aq[i] == 0 && at[j] == 0) ? c.lol[o] * invT + softplus(lf) : -INFINITY;
            out[o] = lf;
            if (lf > zMax) { zSum = zSum * __expf(zMax - lf) + 1.0f; zMax = lf; }
            else if (lf > -INFINITY) zSum += __expf(lf - zMax);
        }
    }
    const float m = warpReduceMax(zMax);
    float sum = (zMax == -INFINITY) ? 0.0f : zSum * __expf(zMax - m);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    // the empty alignment (weight 1) belongs to the model: a rectangle without positive LoL evidence
    // cannot produce P > 0.5 (otherwise a lone free cell gets P = 1)
    const float logZ = softplus(m + __logf(sum));
    __syncwarp();
    for (int d = lane; d < nD; d += 32) {
        const int i0 = d < R ? r0 + (R - 1 - d) : r0;
        const int j0 = d < R ? c0 : c0 + (d - R + 1);
        const int len = min(r1 - i0, c1 - j0);
        float lb = -INFINITY;  // log B of the next cell on the diagonal
        for (int k = len - 1; k >= 0; --k) {
            const size_t o = (size_t)(i0 + k) * T + j0 + k;
            const float sp = softplus(lb);
            const float lfv = out[o];
            const bool free = aq[i0 + k] == 0 && at[j0 + k] == 0;
            out[o] = free ? __expf(lfv + sp - logZ) : 0.0f;
            lb = free ? c.lol[o] * invT + sp : -INFINITY;
        }
    }
    __syncwarp();
}

// Refinement B (fast modes): DP-free anchoring. Within the gap rectangles a cell becomes an anchor
// if it holds the maximum LoL score of its row and of its column and exceeds bTheta; candidates that
// cross a higher-scoring candidate (or share its column) are dropped, so the new anchors are ordered.
// Every step is independent per cell / row / column / candidate. Returns the number of new anchors.
__device__ int phaseMutual(Ctx& c, const KParams& kp, PairState& ps) {
    const int lane = c.lane, Q = c.Q, T = c.T, slot = ps.slot;
    signed char* aq = c.aqm + (size_t)slot * Q;
    signed char* at = c.atm + (size_t)slot * T;
    const int nRects = ps.nRects;
    float* colMax = c.vec;   // [T]
    float* rowMax = c.ascV;  // [Q] (seed buffers, free during the refinement)
    int* rowArg = c.ascJ;
    int* candI = c.descJ;
    int* candJ = c.contribAt;
    float* candV = c.descV;
    float* sm = c.prob;  // selection score per cell (free during the refinement): smoothed LoL, -inf if not admitted
    const int round = kp.bRounds - ps.bLeft;
    const int G = kp.bGrow > 0 ? kp.bGrow << min(round, 20) : (1 << 30);
    const int w = kp.bSmooth;
    // anchor ranks (exclusive prefix counts of anchored rows / columns): the last rectangle of
    // enumerateRects(maxLol) extends to column T and can reach past anchors below maxLol, so a
    // candidate (i, j) must satisfy rowRank[i] == colRank[j] to keep the chain increasing
    int* rowRank = c.candCnt;                          // [Q + 8], free during B rounds
    int* colRank = reinterpret_cast<int*>(c.vec2);     // [max(Q, T) + 8], free during the refinement
    anchorRanks(c, aq, at, rowRank, colRank);
    int nc = 0;
    for (int r = 0; r < nRects; ++r) {
        const int r0 = c.rects[4 * r], r1 = c.rects[4 * r + 1];
        const int c0 = c.rects[4 * r + 2], c1 = c.rects[4 * r + 3];
        const int W = c1 - c0;
        // growth: corner squares next to the anchors that bound the gap
        const bool hasPrev = r0 > 0 && c0 > 0 && aq[r0 - 1] != 0 && at[c0 - 1] != 0;
        const bool hasNext = r1 < Q && c1 < T && aq[r1] != 0 && at[c1] != 0;
        if (kp.bDiag) {
            diagFwbw(c, aq, at, sm, r0, r1, c0, c1);
            if (kp.bDiag == 2) {  // mutual best on the posterior (adaptive diagonal smoothing)
                for (int j = c0 + lane; j < c1; j += 32) {
                    float m = -INFINITY;
                    for (int i = r0; i < r1; ++i) m = fmaxf(m, sm[(size_t)i * T + j]);
                    colMax[j] = m;
                }
            }
        } else {
            for (int e = lane; e < (r1 - r0) * W; e += 32) {
                const int i = r0 + e / W, j = c0 + e % W;
                const bool ok = aq[i] == 0 && at[j] == 0 &&
                                (kp.bGrow <= 0 || (hasPrev && i - r0 < G && j - c0 < G) ||
                                 (hasNext && r1 - 1 - i < G && c1 - 1 - j < G));
                float v = -INFINITY;
                if (ok) {
                    v = 0.0f;
                    const int k0 = max(-w, max(r0 - i, c0 - j)), k1 = min(w, min(r1 - 1 - i, c1 - 1 - j));
                    for (int k = k0; k <= k1; ++k) v += c.lol[(size_t)(i + k) * T + j + k];
                }
                sm[(size_t)i * T + j] = v;
            }
            __syncwarp();
            for (int j = c0 + lane; j < c1; j += 32) {
                float m = -INFINITY;
                for (int i = r0; i < r1; ++i) m = fmaxf(m, sm[(size_t)i * T + j]);
                colMax[j] = m;
            }
        }
        for (int i = r0 + lane; i < r1; i += 32) {
            const float* row = sm + (size_t)i * T;
            float m = -INFINITY;
            int a = -1;
            for (int j = c0; j < c1; ++j) {
                const float v = row[j];
                if (v > m) { m = v; a = j; }
            }
            rowMax[i] = m; rowArg[i] = a;
        }
        __syncwarp();
        for (int ib = r0; ib < r1; ib += 32) {
            const int i = ib + lane;
            bool on = false;
            int j = -1;
            float v = 0.0f;
            if (i < r1) {
                j = rowArg[i]; v = rowMax[i];
                // diag: posterior and LoL evidence (rows without contributions have L = 0, e = 1: a segment
                // extends through them for free, so their cells can reach P > 0.5 without any evidence)
                on = kp.bDiag ? (j >= 0 && v > kp.bPmin && c.lol[(size_t)i * T + j] > kp.bTheta &&
                                 (kp.bDiag == 1 || v >= colMax[j]))
                              : (j >= 0 && v > -INFINITY && v >= colMax[j] && c.lol[(size_t)i * T + j] > kp.bTheta);
                on = on && aq[i] == 0 && at[j] == 0 && rowRank[i] == colRank[j];
            }
            const unsigned b = __ballot_sync(0xffffffffu, on);
            if (on) {
                const int k = nc + __popc(b & ((1u << lane) - 1));
                candI[k] = i; candJ[k] = j; candV[k] = v;
            }
            nc += __popc(b);
        }
        __syncwarp();
    }
    int added = 0;
    for (int kb = 0; kb < nc; kb += 32) {
        const int k = kb + lane;
        bool keep = false;
        int ik = 0, jk = 0;
        if (k < nc) {
            keep = true;
            ik = candI[k]; jk = candJ[k];
            const float vk = candV[k];
            for (int m = 0; m < nc && keep; ++m) {
                const float vm = candV[m];
                if (m != k && (vm > vk || (vm == vk && m < k))) {
                    const int di = candI[m] - ik, dj = candJ[m] - jk;
                    if (dj == 0 || ((di < 0) != (dj < 0))) keep = false;
                }
            }
        }
        const unsigned b = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            const int a = added + __popc(b & ((1u << lane) - 1));
            c.fq[2 * a] = ik; c.fq[2 * a + 1] = jk;
            aq[ik] = 2; at[jk] = 2;
        }
        added += __popc(b);
    }
    __syncwarp();
    if (lane == 0) {
        c.anchorLen[slot] += added;
        c.newAnchorLen[slot] = added;
        ps.pairsStored = added > 0;
    }
    __syncwarp();
    return added;
}

// After the selection: next iteration, multi-domain extension (addSeq), next seed or done.
// Fraction of slot's seed anchors (status 2, paired in order) that lie on the final alignment of an
// earlier refined seed (its anchors paired in order); maximum over the earlier seeds. Lane 0 only.
__device__ float seedOverlap(const Ctx& c, const KParams& kp, int slot, int si) {
    const int Q = c.Q, T = c.T, nSA = kp.numStartAnchors;
    const signed char* aq = c.aqm + (size_t)slot * Q;
    const signed char* at = c.atm + (size_t)slot * T;
    int* partner = c.ascJ;  // free during the refinement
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

__device__ void phaseAdvance(Ctx& c, const KParams& kp, PairState& ps, int added) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors;
    bool seedDone = false;
    if (added == 0) {
        if (!ps.addSeq && kp.multiDomain == 1) {
            const int slot = ps.slot, si = ps.si;
            if (c.s0Raw != nullptr) {  // row by row, S0 from the class table (the same values as s0qt)
                for (int i = 0; i < Q; ++i) {
                    const float* tab = c.s0Raw + (c.qaa[i] * 21 + c.qss[i]) * kResCls;
                    float* lr = c.lol + (size_t)i * T;
                    for (int j = lane; j < T; j += 32) lr[j] = __fadd_rn(lr[j], __ldg(&tab[c.taa[j] * 21 + c.tss[j]]));
                }
            } else {
                for (int k = lane; k < Q * T; k += 32) c.lol[k] = __fadd_rn(c.lol[k], s0qt(c, k / T, k % T));
            }
#if LOL_STATS
            for (int k = lane; k < Q; k += 32) reinterpret_cast<int*>(c.cDq)[k] = 1;
#endif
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
    if (!seedDone && ps.iteration + 1 >= ps.iterCap) seedDone = true;  // CPU loop bound 1000
    if (seedDone) {
        // pairs recorded by this seed's last selection must not leak into the next seed (a capped seed
        // can end with new anchors)
        if (lane == 0) ps.pairsStored = 0;
        for (int k = lane; k < Q * T; k += 32) c.lol[k] = 0.0f;
        __syncwarp();
        if (lane == 0) {
            ps.si += 1;
            // fast modes: seeds starting on an alignment found by an earlier seed are not refined
            while (kp.seedSkip <= 1.0f && ps.si < ps.nSeeds &&
                   seedOverlap(c, kp, c.idx[nSA - ps.si - 1], ps.si) >= kp.seedSkip)
                ps.si += 1;
            if (ps.si < ps.nSeeds) {
                ps.slot = c.idx[nSA - ps.si - 1];
                ps.iteration = 0;
                ps.addSeq = 0;
                ps.status = kStPrepare;
                ps.bLeft = kp.bRounds;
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

// final selection over the refined (and multi-domain copy) slots, result partial sums
__device__ void phaseFinal(Ctx& c, const KParams& kp, PairState& ps, JobOut* out, ListT* ol) {
    const int lane = c.lane, Q = c.Q, T = c.T, nSA = kp.numStartAnchors;
    // returns the number of complete (row, column) anchor pairs; anchorLen must equal both counts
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
            if (lane == 0 && atomicAdd(&gAnchorMismatch, 1ull) < 8)
                printf("lolgpu: anchor mismatch Q=%d T=%d slot=%d anchorLen=%d rows=%d cols=%d (clamped)\n", Q, T,
                       slot, A, nq, nt);
        }
        return min(A, min(nq, nt));
    };
    const int seedIter = kp.multiDomain ? 2 * kp.seedNumber : kp.seedNumber;
    float maxLolScore = FLT_MIN;  // std::numeric_limits<float>::min(), sic
    int maxLolIdx = 0;
    for (int si = 0; si < seedIter; ++si) {
        const int ix = nSA - si - 1;
        if (ix < 0) break;
        const int slot = c.idx[ix];
        const int A = buildLists(slot);
        for (int k = lane; k < A; k += 32) c.vec[k] = s0(c, c.qaa[c.fq[k]], c.qss[c.fq[k]], c.taa[c.ft[k]], c.tss[c.ft[k]]);
        __syncwarp();
        for (int i = 0; i < A; ++i) {
            const int fi = c.fq[i], ti = c.ft[i];
            for (int j = lane; j < A; j += 32) {
                const float dqv = dqAt(c, fi, c.fq[j]);
                if (dqv > 0.0f) {
                    const float dd = fabsf(__fsub_rn(dqv, dtAt(c, ti, c.ft[j])));
                    c.vec[j] = mlpScalar(c.vec[j], dd, seqDist(c, fi - c.fq[j]));
                }
            }
        }
        __syncwarp();
        if (lane == 0) {
            float total = 0.0f;
            for (int i = 0; i < A; ++i) total = __fadd_rn(total, c.vec[i]);
            uint32_t w[4] = {(uint32_t)si, (uint32_t)slot, fb(total), (uint32_t)A};
            trRec(c, 'F', w, 4);
            if (total > maxLolScore) { maxLolScore = total; maxLolIdx = slot; }
        }
        __syncwarp();
    }
    maxLolIdx = __shfl_sync(0xffffffffu, maxLolIdx, 0);
    maxLolScore = __shfl_sync(0xffffffffu, maxLolScore, 0);
    if (lane == 0) { uint32_t w[2] = {(uint32_t)maxLolIdx, fb(maxLolScore)}; trRec(c, 'B', w, 2); }

    const int A = buildLists(maxLolIdx);
    for (int j = lane; j < A; j += 32) {
        float vs = 0.0f, v = 0.0f;
        const int fj = c.fq[j], tj = c.ft[j];
        for (int i = 0; i < A; ++i) {
            const float dqv = dqAt(c, c.fq[i], fj);
            if (dqv > 0.0f) {
                const float s = seqDist(c, c.fq[i] - fj);
                vs = mlpScalar(vs, 0.0f, s);
                v = mlpScalar(v, fabsf(__fsub_rn(dqv, dtAt(c, c.ft[i], tj))), s);
            }
        }
        c.vec[j] = v;
        c.vec2[j] = vs;
    }
    __syncwarp();
    if (lane == 0) {
        float maxAA3Di = 0.0f;
        for (int i = 0; i < A; ++i)
            maxAA3Di = __fadd_rn(maxAA3Di, s0(c, c.qaa[c.fq[i]], c.qss[c.fq[i]], c.taa[c.ft[i]], c.tss[c.ft[i]]));
        float norm = 0.0f, lolSum = 0.0f;
        for (int i = 0; i < A; ++i) {
            lolSum = __fadd_rn(lolSum, c.vec[i]);
            if (c.vec2[i] != 0.0f) {
                const float r = __fdiv_rn(c.vec[i], c.vec2[i]);
                norm = __fadd_rn(norm, r == r ? r : 0.0f);
            }
        }
        JobOut o = {};
        o.qqLol = ps.qqLol; o.qqDi = ps.qqDi; o.maxLol = lolSum; o.maxAA3Di = maxAA3Di; o.normSelf = norm;
        o.preScore = ps.preScore;
        o.A = A; o.best = maxLolIdx; o.traceLen = ps.traceLen;
        o.fwbwCalls = ps.nCalls; o.fwbwFlagged = ps.nFlagged; o.fwbwFlags = ps.flagsOr;
#if LOL_TIMED
        o.cyclesFwbw = ps.cycFwbw;
#endif
        *out = o;
    }
    for (int k = lane; k < A; k += 32) { ol[k] = (ListT)c.fq[k]; ol[A + k] = (ListT)c.ft[k]; }
    __syncwarp();
}

// ------------------------------------------------------------------ per-structure cache
// Distance matrix of every structure (cut: the query form of phaseSetup with the 20 A cutoff, else the
// target form) and, for cut tables, the query self scores (qqLol, qqDi). Same arithmetic and
// summation order as phaseSetup (bit-identical). One warp per structure. out == nullptr: self scores
// only, distances on the fly (as dqAt without a table), for runs without the distance cache.
__global__ void __launch_bounds__(128) distCacheKernel(DevSet s, int n, const long long* __restrict__ doff, float* out,
                                                       int cut, float* self, const float* __restrict__ seqTab,
                                                       const short* subAA, const short* m3, const float* s0tab,
                                                       int subMin, int m3Min, int nm) {
    const int lane = threadIdx.x & 31;
    const int w0 = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, nw = (gridDim.x * blockDim.x) >> 5;
    Ctx c;
    c.lane = lane; c.seqTab = seqTab; c.subAA = subAA; c.m3 = m3; c.s0tab = s0tab;
    c.subMin = subMin; c.m3Min = m3Min; c.nm = nm;
    for (int q = w0; q < n; q += nw) {
        const int L = s.length[q];
        const long long o = s.offset[q];
        const float *x = s.x + o, *y = s.y + o, *z = s.z + o;
        float* d = out != nullptr ? out + doff[q] : nullptr;
        for (int k = lane; d != nullptr && k < L * L; k += 32) {
            const int i = k / L, j = k % L;
            float v = 0.0f;
            if (i != j) {
                const float d2 = caDist2(x, y, z, min(i, j), max(i, j));
                v = cut ? ((d2 > 400.0f) ? 0.0f : sqrtf(d2)) : sqrtf(d2);
            }
            d[k] = v;
        }
        __syncwarp();
        if (self != nullptr) {
            float qqLol = 0.0f;
            for (int base = 0; base < L; base += 32) {
                const int j = base + lane;
                float v = 0.0f;
                if (j < L)
                    for (int i = 0; i < L; ++i) {
                        float dij;
                        if (d != nullptr) dij = d[(size_t)i * L + j];
                        else if (i == j) dij = 0.0f;
                        else {
                            const float d2 = caDist2(x, y, z, min(i, j), max(i, j));
                            dij = (d2 > 400.0f) ? 0.0f : sqrtf(d2);
                        }
                        if (dij > 0.0f) v = mlpScalar(v, 0.0f, seqDist(c, i - j));
                    }
                for (int k = 0; k < 32 && base + k < L; ++k) qqLol = __fadd_rn(qqLol, __shfl_sync(0xffffffffu, v, k));
            }
            if (lane == 0) {
                const unsigned char *aa = s.aa + o, *ss = s.ss + o;
                float qqDi = 0.0f;
                for (int i = 0; i < L; ++i) qqDi = __fadd_rn(qqDi, s0(c, aa[i], ss[i], aa[i], ss[i]));
                self[2 * (size_t)q] = qqLol;
                self[2 * (size_t)q + 1] = qqDi;
            }
        }
        __syncwarp();
    }
}

// ------------------------------------------------------------------ scratch allocator
// Scratch blocks in size classes (quarter octaves). Jobs are sorted by class (largest first); a warp
// keeps its block while its jobs stay in the class, otherwise it returns the block and takes one of
// the new class: a free block of the class, else fresh pool memory, else a larger free block split
// into blocks of the class (the rest goes to smaller classes). Unlike the static ring (a job waits
// for the earlier jobs whose regions it reuses), a job waits only while the pool is exhausted.
// Deadlock freedom: allocations are served in job order (a job allocates once all earlier jobs have
// started), so every block in existence belongs to a class >= the waiting request's class, and the
// running warps return theirs.
struct Alloc {
    int nCls;                     // 0: static ring with dependency lists
    const long long* clsBytes;    // [nCls] block bytes (multiples of 1 KB)
    const long long* bufOff;      // [nCls] start of the class's free list in buf
    int* lock;                    // [nCls]
    int* cnt;                     // [nCls] free blocks
    int* buf;                     // free block offsets in KB
    unsigned long long* bump;     // pool bytes handed out so far
    unsigned long long pool;
    int* head;                    // first job that has not started
    // best fit (bestFit != 0, nCls == 0): exact-size blocks from a free list sorted by offset, freed
    // right after each pair (merged with free neighbours); allocations are served in job order
    int bestFit;
    long long* bfOff;             // [bfCap] free block offsets (bytes), ascending
    long long* bfSize;            // [bfCap] free block sizes
    int* bfN;                     // number of free blocks
    int* bfLock;
    int* bfServe;                 // next job allowed to allocate
    int bfCap;
};
__device__ __forceinline__ void allocLock(int* l) {
    while (atomicCAS(l, 0, 1) != 0) __nanosleep(32);
    __threadfence();
}
__device__ __forceinline__ void allocUnlock(int* l) {
    __threadfence();
    atomicExch(l, 0);
}
__device__ bool allocPop(const Alloc& a, int c, long long& off) {
    if (*(volatile int*)&a.cnt[c] == 0) return false;
    allocLock(&a.lock[c]);
    volatile int* cnt = a.cnt + c;
    const int n = *cnt;
    const bool ok = n > 0;
    if (ok) {
        off = (long long)((volatile int*)a.buf)[a.bufOff[c] + n - 1] << 10;
        *cnt = n - 1;
    }
    allocUnlock(&a.lock[c]);
    return ok;
}
// k blocks of class c at off, off + S, ...
__device__ void allocPush(const Alloc& a, int c, long long off, long long k) {
    if (k <= 0) return;
    const long long S = a.clsBytes[c];
    allocLock(&a.lock[c]);
    volatile int* cnt = a.cnt + c;
    volatile int* buf = (volatile int*)a.buf + a.bufOff[c];
    int n = *cnt;
    for (long long q = 0; q < k; ++q) buf[n++] = (int)((off + q * S) >> 10);
    *cnt = n;
    allocUnlock(&a.lock[c]);
}
// free memory [off, off + bytes) as blocks of the largest classes that fit
__device__ void allocPushRest(const Alloc& a, long long off, long long bytes) {
    for (int c = a.nCls - 1; c >= 0 && bytes >= a.clsBytes[0]; --c) {
        const long long S = a.clsBytes[c];
        if (S > bytes) continue;
        const long long k = bytes / S;
        allocPush(a, c, off, k);
        off += k * S; bytes -= k * S;
    }
}
__device__ long long allocAcquire(const Alloc& a, int c) {
    const long long S = a.clsBytes[c];
    for (unsigned spin = 0;; ++spin) {
        long long off;
        if (allocPop(a, c, off)) return off;
        unsigned long long cur = atomicAdd(a.bump, 0ull);
        while (cur + S <= a.pool) {
            const unsigned long long prev = atomicCAS(a.bump, cur, cur + S);
            if (prev == cur) return (long long)cur;
            cur = prev;
        }
        for (int d = c + 1; d < a.nCls; ++d) {
            if (allocPop(a, d, off)) {
                const long long D = a.clsBytes[d], k = D / S;
                allocPush(a, c, off + S, k - 1);
                allocPushRest(a, off + k * S, D - k * S);
                return off;
            }
        }
        __nanosleep(spin < 16 ? 256 : 2048);
    }
}
// advances a.head over started jobs; returns it
__device__ int allocHead(const Alloc& a, const int* started, int nJobs) {
    int h = atomicAdd(a.head, 0);
    while (h < nJobs && atomicAdd(const_cast<int*>(&started[h]), 0) != 0) {
        atomicCAS(a.head, h, h + 1);
        h = atomicAdd(a.head, 0);
    }
    return h;
}

// Best-fit allocator (warp-wide calls; lane 0 holds the lock, all lanes scan / shift the list).
__device__ __forceinline__ void bfLockWarp(const Alloc& a) {
    if ((threadIdx.x & 31) == 0) { while (atomicCAS(a.bfLock, 0, 1) != 0) __nanosleep(64); __threadfence(); }
    __syncwarp();
}
__device__ __forceinline__ void bfUnlockWarp(const Alloc& a) {
    __syncwarp();
    __threadfence();
    if ((threadIdx.x & 31) == 0) atomicExch(a.bfLock, 0);
    __syncwarp();
}
// remove entry k of the free list (n entries), shift left chunk by chunk
__device__ void bfRemove(const Alloc& a, int k, int n) {
    volatile long long* off = a.bfOff; volatile long long* sz = a.bfSize;
    for (int b0 = k; b0 < n - 1; b0 += 32) {
        const int i = b0 + (threadIdx.x & 31);
        long long o = 0, z = 0;
        if (i < n - 1) { o = off[i + 1]; z = sz[i + 1]; }
        __syncwarp();
        if (i < n - 1) { off[i] = o; sz[i] = z; }
        __syncwarp();
    }
}
// insert (o, z) at position p, shift right chunk by chunk from the end
__device__ void bfInsert(const Alloc& a, int p, int n, long long o, long long z) {
    volatile long long* off = a.bfOff; volatile long long* sz = a.bfSize;
    for (int top = n - 1; top >= p; top -= 32) {
        const int i = top - (threadIdx.x & 31);
        long long vo = 0, vz = 0;
        if (i >= p) { vo = off[i]; vz = sz[i]; }
        __syncwarp();
        if (i >= p) { off[i + 1] = vo; sz[i + 1] = vz; }
        __syncwarp();
    }
    if ((threadIdx.x & 31) == 0) { off[p] = o; sz[p] = z; }
    __syncwarp();
}
// returns the offset of a block of `need` bytes, or -1 if no free block is large enough
__device__ long long bfAlloc(const Alloc& a, long long need) {
    const int lane = threadIdx.x & 31;
    bfLockWarp(a);
    const int n = *(volatile int*)a.bfN;
    long long bs = LLONG_MAX; int bi = -1;
    for (int i = lane; i < n; i += 32) {
        const long long z = ((volatile long long*)a.bfSize)[i];
        if (z >= need && z < bs) { bs = z; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const long long os = __shfl_xor_sync(0xffffffffu, bs, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (os < bs || (os == bs && oi >= 0 && (bi < 0 || oi < bi))) { bs = os; bi = oi; }
    }
    long long res = -1;
    if (bi >= 0) {
        res = ((volatile long long*)a.bfOff)[bi];
        __syncwarp();
        if (bs == need) {
            bfRemove(a, bi, n);
            if (lane == 0) *(volatile int*)a.bfN = n - 1;
        } else if (lane == 0) {
            ((volatile long long*)a.bfOff)[bi] = res + need;
            ((volatile long long*)a.bfSize)[bi] = bs - need;
        }
    }
    bfUnlockWarp(a);
    return res;
}
__device__ void bfFree(const Alloc& a, long long o, long long z) {
    const int lane = threadIdx.x & 31;
    bfLockWarp(a);
    volatile long long* off = a.bfOff; volatile long long* sz = a.bfSize;
    const int n = *(volatile int*)a.bfN;
    int cnt = 0;  // entries below o = insertion position
    for (int b0 = 0; b0 < n; b0 += 32) {
        const int i = b0 + lane;
        cnt += __popc(__ballot_sync(0xffffffffu, i < n && off[i] < o));
    }
    const int p = cnt;
    const bool mPrev = p > 0 && off[p - 1] + sz[p - 1] == o;
    const bool mNext = p < n && o + z == off[p];
    __syncwarp();
    if (mPrev && mNext) {
        const long long nz = sz[p - 1] + z + sz[p];
        __syncwarp();
        if (lane == 0) sz[p - 1] = nz;
        __syncwarp();
        bfRemove(a, p, n);
        if (lane == 0) *(volatile int*)a.bfN = n - 1;
    } else if (mPrev) {
        if (lane == 0) sz[p - 1] = sz[p - 1] + z;
    } else if (mNext) {
        if (lane == 0) { off[p] = o; sz[p] = sz[p] + z; }
    } else {
        bfInsert(a, p, n, o, z);
        if (lane == 0) *(volatile int*)a.bfN = n + 1;
    }
    bfUnlockWarp(a);
}
__global__ void bfInitKernel(Alloc a) {
    a.bfOff[0] = 0; a.bfSize[0] = (long long)a.pool; *a.bfN = 1; *a.bfLock = 0; *a.bfServe = 0;
}

// ------------------------------------------------------------------ megakernel (one warp per pair)
// FT: storage type of the fast FwBw's forward mantissas (float, or __nv_bfloat16 for kp.fwdBf16)
template <class FT>
__global__ void __launch_bounds__(128, kMegaBlocksPerSm)
lolalignKernel(const JobDesc* __restrict__ jobs, int nJobs, DevSet qs, DevSet ts, KParams kp,
               const short* __restrict__ gSubAA, const short* __restrict__ gM3, const float* __restrict__ gS0,
               const float* __restrict__ seqTab, float* fpool, int* ipool, signed char* bpool, uint32_t* tpool,
               ListT* outLists, JobOut* outs, int* jobCounter, int* done, const int* __restrict__ depOff,
               const int* __restrict__ depList, Alloc al) {
    // kept small: the remaining L1 capacity serves the per-pair scratch (S0 is read through L1)
    __shared__ short sSubAA[21 * 21];
    __shared__ short sM3[21 * 21];
    __shared__ float sStage[4][32];  // per-warp staging for the exact sum_exp
    __shared__ int sLolAt[4][kLolBatch];
    __shared__ int sLolPq[4][kLolBatch];
    __shared__ cpuexact::Consts sEx[2];
    for (int k = threadIdx.x; k < 21 * 21; k += blockDim.x) { sSubAA[k] = gSubAA[k]; sM3[k] = gM3[k]; }
    if (threadIdx.x == 0) { sEx[0] = kp.exSeed; sEx[1] = kp.exLol; }
    __syncthreads();
    const int wib = (threadIdx.x >> 5) & 3;
    const SharedPtrs sh{&sEx[0], &sEx[1], sSubAA, sM3, gS0, sStage[wib], sLolAt[wib], sLolPq[wib]};

    // persistent: every warp takes jobs (longest first) from a global counter until none are left.
    // A job's scratch region (ring buffer, assigned on the host) may still belong to earlier jobs:
    // wait for exactly those (depList) before starting.
    const int lane = threadIdx.x & 31;
    long long blk = -1;  // scratch block of this warp (Alloc)
    int blkCls = -1;
    long long bfBlk = -1, bfBytes = 0;  // best fit: block of the previous job, freed before the next one
    for (;;) {
        if (al.bestFit && bfBlk >= 0) { bfFree(al, bfBlk, bfBytes); bfBlk = -1; }
        int job = 0;
        if (lane == 0) job = atomicAdd(jobCounter, 1);
        job = __shfl_sync(0xffffffffu, job, 0);
        if (job >= nJobs) {
            if (lane == 0 && blk >= 0) allocPush(al, blkCls, blk, 1);  // for jobs still waiting for memory
            break;
        }
        JobDesc jb = jobs[job];
        if (al.bestFit) {
            // allocations in job order: wait for this job's turn, then for a free block that fits
            if (lane == 0) while (*(volatile int*)al.bfServe != job) __nanosleep(128);
            __syncwarp();
            const long long need = (long long)jb.cls << 10;  // bytes (cls holds KB in this scheme)
            long long o;
            for (unsigned spin = 0; (o = bfAlloc(al, need)) < 0; ++spin) __nanosleep(spin < 16 ? 256 : 2048);
            if (lane == 0) { __threadfence(); atomicExch(al.bfServe, job + 1); }
            bfBlk = o; bfBytes = need;
            jb.fOff += o / 4; jb.iOff += o / 4; jb.bOff += o;
        } else if (al.nCls > 0) {
            // done[] marks started jobs here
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
        Ctx c = makeCtx(jb, qs, ts, kp, sh, seqTab, fpool, ipool, bpool, tpool, ps);
        const long long t0 = lolClock();
        long long ph[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // see kPhaseNames; only lane 0's copy is stored
        long long tp = t0;
        auto lap = [&](int k) { const long long t = lolClock(); ph[k] += t - tp; tp = t; };
        phaseSetup(c, kp, ps);
        float screen = 0.0f;
        if (kp.screenCalc) {
            screen = preScreen(c);
            if (screen < kp.screenMin) {  // removed before the seed: no alignment
                if (lane == 0) {
                    JobOut o = {};
                    o.screen = screen; o.screened = 1;
#if LOL_TIMED
                    o.cyclesTotal = lolClock() - t0;
#endif
                    outs[job] = o;
                }
                __syncwarp();
                __threadfence();
                if (lane == 0 && al.nCls == 0) atomicExch(&done[job], 1);
                continue;
            }
        }
        lap(0);
        const long long fw0 = lane == 0 ? *c.cyclesFwbw : 0;
        phaseSeed<FT>(c, kp, ps);
        lap(2);
        if (lane == 0) { ph[1] = *c.cyclesFwbw - fw0; ph[2] -= ph[1]; }
        // the PairState fields written by lane 0 must be visible to the whole warp
        ps.status = __shfl_sync(0xffffffffu, ps.status, 0);
        ps.slot = __shfl_sync(0xffffffffu, ps.slot, 0);
        ps.bLeft = __shfl_sync(0xffffffffu, ps.bLeft, 0);
        ps.iterCap = __shfl_sync(0xffffffffu, ps.iterCap, 0);
        const bool useCand = kp.fwbwMode == 1 || kp.fwbwMode == 3;
        while (ps.status != kStDone) {
            phasePrepare(c, kp, ps);
            ps.nRects = __shfl_sync(0xffffffffu, ps.nRects, 0);
            ps.maxPfloor = __shfl_sync(0xffffffffu, ps.maxPfloor, 0);
            ps.minLol = __shfl_sync(0xffffffffu, ps.minLol, 0);
            ps.maxLol = __shfl_sync(0xffffffffu, ps.maxLol, 0);
            lap(3);
            int added;
            if (ps.bLeft > 0 && !ps.addSeq) {
                // refinement B round; afterwards (no new anchor or rounds used up) bPolish FwBw iterations
                added = phaseMutual(c, kp, ps);
                lap(5);
                if (lane == 0) {
                    // an empty round ends the B rounds unless the growth radius can still widen
                    const int G = kp.bGrow > 0 ? kp.bGrow << min(kp.bRounds - ps.bLeft, 20) : (1 << 30);
                    ps.bLeft = (added == 0 && G >= max(c.Q, c.T)) ? 0 : ps.bLeft - 1;
                    if (ps.bLeft == 0) ps.iterCap = ps.iteration + 1 + kp.bPolish;
                }
                ps.bLeft = __shfl_sync(0xffffffffu, ps.bLeft, 0);
                ps.iterCap = __shfl_sync(0xffffffffu, ps.iterCap, 0);
                if (added == 0 && kp.bPolish > 0) added = 1;  // continue with the polish iterations
            } else {
                const float maxP = phaseFwbwSequential<FT>(c, kp, ps);
                lap(4);
#if LOL_STATS
                const long long tS0 = clock64();
#endif
                added = phaseSelect(c, kp, ps, maxP, useCand);
#if LOL_STATS
                LOL_STAT(55, clock64() - tS0);
#endif
                lap(5);
            }
#if LOL_STATS
            const long long tA0 = clock64();
#endif
            phaseAdvance(c, kp, ps, added);
#if LOL_STATS
            LOL_STAT(56, clock64() - tA0);
#endif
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
#if LOL_STATS
        const long long tF0 = clock64();
#endif
        phaseFinal(c, kp, ps, &outs[job], outLists + jb.outOff);
#if LOL_STATS
        LOL_STAT(57, clock64() - tF0);
        LOL_STAT(59, clock64() - t0);
#endif
        lap(7);
        if (lane == 0) {
#if LOL_TIMED
            outs[job].cyclesTotal = lolClock() - t0;
            for (int k = 0; k < 8; ++k) outs[job].phase[k] = ph[k];
#endif
            outs[job].screen = screen; outs[job].screened = 0;
        }
        // release the scratch region of this job (ring)
        __syncwarp();
        __threadfence();
        if (lane == 0 && al.nCls == 0) atomicExch(&done[job], 1);
    }
}

#include "lolalign_fast.cuh"

// ------------------------------------------------------------------ batched pipeline
// All pairs of a batch advance through the phases together; every refinement round runs one kernel
// per phase over all active pairs, and the forward-backward runs over the rectangles of all pairs
// at once, bucketed by width, so that many small rectangles of different pairs share a warp.

// FwBw task classes: packed systolic groups for narrow rectangles, one warp for wide ones,
// bit-exact emulation (exact mode)
enum : int { kClsSys4K2 = 0, kClsSys4K4, kClsSys4K8, kClsSys8K8, kClsSys16K8, kClsWarp, kClsExact, kNumCls };
__host__ __device__ inline int clsGroup(int cls) {
    return cls <= kClsSys4K8 ? 4 : (cls == kClsSys8K8 ? 8 : 16);
}
__host__ __device__ inline int clsK(int cls) { return cls == kClsSys4K2 ? 2 : (cls == kClsSys4K4 ? 4 : 8); }

struct FwTask {
    int pair;    // index in the batch
    int rect;    // rectangle index in the pair's list
    long long off;  // systolic scratch offset in the round pool (floats / ints)
};

struct BatchCtl {
    int classCount[kNumCls];
    int nextActive;              // size of the next active list
    unsigned long long poolUsed; // systolic scratch reserved in this round
    int setupCounter;            // persistent job counter of the setup kernel
    int finalCounter;
};

struct BatchArgs {
    const JobDesc* jobs;
    PairState* st;
    DevSet qs, ts;
    KParams kp;
    const short* gSubAA;
    const short* gM3;
    const float* gS0;
    const float* seqTab;
    float* fpool;
    int* ipool;
    signed char* bpool;
    uint32_t* tpool;
    ListT* outLists;
    JobOut* outs;
    BatchCtl* ctl;
    FwTask* tasks;               // [kNumCls][taskCap]
    int taskCap;
    float* sysF;                 // round pool for systolic forward buffers
    int* sysI;
    unsigned long long sysCap;
    const int* active;
    int nActive;
    int* nextActive;
};

#define LOL_BATCH_SHARED()                                                                            \
    __shared__ short sSubAA[21 * 21];                                                                 \
    __shared__ short sM3[21 * 21];                                                                    \
    __shared__ float sS0[kMaxS0];                                                                     \
    __shared__ float sStage[4][32];                                                                   \
    __shared__ int sLolAt[4][kLolBatch];                                                              \
    __shared__ int sLolPq[4][kLolBatch];                                                              \
    for (int k = threadIdx.x; k < 21 * 21; k += blockDim.x) { sSubAA[k] = a.gSubAA[k]; sM3[k] = a.gM3[k]; } \
    __shared__ cpuexact::Consts sEx[2];                                                               \
    for (int k = threadIdx.x; k < a.kp.nS0; k += blockDim.x) sS0[k] = a.gS0[k];                     \
    if (threadIdx.x == 0) { sEx[0] = a.kp.exSeed; sEx[1] = a.kp.exLol; }                             \
    __syncthreads();                                                                                  \
    const int wib__ = (threadIdx.x >> 5) & 3;                                                        \
    const SharedPtrs sh{&sEx[0], &sEx[1], sSubAA, sM3, sS0, sStage[wib__], sLolAt[wib__], sLolPq[wib__]}

__device__ __forceinline__ Ctx batchCtx(const BatchArgs& a, const SharedPtrs& sh, int p) {
    return makeCtx(a.jobs[p], a.qs, a.ts, a.kp, sh, a.seqTab, a.fpool, a.ipool, a.bpool, a.tpool, a.st[p]);
}

// setup + seed for every pair of the batch (persistent warps)
__global__ void __launch_bounds__(128) kBatchSetupSeed(BatchArgs a, int nPairs) {
    LOL_BATCH_SHARED();
    const int lane = threadIdx.x & 31;
    for (;;) {
        int p = 0;
        if (lane == 0) p = atomicAdd(&a.ctl->setupCounter, 1);
        p = __shfl_sync(0xffffffffu, p, 0);
        if (p >= nPairs) break;
        PairState& ps = a.st[p];
        if (lane == 0) { ps = PairState{}; }
        __syncwarp();
        Ctx c = batchCtx(a, sh, p);
        phaseSetup(c, a.kp, ps);
        phaseSeed(c, a.kp, ps);
        __syncwarp();
    }
}

// LoL update + rectangles + task queueing, one warp per active pair
__global__ void __launch_bounds__(128) kBatchPrepare(BatchArgs a) {
    LOL_BATCH_SHARED();
    const int lane = threadIdx.x & 31;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= a.nActive) return;
    const int p = a.active[w];
    PairState& ps = a.st[p];
    Ctx c = batchCtx(a, sh, p);
    phasePrepare(c, a.kp, ps);
    __syncwarp();
    const int nRects = ps.nRects;
    const bool exact = a.kp.fwbwMode == 0 || a.kp.fwbwMode == 2;
    for (int r = lane; r < nRects; r += 32) {
        const int R = c.rects[4 * r + 1] - c.rects[4 * r];
        const int C = c.rects[4 * r + 3] - c.rects[4 * r + 2];
        int cls;
        if (exact) cls = kClsExact;
        else if (a.kp.forceWarp) cls = kClsWarp;
        else if (C <= 8) cls = kClsSys4K2;
        else if (C <= 16) cls = kClsSys4K4;
        else if (C <= 32) cls = kClsSys4K8;
        else if (C <= 64) cls = kClsSys8K8;
        else if (C <= 128) cls = kClsSys16K8;
        else cls = kClsWarp;
        long long off = -1;
        if (cls < kClsWarp) {
            const unsigned long long need = sysFwdElems(R, clsGroup(cls), clsK(cls), 1);
            const unsigned long long o = atomicAdd(&a.ctl->poolUsed, need);
            if (o + need <= a.sysCap) off = (long long)o;
            else cls = kClsWarp;  // pool exhausted: the warp path uses the pair's own buffer
        }
        const int k = atomicAdd(&a.ctl->classCount[cls], 1);
        a.tasks[(size_t)cls * a.taskCap + k] = FwTask{p, r, off};
    }
    if (lane == 0) {  // candidate rows of all rectangles are reset by the FwBw tasks themselves
        ps.status = kStPrepare;
    }
}

// systolic FwBw: groups of G lanes, one task (rectangle) per group
template <int G, int K>
__global__ void __launch_bounds__(128) kBatchFwSys(BatchArgs a, int cls) {
    LOL_BATCH_SHARED();
    const int lane = threadIdx.x & 31;
    const int g = lane / G, gl = lane % G;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int t = warp * (32 / G) + g;
    const int n = a.ctl->classCount[cls];
    if (t >= n) return;  // whole groups leave together
    const unsigned gmask = (G == 32) ? 0xffffffffu : (((1u << G) - 1u) << (g * G));
    const FwTask task = a.tasks[(size_t)cls * a.taskCap + t];
    const int p = task.pair, r = task.rect;
    PairState& ps = a.st[p];
    Ctx c = batchCtx(a, sh, p);
    const int r0 = c.rects[4 * r], r1 = c.rects[4 * r + 1], c0 = c.rects[4 * r + 2], c1 = c.rects[4 * r + 3];
    for (int i = r0 + gl; i < r1; i += G) c.candCnt[i] = 0;
    __syncwarp(gmask);
    const float T = ps.temperature;
    LolScore sc{c.lol, c.T, r0, c0};
    ProbSink sk{c.prob, c.T, r0, c0, c.candCnt, c.candCol, c.candP};
    const SysScratch scr{a.sysF + task.off, a.sysI + task.off, 0, nullptr, 0};
    unsigned fl = 0;
    const float mp = fwbwGroup<K>(sc, sk, r1 - r0, c1 - c0, G, gl, gmask, 1, makeConsts(kLolGo, kLolGe, T),
                                  scr, fl);
    if (gl == 0) { c.rectP[r] = mp; c.rectFlags[r] = (int)fl; }
}

// one warp per task: row-synchronous fast FwBw (wide rectangles) or bit-exact emulation
__global__ void __launch_bounds__(128) kBatchFwWarp(BatchArgs a, int cls) {
    LOL_BATCH_SHARED();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int n = a.ctl->classCount[cls];
    if (warp >= n) return;
    const FwTask task = a.tasks[(size_t)cls * a.taskCap + warp];
    const int p = task.pair, r = task.rect;
    PairState& ps = a.st[p];
    Ctx c = batchCtx(a, sh, p);
    const int r0 = c.rects[4 * r], r1 = c.rects[4 * r + 1], c0 = c.rects[4 * r + 2], c1 = c.rects[4 * r + 3];
    const int R = r1 - r0, C = c1 - c0;
    for (int i = r0 + lane; i < r1; i += 32) c.candCnt[i] = 0;
    __syncwarp();
    const float T = ps.temperature;
    LolScore sc{c.lol, c.T, r0, c0};
    ProbSink sk{c.prob, c.T, r0, c0, c.candCnt, c.candCol, c.candP};
    float mp = 0.0f;
    unsigned fl = 0;
    if (cls == kClsExact) {
        // scratch: rows r0.. of the pair's buffers (rectangles of a pair have disjoint rows)
        const int nbMax = (c.T + 15) / 16;
        const cpuexact::ParScratch scr{c.fwd + (size_t)r0 * c.ldFwd, ((C + 7) / 8) * 8, c.zbuf + (size_t)3 * r0 * nbMax,
                                       c.paux + 6 * (r0 + 2 * r), c.stage};
        if (a.kp.fwbwMode == 2) {
            if (lane == 0) {
                const cpuexact::Fusion fu;
                mp = cpuexact::runFwbwExact(sc, sk, R, C, T, *c.exLol, fu,
                                            cpuexact::Scratch{scr.zm, scr.ldZm, scr.aux});
            }
            mp = __shfl_sync(0xffffffffu, mp, 0);
        } else {
            cpuexact::Consts exT;
            mp = cpuexact::runFwbwExactWarp(sc, sk, R, C, T, *lolExactConsts(c, T, exT), scr);
        }
    } else {
        int K, nCh;
        chooseLayout(C, kMaxK, K, nCh);
        const FwBwScratch scr{c.fwd + (size_t)r0 * c.ldFwd, c.fwdScale + (size_t)r0 * c.ldScale,
                              c.bnd + (size_t)r0 * c.nChMax};
        const FwBwConsts kc = makeConsts(kLolGo, kLolGe, T);
        float lz;
        switch (K) {
            case 1: fwbwWarp<1>(sc, sk, R, C, nCh, kc, scr, mp, lz, &fl); break;
            case 2: fwbwWarp<2>(sc, sk, R, C, nCh, kc, scr, mp, lz, &fl); break;
            case 3: fwbwWarp<3>(sc, sk, R, C, nCh, kc, scr, mp, lz, &fl); break;
            case 4: fwbwWarp<4>(sc, sk, R, C, nCh, kc, scr, mp, lz, &fl); break;
            case 5: fwbwWarp<5>(sc, sk, R, C, nCh, kc, scr, mp, lz, &fl); break;
            case 6: fwbwWarp<6>(sc, sk, R, C, nCh, kc, scr, mp, lz, &fl); break;
            case 7: fwbwWarp<7>(sc, sk, R, C, nCh, kc, scr, mp, lz, &fl); break;
            default: fwbwWarp<8>(sc, sk, R, C, nCh, kc, scr, mp, lz, &fl); break;
        }
    }
    if (lane == 0) { c.rectP[r] = mp; c.rectFlags[r] = (int)fl; }
}

// replay in CPU order (maxP, restart rule), selection, advance; collects the next active list
__global__ void __launch_bounds__(128) kBatchFinish(BatchArgs a) {
    LOL_BATCH_SHARED();
    const int lane = threadIdx.x & 31;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= a.nActive) return;
    const int p = a.active[w];
    PairState& ps = a.st[p];
    Ctx c = batchCtx(a, sh, p);
    const bool fast = a.kp.fwbwMode == 1 || a.kp.fwbwMode == 3;
    float maxP = ps.maxPfloor;
    int failAt = -1;
    if (lane == 0) {
        for (int r = 0; r < ps.nRects; ++r) {
            const float rp = c.rectP[r];
            uint32_t wv[9] = {(uint32_t)ps.si, (uint32_t)ps.slot, (uint32_t)ps.iteration, (uint32_t)c.rects[4 * r],
                              (uint32_t)c.rects[4 * r + 1], (uint32_t)c.rects[4 * r + 2], (uint32_t)c.rects[4 * r + 3],
                              fb(ps.temperature), fb(rp)};
            trRec(c, 'R', wv, 9);
            if (fast) {
                ++ps.nCalls;
                if (c.rectFlags[r]) { ++ps.nFlagged; ps.flagsOr |= (unsigned)c.rectFlags[r]; }
            }
            maxP = (maxP < rp) ? rp : maxP;
            if (rp == 0.0f) { failAt = r; break; }
        }
    }
    failAt = __shfl_sync(0xffffffffu, failAt, 0);
    maxP = __shfl_sync(0xffffffffu, maxP, 0);
    bool retry = false;
    if (lane == 0) {
        ps.maxPfloor = maxP;  // the CPU keeps maxP across restarts
        if (failAt >= 0) {
            if (ps.temperature > 30.0f) {
                ps.temperature = kLolT;
            } else {
                ps.temperature += 2.0f;
                retry = true;
            }
        }
    }
    retry = __shfl_sync(0xffffffffu, (int)retry, 0) != 0;
    if (retry) {
        if (lane == 0) {
            ps.status = kStRetry;
            a.nextActive[atomicAdd(&a.ctl->nextActive, 1)] = p;
        }
        return;
    }
    const int added = phaseSelect(c, a.kp, ps, maxP, true);
    phaseAdvance(c, a.kp, ps, added);
    if (lane == 0 && ps.status != kStDone) a.nextActive[atomicAdd(&a.ctl->nextActive, 1)] = p;
}

// final scoring (persistent warps)
__global__ void __launch_bounds__(128) kBatchFinal(BatchArgs a, int nPairs) {
    LOL_BATCH_SHARED();
    const int lane = threadIdx.x & 31;
    for (;;) {
        int p = 0;
        if (lane == 0) p = atomicAdd(&a.ctl->finalCounter, 1);
        p = __shfl_sync(0xffffffffu, p, 0);
        if (p >= nPairs) break;
        Ctx c = batchCtx(a, sh, p);
        phaseFinal(c, a.kp, a.st[p], &a.outs[p], a.outLists + a.jobs[p].outOff);
    }
}

size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

}  // namespace
// defined in src/cpuexact_host.cpp (glibc expf, no contraction)
cpuexact::Consts cpuexactConsts(float go, float ge, float T);
namespace {

}  // namespace

// ------------------------------------------------------------------ host side
namespace {
// Output lists (anchor positions, 2 * min(Q, T) entries per pair, written once at the end of a pair)
// in pinned, device-mapped host memory: they would otherwise take ~1 KB of device memory per AFDB pair
// and batch from the scratch pool (docs/NOTES.md 46). Buffers are reused across batches.
// LOLGPU_HOST_OUT=0: device buffers and a copy (experiments).
bool hostOutLists() {
    static const bool on = !(getenv("LOLGPU_HOST_OUT") && atoi(getenv("LOLGPU_HOST_OUT")) == 0);
    return on;
}
struct PinnedLists {
    std::mutex mu;
    std::vector<std::pair<void*, size_t>> free;
    ~PinnedLists() { for (const auto& b : free) cudaFreeHost(b.first); }
    std::pair<void*, size_t> get(size_t bytes) {
        std::lock_guard<std::mutex> lk(mu);
        int best = -1;
        for (int k = 0; k < (int)free.size(); ++k)
            if (free[k].second >= bytes && (best < 0 || free[k].second < free[best].second)) best = k;
        if (best >= 0) {
            const auto b = free[best];
            free.erase(free.begin() + best);
            return b;
        }
        if (!free.empty()) {  // all too small: replace the largest (keeps the number of buffers bounded)
            auto it = std::max_element(free.begin(), free.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
            cudaFreeHost(it->first);
            free.erase(it);
        }
        const size_t cap = ((bytes + bytes / 4) | ((size_t)(64 << 20) - 1)) + 1;  // headroom for later batches
        void* p = nullptr;
        CUDA_CHECK(cudaHostAlloc(&p, cap, cudaHostAllocMapped | cudaHostAllocPortable));
        return {p, cap};
    }
    void put(const std::pair<void*, size_t>& b) {
        std::lock_guard<std::mutex> lk(mu);
        free.push_back(b);
    }
};
}  // namespace

struct LolAlignGpu::Impl {
    LolTables tables;
    LolGpuParams params;
    short* dSubAA = nullptr;
    short* dM3 = nullptr;
    float* dS0 = nullptr;
    float* dSeqTab = nullptr;
    float* dS0Exp = nullptr;  // KParams::s0Exp
    int seqTabLen = 0;
    struct DevSetBuf {
        long long* offset = nullptr; int* length = nullptr;
        float *x = nullptr, *y = nullptr, *z = nullptr;
        unsigned char *aa = nullptr, *ss = nullptr;
        std::vector<int> hLength;
        const float* dist = nullptr;      // per-structure cache, owned by Impl (see buildCache)
        const long long* doff = nullptr;
        const float* self = nullptr;
        void free_() { cudaFree(offset); cudaFree(length); cudaFree(x); cudaFree(y); cudaFree(z); cudaFree(aa); cudaFree(ss); *this = DevSetBuf{}; }
        DevSet view() const { return DevSet{offset, length, x, y, z, aa, ss, dist, doff, self}; }
    } qset, tset;
    bool alias = false;
    // per-structure distance / self-score cache, built on the first align() after setStructures
    bool cacheTried = false;
    size_t poolBytes = 0;     // megakernel scratch pool (sized once, kept across launches)
    void* poolMem = nullptr;
    std::shared_ptr<PinnedLists> pinned = std::make_shared<PinnedLists>();  // output lists (hostOutLists)
    // megakernel streams: kernels; uploads of a batch's inputs; downloads of its results (a batch can
    // be launched while the previous one runs, its downloads overlap the next kernel)
    cudaStream_t sCompute = nullptr, sUp = nullptr, sCopy = nullptr;
    int megaBlocks = 0, megaThreads = 0;  // launch configuration (computed once)
    int fastBlocks = 0, fastThreads = 0;  // lolalignFastKernel launch configuration
    unsigned long long mismatchSeen = 0;  // gAnchorMismatch is cumulative
    // scratch allocator (Alloc): size classes of the pool, device state
    std::vector<long long> clsBytes;
    long long *dClsBytes = nullptr, *dBufOff = nullptr;
    int *dAllocLock = nullptr, *dAllocCnt = nullptr, *dAllocBuf = nullptr;
    unsigned long long* dBump = nullptr;
    long long *dBfOff = nullptr, *dBfSize = nullptr;  // best-fit free list
    int* dBfState = nullptr;                           // count, lock, serve
    void freePool() {
        cudaFree(dBfOff); cudaFree(dBfSize); cudaFree(dBfState); dBfOff = dBfSize = nullptr; dBfState = nullptr;
        cudaFree(poolMem); cudaFree(dClsBytes); cudaFree(dBufOff); cudaFree(dAllocLock); cudaFree(dAllocCnt);
        cudaFree(dAllocBuf); cudaFree(dBump);
        poolMem = nullptr; dClsBytes = dBufOff = nullptr; dAllocLock = dAllocCnt = dAllocBuf = nullptr; dBump = nullptr;
        clsBytes.clear();
    }
    float *cDistQ = nullptr, *cDistT = nullptr, *cSelf = nullptr;
    long long *cOffQ = nullptr, *cOffT = nullptr;
    void freeCache() {
        cudaFree(cDistQ); cudaFree(cDistT); cudaFree(cSelf); cudaFree(cOffQ); cudaFree(cOffT);
        cDistQ = cDistT = cSelf = nullptr; cOffQ = cOffT = nullptr;
        qset.dist = tset.dist = nullptr; qset.doff = tset.doff = nullptr; qset.self = tset.self = nullptr;
        cacheTried = false;
    }
};

namespace {
template <class T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T)));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
}  // namespace

LolAlignGpu::LolAlignGpu(const LolTables& tables, const LolGpuParams& params) : impl_(new Impl) {
    Impl& m = *impl_;
    m.tables = tables;
    m.params = params;
    if (params.multiDomain && params.candidateSeeds < 2 * params.refineSeeds) {
        // upstream indexes startAnchorIndex[numStartAnchors - iter - 1 - seedNumber] (would be negative)
        throw std::runtime_error("multi-domain mode needs candidateSeeds >= 2 * refineSeeds");
    }
    std::vector<short> sub(21 * 21);
    std::vector<short> m3(21 * 21);
    for (int a = 0; a < 21; ++a)
        for (int b = 0; b < 21; ++b) { sub[a * 21 + b] = tables.subAA[a][b]; m3[a * 21 + b] = (short)tables.m3di[a][b]; }
    if (tables.s0.size() > (size_t)kMaxS0) throw std::runtime_error("S0 table too large");
    m.dSubAA = upload(sub);
    m.dM3 = upload(m3);
    m.dS0 = upload(tables.s0);
    m.dSeqTab = upload(tables.seqDist);
    CUDA_CHECK(cudaMalloc(&m.dS0Exp, 2 * kResCls * kResCls * sizeof(float)));
    s0ExpKernel<<<(kResCls * kResCls + 255) / 256, 256>>>(m.dSubAA, m.dM3, m.dS0, (int)tables.s0.size(), tables.subMin,
                                                        tables.m3Min, tables.m3Max - tables.m3Min + 1,
                                                        makeConsts(kStartGo, kStartGe, kStartT), m.dS0Exp);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    m.seqTabLen = (int)tables.seqDist.size();
}

LolAlignGpu::~LolAlignGpu() {
    Impl& m = *impl_;
    m.freeCache();
    m.freePool();
    if (lastE1_ != nullptr) { cudaEventDestroy((cudaEvent_t)lastE1_); lastE1_ = nullptr; }
    if (m.sCompute) { cudaStreamDestroy(m.sCompute); cudaStreamDestroy(m.sUp); cudaStreamDestroy(m.sCopy); }
    cudaFree(m.dSubAA); cudaFree(m.dM3); cudaFree(m.dS0); cudaFree(m.dSeqTab); cudaFree(m.dS0Exp);
    m.qset.free_();
    if (!m.alias) m.tset.free_();
    delete impl_;
}

void LolAlignGpu::setStructures(const LolStructures& queries, const LolStructures& targets) {
    Impl& m = *impl_;
    m.freeCache();
    m.freePool();  // the pool size depends on the memory the cache takes
    m.poolBytes = 0;
    m.qset.free_();
    if (!m.alias) m.tset.free_();
    auto up = [](const LolStructures& s, Impl::DevSetBuf& d) {
        d.offset = upload(s.offset); d.length = upload(s.length);
        d.x = upload(s.x); d.y = upload(s.y); d.z = upload(s.z);
        d.aa = upload(s.aa); d.ss = upload(s.ss);
        d.hLength = s.length;
    };
    up(queries, m.qset);
    m.alias = (&queries == &targets);
    if (m.alias) m.tset = m.qset; else up(targets, m.tset);
    if (std::max(queries.maxLen, targets.maxLen) >= m.seqTabLen)
        throw std::runtime_error("seqDist table shorter than the longest structure");
}

namespace {
// Host driver of the batched pipeline (see kBatch* kernels).
template <class SizesFn>
double alignBatchedImpl(LolAlignGpu::Impl& m, const KParams& kp, const std::vector<LolGpuPair>& pairs,
                        const std::vector<int>& order, std::vector<LolGpuRaw>& results, SizesFn sizes, int nSlots,
                        double* phaseMs) {
    const LolGpuParams& P = m.params;
    size_t budget = P.memBudget;
    if (budget == 0) {
        size_t freeB = 0, totalB = 0;
        CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
        budget = (size_t)(0.6 * (double)freeB);
    }
    // round pool for the systolic forward buffers (floats + ints)
    const unsigned long long sysCap = std::min<unsigned long long>(128ull << 20, budget / 32);
    float* sysF; int* sysI; BatchCtl* ctl;
    CUDA_CHECK(cudaMalloc(&sysF, sysCap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&sysI, sysCap * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ctl, sizeof(BatchCtl)));
    const size_t pairBudget = budget - std::min(budget / 2, (size_t)sysCap * 8);
    int dev = 0, sms = 0, perSm = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, kBatchSetupSeed, 128, 0));
    const int persistentBlocks = std::max(1, perSm) * sms;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    double totalMs = 0;
    auto timed = [&](int ph, auto launch) {
        cudaEventRecord(e0);
        launch();
        CUDA_CHECK(cudaGetLastError());
        cudaEventRecord(e1);
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        phaseMs[ph] += ms;
        totalMs += ms;
    };
    size_t pos = 0;
    while (pos < order.size()) {
        // ---- batch: as many pairs as fit the budget
        std::vector<JobDesc> jobs;
        size_t f = 0, i = 0, b = 0, o = 0, bytes = 0, taskCap = 0;
        while (pos < order.size()) {
            const LolGpuPair& pr = pairs[order[pos]];
            const int Q = m.qset.hLength[pr.q], T = m.tset.hLength[pr.t];
            const auto s = sizes(Q, T);
            const size_t add = 4 * (s.f + s.i + s.o) + s.b + sizeof(PairState) + sizeof(JobOut) +
                               kNumCls * sizeof(FwTask) * (std::min(Q, T) + 2) +
                               (P.trace ? 4 * P.traceWordsPerPair : 0);
            if (!jobs.empty() && bytes + add > pairBudget) break;
            JobDesc jd;
            jd.q = pr.q; jd.t = pr.t; jd.Q = Q; jd.T = T; jd.sal = pr.sal; jd.cls = 0;
            jd.fOff = (long long)f; jd.iOff = (long long)i; jd.bOff = (long long)b;
            jd.trOff = (long long)(jobs.size() * (P.trace ? P.traceWordsPerPair : 0));
            jd.outOff = (long long)o;
            f += s.f; i += s.i; b += s.b; o += s.o;
            taskCap += std::min(Q, T) + 2;
            bytes += add;
            jobs.push_back(jd);
            ++pos;
        }
        const int n = (int)jobs.size();
        BatchArgs a;
        a.qs = m.qset.view(); a.ts = m.tset.view(); a.kp = kp;
        a.gSubAA = m.dSubAA; a.gM3 = m.dM3; a.gS0 = m.dS0; a.seqTab = m.dSeqTab;
        a.ctl = ctl; a.taskCap = (int)taskCap; a.sysF = sysF; a.sysI = sysI; a.sysCap = sysCap;
        int *dAct0, *dAct1;
        CUDA_CHECK(cudaMalloc(&a.fpool, f * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&a.ipool, i * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&a.bpool, b));
        CUDA_CHECK(cudaMalloc(&a.outLists, std::max<size_t>(o, 1) * sizeof(ListT)));
        CUDA_CHECK(cudaMalloc(&a.outs, n * sizeof(JobOut)));
        CUDA_CHECK(cudaMalloc(&a.st, n * sizeof(PairState)));
        CUDA_CHECK(cudaMalloc(&a.tasks, (size_t)kNumCls * taskCap * sizeof(FwTask)));
        CUDA_CHECK(cudaMalloc(&dAct0, n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dAct1, n * sizeof(int)));
        a.tpool = nullptr;
        if (P.trace) CUDA_CHECK(cudaMalloc(&a.tpool, (size_t)n * P.traceWordsPerPair * sizeof(uint32_t)));
        a.jobs = upload(jobs);
        CUDA_CHECK(cudaMemset(ctl, 0, sizeof(BatchCtl)));
        timed(0, [&] { kBatchSetupSeed<<<std::min(persistentBlocks, (n * 32 + 127) / 128), 128>>>(a, n); });
        std::vector<int> act(n);
        for (int k = 0; k < n; ++k) act[k] = k;
        CUDA_CHECK(cudaMemcpy(dAct0, act.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        int nActive = kp.seedNumber > 0 ? n : 0;
        int* cur = dAct0;
        int* nxt = dAct1;
        while (nActive > 0) {
            a.active = cur; a.nActive = nActive; a.nextActive = nxt;
            BatchCtl zero = {};
            zero.setupCounter = n; zero.finalCounter = 0;
            CUDA_CHECK(cudaMemcpy(ctl, &zero, sizeof(BatchCtl), cudaMemcpyHostToDevice));
            const int warpBlocks = (nActive * 32 + 127) / 128;
            timed(1, [&] { kBatchPrepare<<<warpBlocks, 128>>>(a); });
            BatchCtl h;
            CUDA_CHECK(cudaMemcpy(&h, ctl, sizeof(BatchCtl), cudaMemcpyDeviceToHost));
            auto sysLaunch = [&](int cls, auto kern) {
                const int cnt = h.classCount[cls];
                if (cnt == 0) return;
                const int perWarp = 32 / clsGroup(cls);
                const int warps = (cnt + perWarp - 1) / perWarp;
                timed(2, [&] { kern<<<(warps * 32 + 127) / 128, 128>>>(a, cls); });
            };
            sysLaunch(kClsSys4K2, kBatchFwSys<4, 2>);
            sysLaunch(kClsSys4K4, kBatchFwSys<4, 4>);
            sysLaunch(kClsSys4K8, kBatchFwSys<4, 8>);
            sysLaunch(kClsSys8K8, kBatchFwSys<8, 8>);
            sysLaunch(kClsSys16K8, kBatchFwSys<16, 8>);
            for (int cls : {kClsWarp, kClsExact}) {
                const int cnt = h.classCount[cls];
                if (cnt) timed(cls == kClsExact ? 4 : 3, [&] { kBatchFwWarp<<<(cnt * 32 + 127) / 128, 128>>>(a, cls); });
            }
            timed(5, [&] { kBatchFinish<<<warpBlocks, 128>>>(a); });
            if (getenv("LOLGPU_ROUNDS")) {
                std::fprintf(stderr, "round active %d tasks:", nActive);
                for (int q = 0; q < kNumCls; ++q) std::fprintf(stderr, " %d", h.classCount[q]);
                std::fprintf(stderr, " pool %.1fM\n", h.poolUsed / 1e6);
            }
            CUDA_CHECK(cudaMemcpy(&h, ctl, sizeof(BatchCtl), cudaMemcpyDeviceToHost));
            nActive = h.nextActive;
            std::swap(cur, nxt);
        }
        CUDA_CHECK(cudaMemset(&ctl->finalCounter, 0, sizeof(int)));
        timed(6, [&] { kBatchFinal<<<std::min(persistentBlocks, (n * 32 + 127) / 128), 128>>>(a, n); });
        // ---- results
        std::vector<JobOut> hout(n);
        std::vector<ListT> hl(o);
        CUDA_CHECK(cudaMemcpy(hout.data(), a.outs, n * sizeof(JobOut), cudaMemcpyDeviceToHost));
        if (o) CUDA_CHECK(cudaMemcpy(hl.data(), a.outLists, o * sizeof(ListT), cudaMemcpyDeviceToHost));
        std::vector<uint32_t> htr;
        if (P.trace) {
            htr.resize((size_t)n * P.traceWordsPerPair);
            CUDA_CHECK(cudaMemcpy(htr.data(), a.tpool, htr.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
        for (int k = 0; k < n; ++k) {
            LolGpuRaw& r = results[order[pos - n + k]];
            const JobOut& jo = hout[k];
            r.qqLolSum = jo.qqLol; r.qqDiSum = jo.qqDi; r.maxLolScore = jo.maxLol; r.maxAA3Di = jo.maxAA3Di; r.preScore = jo.preScore;
        r.screen = jo.screen; r.screened = jo.screened;
            r.normSelf = jo.normSelf; r.anchorLength = jo.A; r.bestSlot = jo.best;
            r.fwbwCalls = jo.fwbwCalls; r.fwbwFlagged = jo.fwbwFlagged; r.fwbwFlags = jo.fwbwFlags;
            const ListT* l = hl.data() + jobs[k].outOff;
            r.aq.assign(l, l + jo.A);
            r.at.assign(l + jo.A, l + 2 * jo.A);
            if (P.trace) {
                const int tl = jo.traceLen >= 0 ? jo.traceLen : -jo.traceLen;
                const uint32_t* t = htr.data() + jobs[k].trOff;
                r.trace.assign(t, t + std::min<size_t>(tl, P.traceWordsPerPair));
            }
        }
        cudaFree(a.fpool); cudaFree(a.ipool); cudaFree(a.bpool); cudaFree(a.outLists); cudaFree(a.outs);
        cudaFree(a.st); cudaFree(a.tasks); cudaFree(dAct0); cudaFree(dAct1); cudaFree((void*)a.jobs);
        if (a.tpool) cudaFree(a.tpool);
    }
    cudaFree(sysF); cudaFree(sysI); cudaFree(ctl);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return totalMs;
}
}  // namespace

namespace {
// Query self scores only (8 bytes per query), for runs without the distance cache: phaseSetup would
// otherwise recompute the O(Q^2) self score of the query for every pair (LOLGPU_SELF_CACHE=0: off).
void buildSelfCache(LolAlignGpu::Impl& m) {
    if (const char* e = getenv("LOLGPU_SELF_CACHE"))
        if (atoi(e) == 0) return;
    const size_t nQ = m.qset.hLength.size();
    CUDA_CHECK(cudaMalloc(&m.cSelf, std::max<size_t>(2 * nQ, 1) * sizeof(float)));
    const int nm = m.tables.m3Max - m.tables.m3Min + 1;
    distCacheKernel<<<1024, 128>>>(m.qset.view(), (int)nQ, nullptr, nullptr, 1, m.cSelf, m.dSeqTab, m.dSubAA, m.dM3,
                                   m.dS0, m.tables.subMin, m.tables.m3Min, nm);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    m.qset.self = m.cSelf;
}

// Per-structure distance matrices and query self scores (see distCacheKernel), if they take at most
// 35% of the free device memory; else the query self scores alone (distances on the fly).
// LOLGPU_DIST_CACHE=0: self scores only; 2: query matrices and self scores, target distances on the
// fly (no gain on AFDB: the on-the-fly query distances are hidden by the other warps, NOTES 47).
void buildCache(LolAlignGpu::Impl& m) {
    if (m.cacheTried) return;
    m.cacheTried = true;
    const int mode = getenv("LOLGPU_DIST_CACHE") ? atoi(getenv("LOLGPU_DIST_CACHE")) : 1;
    if (mode == 0) { buildSelfCache(m); return; }
    auto offsets = [](const std::vector<int>& len, std::vector<long long>& off) {
        off.resize(len.size());
        long long t = 0;
        for (size_t k = 0; k < len.size(); ++k) { off[k] = t; t += (long long)len[k] * len[k]; }
        return t;
    };
    std::vector<long long> offQ, offT;
    const long long nQ = offsets(m.qset.hLength, offQ);
    const long long nT = offsets(m.tset.hLength, offT);
    const size_t bytes = 4 * (size_t)(nQ + nT) + 8 * (offQ.size() + offT.size()) + 8 * offQ.size();
    const size_t bytesQ = 4 * (size_t)nQ + 16 * offQ.size();
    size_t freeB = 0, totalB = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
    const int nm = m.tables.m3Max - m.tables.m3Min + 1;
    const int blocks = 1024;
    if (mode != 2 && (double)bytes > 0.35 * (double)freeB) {
        std::fprintf(stderr, "distance cache off (needs %.2f GB)\n", bytes / 1e9);
        buildSelfCache(m);
        return;
    }
    if (mode == 2) {
        if ((double)bytesQ > 0.35 * (double)freeB) {
            std::fprintf(stderr, "query distance cache off (needs %.2f GB)\n", bytesQ / 1e9);
            buildSelfCache(m);
            return;
        }
        std::fprintf(stderr, "distance cache: queries only (%.2f GB; all: %.2f GB)\n", bytesQ / 1e9, bytes / 1e9);
        CUDA_CHECK(cudaMalloc(&m.cDistQ, std::max<long long>(nQ, 1) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m.cSelf, std::max<size_t>(2 * offQ.size(), 1) * sizeof(float)));
        m.cOffQ = upload(offQ);
        distCacheKernel<<<blocks, 128>>>(m.qset.view(), (int)offQ.size(), m.cOffQ, m.cDistQ, 1, m.cSelf, m.dSeqTab,
                                         m.dSubAA, m.dM3, m.dS0, m.tables.subMin, m.tables.m3Min, nm);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        m.qset.dist = m.cDistQ; m.qset.doff = m.cOffQ; m.qset.self = m.cSelf;
        m.tset.dist = nullptr; m.tset.doff = nullptr; m.tset.self = nullptr;
        return;
    }
    CUDA_CHECK(cudaMalloc(&m.cDistQ, std::max<long long>(nQ, 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m.cDistT, std::max<long long>(nT, 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m.cSelf, std::max<size_t>(2 * offQ.size(), 1) * sizeof(float)));
    m.cOffQ = upload(offQ);
    m.cOffT = upload(offT);
    distCacheKernel<<<blocks, 128>>>(m.qset.view(), (int)offQ.size(), m.cOffQ, m.cDistQ, 1, m.cSelf, m.dSeqTab,
                                     m.dSubAA, m.dM3, m.dS0, m.tables.subMin, m.tables.m3Min, nm);
    CUDA_CHECK(cudaGetLastError());
    distCacheKernel<<<blocks, 128>>>(m.tset.view(), (int)offT.size(), m.cOffT, m.cDistT, 0, nullptr, m.dSeqTab,
                                     m.dSubAA, m.dM3, m.dS0, m.tables.subMin, m.tables.m3Min, nm);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    m.qset.dist = m.cDistQ; m.qset.doff = m.cOffQ; m.qset.self = m.cSelf;
    m.tset.dist = m.cDistT; m.tset.doff = m.cOffT; m.tset.self = nullptr;
}
}  // namespace

// ------------------------------------------------------------------ megakernel launch, in stages
// prepare: host only (job order, scratch regions, dependencies); launch: uploads and the kernel
// (asynchronous); finish: waits and downloads; results: assembles the outputs on the host. A caller
// can prepare the next batch and assemble / write the previous one while a kernel runs.
struct LolAlignGpu::Pending {
    size_t n = 0;
    bool ring = false;  // static scratch ring with dependency lists instead of the allocator
    bool bestFit = false;  // best-fit scratch allocator (LOLGPU_SCRATCH=bestfit)
    bool fastSplit = false;  // dedicated lolalignFastKernel + lolalignFallbackKernel
    std::vector<int> order;
    std::vector<JobDesc> jobs;
    std::vector<int> depOff, depList;
    size_t o = 0;
    KParams kp;
    uint32_t* tpool = nullptr;
    ListT* olist = nullptr;
    int *counter = nullptr, *done = nullptr, *dDepOff = nullptr, *dDepList = nullptr;
    int *dFlagged = nullptr, *dFlaggedCount = nullptr;
    JobOut* outs = nullptr;
    JobDesc* djobs = nullptr;
    cudaEvent_t eUp = nullptr, e0 = nullptr, e1 = nullptr;
    std::vector<JobOut> hout;
    std::vector<ListT> hl;
    const ListT* hlp = nullptr;  // output lists on the host: hl, or the pinned buffer
    std::shared_ptr<PinnedLists> pin;
    std::pair<void*, size_t> pinBuf{nullptr, 0};
    std::vector<uint32_t> htr;
    // per-batch structures (prepare with structure sets): lengths (host), the sets until launch()
    // uploads them, the device copies (freed by finish()) and the batch's query self scores
    bool batchSets = false;
    std::vector<int> qLen, tLen;
    const LolStructures* hq = nullptr;
    const LolStructures* ht = nullptr;
    LolAlignGpu::Impl::DevSetBuf dq, dt;
    float* dSelf = nullptr;
    Pending() = default;
    Pending(const Pending&) = delete;
    Pending& operator=(const Pending&) = delete;
    ~Pending() { if (pinBuf.first) pin->put(pinBuf); }
};

namespace {
struct Sz { size_t f, i, b, o; };
// scratch of one pair (must match makeCtx)
struct ScratchSizes {
    int nSA, nSlots;
    bool cached;
    bool tightRows = false, aliasProb = false, bf16 = false;  // see KParams (bf16: fwdBf16)
    Sz operator()(int Q, int T) const {
        const int L = std::max(Q, T);
        const int nChMax = (T + 32 * kMegaMaxK - 1) / (32 * kMegaMaxK);
        const size_t CpMax = (size_t)scratchRow(T, nChMax, tightRows);
#if LOLCUDA_IDX32_GUARD
        // with LOL_A100_TUNING (device code), the FwBw (fwbw_device.cuh) and LolScore / ProbSink index
        // with 32-bit ints. The host pass cannot see the device setting: CMake defines LOLCUDA_IDX32_GUARD
        // when the build can contain tuned code (sm_80 target or LOL_A100_TUNING=1 forced). Forward buffer
        // Q * CpMax (>= Q * T, LoL / posterior matrix, and >= Q * 32 * nChMax, segment scales) < 2^31
        if ((size_t)Q * CpMax >= ((size_t)1 << 31) || (size_t)Q * T >= ((size_t)1 << 31))
            throw std::runtime_error("pair too large for 32-bit scratch indices of the A100 build (Q = " + std::to_string(Q) +
                                     ", T = " + std::to_string(T) + "): Q * T and Q * padded T must be < 2^31");
#endif
        Sz s;
        s.f = (aliasProb ? 1 : 2) * (size_t)Q * T + (cached ? 0 : (size_t)Q * Q + (size_t)T * T) + 2 * (L + 8) + 4 * (Q + 8) + nSA + 8 +
              kCandPerRow * Q + 8 + std::min(Q, T) + 8 +
              6 * (3 * Q + 4) + 8 + 3 * (size_t)Q * ((T + 15) / 16) + 8 + fwdFloats(Q, T, (int)CpMax, nChMax, bf16 && tightRows) + 4 +
              4 * (size_t)Q * std::max(nChMax, 1);
        s.i = (size_t)Q * 32 * std::max(nChMax, 1) + 2 * (Q + 8) + 2 * Q + 8 + 4 * (std::min(Q, T) + 2) + (Q + 8) + 2 * (L + 8) + nSA + 8 +
              2 * (nSlots + 8) + (Q + 8) + kCandPerRow * Q + 8 + std::min(Q, T) + 8;
        s.b = (size_t)nSlots * (Q + T);
        s.o = 2 * (size_t)std::min(Q, T);  // anchor lists: A <= min(Q, T) (phaseFinal clamps A)
        s.f = align256(s.f); s.i = align256(s.i); s.b = align256(s.b);
        s.o = (s.o + 7) & ~(size_t)7;  // output lists (per-batch buffer, not the pool): 16-byte aligned
        return s;
    }
};

// LPT order (largest Q * T first)
std::vector<int> lptOrder(const std::vector<int>& QL, const std::vector<int>& TL, const std::vector<LolGpuPair>& pairs) {
    std::vector<int> order(pairs.size());
    for (size_t k = 0; k < order.size(); ++k) order[k] = (int)k;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const long long ca = (long long)QL[pairs[a].q] * TL[pairs[a].t];
        const long long cb = (long long)QL[pairs[b].q] * TL[pairs[b].t];
        return ca > cb;
    });
    return order;
}

KParams makeKParams(const LolAlignGpu::Impl& m) {
    const LolGpuParams& P = m.params;
    const int nSA = P.candidateSeeds;
    const int nSlots = std::max(nSA, 2 * P.refineSeeds);
    KParams kp;
    kp.multiDomain = P.multiDomain; kp.numStartAnchors = nSA; kp.seedNumber = P.refineSeeds; kp.nSlots = nSlots;
    kp.subMin = m.tables.subMin; kp.m3Min = m.tables.m3Min; kp.nm = m.tables.m3Max - m.tables.m3Min + 1;
    kp.nS0 = (int)m.tables.s0.size();
    kp.s0Exp = (getenv("LOLGPU_S0_TABLE") && atoi(getenv("LOLGPU_S0_TABLE")) == 0) ? nullptr : m.dS0Exp;  // env: experiments
    kp.s0Raw = (getenv("LOLGPU_ADV_TABLE") && atoi(getenv("LOLGPU_ADV_TABLE")) == 0) ? nullptr : m.dS0Exp + kResCls * kResCls;
    kp.exactWarp = !(getenv("LOLGPU_EXACT_WARP") && atoi(getenv("LOLGPU_EXACT_WARP")) == 0);  // env: experiments
    kp.trace = P.trace; kp.traceCap = (int)P.traceWordsPerPair;
    kp.maxSeqTab = m.seqTabLen;
    kp.fwdBf16 = 0;  // set by prepare() (megakernel, fast mode)
    kp.fwbwMode = P.fwbwMode == LolGpuParams::FwBwMode::Exact ? 0
                : P.fwbwMode == LolGpuParams::FwBwMode::Fast  ? 1
                : P.fwbwMode == LolGpuParams::FwBwMode::Serial ? 2 : 3;
    kp.exSeed = cpuexactConsts(kStartGo, kStartGe, kStartT);
    kp.forceWarp = getenv("LOL_FORCE_WARP") ? 1 : 0;
    // turbo: single-domain greedy-then-bulk with an iteration cap; multi-domain (full-length proteins,
    // extension stage) per-rectangle threshold without a cap (docs/NOTES.md 26)
    const bool turboMd = P.turbo && P.multiDomain != 0;
    kp.selMode = getenv("LOLGPU_SEL_MODE") ? atoi(getenv("LOLGPU_SEL_MODE")) : (P.turbo ? (turboMd ? 1 : 2) : 0);  // env: experiments
    kp.selMargin = getenv("LOLGPU_SEL_MARGIN") ? (float)atof(getenv("LOLGPU_SEL_MARGIN")) : 0.1f;
    kp.selAbs = getenv("LOLGPU_SEL_ABS") ? (float)atof(getenv("LOLGPU_SEL_ABS")) : (P.turbo ? P.turboBulk : 0.0f);
    kp.selStart = getenv("LOLGPU_SEL_START") ? (float)atof(getenv("LOLGPU_SEL_START")) : 0.9f;
    kp.selStep = getenv("LOLGPU_SEL_STEP") ? (float)atof(getenv("LOLGPU_SEL_STEP")) : 0.1f;
    kp.selSwitch = getenv("LOLGPU_SEL_SWITCH") ? atoi(getenv("LOLGPU_SEL_SWITCH")) : (P.turbo && !turboMd ? P.turboGreedy : 0);
    kp.rankFix = getenv("LOLGPU_RANK_FIX") ? atoi(getenv("LOLGPU_RANK_FIX")) : (P.turbo ? 1 : 0);
    kp.bRounds = getenv("LOLGPU_B_ROUNDS") ? atoi(getenv("LOLGPU_B_ROUNDS")) : 0;  // experiments
    kp.bPolish = getenv("LOLGPU_B_POLISH") ? atoi(getenv("LOLGPU_B_POLISH")) : 2;
    kp.tCut = getenv("LOLGPU_TCUT") ? (float)atof(getenv("LOLGPU_TCUT")) : 0.0f;  // experiments
    kp.bTheta = getenv("LOLGPU_B_THETA") ? (float)atof(getenv("LOLGPU_B_THETA")) : 1.0f;
    kp.bSmooth = getenv("LOLGPU_B_SMOOTH") ? atoi(getenv("LOLGPU_B_SMOOTH")) : 0;
    kp.bGrow = getenv("LOLGPU_B_GROW") ? atoi(getenv("LOLGPU_B_GROW")) : 0;
    kp.bDiag = getenv("LOLGPU_B_DIAG") ? atoi(getenv("LOLGPU_B_DIAG")) : 0;
    kp.bPmin = getenv("LOLGPU_B_PMIN") ? (float)atof(getenv("LOLGPU_B_PMIN")) : 0.5f;
    kp.seedSkip = getenv("LOLGPU_SEED_SKIP") ? (float)atof(getenv("LOLGPU_SEED_SKIP")) : 2.0f;  // experiments
    kp.maxIter = getenv("LOLGPU_MAX_ITER") ? atoi(getenv("LOLGPU_MAX_ITER")) : (P.turbo && !turboMd ? P.turboMaxIter : 1000);
    kp.glue = getenv("LOLGPU_GLUE") ? atoi(getenv("LOLGPU_GLUE")) : (P.turbo ? 1 : 0);
    kp.preScoreMin = getenv("LOLGPU_PRESCORE") ? (float)atof(getenv("LOLGPU_PRESCORE")) : P.preScoreMin;  // env: experiments
    kp.gradedMin = getenv("LOLGPU_GRADED") ? (float)atof(getenv("LOLGPU_GRADED")) : P.gradedMin;
    kp.screenMin = getenv("LOLGPU_SCREEN") ? (float)atof(getenv("LOLGPU_SCREEN")) : P.preScreenMin;
    kp.screenCalc = (kp.screenMin > -INFINITY || (getenv("LOLGPU_SCREEN_OUT") && atoi(getenv("LOLGPU_SCREEN_OUT")))) ? 1 : 0;
    kp.flyDist = 0;  // set by prepare() (megakernel) when there is no distance cache
    kp.tightRows = 0; kp.aliasProb = 0;  // set by prepare() (megakernel)
    kp.runWalk = getenv("LOLGPU_RUN_WALK") ? atoi(getenv("LOLGPU_RUN_WALK")) : 1;     // experiments: 0 = old walk
    kp.parSelect = getenv("LOLGPU_PAR_SELECT") ? atoi(getenv("LOLGPU_PAR_SELECT")) : 1;
    kp.fastFallbackOnly = (getenv("LOLGPU_FAST_FALLBACK_ONLY") && atoi(getenv("LOLGPU_FAST_FALLBACK_ONLY")) != 0) ? 1 : 0;
    if (P.fwbwMode != LolGpuParams::FwBwMode::Fast && P.fwbwMode != LolGpuParams::FwBwMode::Hybrid) {
        kp.selMode = 0; kp.selMargin = 0.1f; kp.seedSkip = 2.0f; kp.maxIter = 1000; kp.glue = 0;  // exact modes follow the CPU
        kp.bRounds = 0; kp.selSwitch = 0; kp.rankFix = 0; kp.tCut = 0.0f; kp.preScoreMin = -INFINITY;
        kp.gradedMin = -INFINITY;
        kp.screenMin = -INFINITY;
    }
    kp.exLol = cpuexactConsts(kLolGo, kLolGe, kLolT);

    return kp;
}
}  // namespace

namespace {
// prepare(): per-batch structure sets when bq / bt are given (pairs index into them)
std::shared_ptr<LolAlignGpu::Pending> prepareMega(LolAlignGpu::Impl& m, const std::vector<LolGpuPair>& pairs,
                                                  const LolStructures* bq, const LolStructures* bt) {
    using Pending = LolAlignGpu::Pending;
    const LolGpuParams& P = m.params;
    if (P.pipeline != LolGpuParams::Pipeline::Mega) throw std::runtime_error("prepare/launch: megakernel pipeline only");
    const int nSA = P.candidateSeeds;
    const int nSlots = std::max(nSA, 2 * P.refineSeeds);
    // per-batch structure sets: no distance cache (distances on the fly), lengths from the sets
    const bool batchSets = bq != nullptr;
    auto pd = std::make_shared<Pending>();
    if (batchSets) {
        if (std::max(bq->maxLen, bt->maxLen) >= m.seqTabLen)
            throw std::runtime_error("seqDist table shorter than the longest structure");
        pd->batchSets = true; pd->hq = bq; pd->ht = bt;
        pd->qLen = bq->length; pd->tLen = bt->length;
    } else {
        buildCache(m);  // CUDA work only on the first call (later calls may run on another host thread)
    }
    const std::vector<int>& QL = batchSets ? pd->qLen : m.qset.hLength;
    const std::vector<int>& TL = batchSets ? pd->tLen : m.tset.hLength;
    // without the per-structure cache, distances are computed on the fly (LOLGPU_FLY_DIST=0: per-pair
    // scratch matrices): Q^2 + T^2 floats less scratch per pair, i.e. more pairs in flight on long proteins
    const bool cached = !batchSets && m.qset.dist != nullptr;
    const bool fly = !cached && !(getenv("LOLGPU_FLY_DIST") && atoi(getenv("LOLGPU_FLY_DIST")) == 0);
    const KParams kpre = makeKParams(m);
    const bool aliasProb = (kpre.fwbwMode == 1 || kpre.fwbwMode == 3) && kpre.bRounds == 0;
    // bf16 forward mantissas: --turbo by default (fwdBf16 -1), LOLGPU_BF16=0/1 overrides (fast mode only)
    int bf16Opt = P.fwdBf16 < 0 ? (P.turbo ? 1 : 0) : P.fwdBf16;
    if (const char* e = getenv("LOLGPU_BF16")) bf16Opt = atoi(e);
    const bool bf16 = bf16Opt != 0 && kpre.fwbwMode == 1;
    // Dedicated slim fast/turbo kernel (zero IEEE ABI calls, chunk-scaled multi-chunk FwBw, 1-kink LoL update).
    // LOLGPU_FAST_SPLIT=0 runs the legacy monolithic lolalignKernel for paired A/B testing.
    bool fastSplit = kpre.fwbwMode == 1 && !P.trace && kpre.bRounds == 0 && !kpre.screenCalc &&
                     kpre.s0Exp != nullptr && kpre.s0Raw != nullptr && kMegaMaxK == 2 &&
                     !(getenv("LOLGPU_FAST_SPLIT") && atoi(getenv("LOLGPU_FAST_SPLIT")) == 0);
    if (fastSplit) {
        for (const LolGpuPair& pr : pairs) {
            const int Q = QL[pr.q], T = TL[pr.t];
            const int nChMax = std::max(1, (T + 32 * kMegaMaxK - 1) / (32 * kMegaMaxK));
            const size_t CpMax = (size_t)scratchRow(T, nChMax, true);
            if ((size_t)Q * CpMax >= ((size_t)1 << 31) || (size_t)Q * T >= ((size_t)1 << 31)) {
                fastSplit = false;
                break;
            }
        }
    }
    const ScratchSizes sizes{nSA, nSlots, cached || fly, true, aliasProb, bf16};
    if (m.poolBytes == 0) {
        size_t pool = P.memBudget;
        if (pool == 0) {
            // The free memory minus the per-batch device buffers (job descriptors and results; the
            // output lists are in pinned host memory, hostOutLists) of two batches in flight (the next
            // one is launched while the current one runs) with headroom for larger later batches, and a
            // margin; at most 92% of the free memory (was a fixed 60%: on long proteins the pool limits
            // the pairs in flight, docs/NOTES.md 42, 46). LOLGPU_POOL_FRAC / LOLGPU_POOL_MARGIN_MB: experiments.
            size_t perBatch = 0;
            for (const LolGpuPair& pr : pairs)
                perBatch += (hostOutLists() ? 0 : sizeof(ListT) * sizes(QL[pr.q], TL[pr.t]).o) +
                            sizeof(JobOut) + 2 * sizeof(JobDesc) + 64;
            if (batchSets)  // the batch's structures: x, y, z, aa, 3Di per residue, offset + length (+ self);
                            // later batches may carry more (up to P.batchSetBytes)
                perBatch += std::max<size_t>(14 * (bq->x.size() + bt->x.size()) + 20 * bq->size() + 12 * bt->size(),
                                             P.batchSetBytes);
            size_t freeB = 0, totalB = 0;
            CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
            const double frac = getenv("LOLGPU_POOL_FRAC") ? atof(getenv("LOLGPU_POOL_FRAC")) : 0.92;
            const double margin = (getenv("LOLGPU_POOL_MARGIN_MB") ? atof(getenv("LOLGPU_POOL_MARGIN_MB")) : 512.0) * (1 << 20);
            const double avail = (double)freeB - 2.5 * (double)perBatch - margin;
            pool = (size_t)std::min(frac * (double)freeB, std::max(avail, 0.2 * (double)freeB)) & ~(size_t)1023;
        }
        m.poolBytes = pool;
    }
    // Scratch scheme: the static ring unless the pool limits concurrency (long proteins: a large share of
    // the work in pairs of which fewer fit into the pool than warps are resident), where best fit packs
    // the scarce pool (docs/NOTES.md 29, 35). The ring has no allocation gate: q200 turbo -1.9% on the
    // A100, -0.6% on the RTX 5070 Ti against the size classes (docs/NOTES.md 55).
    bool ring;
    double share = 0, warps = 0;
    {
        int dev = 0, sms = 0, perSm = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        if (fastSplit)
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, bf16 ? lolalignFastKernel<__nv_bfloat16> : lolalignFastKernel<float>, 128, 0));
        else
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, bf16 ? lolalignKernel<__nv_bfloat16> : lolalignKernel<float>, 128, 0));
        warps = (double)std::max(1, perSm * sms * 4);
        double tot = 0, lim = 0;
        for (const LolGpuPair& pr : pairs) {
            const int Q = QL[pr.q], T = TL[pr.t];
            const Sz s = sizes(Q, T);
            tot += (double)Q * T;
            if ((double)m.poolBytes / (double)(4 * (s.f + s.i) + s.b) < warps) lim += (double)Q * T;
        }
        share = tot > 0 ? lim / tot : 0.0;
        // best fit as soon as a noticeable share of the work is memory-limited (with the larger pool of
        // NOTES 46 AFDB is at ~20%, SCOPe at < 1%); LOLGPU_BESTFIT_SHARE: experiments
        ring = share > (getenv("LOLGPU_BESTFIT_SHARE") ? atof(getenv("LOLGPU_BESTFIT_SHARE")) : 0.05);
        if (const char* e = getenv("LOLGPU_RING")) ring = atoi(e) != 0;  // experiments (1: best fit)
    }
    // Scratch-limited batches use the best-fit allocator (exact-size blocks, freed after each pair): the
    // ring's waits on the earlier pairs whose region a pair reuses keep it below the pool's capacity
    // (AFDB subset: 11.6 -> 18.3 resident warps per SM, +34%). With many short pairs its global lock and
    // in-order allocation cost more than the size classes (SCOPe sample: 68k vs 94k pairs/s).
    // LOLGPU_SCRATCH=ring|classes|bestfit overrides the choice (experiments).
    bool bestFit = ring;
    ring = !bestFit;
    if (const char* e = getenv("LOLGPU_SCRATCH")) {
        bestFit = !std::strcmp(e, "bestfit");
        ring = !std::strcmp(e, "ring");
    }
    if (bestFit) ring = false;
    if (getenv("LOLGPU_POOL_STATS"))
        std::fprintf(stderr, "\npool %.2f GB, %d resident warps: %.1f%% of the Q*T work in pairs of which fewer fit -> %s\n",
                     m.poolBytes / 1e9, (int)warps, 100 * share, bestFit ? "best fit" : ring ? "ring" : "size classes");
    if (!ring && !bestFit && m.clsBytes.empty()) {
        for (int c = 0;; ++c) {
            const long long b = ((long long)std::ceil(16384.0 * std::pow(2.0, c / 4.0)) + 1023) & ~1023LL;
            if (b >= (long long)m.poolBytes) break;
            m.clsBytes.push_back(b);
        }
        m.clsBytes.push_back((long long)m.poolBytes & ~1023LL);
    }
    pd->ring = ring;
    pd->bestFit = bestFit;
    pd->fastSplit = fastSplit;
    pd->kp = makeKParams(m);
    pd->kp.flyDist = fly ? 1 : 0;
    pd->kp.tightRows = 1;
    pd->kp.aliasProb = aliasProb ? 1 : 0;
    pd->kp.fwdBf16 = bf16 ? 1 : 0;
    pd->order = lptOrder(QL, TL, pairs);
    if (!ring && !bestFit) {  // the allocator needs non-increasing classes in job order (LPT within a class)
        std::vector<int> cls(pairs.size());
        for (size_t k = 0; k < pairs.size(); ++k) {
            const Sz s = sizes(QL[pairs[k].q], TL[pairs[k].t]);
            const long long bytes = (long long)(((4 * (s.f + s.i) + s.b) + 1023) & ~(size_t)1023);
            cls[k] = (int)(std::lower_bound(m.clsBytes.begin(), m.clsBytes.end(), bytes) - m.clsBytes.begin());
        }
        std::stable_sort(pd->order.begin(), pd->order.end(), [&](int a, int b) { return cls[a] > cls[b]; });
    }
    const std::vector<int>& order = pd->order;
    // Scratch: one byte ring of P.memBudget; jobs get regions in processing (LPT) order. depList[j]
    // holds the earlier jobs whose regions job j overwrites; the kernel waits for exactly those.
    const size_t n = order.size();
    std::vector<JobDesc> jobs(n);
    std::vector<int> depOff(n + 1, 0), depList;
    size_t o = 0, cursor = 0;
    const size_t pool = m.poolBytes;
    std::map<size_t, std::pair<size_t, int>> live;  // start -> (end, job)
    for (size_t k = 0; k < n; ++k) {
        const LolGpuPair& pr = pairs[order[k]];
        const int Q = QL[pr.q], T = TL[pr.t];
        if (Q > 65536 || T > 65536) throw std::runtime_error("protein longer than 65,536 residues");
        const Sz s = sizes(Q, T);
        const size_t bytes = ((4 * (s.f + s.i) + s.b) + 1023) & ~(size_t)1023;
        if (bytes > pool) throw std::runtime_error("memBudget too small for a pair of lengths " + std::to_string(Q) +
                                                   " x " + std::to_string(T));
        JobDesc& jd = jobs[k];
        if (!ring) {
            jd.q = pr.q; jd.t = pr.t; jd.Q = Q; jd.T = T; jd.sal = pr.sal;
            jd.cls = bestFit ? (int)(bytes >> 10)  // best fit: block size in KB
                             : (int)(std::lower_bound(m.clsBytes.begin(), m.clsBytes.end(), (long long)bytes) - m.clsBytes.begin());
            jd.fOff = 0;
            jd.iOff = (long long)s.f;
            jd.bOff = (long long)(4 * (s.f + s.i));
            jd.trOff = (long long)(k * (P.trace ? P.traceWordsPerPair : 0));
            jd.outOff = (long long)o;
            o += s.o;
            continue;
        }
        if (cursor + bytes > pool) cursor = 0;
        const size_t lo = cursor, hi = cursor + bytes;
        auto it = live.lower_bound(lo);
        if (it != live.begin()) {
            auto pv = std::prev(it);
            if (pv->second.first > lo) it = pv;
        }
        // every live region overlapping [lo, hi) is a dependency; parts of it outside [lo, hi) stay live
        // (owned by the same job), otherwise a later job landing there would not wait for it
        std::vector<std::pair<size_t, std::pair<size_t, int>>> keep;
        while (it != live.end() && it->first < hi) {
            const size_t s0 = it->first, e0 = it->second.first;
            const int owner = it->second.second;
            depList.push_back(owner);
            if (s0 < lo) keep.push_back({s0, {lo, owner}});
            if (e0 > hi) keep.push_back({hi, {e0, owner}});
            it = live.erase(it);
        }
        for (const auto& kv : keep) live[kv.first] = kv.second;
        live[lo] = {hi, (int)k};
        depOff[k + 1] = (int)depList.size();
        jd.q = pr.q; jd.t = pr.t; jd.Q = Q; jd.T = T; jd.sal = pr.sal; jd.cls = 0;
        jd.fOff = (long long)(lo / 4);
        jd.iOff = (long long)((lo + 4 * s.f) / 4);
        jd.bOff = (long long)(lo + 4 * (s.f + s.i));
        jd.trOff = (long long)(k * (P.trace ? P.traceWordsPerPair : 0));
        jd.outOff = (long long)o;
        o += s.o;
        cursor = hi;
    }
    pd->n = n;
    pd->jobs = std::move(jobs);
    pd->depOff = std::move(depOff);
    pd->depList = std::move(depList);
    pd->o = o;
    return pd;
}
}  // namespace

std::shared_ptr<LolAlignGpu::Pending> LolAlignGpu::prepare(const std::vector<LolGpuPair>& pairs) {
    return prepareMega(*impl_, pairs, nullptr, nullptr);
}
std::shared_ptr<LolAlignGpu::Pending> LolAlignGpu::prepare(const std::vector<LolGpuPair>& pairs, const LolStructures& qs,
                                                           const LolStructures& ts) {
    return prepareMega(*impl_, pairs, &qs, &ts);
}

void LolAlignGpu::launch(const std::shared_ptr<Pending>& pd) {
    Impl& m = *impl_;
    const LolGpuParams& P = m.params;
    const size_t n = pd->n;
    if (n == 0) return;
    {
        if (m.sCompute == nullptr) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&m.sCompute, cudaStreamNonBlocking));
            CUDA_CHECK(cudaStreamCreateWithFlags(&m.sUp, cudaStreamNonBlocking));
            CUDA_CHECK(cudaStreamCreateWithFlags(&m.sCopy, cudaStreamNonBlocking));
        }
        const cudaStream_t sc = m.sCompute, su = m.sUp;
        if (m.poolMem == nullptr) CUDA_CHECK(cudaMalloc(&m.poolMem, m.poolBytes));
        if ((pd->bestFit || pd->fastSplit) && m.dBfOff == nullptr) {
            CUDA_CHECK(cudaMalloc(&m.dBfOff, kBfCap * sizeof(long long)));
            CUDA_CHECK(cudaMalloc(&m.dBfSize, kBfCap * sizeof(long long)));
            CUDA_CHECK(cudaMalloc(&m.dBfState, 3 * sizeof(int)));
        }
        if (!pd->ring && !pd->bestFit && m.dClsBytes == nullptr) {
            const int nc = (int)m.clsBytes.size();
            std::vector<long long> bufOff(nc);
            long long tot = 0;
            for (int c = 0; c < nc; ++c) { bufOff[c] = tot; tot += (long long)(m.poolBytes / m.clsBytes[c]) + 1; }
            m.dClsBytes = upload(m.clsBytes);
            m.dBufOff = upload(bufOff);
            CUDA_CHECK(cudaMalloc(&m.dAllocLock, nc * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&m.dAllocCnt, nc * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&m.dAllocBuf, (size_t)tot * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&m.dBump, sizeof(unsigned long long)));
        }
        // per-batch buffers and inputs on the upload stream (independent of the running kernel)
        if (pd->batchSets) {  // the batch's structures (pageable copies: staged before the call returns)
            auto up = [&](const auto& v, auto*& d) {
                using T = std::decay_t<decltype(v[0])>;
                CUDA_CHECK(cudaMallocAsync((void**)&d, std::max<size_t>(v.size(), 1) * sizeof(T), su));
                if (!v.empty()) CUDA_CHECK(cudaMemcpyAsync((void*)d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, su));
            };
            for (int w = 0; w < 2; ++w) {
                const LolStructures& h = w == 0 ? *pd->hq : *pd->ht;
                Impl::DevSetBuf& d = w == 0 ? pd->dq : pd->dt;
                up(h.offset, d.offset); up(h.length, d.length);
                up(h.x, d.x); up(h.y, d.y); up(h.z, d.z); up(h.aa, d.aa); up(h.ss, d.ss);
            }
            const int nq = (int)pd->hq->size();
            if (!(getenv("LOLGPU_SELF_CACHE") && atoi(getenv("LOLGPU_SELF_CACHE")) == 0) && nq > 0) {
                CUDA_CHECK(cudaMallocAsync((void**)&pd->dSelf, 2 * (size_t)nq * sizeof(float), su));
                distCacheKernel<<<std::min(1024, (nq + 3) / 4), 128, 0, su>>>(pd->dq.view(), nq, nullptr, nullptr, 1, pd->dSelf,
                                                                               m.dSeqTab, m.dSubAA, m.dM3, m.dS0, m.tables.subMin,
                                                                               m.tables.m3Min, m.tables.m3Max - m.tables.m3Min + 1);
                CUDA_CHECK(cudaGetLastError());
                pd->dq.self = pd->dSelf;
            }
            pd->hq = nullptr; pd->ht = nullptr;  // not needed any more
        }
        if (hostOutLists()) {
            pd->pin = m.pinned;
            pd->pinBuf = m.pinned->get(std::max<size_t>(pd->o, 1) * sizeof(ListT));
            CUDA_CHECK(cudaHostGetDevicePointer((void**)&pd->olist, pd->pinBuf.first, 0));
        } else {
            CUDA_CHECK(cudaMallocAsync((void**)&pd->olist, std::max<size_t>(pd->o, 1) * sizeof(ListT), su));
        }
        CUDA_CHECK(cudaMallocAsync((void**)&pd->outs, n * sizeof(JobOut), su));
        CUDA_CHECK(cudaMallocAsync((void**)&pd->counter, 2 * sizeof(int), su));  // job counter, allocator head
        CUDA_CHECK(cudaMallocAsync((void**)&pd->done, n * sizeof(int), su));
        CUDA_CHECK(cudaMallocAsync((void**)&pd->djobs, n * sizeof(JobDesc), su));
        CUDA_CHECK(cudaMallocAsync((void**)&pd->dDepOff, std::max<size_t>(pd->depOff.size(), 1) * sizeof(int), su));
        CUDA_CHECK(cudaMallocAsync((void**)&pd->dDepList, std::max<size_t>(pd->depList.size(), 1) * sizeof(int), su));
        if (pd->fastSplit) {
            CUDA_CHECK(cudaMallocAsync((void**)&pd->dFlagged, n * sizeof(int), su));
            CUDA_CHECK(cudaMallocAsync((void**)&pd->dFlaggedCount, 2 * sizeof(int), su));
            CUDA_CHECK(cudaMemsetAsync(pd->dFlaggedCount, 0, 2 * sizeof(int), su));
        }
        if (P.trace) CUDA_CHECK(cudaMallocAsync((void**)&pd->tpool, n * P.traceWordsPerPair * sizeof(uint32_t), su));
        CUDA_CHECK(cudaMemsetAsync(pd->counter, 0, 2 * sizeof(int), su));
        CUDA_CHECK(cudaMemsetAsync(pd->done, 0, n * sizeof(int), su));
        CUDA_CHECK(cudaMemcpyAsync(pd->djobs, pd->jobs.data(), n * sizeof(JobDesc), cudaMemcpyHostToDevice, su));
        if (!pd->depOff.empty())
            CUDA_CHECK(cudaMemcpyAsync(pd->dDepOff, pd->depOff.data(), pd->depOff.size() * sizeof(int), cudaMemcpyHostToDevice, su));
        if (!pd->depList.empty())
            CUDA_CHECK(cudaMemcpyAsync(pd->dDepList, pd->depList.data(), pd->depList.size() * sizeof(int), cudaMemcpyHostToDevice, su));
        CUDA_CHECK(cudaEventCreateWithFlags(&pd->eUp, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(pd->eUp, su));
        // compute stream: after the previous kernel, reset the allocator state, wait for the inputs
        Alloc al{};
        if (pd->bestFit) {
            al.pool = (unsigned long long)m.poolBytes; al.bestFit = 1;
            al.bfOff = m.dBfOff; al.bfSize = m.dBfSize; al.bfN = m.dBfState; al.bfLock = m.dBfState + 1;
            al.bfServe = m.dBfState + 2; al.bfCap = kBfCap;
            bfInitKernel<<<1, 1, 0, sc>>>(al);
            CUDA_CHECK(cudaGetLastError());
        } else if (!pd->ring) {
            const int nc = (int)m.clsBytes.size();
            CUDA_CHECK(cudaMemsetAsync(m.dAllocLock, 0, nc * sizeof(int), sc));
            CUDA_CHECK(cudaMemsetAsync(m.dAllocCnt, 0, nc * sizeof(int), sc));
            CUDA_CHECK(cudaMemsetAsync(m.dBump, 0, sizeof(unsigned long long), sc));
            al = Alloc{nc, m.dClsBytes, m.dBufOff, m.dAllocLock, m.dAllocCnt, m.dAllocBuf, m.dBump,
                       (unsigned long long)m.poolBytes, pd->counter + 1};
        }
        // debug: fill the scratch with garbage so reads of uninitialised scratch show up in short runs
        if (const char* e = getenv("LOLGPU_POISON")) CUDA_CHECK(cudaMemsetAsync(m.poolMem, atoi(e), m.poolBytes, sc));
        CUDA_CHECK(cudaStreamWaitEvent(sc, pd->eUp, 0));
        if (m.megaBlocks == 0) {
            const int threads = getenv("LOLGPU_THREADS") ? atoi(getenv("LOLGPU_THREADS")) : 128;  // experiments
            int dev = 0, sms = 0, perSm = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            // The kernel is limited by the memory system: give L1 everything except the shared memory
            // needed for full occupancy (the default carveout picks the largest shared configuration).
            // (both instantiations: float / bf16 forward mantissas; same resources)
            int full = 0, carve = 100;
            const void* kfns[2] = {(const void*)lolalignKernel<float>, (const void*)lolalignKernel<__nv_bfloat16>};
            CUDA_CHECK(cudaFuncSetAttribute(kfns[0], cudaFuncAttributePreferredSharedMemoryCarveout, 100));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&full, kfns[0], threads, 0));
            for (int cv : {0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90}) {
                CUDA_CHECK(cudaFuncSetAttribute(kfns[0], cudaFuncAttributePreferredSharedMemoryCarveout, cv));
                int pb = 0;
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&pb, kfns[0], threads, 0));
                if (pb >= full) { carve = cv; break; }
            }
            if (const char* e = getenv("LOLGPU_CARVEOUT")) carve = atoi(e);  // experiments
            perSm = 1 << 30;
            for (const void* kf : kfns) {
                int pb = 0;
                CUDA_CHECK(cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, carve));
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&pb, kf, threads, 0));
                perSm = std::min(perSm, pb);
            }
            if (const char* e = getenv("LOLGPU_BLOCKS_PER_SM")) perSm = std::min(perSm, atoi(e));  // experiments
            m.megaThreads = threads;
            m.megaBlocks = std::max(1, perSm) * sms;
        }
        if (pd->fastSplit && m.fastBlocks == 0) {
            const int threads = getenv("LOLGPU_THREADS") ? atoi(getenv("LOLGPU_THREADS")) : 128;  // experiments
            int dev = 0, sms = 0, perSm = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            int full = 0, carve = 100;
            const void* kfns[2] = {(const void*)lolalignFastKernel<float>, (const void*)lolalignFastKernel<__nv_bfloat16>};
            CUDA_CHECK(cudaFuncSetAttribute(kfns[0], cudaFuncAttributePreferredSharedMemoryCarveout, 100));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&full, kfns[0], threads, 0));
            for (int cv : {0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90}) {
                CUDA_CHECK(cudaFuncSetAttribute(kfns[0], cudaFuncAttributePreferredSharedMemoryCarveout, cv));
                int pb = 0;
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&pb, kfns[0], threads, 0));
                if (pb >= full) { carve = cv; break; }
            }
            if (const char* e = getenv("LOLGPU_CARVEOUT")) carve = atoi(e);  // experiments
            perSm = 1 << 30;
            for (const void* kf : kfns) {
                int pb = 0;
                CUDA_CHECK(cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, carve));
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&pb, kf, threads, 0));
                perSm = std::min(perSm, pb);
            }
            if (const char* e = getenv("LOLGPU_BLOCKS_PER_SM")) perSm = std::min(perSm, atoi(e));  // experiments
            m.fastThreads = threads;
            m.fastBlocks = std::max(1, perSm) * sms;
        }
        cudaEventCreate(&pd->e0); cudaEventCreate(&pd->e1);
        cudaEventRecord(pd->e0, sc);
        const DevSet vq = pd->batchSets ? pd->dq.view() : m.qset.view();
        const DevSet vt = pd->batchSets ? pd->dt.view() : m.tset.view();
        if (pd->fastSplit) {
            const int threads = m.fastThreads;
            const int blocks = (int)std::min<size_t>((n * 32 + threads - 1) / threads, (size_t)m.fastBlocks);
            auto fkfn = pd->kp.fwdBf16 ? lolalignFastKernel<__nv_bfloat16> : lolalignFastKernel<float>;
            fkfn<<<blocks, threads, 0, sc>>>(pd->djobs, (int)n, vq, vt, pd->kp, m.dSeqTab,
                                             (float*)m.poolMem, (int*)m.poolMem, (signed char*)m.poolMem,
                                             pd->olist, pd->outs, pd->counter, pd->done,
                                             pd->dDepOff, pd->dDepList, al, pd->dFlagged, pd->dFlaggedCount);
            CUDA_CHECK(cudaGetLastError());
            // Re-align any flagged fast seeds on the same stream (instant no-op when *dFlaggedCount == 0).
            Alloc fbAl{};
            fbAl.pool = (unsigned long long)m.poolBytes; fbAl.bestFit = 1;
            fbAl.bfOff = m.dBfOff; fbAl.bfSize = m.dBfSize; fbAl.bfN = m.dBfState; fbAl.bfLock = m.dBfState + 1;
            fbAl.bfServe = m.dBfState + 2; fbAl.bfCap = kBfCap;
            bfInitKernel<<<1, 1, 0, sc>>>(fbAl);
            CUDA_CHECK(cudaGetLastError());
            const int fbBlocks = (int)std::min<size_t>((n * 32 + m.megaThreads - 1) / m.megaThreads, (size_t)m.megaBlocks);
            lolalignFallbackKernel<<<fbBlocks, m.megaThreads, 0, sc>>>(
                pd->djobs, vq, vt, pd->kp, m.dSubAA, m.dM3, m.dS0, m.dSeqTab,
                (float*)m.poolMem, (int*)m.poolMem, (signed char*)m.poolMem,
                pd->olist, pd->outs, fbAl, pd->dFlagged, pd->dFlaggedCount);
            CUDA_CHECK(cudaGetLastError());
        } else {
            const int threads = m.megaThreads;
            const int blocks = (int)std::min<size_t>((n * 32 + threads - 1) / threads, (size_t)m.megaBlocks);
            auto kfn = pd->kp.fwdBf16 ? lolalignKernel<__nv_bfloat16> : lolalignKernel<float>;
            kfn<<<blocks, threads, 0, sc>>>(pd->djobs, (int)n, vq, vt, pd->kp, m.dSubAA, m.dM3,
                                                      m.dS0, m.dSeqTab, (float*)m.poolMem, (int*)m.poolMem,
                                                      (signed char*)m.poolMem, pd->tpool, pd->olist, pd->outs, pd->counter,
                                                      pd->done, pd->dDepOff, pd->dDepList, al);
            CUDA_CHECK(cudaGetLastError());
        }
        cudaEventRecord(pd->e1, sc);
    }
}

void LolAlignGpu::finish(const std::shared_ptr<Pending>& pd) {
    Impl& m = *impl_;
    const LolGpuParams& P = m.params;
    lastMs_ = 0;
    const size_t n = pd->n;
    if (n == 0) return;
    // downloads on the copy stream once this batch's kernel has ended (the next batch may already run)
    const cudaStream_t sy = m.sCopy;
    CUDA_CHECK(cudaStreamWaitEvent(sy, pd->e1, 0));
    pd->hout.resize(n);
    CUDA_CHECK(cudaMemcpyAsync(pd->hout.data(), pd->outs, n * sizeof(JobOut), cudaMemcpyDeviceToHost, sy));
    if (pd->pinBuf.first) {
        pd->hlp = (const ListT*)pd->pinBuf.first;  // written by the kernel (complete once sy has synchronised)
    } else {
        pd->hl.resize(pd->o);
        if (pd->o) CUDA_CHECK(cudaMemcpyAsync(pd->hl.data(), pd->olist, pd->o * sizeof(ListT), cudaMemcpyDeviceToHost, sy));
        pd->hlp = pd->hl.data();
    }
    if (P.trace) {
        pd->htr.resize(n * P.traceWordsPerPair);
        CUDA_CHECK(cudaMemcpyAsync(pd->htr.data(), pd->tpool, pd->htr.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, sy));
    }
    {
        unsigned long long mism = 0;
        CUDA_CHECK(cudaMemcpyFromSymbolAsync(&mism, gAnchorMismatch, sizeof(mism), 0, cudaMemcpyDeviceToHost, sy));
        CUDA_CHECK(cudaStreamSynchronize(sy));
        if (mism > m.mismatchSeen)
            std::fprintf(stderr, "\nwarning: %llu anchor slots inconsistent (clamped)\n", mism - m.mismatchSeen);
        m.mismatchSeen = mism;
    }
    float ms = 0;
    cudaEventElapsedTime(&ms, pd->e0, pd->e1);
    lastMs_ = ms;
#if LOL_STATS
        {
            unsigned long long st[64];
            CUDA_CHECK(cudaMemcpyFromSymbolAsync(st, gStats, sizeof(st), 0, cudaMemcpyDeviceToHost, sy));
            CUDA_CHECK(cudaStreamSynchronize(sy));
            std::fprintf(stderr, "stats (cumulative): refine calls %llu cells %llu | seed calls %llu cells %llu | "
                                 "LoL MLP evals %llu batches %llu | iterations %llu | refine rows %llu | nPairs %llu nPairs^2 %llu "
                                 "LoL rows %llu LoL cells %llu\n",
                         st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9], st[10], st[11]);
            std::fprintf(stderr, "LoL update: rect cells x batches %llu, (anchor, cell) iterations %llu, contributing %llu\n", st[25], st[23], st[24]);
            std::fprintf(stderr, "reuse study: refine FwBw calls %llu, unchanged %llu (%.1f%%) | cells %llu, unchanged %.1f%% | cycles unchanged %.1f%%\n",
                         st[32], st[33], 100.0 * st[33] / std::max(1ull, st[32]), st[34], 100.0 * st[35] / std::max(1ull, st[34]),
                         100.0 * st[37] / std::max(1ull, st[36]));
            {
                double tot = 0; for (int k = 48; k < 54; ++k) tot += st[k];
                std::fprintf(stderr, "seed cand split: row summary %.1f%% | scan %.1f%% | diag LoL %.1f%% | kadane+anchors %.1f%% | re-summary %.1f%% | lol clear %.1f%%\n",
                             100 * st[48] / tot, 100 * st[49] / tot, 100 * st[50] / tot, 100 * st[51] / tot, 100 * st[52] / tot, 100 * st[53] / tot);
            }
            std::fprintf(stderr, "orientation study: refine FwBw %.1f%% of pair cycles; calls better transposed %llu of %llu (%.1f%% of their cycles); "
                                 "modelled saving %.1f%% of refine FwBw = %.2f%% of pair cycles\n",
                         100.0 * st[36] / std::max(1ull, st[59]), st[62], st[32], 100.0 * st[60] / std::max(1ull, st[36]),
                         100.0 * st[61] / std::max(1ull, st[36]), 100.0 * st[61] / std::max(1ull, st[59]));
            std::fprintf(stderr, "orientation study, single-chunk rectangles (R, C <= 64) with C < R: modelled saving %.2f%% of pair cycles\n",
                         100.0 * st[63] / std::max(1ull, st[59]));
            std::fprintf(stderr, "lane-0 phases (share of pair cycles): enumerateRects %.2f%% | phaseSelect %.2f%% | phaseAdvance %.2f%% | phaseFinal %.2f%%\n",
                         100.0 * st[54] / std::max(1ull, st[59]), 100.0 * st[55] / std::max(1ull, st[59]),
                         100.0 * st[56] / std::max(1ull, st[59]), 100.0 * st[57] / std::max(1ull, st[59]));
            std::fprintf(stderr, "glue zero rectangles skipped %llu | temperature retries %llu, retry breaks %llu\n", st[20], st[21], st[22]);
            std::fprintf(stderr, "row-scale FwBw: %llu calls, %llu fell back (%.4f%%)\n", st[12], st[13], 100.0 * st[13] / std::max(1ull, st[12]));
            std::fprintf(stderr, "anchor walk: after selection %llu updates, %llu (%.2f%%) mis-paired, %llu of %llu pairs wrong (%.2f%%); "
                                 "seed updates %llu (%llu pairs)\n", st[38], st[39], 100.0 * st[39] / std::max(1ull, st[38]),
                         st[41], st[40], 100.0 * st[41] / std::max(1ull, st[40]), st[42], st[43]);
        }
#endif
    if (lastE1_ != nullptr) {
        float g = 0;
        if (cudaEventElapsedTime(&g, (cudaEvent_t)lastE1_, pd->e0) == cudaSuccess) idleMs_ += g;
        cudaEventDestroy((cudaEvent_t)lastE1_);
    }
    lastE1_ = (void*)pd->e1;
    cudaEventDestroy(pd->e0);
    cudaEventDestroy(pd->eUp);
    // stream-ordered frees (no device-wide synchronisation while the next batch runs)
    if (!pd->pinBuf.first) cudaFreeAsync(pd->olist, sy);
    cudaFreeAsync(pd->outs, sy); cudaFreeAsync(pd->counter, sy); cudaFreeAsync(pd->done, sy);
    cudaFreeAsync(pd->dDepOff, sy); cudaFreeAsync(pd->dDepList, sy); cudaFreeAsync(pd->djobs, sy);
    if (pd->dFlagged) cudaFreeAsync(pd->dFlagged, sy);
    if (pd->dFlaggedCount) cudaFreeAsync(pd->dFlaggedCount, sy);
    if (pd->tpool) cudaFreeAsync(pd->tpool, sy);
    if (pd->batchSets) {
        for (Impl::DevSetBuf* d : {&pd->dq, &pd->dt}) {
            cudaFreeAsync(d->offset, sy); cudaFreeAsync(d->length, sy); cudaFreeAsync(d->x, sy); cudaFreeAsync(d->y, sy);
            cudaFreeAsync(d->z, sy); cudaFreeAsync(d->aa, sy); cudaFreeAsync(d->ss, sy);
            *d = Impl::DevSetBuf{};
        }
        if (pd->dSelf) cudaFreeAsync(pd->dSelf, sy);
        pd->dSelf = nullptr;
    }
    pd->olist = nullptr; pd->outs = nullptr; pd->counter = nullptr; pd->done = nullptr;
    pd->dDepOff = nullptr; pd->dDepList = nullptr; pd->djobs = nullptr; pd->tpool = nullptr;
    pd->dFlagged = nullptr; pd->dFlaggedCount = nullptr;
}

std::vector<LolGpuRaw> LolAlignGpu::results(const Pending& pd, size_t nPairs) const {
    const LolGpuParams& P = impl_->params;
    std::vector<LolGpuRaw> results(nPairs);
    for (size_t k = 0; k < pd.n; ++k) {
        LolGpuRaw& r = results[pd.order[k]];
        const JobOut& jo = pd.hout[k];
        r.qqLolSum = jo.qqLol; r.qqDiSum = jo.qqDi; r.maxLolScore = jo.maxLol; r.maxAA3Di = jo.maxAA3Di; r.preScore = jo.preScore;
        r.screen = jo.screen; r.screened = jo.screened;
        r.normSelf = jo.normSelf; r.anchorLength = jo.A; r.bestSlot = jo.best;
        r.fwbwCalls = jo.fwbwCalls; r.fwbwFlagged = jo.fwbwFlagged; r.fwbwFlags = jo.fwbwFlags;
#if LOL_TIMED
        r.cyclesTotal = jo.cyclesTotal; r.cyclesFwbw = jo.cyclesFwbw;
        for (int q = 0; q < 8; ++q) r.phase[q] = jo.phase[q];
#endif
        const ListT* l = pd.hlp + pd.jobs[k].outOff;
        r.aq.assign(l, l + jo.A);
        r.at.assign(l + jo.A, l + 2 * jo.A);
        if (P.trace) {
            const int tl = jo.traceLen >= 0 ? jo.traceLen : -jo.traceLen;
            const uint32_t* t = pd.htr.data() + pd.jobs[k].trOff;
            r.trace.assign(t, t + std::min<size_t>(tl, P.traceWordsPerPair));
        }
    }
    return results;
}

std::vector<LolGpuRaw> LolAlignGpu::align(const std::vector<LolGpuPair>& pairs) {
    Impl& m = *impl_;
    const LolGpuParams& P = m.params;
    if (P.pipeline == LolGpuParams::Pipeline::Batched) {
        const int nSA = P.candidateSeeds;
        const int nSlots = std::max(nSA, 2 * P.refineSeeds);
        buildCache(m);
        const ScratchSizes sizes{nSA, nSlots, m.qset.dist != nullptr};
        const std::vector<int> order = lptOrder(m.qset.hLength, m.tset.hLength, pairs);
        const KParams kp = makeKParams(m);
        std::vector<LolGpuRaw> results(pairs.size());
        for (double& v : phaseMs_) v = 0;
        lastMs_ = alignBatchedImpl(m, kp, pairs, order, results, sizes, nSlots, phaseMs_);
        return results;
    }
    const std::shared_ptr<Pending> pd = prepare(pairs);
    launch(pd);
    finish(pd);
    return results(*pd, pairs.size());
}

size_t deviceFreeBytes() {
    size_t freeB = 0, totalB = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
    return freeB;
}

}  // namespace lolcuda
