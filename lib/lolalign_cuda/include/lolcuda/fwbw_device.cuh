// Device-side forward-backward (local, affine, 3-state M/E/F) used by LoL-align.
//
// Math (identical to mmseqs FwBwAligner, see docs/NOTES.md):
//   ZM_ij = (ZM_{i-1,j-1} + ZE_{i-1,j-1} + ZF_{i-1,j-1} + 1) * exp(S_ij / T)
//   ZE_ij = ZM_{i,j-1} * e^{go/T} + ZE_{i,j-1} * e^{ge/T}
//   ZF_ij = ZM_{i-1,j} * e^{go/T} + ZF_{i-1,j} * e^{ge/T}
//   Z     = sum_ij ZM_ij,   P_ij = ZM_ij * ZMb_ij / (exp(S_ij/T) * Z)
// where ZMb is the same recurrence run on the reversed matrix.
//
// Execution model: a rectangle of R rows x C cols is processed by one warp group.
// Columns are padded to Cp = nChunks * 32 * K and split into chunks of 32*K columns;
// lane l of a warp owns K consecutive columns of a chunk. Rows are processed
// sequentially; the E recurrence along a row is a warp-level affine scan.
// Boundary values between chunks are passed through a per-row buffer (like the CPU's
// column blocks). With several warps per group, chunk c is handled by warp c % nWarps
// in a pipelined wavefront (warp of chunk c waits for row i of chunk c-1).
//
// Numerics: each (row, lane) segment carries its own power-of-two scale s >= 0, i.e.
// true value = stored * 2^s. Scales never go below 0: values below 2^-24 relative to the
// local-start term "1" can never matter (every ZM gets the +1), so tiny values are allowed
// to underflow instead of being scaled up. This mirrors the CPU's per (row, block)
// rescaling and keeps the full dynamic range across columns.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdint>
#include <utility>

namespace lolcuda {

// Matches mmseqs simdf32_exp: |x| >= 87.3 saturates to +inf / 0, NaN passes through.
__device__ __forceinline__ float cpuLikeExp(float x) {
    if (fabsf(x) >= 87.3f) {
        return x > 0.0f ? __int_as_float(0x7f800000) : 0.0f;
    }
    return expf(x);
}

// 2^e for integer e, flushes to 0 below 2^-126 and clamps at 2^127.
__device__ __forceinline__ float pow2i(int e) {
    e = max(-127, min(e, 127));
    return __int_as_float((e + 127) << 23);
}

// Unbiased binary exponent of a positive finite float (denormals -> -127).
__device__ __forceinline__ int floatExp(float x) {
    return ((__float_as_int(x) >> 23) & 0xff) - 127;
}

// acc (v, s) += (v2, s2) for values v * 2^s; zero values carry scale 0 by convention.
__device__ __forceinline__ void scaledAdd(float& v, int& s, float v2, int s2) {
    if (v2 == 0.0f) return;
    if (v == 0.0f) { v = v2; s = s2; return; }
    const int ns = max(s, s2);
    v = v * pow2i(s - ns) + v2 * pow2i(s2 - ns);
    s = ns;
}

#ifndef LOL_SEG_PREFETCH
#define LOL_SEG_PREFETCH 1  // fwbwPass: one-row-ahead loads in single-warp mode
#endif

// LOL_A100_TUNING: code shape for the A100 (sm_80), where the megakernel is instruction-cache bound
// (docs/NOTES.md 55): forward and backward pass share one code copy (run-time bwd flag
// instead of a template parameter), score functor and sink are passed by value, the FwBw scratch and
// LolScore / ProbSink use 32-bit indices, and the LoL update cell loop (lolalign_kernel.cu) avoids
// divides and reloads. A100, q200 --turbo: 52.8 s -> 36.3 s, same outputs. On sm_120 (RTX 5070 Ti)
// the same code is 1-4 % slower, so the default is 1 only when compiling device code for sm_80;
// -DLOL_A100_TUNING=0 / =1 (e.g. in CMAKE_CUDA_FLAGS) forces it for every architecture.
// __CUDA_ARCH__ is undefined in the host pass (default 0 there): the setting only changes __device__
// code; host code and host/device data layouts do not depend on it.
// The default follows the COMPILE target, not the GPU that runs the code: compute_80 PTX JIT-compiled
// on an sm_90 / sm_120 GPU runs the tuned code, an sm_90 build on an H100 the untuned one. Build for
// each GPU generation explicitly (e.g. CMAKE_CUDA_ARCHITECTURES="80;90;120").
#ifndef LOL_A100_TUNING
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
#define LOL_A100_TUNING 1
#else
#define LOL_A100_TUNING 0
#endif
#endif
// must be 0 or 1 (an empty -DLOL_A100_TUNING= makes this line a syntax error)
#if LOL_A100_TUNING != 0 && LOL_A100_TUNING != 1
#error "LOL_A100_TUNING must be 0 or 1"
#endif
#if LOL_A100_TUNING
// 32-bit offsets (callers guarantee R * Cp < 2^31, see planFwBw / ScratchSizes): 64-bit index math
// kept sign-extension high words of loop invariants alive, which ptxas spilled in the row loop
typedef int FwIdx;
#define LOL_ROW_PTR(base, i, n, col) ((base) + ((i) * (n) + (col)))  // &base[i * n + col]
// score functor and sink by value: their fields live in registers instead of being reloaded through
// a pointer to the caller's stack frame (local memory) every row
#define LOL_SCORE_PARAM(T) const T
#define LOL_SINK_PARAM(T) const T
// pass direction: run-time parameter "const bool bwd" (forward and backward share one code copy,
// which halves the hot instruction footprint)
#define LOL_BWD_TPARAM
#define LOL_BWD_PARAM const bool bwd,
#else
typedef size_t FwIdx;
#define LOL_ROW_PTR(base, i, n, col) ((base) + (size_t)(i) * (n) + (col))
#define LOL_SCORE_PARAM(T) const T&
#define LOL_SINK_PARAM(T) T&
// pass direction: template parameter "bool bwd" (one specialised copy per pass)
#define LOL_BWD_TPARAM bool bwd,
#define LOL_BWD_PARAM
#endif

// Zero rows ("glue"): a score functor may provide bool zeroRow(int i) and float zeroRowRaw(int i), the
// value whose == 0 test zeroRow is (loaded a row ahead by the prefetching passes). Such a row admits no match
// (and so no horizontal gap): only the vertical gap state passes it, i.e. a block of k zero rows
// costs gap open + (k - 1) gap extensions, as if the rows were cut out and the parts glued with a
// gap. The row then needs no scores, no exp and no scan; its posteriors are 0.
template <class S, class = void>
struct HasZeroRow { static constexpr bool value = false; };
template <class S>
struct HasZeroRow<S, decltype((void)std::declval<const S&>().zeroRow(0))> { static constexpr bool value = true; };

// Table scores: a score functor may provide int col(int j), int row(int i) and float at(int row, int col)
// returning the finished e^{s/T} (a table built with the pass's constants: no division and no exp per
// cell). col() is evaluated once per chunk and kept in registers (two 16-bit values per register),
// row() once per row; operator()(i, j) must return at(row(i), col(j)).
template <class S, class = void>
struct IsTableScore { static constexpr bool value = false; };
template <class S>
struct IsTableScore<S, decltype((void)std::declval<const S&>().col(0))> { static constexpr bool value = true; };

struct FwBwConsts {
    float scoreT;  // scores are divided by this (IEEE division, like FwBwAligner::initScoreMatrix)
    float expGo;   // e^{go/T}
    float expGe;   // e^{ge/T}
    float log2Ge;  // log2(e^{ge/T}) = ge/T * log2(e)
    float invT;    // 1/T if T is a power of two (s * invT == s / T exactly), else 0
};

// s / T. The IEEE division takes a called slow path for many score values (~28% of the row steps
// in the refinement); for power-of-two T (2, 4, 8, ...) the reciprocal multiply is exact.
__device__ __forceinline__ float divT(float s, const FwBwConsts& kc) {
    return kc.invT != 0.0f ? s * kc.invT : s / kc.scoreT;
}
// e^{s/T} of a raw score (table scores: the value as loaded)
template <class S>
__device__ __forceinline__ float scoreExp(float raw, const FwBwConsts& kc) {
    if constexpr (IsTableScore<S>::value) return raw;
    else return cpuLikeExp(divT(raw, kc));
}
// IsTableScore accessors (0 for other functors; only called for table scores)
template <class S>
__device__ __forceinline__ int tableCol(const S& s, int j) {
    if constexpr (IsTableScore<S>::value) return s.col(j);
    else return 0;
}
template <class S>
__device__ __forceinline__ int tableRow(const S& s, int i) {
    if constexpr (IsTableScore<S>::value) return s.row(i);
    else return 0;
}
template <class S>
__device__ __forceinline__ float tableAt(const S& s, int r, int c) {
    if constexpr (IsTableScore<S>::value) return s.at(r, c);
    else return 0.0f;
}

// gapT: temperature the gap terms were computed with. FwBwAligner only recomputes them in
// resetParams(); LoLAlign's temperature retry assigns `temperature` directly, so during a retry
// scores use the new T while the gap terms keep the old one (docs/NOTES.md Q6).
__host__ __device__ inline FwBwConsts makeConsts(float go, float ge, float T, float gapT) {
    FwBwConsts k;
    k.scoreT = T;
    int e;
    k.invT = (T > 0.0f && frexpf(T, &e) == 0.5f) ? 1.0f / T : 0.0f;
    k.expGo = expf(go / gapT);
    k.expGe = expf(ge / gapT);
    k.log2Ge = (ge / gapT) * 1.4426950408889634f;
    return k;
}
__host__ __device__ inline FwBwConsts makeConsts(float go, float ge, float T) { return makeConsts(go, ge, T, T); }

// Per-group shared state for the pipelined multi-warp mode (nullptr in single-warp mode).
struct GroupSync {
    int* progress;  // [nChunks] rows completed per chunk (shared memory)
};

__device__ __forceinline__ int loadAcquire(int* p) {
    cuda::atomic_ref<int, cuda::thread_scope_block> a(*p);
    return a.load(cuda::memory_order_acquire);
}
__device__ __forceinline__ void storeRelease(int* p, int v) {
    cuda::atomic_ref<int, cuda::thread_scope_block> a(*p);
    a.store(v, cuda::memory_order_release);
}

// Scratch layout for one rectangle (all in global memory):
//   fwd      [R * Cp]        forward ZM mantissas
//   fwdScale [R * Cp / K]    per (row, lane segment) power-of-two scale
//   bnd      [(nChunks-1)*R] chunk boundary: x = D (M+E+F at last col), y = scale(D),
//                                            z = E carry into next chunk, w = scale(carry)
// All three are indexed with FwIdx offsets (32-bit with LOL_A100_TUNING: callers guarantee R * Cp < 2^31).
struct FwBwScratch {
    float* fwd;
    int* fwdScale;
    float4* bnd;
};

// Overflow / numerical-failure flags of one forward-backward call. Any flag makes the driver
// report maxP = 0, which is the CPU's signal for LoLAlign's temperature retry.
enum FwBwFlag : unsigned {
    kFlagNaN = 1u,         // NaN in the M/E/F recurrence
    kFlagHuge = 2u,        // recurrence value >= 1e38 or inf (e.g. exp(S/T) saturated)
    kFlagZ = 4u,           // partition function Z zero or not finite
    kFlagPNonFinite = 8u,  // posterior inf / NaN (segment dynamic range beyond float)
    kFlagPAboveOne = 16u,  // posterior > 1 + kPTolerance (same cause, milder)
};
constexpr float kPTolerance = 1e-3f;  // fast FwBw posteriors are accurate to ~1e-6
// Storage type FT of the forward mantissas kept for the backward pass (template parameter of the
// passes): float, or bfloat16 (half the bytes; the recursion itself stays in float, posteriors then
// carry ~2^-9 relative rounding, tolerance 5e-3).
template <class FT> struct FwdStore;
template <> struct FwdStore<float> {
    __device__ static __forceinline__ float put(float v) { return v; }
    __device__ static __forceinline__ float get(float v) { return v; }
    static constexpr float kTol = kPTolerance;
};
template <> struct FwdStore<__nv_bfloat16> {
    __device__ static __forceinline__ __nv_bfloat16 put(float v) { return __float2bfloat16_rn(v); }
    __device__ static __forceinline__ float get(__nv_bfloat16 v) { return __bfloat162float(v); }
    static constexpr float kTol = 5e-3f;
};

struct PassResult {
    float zv;        // forward: partial Z mantissa (per lane)
    int zs;          // forward: partial Z scale
    float maxP;      // backward: per-lane max posterior
    unsigned flags;  // FwBwFlag bits
};

// One pass (forward if !bwd, backward + posterior if bwd) over all chunks assigned to this warp.
// ScoreFn: float operator()(int i, int j) const  -> raw (unscaled) score of rectangle cell.
// Sink:    void operator()(int i, int j, float p) const -> receives posteriors (bwd only).
// score and sink: by value with LOL_A100_TUNING, else by reference (LOL_SCORE_PARAM / LOL_SINK_PARAM).
// GE0: gap extension 0 (log2Ge == 0, LoL refinement): the scan's decay factors are 1, so the
// exp2f(la) terms reduce to exact powers of two (bit-identical results, fewer instructions).
// bwd: a run-time (warp-uniform) flag with LOL_A100_TUNING (forward and backward share one code copy,
// the kernel is instruction-cache bound on the A100), else a template parameter (LOL_BWD_TPARAM /
// LOL_BWD_PARAM).
template <int K, LOL_BWD_TPARAM class ScoreFn, class Sink, bool GE0 = false, class FT = float>
__device__ void fwbwPass(LOL_SCORE_PARAM(ScoreFn) score, LOL_SINK_PARAM(Sink) sink, int R, int C, int nChunks,
                         const FwBwConsts& kcIn, const FwBwScratch& scr, GroupSync gs,
                         int warpRank, int nWarps, LOL_BWD_PARAM int zExp, float zLog2Mant, PassResult& res) {
    const FwBwConsts kc = kcIn;  // in registers (the caller's object may live in local memory)
    const int lane = threadIdx.x & 31;
    const int Cp = nChunks * 32 * K;
    const int segPerRow = Cp / K;
    const float laK = GE0 ? 0.0f : K * kc.log2Ge;

    for (int c = warpRank; c < nChunks; c += nWarps) {
        const int jl0 = c * 32 * K + lane * K;           // logical column of t = 0
        // physical columns of this lane: fwd: jl0 + t, bwd: Cp - 1 - jl0 - t
        const int seg = bwd ? (Cp - jl0) / K - 1 : jl0 / K;
        float pM[K], pE[K], pF[K];
#pragma unroll
        for (int t = 0; t < K; ++t) { pM[t] = 0.0f; pE[t] = 0.0f; pF[t] = 0.0f; }
        int ps = 0;
        int seen = 0;                 // progress of chunk c-1 observed (lane 0)
        float bPrevD = 0.0f; int bPrevDs = 0;  // D of chunk c-1 at previous row (lane 0)

        // single-warp mode: the next row's loads (scores, chunk boundary, backward: forward mantissas
        // and segment scale) are issued one row ahead (chunk c-1 is complete before chunk c starts)
        const bool pf = LOL_SEG_PREFETCH && gs.progress == nullptr;
        // prefetched values stay raw (FT, the zero-row flag as loaded) until the next row uses them, so
        // that no instruction waits on these loads before then
        float nS[K];
        FT nF[K];
        int nFs = 0;
        float nZ = 1.0f;
        float4 nB = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        constexpr bool kTab = IsTableScore<ScoreFn>::value;
        unsigned colS[kTab ? (K + 1) / 2 : 1];  // table scores: this lane's column classes (see IsTableScore)
        if (kTab) {
#pragma unroll
            for (int t = 0; t < (K + 1) / 2; ++t) colS[t] = 0u;
#pragma unroll
            for (int t = 0; t < K; ++t) {
                const int j = bwd ? (Cp - 1 - jl0 - t) : (jl0 + t);
                if (j < C) colS[t / 2] |= (unsigned)tableCol(score, j) << (16 * (t & 1));
            }
        }
        auto loadRow = [&](int il) {
            const int i = bwd ? (R - 1 - il) : il;
            const int rb = kTab ? tableRow(score, i) : 0;
#pragma unroll
            for (int t = 0; t < K; ++t) {
                const int j = bwd ? (Cp - 1 - jl0 - t) : (jl0 + t);
                if (kTab) nS[t] = (j < C) ? tableAt(score, rb, (int)((colS[t / 2] >> (16 * (t & 1))) & 0xffffu)) : 0.0f;
                else nS[t] = (j < C) ? score(i, j) : 0.0f;
            }
            if constexpr (HasZeroRow<ScoreFn>::value) nZ = score.zeroRowRaw(i);
            if (lane == 0 && c > 0) nB = scr.bnd[(FwIdx)(c - 1) * R + il];
            if (bwd) {
                nFs = scr.fwdScale[(FwIdx)i * segPerRow + seg];
                const FT* fm = LOL_ROW_PTR(reinterpret_cast<const FT*>(scr.fwd), i, Cp, Cp - jl0 - K);
#pragma unroll
                for (int t = 0; t < K; ++t) nF[t] = fm[K - 1 - t];
            }
        };
        if (pf) loadRow(0);

        for (int il = 0; il < R; ++il) {
            const int i = bwd ? (R - 1 - il) : il;
            float rawS[K], fwdM[K];
            int fwdS = 0;
            bool zRow = false;
            float4 bRow = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (pf) {
#pragma unroll
                for (int t = 0; t < K; ++t) { rawS[t] = nS[t]; fwdM[t] = FwdStore<FT>::get(nF[t]); }
                fwdS = nFs; bRow = nB; zRow = nZ == 0.0f;
                if (il + 1 < R) loadRow(il + 1);
            }

            // --- wait for left chunk (pipelined mode) ---
            if (c > 0 && gs.progress != nullptr) {
                if (lane == 0) {
                    while (seen <= il) {
                        seen = loadAcquire(&gs.progress[c - 1]);
                        if (seen <= il) __nanosleep(32);
                    }
                }
            }

            // --- zero row (single-warp mode): only the vertical gap passes ---
            if constexpr (HasZeroRow<ScoreFn>::value) {
                if (gs.progress == nullptr && (pf ? zRow : score.zeroRow(i))) {
                    if (lane == 0 && c > 0) {
                        const float4 b = pf ? bRow : scr.bnd[(FwIdx)(c - 1) * R + il];
                        bPrevD = b.x; bPrevDs = __float_as_int(b.y);
                    }
#pragma unroll
                    for (int t = 0; t < K; ++t) {
                        const float f = pM[t] * kc.expGo + pF[t] * kc.expGe;
                        pM[t] = 0.0f; pE[t] = 0.0f; pF[t] = f;
                    }
                    if (c < nChunks - 1 && lane == 31) {
                        const float D = pF[K - 1];
                        scr.bnd[(FwIdx)c * R + il] = make_float4(D, __int_as_float(D == 0.0f ? 0 : ps), 0.0f, __int_as_float(0));
                    }
                    if (!bwd) {
                        FT* fm = LOL_ROW_PTR(reinterpret_cast<FT*>(scr.fwd), i, Cp, jl0);
#pragma unroll
                        for (int t = 0; t < K; ++t) fm[t] = FwdStore<FT>::put(0.0f);
                        scr.fwdScale[(FwIdx)i * segPerRow + seg] = ps;
                    }
                    continue;
                }
            }

            // --- scores ---
            float eS[K];
#pragma unroll
            for (int t = 0; t < K; ++t) {
                const int j = bwd ? (Cp - 1 - jl0 - t) : (jl0 + t);
                eS[t] = (j < C) ? scoreExp<ScoreFn>(pf ? rawS[t] : score(i, j), kc) : 0.0f;
            }

            // --- left neighbour values ---
            const float pDlast = pM[K - 1] + pE[K - 1] + pF[K - 1];
            float nbD = __shfl_up_sync(0xffffffffu, pDlast, 1);
            int nbs = __shfl_up_sync(0xffffffffu, ps, 1);
            float c0v = 0.0f; int c0s = 0;
            if (lane == 0) {
                nbD = bPrevD; nbs = bPrevDs;
                if (c > 0) {
                    const float4 b = pf ? bRow : scr.bnd[(FwIdx)(c - 1) * R + il];
                    c0v = b.z; c0s = __float_as_int(b.w);
                    bPrevD = b.x; bPrevDs = __float_as_int(b.y);
                }
            }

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

            // --- posterior (needs q before any rescale) ---
            if (bwd) {
                const int fs = pf ? fwdS : scr.fwdScale[(FwIdx)i * segPerRow + seg];
                // integer part of the exponent kept exact: log2 Z = zExp + zLog2Mant
                const float fct = exp2f((float)(fs + wq - zExp) - zLog2Mant);
                const FT* fm = LOL_ROW_PTR(reinterpret_cast<const FT*>(scr.fwd), i, Cp, Cp - jl0 - K);
#pragma unroll
                for (int t = 0; t < K; ++t) {
                    const int j = Cp - 1 - jl0 - t;
                    if (j < C) {
                        const float p = (pf ? fwdM[t] : FwdStore<FT>::get(fm[K - 1 - t])) * q[t] * fct;
                        if (!(p <= 3.0e38f)) res.flags |= kFlagPNonFinite;  // inf or NaN
                        else if (p > 1.0f + FwdStore<FT>::kTol) res.flags |= kFlagPAboveOne;
                        res.maxP = fmaxf(res.maxP, p);
                        sink(i, j, p);
                    }
                }
            }

            // --- E: local affine segment, then warp scan ---
            float x = 0.0f;
#pragma unroll
            for (int t = 0; t < K; ++t) x = x * kc.expGe + M[t] * kc.expGo;
            float B = x; int sB = (B == 0.0f) ? 0 : w;
            if (lane == 0 && c0v != 0.0f) {
                // fold chunk-boundary carry (lane "-1") into lane 0's element
                if (B == 0.0f) { B = GE0 ? c0v : c0v * exp2f(laK); sB = c0s; }
                else {
                    const int ns = max(sB, c0s);
                    B = B * pow2i(sB - ns) + (GE0 ? c0v * pow2i(c0s - ns) : c0v * exp2f((float)(c0s - ns) + laK));
                    sB = ns;
                }
            }
            float la = laK;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const float Bl = __shfl_up_sync(0xffffffffu, B, d);
                const int sl = __shfl_up_sync(0xffffffffu, sB, d);
                const float lal = GE0 ? 0.0f : __shfl_up_sync(0xffffffffu, la, d);
                if (lane >= d && Bl != 0.0f) {
                    if (B == 0.0f) { B = GE0 ? Bl : Bl * exp2f(la); sB = sl; }
                    else {
                        const int ns = max(sB, sl);
                        B = B * pow2i(sB - ns) + (GE0 ? Bl * pow2i(sl - ns) : Bl * exp2f((float)(sl - ns) + la));
                        sB = ns;
                    }
                }
                if (!GE0 && lane >= d) la += lal;
            }
            float cv = __shfl_up_sync(0xffffffffu, B, 1);
            int cs = __shfl_up_sync(0xffffffffu, sB, 1);
            if (lane == 0) { cv = c0v; cs = c0s; }
            if (cv != 0.0f && cs > w) {
                const float f = pow2i(w - cs);
#pragma unroll
                for (int t = 0; t < K; ++t) { M[t] *= f; F[t] *= f; }
                w = cs;
            }
            x = (cv == 0.0f) ? 0.0f : cv * pow2i(cs - w);
#pragma unroll
            for (int t = 0; t < K; ++t) {
                E[t] = x;
                x = x * kc.expGe + M[t] * kc.expGo;
            }

            // --- publish chunk boundary (lane 31) ---
            if (c < nChunks - 1) {
                if (lane == 31) {
                    const float D = M[K - 1] + E[K - 1] + F[K - 1];
                    scr.bnd[(FwIdx)c * R + il] = make_float4(D, __int_as_float(D == 0.0f ? 0 : w),
                                                              x, __int_as_float(x == 0.0f ? 0 : w));
                    if (gs.progress != nullptr) storeRelease(&gs.progress[c], il + 1);
                }
            }

            // --- renormalise segment ---
            float mx = 0.0f;
            bool nan = false;  // fmaxf drops NaN, so test explicitly
#pragma unroll
            for (int t = 0; t < K; ++t) {
                mx = fmaxf(mx, fmaxf(M[t], fmaxf(E[t], F[t])));
                nan |= (M[t] != M[t]) | (E[t] != E[t]) | (F[t] != F[t]);
            }
            if (nan) res.flags |= kFlagNaN;
            int sn;
            float fac;
            if (!(mx > 0.0f)) {          // all zero
                sn = 0; fac = 1.0f;
            } else if (mx >= 1.0e38f) {  // inf (or so close that 2^-exp underflows)
                res.flags |= kFlagHuge;
                sn = w; fac = 1.0f;
            } else {
                sn = max(0, w + floatExp(mx));
                fac = pow2i(w - sn);
            }
#pragma unroll
            for (int t = 0; t < K; ++t) {
                pM[t] = M[t] * fac; pE[t] = E[t] * fac; pF[t] = F[t] * fac;
            }
            ps = sn;

            if (!bwd) {
                FT* fm = LOL_ROW_PTR(reinterpret_cast<FT*>(scr.fwd), i, Cp, jl0);
                float rs = 0.0f;
#pragma unroll
                for (int t = 0; t < K; ++t) { fm[t] = FwdStore<FT>::put(pM[t]); rs += pM[t]; }
                scr.fwdScale[(FwIdx)i * segPerRow + seg] = sn;
                scaledAdd(res.zv, res.zs, rs, rs == 0.0f ? 0 : sn);
            }
        }
        // order lane 31's boundary writes before lane 0 reads them in the next chunk
        __syncwarp();
    }
}

// Warp-level reduction of (v, s) scaled sums; result valid in all lanes.
__device__ __forceinline__ void warpReduceScaled(float& v, int& s) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, d);
        const int s2 = __shfl_xor_sync(0xffffffffu, s, d);
        scaledAdd(v, s, v2, s2);
    }
}

__device__ __forceinline__ float warpReduceMax(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

__device__ __forceinline__ bool warpAny(bool b) { return __any_sync(0xffffffffu, b); }

// Choose K (columns per lane) and chunk count for a rectangle with C columns.
// Chunk width is 32*K with K <= maxK; K is chosen to minimise padding.
// Smaller K = finer scaling granularity: one lane segment must hold the dynamic range of its
// K cells within float range (~e^87); K = 8 fails on very steep score bands (see docs/NOTES.md).
constexpr int kMaxK = 8;
__host__ __device__ inline void chooseLayout(int C, int maxK, int& K, int& nChunks) {
    nChunks = (C + 32 * maxK - 1) / (32 * maxK);
    if (nChunks < 1) nChunks = 1;
    K = (C + 32 * nChunks - 1) / (32 * nChunks);
    if (K < 1) K = 1;
}

// Single-warp driver: whole rectangle by one warp. Returns maxP (0 on any FwBwFlag), log(Z)
// and, optionally, the flags (same value in all lanes).
template <int K, class ScoreFn, class Sink, bool GE0 = false, class FT = float>
__device__ void fwbwWarp(LOL_SCORE_PARAM(ScoreFn) score, LOL_SINK_PARAM(Sink) sink, int R, int C, int nChunks,
                         const FwBwConsts& kc, const FwBwScratch& scr,
                         float& outMaxP, float& outLogZ, unsigned* outFlags = nullptr) {
    PassResult r{0.0f, 0, 0.0f, 0u};
#if LOL_A100_TUNING
    float zl = 0.0f;
    // one call site for both passes (not unrolled), so only one inlined copy of fwbwPass exists
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const bool bwd = pass != 0;
        fwbwPass<K, ScoreFn, Sink, GE0, FT>(score, sink, R, C, nChunks, kc, scr, GroupSync{nullptr}, 0, 1, bwd,
                                            bwd ? r.zs : 0, bwd ? zl : 0.0f, r);
        if (!bwd) {
            warpReduceScaled(r.zv, r.zs);
            __syncwarp();
            zl = log2f(r.zv);
        }
    }
#else
    fwbwPass<K, false, ScoreFn, Sink, GE0, FT>(score, sink, R, C, nChunks, kc, scr, GroupSync{nullptr}, 0, 1, 0, 0.0f, r);
    warpReduceScaled(r.zv, r.zs);
    __syncwarp();
    const float zl = log2f(r.zv);
    fwbwPass<K, true, ScoreFn, Sink, GE0, FT>(score, sink, R, C, nChunks, kc, scr, GroupSync{nullptr}, 0, 1, r.zs, zl, r);
#endif
    const float mp = warpReduceMax(r.maxP);
    unsigned flags = __reduce_or_sync(0xffffffffu, r.flags);
    if (!(zl > -3.0e38f && zl < 3.0e38f)) flags |= kFlagZ;  // Z == 0 (-inf), inf or NaN
    outMaxP = flags ? 0.0f : mp;
    outLogZ = ((float)r.zs + zl) * 0.6931471805599453f;
    if (outFlags) *outFlags = flags;
}

// ---------------------------------------------------------------- one scale per row
// Variant of fwbwPass for single-chunk rectangles (C <= 32 * K) with one power-of-two scale per row
// instead of one per (row, lane segment): the E scan is a plain shuffle-add, and rows are
// renormalised only when a warp vote finds values leaving [2^-E, 2^E] (LOL_U_RENORM_EXP). A single scale cannot hold
// two far-apart regions of one row, so the backward pass flags (kFlagPrecision) any posterior that
// could have lost more than kUPrecision through underflow; the caller then reruns fwbwWarp.
constexpr unsigned kFlagPrecision = 32u;
#ifndef LOL_U_RENORM_EXP
#define LOL_U_RENORM_EXP 64  // rows are renormalised when their max leaves [2^-E, 2^E]
#endif
#ifndef LOL_U_PREFETCH
#define LOL_U_PREFETCH 1
#endif
constexpr float kUPrecision = 1e-5f;

// bwd: run-time flag or template parameter like fwbwPass
template <int K, LOL_BWD_TPARAM bool GE0, class ScoreFn, class Sink, class FT = float>
__device__ void fwbwPassU(LOL_SCORE_PARAM(ScoreFn) score, LOL_SINK_PARAM(Sink) sink, int R, int C, const FwBwConsts& kcIn,
                          float* fwd, int* rowScale, LOL_BWD_PARAM int zExp, float zLog2Mant, PassResult& res) {
    const FwBwConsts kc = kcIn;
    const int lane = threadIdx.x & 31;
    constexpr int Cp = 32 * K;
    const int jl0 = lane * K;
    const float laK = GE0 ? 0.0f : K * kc.log2Ge;
    float pM[K], pE[K], pF[K];
#pragma unroll
    for (int t = 0; t < K; ++t) { pM[t] = 0.0f; pE[t] = 0.0f; pF[t] = 0.0f; }
    int ws = 0;  // row scale (warp-uniform): true value = stored * 2^ws

    // the next row's loads (scores; backward: forward mantissas and row scale) do not depend on the
    // recurrence: issue them one row ahead so their latency overlaps the current row
    // (raw values, converted / compared when the row is processed)
    float nS[K];
    FT nF[K];
    int nFs = 0;
    float nZ = 1.0f;
    constexpr bool kTab = IsTableScore<ScoreFn>::value;
    unsigned colS[kTab ? (K + 1) / 2 : 1];  // table scores: this lane's column classes (see IsTableScore)
    if (kTab) {
#pragma unroll
        for (int t = 0; t < (K + 1) / 2; ++t) colS[t] = 0u;
#pragma unroll
        for (int t = 0; t < K; ++t) {
            const int j = bwd ? (Cp - 1 - jl0 - t) : (jl0 + t);
            if (j < C) colS[t / 2] |= (unsigned)tableCol(score, j) << (16 * (t & 1));
        }
    }
    auto loadRow = [&](int il) {
        const int i = bwd ? (R - 1 - il) : il;
        const int rb = kTab ? tableRow(score, i) : 0;
#pragma unroll
        for (int t = 0; t < K; ++t) {
            const int j = bwd ? (Cp - 1 - jl0 - t) : (jl0 + t);
            if (kTab) nS[t] = (j < C) ? tableAt(score, rb, (int)((colS[t / 2] >> (16 * (t & 1))) & 0xffffu)) : 0.0f;
            else nS[t] = (j < C) ? score(i, j) : 0.0f;
        }
        if constexpr (HasZeroRow<ScoreFn>::value) nZ = score.zeroRowRaw(i);
        if (bwd) {
            nFs = rowScale[i];
            const FT* fm = LOL_ROW_PTR(reinterpret_cast<const FT*>(fwd), i, Cp, Cp - jl0 - K);
#pragma unroll
            for (int t = 0; t < K; ++t) nF[t] = fm[K - 1 - t];
        }
    };
    if (LOL_U_PREFETCH) loadRow(0);

    for (int il = 0; il < R; ++il) {
        const int i = bwd ? (R - 1 - il) : il;
        float rawS[K], fwdM[K];
        int fwdS;
        float zRaw;
        if (LOL_U_PREFETCH) {
#pragma unroll
            for (int t = 0; t < K; ++t) { rawS[t] = nS[t]; fwdM[t] = FwdStore<FT>::get(nF[t]); }
            fwdS = nFs; zRaw = nZ;
            if (il + 1 < R) loadRow(il + 1);
        } else {
            loadRow(il);
#pragma unroll
            for (int t = 0; t < K; ++t) { rawS[t] = nS[t]; fwdM[t] = FwdStore<FT>::get(nF[t]); }
            fwdS = nFs; zRaw = nZ;
        }
        if constexpr (HasZeroRow<ScoreFn>::value) {
            if (zRaw == 0.0f) {  // only the vertical gap passes (see HasZeroRow)
#pragma unroll
                for (int t = 0; t < K; ++t) {
                    const float f = pM[t] * kc.expGo + pF[t] * kc.expGe;
                    pM[t] = 0.0f; pE[t] = 0.0f; pF[t] = f;
                }
                if (!bwd) {
                    FT* fm = LOL_ROW_PTR(reinterpret_cast<FT*>(fwd), i, Cp, jl0);
#pragma unroll
                    for (int t = 0; t < K; ++t) fm[t] = FwdStore<FT>::put(0.0f);
                    if (lane == 0) rowScale[i] = ws;
                }
                continue;
            }
        }
        float eS[K];
#pragma unroll
        for (int t = 0; t < K; ++t) {
            const int j = bwd ? (Cp - 1 - jl0 - t) : (jl0 + t);
            eS[t] = (j < C) ? scoreExp<ScoreFn>(rawS[t], kc) : 0.0f;
        }
        float nbD = __shfl_up_sync(0xffffffffu, pM[K - 1] + pE[K - 1] + pF[K - 1], 1);
        if (lane == 0) nbD = 0.0f;
        const float one = pow2i(-ws);
        float q[K], M[K], F[K], E[K];
        q[0] = nbD + one;
#pragma unroll
        for (int t = 1; t < K; ++t) q[t] = (pM[t - 1] + pE[t - 1] + pF[t - 1]) + one;
#pragma unroll
        for (int t = 0; t < K; ++t) {
            M[t] = q[t] * eS[t];
            F[t] = pM[t] * kc.expGo + pF[t] * kc.expGe;
        }
        if (bwd) {
            const float fct = exp2f((float)(fwdS + ws - zExp) - zLog2Mant);
#pragma unroll
            for (int t = 0; t < K; ++t) {
                const int j = Cp - 1 - jl0 - t;
                if (j < C) {
                    const float f = fwdM[t];
                    const float p = f * q[t] * fct;
                    if (!(p <= 3.0e38f)) res.flags |= kFlagPNonFinite;
                    else if (p > 1.0f + FwdStore<FT>::kTol) res.flags |= kFlagPAboveOne;
                    // underflow of either factor (true value below 2^-120 of the row scale)
                    if ((f < 7.5e-37f && 7.5e-37f * q[t] * fct > kUPrecision) ||
                        (q[t] < 7.5e-37f && f * 7.5e-37f * fct > kUPrecision))
                        res.flags |= kFlagPrecision;
                    res.maxP = fmaxf(res.maxP, p);
                    sink(i, j, p);
                }
            }
        }
        float x = 0.0f;
#pragma unroll
        for (int t = 0; t < K; ++t) x = x * kc.expGe + M[t] * kc.expGo;
        float B = x, la = laK;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const float Bl = __shfl_up_sync(0xffffffffu, B, d);
            if (GE0) {
                if (lane >= d) B += Bl;
            } else {
                const float lal = __shfl_up_sync(0xffffffffu, la, d);
                if (lane >= d) { B += Bl * exp2f(la); la += lal; }
            }
        }
        float cv = __shfl_up_sync(0xffffffffu, B, 1);
        if (lane == 0) cv = 0.0f;
        x = cv;
#pragma unroll
        for (int t = 0; t < K; ++t) {
            E[t] = x;
            x = x * kc.expGe + M[t] * kc.expGo;
        }
        float mx = 0.0f;
        bool nan = false;
#pragma unroll
        for (int t = 0; t < K; ++t) {
            mx = fmaxf(mx, fmaxf(M[t], fmaxf(E[t], F[t])));
            nan |= (M[t] != M[t]) | (E[t] != E[t]) | (F[t] != F[t]);
        }
        if (nan) res.flags |= kFlagNaN;
        if (mx >= 1.0e38f) res.flags |= kFlagHuge;
        // lazy renormalisation: only when some value leaves [2^-64, 2^64] (scale kept >= 0 like fwbwPass)
        const bool hi = mx > pow2i(LOL_U_RENORM_EXP);
        const bool lo = ws > 0 && mx < pow2i(-LOL_U_RENORM_EXP);
        if (__any_sync(0xffffffffu, hi) || __all_sync(0xffffffffu, lo)) {
            const float wmx = warpReduceMax(mx);
            if (wmx > 0.0f && wmx < 1.0e38f) {
                const int ns = max(0, ws + floatExp(wmx));
                const float fac = pow2i(ws - ns);
#pragma unroll
                for (int t = 0; t < K; ++t) { M[t] *= fac; E[t] *= fac; F[t] *= fac; }
                ws = ns;
            }
        }
#pragma unroll
        for (int t = 0; t < K; ++t) { pM[t] = M[t]; pE[t] = E[t]; pF[t] = F[t]; }
        if (!bwd) {
            FT* fm = LOL_ROW_PTR(reinterpret_cast<FT*>(fwd), i, Cp, jl0);
            float rs = 0.0f;
#pragma unroll
            for (int t = 0; t < K; ++t) { fm[t] = FwdStore<FT>::put(pM[t]); rs += pM[t]; }
            if (lane == 0) rowScale[i] = ws;
            scaledAdd(res.zv, res.zs, rs, rs == 0.0f ? 0 : ws);
        }
    }
}

// Driver: like fwbwWarp (nChunks = 1); flags include kFlagPrecision when the caller must fall back.
template <int K, bool GE0, class ScoreFn, class Sink, class FT = float>
__device__ void fwbwWarpU(LOL_SCORE_PARAM(ScoreFn) score, LOL_SINK_PARAM(Sink) sink, int R, int C, const FwBwConsts& kc, float* fwd,
                          int* rowScale, float& outMaxP, float& outLogZ, unsigned* outFlags) {
    PassResult r{0.0f, 0, 0.0f, 0u};
#if LOL_A100_TUNING
    float zl = 0.0f;
    // one call site for both passes (not unrolled), so only one inlined copy of fwbwPassU exists
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const bool bwd = pass != 0;
        fwbwPassU<K, GE0, ScoreFn, Sink, FT>(score, sink, R, C, kc, fwd, rowScale, bwd, bwd ? r.zs : 0,
                                             bwd ? zl : 0.0f, r);
        if (!bwd) {
            warpReduceScaled(r.zv, r.zs);
            __syncwarp();
            zl = log2f(r.zv);
        }
    }
#else
    fwbwPassU<K, false, GE0, ScoreFn, Sink, FT>(score, sink, R, C, kc, fwd, rowScale, 0, 0.0f, r);
    warpReduceScaled(r.zv, r.zs);
    __syncwarp();
    const float zl = log2f(r.zv);
    fwbwPassU<K, true, GE0, ScoreFn, Sink, FT>(score, sink, R, C, kc, fwd, rowScale, r.zs, zl, r);
#endif
    const float mp = warpReduceMax(r.maxP);
    unsigned flags = __reduce_or_sync(0xffffffffu, r.flags);
    if (!(zl > -3.0e38f && zl < 3.0e38f)) flags |= kFlagZ;
    outMaxP = flags ? 0.0f : mp;
    outLogZ = ((float)r.zs + zl) * 0.6931471805599453f;
    *outFlags = flags;
}

}  // namespace lolcuda
