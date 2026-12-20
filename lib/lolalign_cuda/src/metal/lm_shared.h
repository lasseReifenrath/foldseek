// Types shared by the Metal host code (C++) and the Metal kernels (MSL). This file is compiled as
// part of the kernel source (prepended to the .metal files at build time) and included by the host;
// both sides must see the same layout. Device pointers are 64-bit GPU addresses on the host
// (MTLBuffer.gpuAddress) and typed pointers in MSL.
#pragma once

#ifdef __METAL_VERSION__
#define LM_DPTR(T) device T*
#define LM_I64 long
#define LM_ATOMIC_INT atomic_int
#define LM_ATOMIC_UINT atomic_uint
#else
#include <cstdint>
#define LM_DPTR(T) uint64_t
#define LM_I64 int64_t
#define LM_ATOMIC_INT int
#define LM_ATOMIC_UINT unsigned
namespace lolcuda {
namespace metal_shared {
#endif

// FwBwAligner::resetParams constants (bit-exact emulation of the CPU forward-backward, used by the
// fast mode as the fallback of a failed seed forward-backward)
struct LmExConsts {
    float expGo, expGe;
    float vj[16], wj[16], expGeArr[16];
};

// one (query, target) pair; scratch offsets are relative to the simdgroup's scratch slot
struct LmJob {
    int q, t, Q, T, sal, pad;
    LM_I64 fOff, iOff, bOff;  // float / int / byte offsets (floats and ints in elements)
    LM_I64 outOff;            // anchor list offset (elements of the batch's list buffer)
};

struct LmOut {
    float qqLol, qqDi, maxLol, maxAA3Di, normSelf, preScore;
    int A, best;
    int fwbwCalls, fwbwFlagged;
    unsigned fwbwFlags;
    float selScore;  // phaseFinal's selection score of the chosen slot (S0 + LoL total)
};

struct LmSet {
    LM_DPTR(const LM_I64) offset;
    LM_DPTR(const int) length;
    LM_DPTR(const float) x;
    LM_DPTR(const float) y;
    LM_DPTR(const float) z;
    LM_DPTR(const unsigned char) aa;
    LM_DPTR(const unsigned char) ss;
    // per-structure cache (0: none): distance matrices, their offsets, query self scores
    LM_DPTR(const float) dist;
    LM_DPTR(const LM_I64) doff;
    LM_DPTR(const float) self;
};

// kernel parameters (see KParams of the CUDA megakernel; only the fast-mode options are ported)
struct LmParams {
    int multiDomain, numStartAnchors, seedNumber, nSlots;
    int subMin, m3Min, nm, maxSeqTab;
    int fwbwMode;       // 1 fast (the only mode of the Metal port so far)
    int selMode;        // 0 global maxP - margin (CPU), 1 per rectangle, 2 bulk absolute, 3 falling bulk
    float selAbs, selStart, selStep;
    int selSwitch;      // iterations < selSwitch of a seed use selMode 1
    int rankFix;        // new anchors ordered against the whole chain
    int glue;           // refinement FwBw: LoL rows without contributions are zero rows
    int maxIter;        // refinement iterations per seed
    float preScoreMin;  // skip the refinement when the best seed scores below (-inf: off)
    float selMargin;    // the "- 0.1" of the selection threshold
    int flyDist;        // no distance cache: distances on the fly
    int aliasProb;      // seed posteriors share the LoL matrix's memory
    int forceSeed;      // >= 0: refine only the candidate of this rank (seed ranking studies; seedNumber = 1)
    float escalateTheta;  // > 0: refine seeds 2.. only if the first seed's result reaches this eval (opt-in)
    LmExConsts exSeed, exLol;
};

struct LmArgs {
    LmSet qs, ts;
    LmParams kp;
    LM_DPTR(const short) subAA;  // [21 * 21]
    LM_DPTR(const short) m3;     // [21 * 21]
    LM_DPTR(const float) s0;     // combined S0 table (see LolTables::s0)
    LM_DPTR(const float) seqTab; // log(1 + d)
    LM_DPTR(const LmJob) jobs;   // jobs of this dispatch
    LM_DPTR(char) pool;          // scratch pool: slot k at k * slotBytes
    LM_DPTR(unsigned short) outLists;
    LM_DPTR(LmOut) outs;         // indexed like jobs
    LM_DPTR(LM_ATOMIC_INT) counter;
    LM_DPTR(LM_ATOMIC_UINT) stats;  // LOLMETAL_STATS: work counters (0: off), see lolalign.metal kSt*
    LM_DPTR(float) seedDump;        // LOLMETAL_SEEDDUMP: candidate seed features (0: off), kDump* in lolalign.metal
    LM_I64 slotBytes;
    int nJobs;
    int pad;
};

// distance cache kernel arguments
struct LmCacheArgs {
    LmSet s;
    LM_DPTR(const LM_I64) doff;
    LM_DPTR(float) out;
    LM_DPTR(float) self;  // 0: no self scores
    LM_DPTR(const short) subAA;
    LM_DPTR(const short) m3;
    LM_DPTR(const float) s0;
    LM_DPTR(const float) seqTab;
    int n, cut, subMin, m3Min, nm, pad;
};

#ifndef __METAL_VERSION__
}  // namespace metal_shared
}  // namespace lolcuda
#endif
