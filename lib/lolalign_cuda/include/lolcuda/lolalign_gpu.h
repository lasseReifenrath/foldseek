// GPU LoL-align (M2-M4): seed selection, iterative refinement and final scoring on the device,
// one warp per (query, target) pair. Mirrors LoLAlign::align() of the Foldseek tree, including
// the quirks listed in docs/NOTES.md. The host only builds the CIGAR / result record.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace lolcuda {

struct LolGpuParams {
    int multiDomain = 1;
    int candidateSeeds = 10;
    int refineSeeds = 3;
    bool trace = false;            // record the CPU trace format (docs/NOTES.md, ref/lol_dump.h)
    // Forward-backward implementation:
    //   Exact  - warp-parallel, bit-exact emulation of the CPU FwBwAligner (default)
    //   Fast   - own scaling scheme, more accurate than the CPU but not bit-identical
    //   Serial - single-thread bit-exact emulation (slow; reference for Exact)
    //   Hybrid - Exact for the seed pass (full matrix, decides the seeds), Fast for refinement
    enum class FwBwMode { Exact, Fast, Serial, Hybrid };
    FwBwMode fwbwMode = FwBwMode::Exact;
    // Execution: Mega - one persistent warp per pair runs the whole alignment;
    //            Batched - all pairs of a batch advance phase by phase, the forward-backward runs
    //                      over the rectangles of all pairs at once (bucketed by width)
    enum class Pipeline { Mega, Batched };
    Pipeline pipeline = Pipeline::Mega;
    size_t traceWordsPerPair = 1 << 20;
    size_t memBudget = 0;          // scratch pool in bytes; 0 = sized from the free device memory (NOTES 46)
    size_t batchSetBytes = 0;      // per-batch structure sets (prepare(pairs, qs, ts)): the largest set size a
                                   // batch may carry, reserved next to the pool; 0 = the first batch's
    // Refinement anchor selection (Fast / Hybrid only; Exact and Serial always follow the CPU).
    // CPU: per iteration every free cell with P >= maxP - 0.1. Turbo (docs/NOTES.md 20-22): the first
    // turboGreedy iterations of a seed per rectangle, afterwards all cells with P >= turboBulk at once,
    // rows without LoL contributions glued, at most turboMaxIter iterations per seed; new anchors are
    // checked against the whole chain (the last gap rectangle can reach past anchors below maxLol).
    // Multi-domain: per-rectangle threshold and glue only (bulk selection and the iteration cap cost
    // sensitivity on full-length proteins, docs/NOTES.md 26).
    bool turbo = false;
    int turboGreedy = 2;
    float turboBulk = 0.7f;
    int turboMaxIter = 8;
    // Pre-score (Fast / Hybrid only, like GTalign's --pre-score): pairs whose best candidate seed has
    // a Kadane LoL score below preScoreMin keep the seed anchors and skip the refinement
    // (docs/NOTES.md 28: 133 costs ~0.5% of the SCOPe40 all-vs-all sensitivity). -inf = off.
    float preScoreMin = -std::numeric_limits<float>::infinity();
    // Seed escalation (Metal backend, opt-in): refine the best-ranked seed; the other seeds only if its
    // result reaches eval >= escalateTheta (docs/NOTES.md 54: theta 0.02 ~1.55x, -0.5% superfamily). 0 = off.
    float escalateTheta = 0.0f;
    // Graded refinement (Fast / Hybrid): pairs whose pre-score is below gradedMin refine only their
    // best seed instead of refineSeeds (the other seeds keep their seed anchors). -inf = off.
    float gradedMin = -std::numeric_limits<float>::infinity();
    // Fast forward-backward of the megakernel stores its forward mantissas as bfloat16: half the
    // largest per-pair buffer and its traffic (docs/NOTES.md 35, 41, 44). -1: on for turbo, 0 off, 1 on
    // (fast mode only; exact / hybrid always use float).
    int fwdBf16 = -1;
    // Pre-screen (Fast / Hybrid, megakernel): pairs whose best ungapped 3Di+AA diagonal segment (S0,
    // Kadane over all diagonals) scores below preScreenMin skip the seed and the refinement and are not
    // reported (docs/NOTES.md 34). -inf = off.
    float preScreenMin = -std::numeric_limits<float>::infinity();
};

// Substitution tables exactly as LoLAlign uses them.
struct LolTables {
    short subAA[21][21];   // SubstitutionMatrix(blosum62, 1.4).subMatrix
    float m3di[21][21];    // LoLAlign::scoringMatrix3Di (row/col 20 = 0)
    // s0[sub - subMin][m3 - m3Min] = static_cast<float>(sub * 1.4 + m3 * 2.1), filled by makeTables
    int subMin = 0, subMax = 0, m3Min = 0, m3Max = 0;
    std::vector<float> s0;
    std::vector<float> seqDist;  // seqDist[d] = log(1 + d) as computed by the CPU (float std::log)
};
// Fills s0 / seqDist with host arithmetic identical to the CPU code (compiled like Foldseek).
void makeTables(LolTables& t, int maxLen);

// Packed structures (one set for queries, one for targets; may be the same object).
struct LolStructures {
    std::vector<long long> offset;
    std::vector<int> length;
    std::vector<float> x, y, z;
    std::vector<unsigned char> aa, ss;  // numeric alphabets (Sequence::numSequence)
    std::vector<char> aaChar;           // amino-acid letters (for sequence identity)
    int maxLen = 0;
    void add(const float* x, const float* y, const float* z, const unsigned char* aa, const unsigned char* ss,
             const char* aaChar, int L);
    size_t size() const { return length.size(); }
};

struct LolGpuPair {
    int q = 0, t = 0;  // indices into the query / target set
    int sal = 3;       // start-anchor length (driver rule, see lolref::startAnchorLength)
};

// Raw device output; finalize() turns it into the Matcher::result_t-equivalent record.
struct LolGpuRaw {
    float qqLolSum = 0, qqDiSum = 0;      // initQuery partial sums
    float preScore = 0;                    // best seed's Kadane LoL score (fast modes: pre-score, LOLGPU_PRESCORE)
    float selScore = 0;                    // Metal: phaseFinal's selection score of the chosen slot (S0 + LoL)
    std::vector<float> seedFeatures;       // Metal, LOLMETAL_SEEDDUMP: candidate seed features (lolalign.metal kDump*)
    float screen = 0;                      // best ungapped S0 diagonal segment (pre-screen; computed when enabled)
    int screened = 0;                      // 1: removed by the pre-screen (no alignment)
    float maxLolScore = 0, maxAA3Di = 0, normSelf = 0;
    int anchorLength = 0, bestSlot = 0;
    // fast forward-backward numerics (only counted in Fast mode): calls, calls whose result was
    // rejected (maxP forced to 0 -> temperature retry), OR of lolcuda::FwBwFlag reasons
    int fwbwCalls = 0, fwbwFlagged = 0;
    unsigned fwbwFlags = 0;
    long long cyclesTotal = 0, cyclesFwbw = 0;  // profiling (SM clock cycles of the pair's warp)
    // per phase: 0 setup (distances, S0, self score), 1 seed FwBw, 2 seed candidates, 3 LoL update,
    // 4 refinement FwBw, 5 anchor selection, 6 bookkeeping (rects, addSeq, ...), 7 final scoring
    long long phase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    long long rectCyc[5] = {0, 0, 0, 0, 0}, rectCells[5] = {0, 0, 0, 0, 0}, rectCnt[5] = {0, 0, 0, 0, 0};
    std::vector<int> aq, at;              // aligned positions of the best slot (ascending)
    std::vector<uint32_t> trace;          // encoded trace records
};

struct LolRecord {
    float eval = 0;
    int score = 0;
    float seqId = 0, qcov = 0, dbcov = 0;
    int qStart = 0, qEnd = 0, dbStart = 0, dbEnd = 0, qLen = 0, dbLen = 0, alnLength = 0;
    std::string backtrace;
};

LolRecord finalizeRecord(const LolGpuRaw& raw, const char* qSeq, int Q, const char* tSeq, int T, int multiDomain);
// Formats the encoded trace like ref/lol_dump.h (the "P" header is written by the caller).
std::string formatTrace(const LolGpuRaw& raw);

// free device memory in bytes (cudaMemGetInfo)
size_t deviceFreeBytes();

class LolAlignGpu {
public:
    LolAlignGpu(const LolTables& tables, const LolGpuParams& params);
    ~LolAlignGpu();
    LolAlignGpu(const LolAlignGpu&) = delete;
    LolAlignGpu& operator=(const LolAlignGpu&) = delete;

    // Uploads structure sets (targets may alias queries).
    void setStructures(const LolStructures& queries, const LolStructures& targets);
    std::vector<LolGpuRaw> align(const std::vector<LolGpuPair>& pairs);
    // align() in stages (megakernel pipeline): prepare() is host work only and may run on another host
    // thread while a launched batch executes (after the first call, which sets up the device state);
    // launch() starts the kernel asynchronously; finish() waits and downloads (lastKernelMs() is then
    // that batch's kernel time); results() assembles the outputs on the host. One batch in flight.
    struct Pending;
    std::shared_ptr<Pending> prepare(const std::vector<LolGpuPair>& pairs);
    // A batch with its own structures (pairs index into qs / ts; setStructures() is not needed): they are
    // uploaded by launch() and freed after the batch, so the sets of all batches together may exceed
    // the device memory. qs / ts must stay valid until launch() returns. No distance cache (distances
    // on the fly); the query self scores are computed per batch.
    std::shared_ptr<Pending> prepare(const std::vector<LolGpuPair>& pairs, const LolStructures& qs, const LolStructures& ts);
    void launch(const std::shared_ptr<Pending>& pending);
    void finish(const std::shared_ptr<Pending>& pending);
    std::vector<LolGpuRaw> results(const Pending& pending, size_t nPairs) const;
    double lastKernelMs() const { return lastMs_; }
    double idleMs() const { return idleMs_; }  // GPU idle between consecutive megakernel launches
    // batched pipeline: GPU time per phase (0 setup+seed, 1 prepare, 2 FwBw packed, 3 FwBw warp,
    // 4 FwBw exact, 5 finish, 6 final)
    const double* phaseMs() const { return phaseMs_; }

    struct Impl;

private:
    Impl* impl_;
    double lastMs_ = 0;
    double idleMs_ = 0;
    void* lastE1_ = nullptr;  // cudaEvent_t of the previous launch's kernel end
    double phaseMs_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

}  // namespace lolcuda
