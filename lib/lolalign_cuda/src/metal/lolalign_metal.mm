// Host side of the Metal backend (see include/lolcuda/lolalign_metal.h, src/metal/lolalign.metal).
//
// Scratch: Apple GPUs give no forward-progress guarantee between threadgroups, so the CUDA scheme
// (one ring buffer / allocator with waits between warps) is replaced by fixed slots: every simdgroup
// of a dispatch owns one slot, sized for the dispatch's largest pair, with as many slots (persistent
// simdgroups) as the pool holds up to the concurrency target. Buffers live in unified memory (no
// copies); the kernels reach them through GPU addresses.
//
// Sharing the GPU with the display: macOS keeps the screen alive only if the window server's GPU
// work gets through. Persistent threadgroups never yield, so a long command buffer starves the
// compositor (a 30 s buffer per 1M-pair chunk got WindowServer killed by its GPU watchdog). A batch
// is therefore cut into pieces of ~LOLMETAL_CB_MS (default 200) ms of estimated GPU time, one command
// buffer each (see prepare() for how the pieces are filled), and the memory footprint is capped (pool <= 25%, distance cache <= 15% of the GPU
// working set).
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include "lolcuda/fwbw_cpuexact.h"
#include "lolcuda/lolalign_metal.h"
#include "lm_shared.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace lolcuda {

using namespace metal_shared;

extern const char* const kLmKernelSource;  // generated from src/metal/*.metal (CMake)

namespace {

constexpr int kCandPerRow = 2;

size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

// scratch of one pair (must match makeCtx in lolalign.metal; fast mode: aliasProb, tight rows)
struct Sz { size_t f, i, b, o; };
struct ScratchSizes {
    int nSA, nSlots;
    bool noDistScratch;  // distance cache or distances on the fly
    int kMegaMaxK;       // LM_MAXK of the kernel
    int padQCp = 0;      // experiments (LOLMETAL_SCRATCH_PAD): extra floats per pair, in units of the forward buffer
    Sz operator()(int Q, int T) const {
        const int L = std::max(Q, T);
        const int nChMax = (T + 32 * kMegaMaxK - 1) / (32 * kMegaMaxK);
        const size_t CpMax = (size_t)std::max(32 * kMegaMaxK * std::max(nChMax, 1), ((T + 7) / 8) * 8);
        Sz s;
        s.f = (size_t)Q * T + (noDistScratch ? 0 : (size_t)Q * Q + (size_t)T * T) + 2 * (L + 8) + 4 * (Q + 8) + nSA + 8 +
              kCandPerRow * Q + 8 + std::min(Q, T) + 8 + 6 * (3 * Q + 4) + 8 + 3 * (size_t)Q * ((T + 15) / 16) + 8 +
              (size_t)Q * CpMax + 4 + 4 * (size_t)Q * std::max(nChMax, 1) + (size_t)padQCp * Q * CpMax;
        s.i = (size_t)Q * 32 * std::max(nChMax, 1) + 2 * (Q + 8) + 2 * Q + 8 + 4 * (std::min(Q, T) + 2) + (Q + 8) +
              2 * (L + 8) + nSA + 8 + 2 * (nSlots + 8) + (Q + 8) + kCandPerRow * Q + 8 + std::min(Q, T) + 8;
        s.b = (size_t)nSlots * (Q + T);
        s.o = 2 * (size_t)std::min(Q, T);
        s.f = align256(s.f); s.i = align256(s.i); s.b = align256(s.b); s.o = align256(s.o);
        return s;
    }
    size_t bytes(int Q, int T) const {
        const Sz s = (*this)(Q, T);
        return (4 * (s.f + s.i) + s.b + 1023) & ~(size_t)1023;
    }
};

// GPU core count from the IORegistry (Metal does not report it); 0 if unknown
int gpuCoreCount() {
    int cores = 0;
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) != KERN_SUCCESS) return 0;
    for (io_object_t s = IOIteratorNext(it); s != 0; s = IOIteratorNext(it)) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(s, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (v != nullptr) {
            if (CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &cores);
            CFRelease(v);
        }
        IOObjectRelease(s);
        if (cores > 0) break;
    }
    IOObjectRelease(it);
    return cores;
}

std::string readFile(const std::string& p) {
    std::ifstream f(p);
    if (!f) throw std::runtime_error("cannot read " + p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int envInt(const char* name, int def) {
    const char* e = getenv(name);
    return e ? atoi(e) : def;
}

}  // namespace

// shared memory; hazards are ordered explicitly (events between the pieces)
constexpr MTLResourceOptions kBufOpts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;

struct LolAlignMetal::Impl {
    LolTables tables;
    LolGpuParams params;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> psAlign = nil, psCache = nil;
    id<MTLBuffer> bSubAA = nil, bM3 = nil, bS0 = nil, bSeqTab = nil;
    int seqTabLen = 0;
    struct Set {
        id<MTLBuffer> offset = nil, length = nil, x = nil, y = nil, z = nil, aa = nil, ss = nil;
        id<MTLBuffer> dist = nil, doff = nil, self = nil;  // per-structure cache
        std::vector<int> hLength;
        LmSet view() const {
            LmSet s{};
            s.offset = offset.gpuAddress; s.length = length.gpuAddress;
            s.x = x.gpuAddress; s.y = y.gpuAddress; s.z = z.gpuAddress; s.aa = aa.gpuAddress; s.ss = ss.gpuAddress;
            s.dist = dist ? dist.gpuAddress : 0; s.doff = doff ? doff.gpuAddress : 0; s.self = self ? self.gpuAddress : 0;
            return s;
        }
        void addTo(NSMutableArray* a) const {
            for (id<MTLBuffer> b : {offset, length, x, y, z, aa, ss, dist, doff, self})
                if (b) [a addObject:b];
        }
    } qset, tset;
    bool cacheTried = false;
    size_t poolBytes = 0;
    id<MTLBuffer> pool = nil;
    int concurrency = 0;  // persistent simdgroups targeted per dispatch
    int warps = 4;        // simdgroups per threadgroup (LM_WARPS)
    int maxK = 4;         // LM_MAXK: columns per lane of the multi-chunk FwBw (1, 2, 4 or 8)
    // Pieces run one after the other (they share the scratch slots). Overlapping consecutive pieces
    // on two queues with two pool halves was tried: the GPU time-slices between the queues instead of
    // co-scheduling them, 2x slower (docs/NOTES.md, Metal section).
    id<MTLEvent> order = nil;
    uint64_t orderValue = 0;
    bool captured = false;  // LOLMETAL_CAPTURE done
    id<MTLBuffer> stats = nil;  // LOLMETAL_STATS counters (kStCount of lolalign.metal), printed at exit
    double cellsPerMs = 3e5;  // GPU speed estimate (Q * T cells per ms; set from the core count, updated per batch)
    double cbMs = 200;        // target GPU time per command buffer

    template <class T>
    id<MTLBuffer> upload(const std::vector<T>& v) {
        const size_t n = std::max<size_t>(v.size() * sizeof(T), 16);
        id<MTLBuffer> b = v.empty() ? [dev newBufferWithLength:n options:kBufOpts]
                                    : [dev newBufferWithBytes:v.data() length:n options:kBufOpts];
        if (!b) throw std::runtime_error("Metal buffer allocation failed");
        return b;
    }
    id<MTLBuffer> alloc(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:kBufOpts];
        if (!b) throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(bytes) + " bytes)");
        return b;
    }
    void buildCache();
};

struct LolAlignMetal::Pending {
    size_t n = 0;
    std::vector<int> order;     // job k = pairs[order[k]]
    std::vector<LmJob> jobs;
    // one piece = one dispatch = one command buffer: jobs [j0, j1) of one size band
    struct Piece { size_t j0, j1; size_t slotBytes; int slots; };
    std::vector<Piece> pieces;
    double cells = 0;  // sum of Q * T (GPU speed estimate)
    size_t o = 0;
    LmParams kp{};
    id<MTLBuffer> bJobs = nil, bOuts = nil, bLists = nil, bCounters = nil, bDump = nil;
    std::vector<id<MTLCommandBuffer>> cbs;
};

LolAlignMetal::LolAlignMetal(const LolTables& tables, const LolGpuParams& params) : impl_(new Impl) {
    Impl& m = *impl_;
    m.tables = tables;
    m.params = params;
    if (params.fwbwMode != LolGpuParams::FwBwMode::Fast)
        throw std::runtime_error("Metal backend: only the fast modes (--fast, --turbo) are implemented");
    if (params.pipeline != LolGpuParams::Pipeline::Mega) throw std::runtime_error("Metal backend: megakernel pipeline only");
    if (params.trace) throw std::runtime_error("Metal backend: no trace support");
    if (params.multiDomain && params.candidateSeeds < 2 * params.refineSeeds)
        throw std::runtime_error("multi-domain mode needs candidateSeeds >= 2 * refineSeeds");
    @autoreleasepool {
        m.dev = MTLCreateSystemDefaultDevice();
        if (!m.dev) throw std::runtime_error("no Metal device");
        m.queue = [m.dev newCommandQueue];
        m.order = [m.dev newEvent];
        // kernel source: built in, or LOLMETAL_SRC_DIR (development: edit without rebuilding)
        std::string src;
        if (const char* d = getenv("LOLMETAL_SRC_DIR")) {
            const std::string dir = d;
            src = "#include <metal_stdlib>\nusing namespace metal;\n" + readFile(dir + "/lm_shared.h") + "\n" +
                  readFile(dir + "/fwbw.metal") + "\n" + readFile(dir + "/lolalign.metal");
        } else {
            src = kLmKernelSource;
        }
        MTLCompileOptions* opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion3_2;
        // the kernels test for NaN / inf: no finite-math assumptions (LOLMETAL_MATH=relaxed: reassociation)
        const char* mm = getenv("LOLMETAL_MATH");
        opt.mathMode = (mm && !strcmp(mm, "relaxed")) ? MTLMathModeRelaxed : MTLMathModeSafe;
        m.warps = std::max(1, envInt("LOLMETAL_WARPS", 4));
        m.maxK = envInt("LOLMETAL_MAXK", 4);
        if (m.maxK != 1 && m.maxK != 2 && m.maxK != 4 && m.maxK != 8) throw std::runtime_error("LOLMETAL_MAXK: 1, 2, 4 or 8");
        opt.preprocessorMacros = @{@"LM_WARPS" : @(m.warps), @"LM_FAST_EXP" : @(envInt("LOLMETAL_FAST_EXP", 0)),
                                   @"LM_MAXK" : @(m.maxK)};
        NSError* err = nil;
        id<MTLLibrary> lib = [m.dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&err];
        if (!lib) throw std::runtime_error(std::string("Metal kernel compilation failed: ") + err.localizedDescription.UTF8String);
        m.psAlign = [m.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"lolalignKernel"] error:&err];
        if (!m.psAlign) throw std::runtime_error(std::string("pipeline lolalignKernel: ") + err.localizedDescription.UTF8String);
        m.psCache = [m.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"distCacheKernel"] error:&err];
        if (!m.psCache) throw std::runtime_error(std::string("pipeline distCacheKernel: ") + err.localizedDescription.UTF8String);
        if (m.psAlign.maxTotalThreadsPerThreadgroup < (NSUInteger)(32 * m.warps))
            throw std::runtime_error("lolalignKernel: too many registers for " + std::to_string(m.warps) +
                                     " simdgroups per threadgroup");

        std::vector<short> sub(21 * 21), m3(21 * 21);
        for (int a = 0; a < 21; ++a)
            for (int b = 0; b < 21; ++b) { sub[a * 21 + b] = tables.subAA[a][b]; m3[a * 21 + b] = (short)tables.m3di[a][b]; }
        m.bSubAA = m.upload(sub);
        m.bM3 = m.upload(m3);
        m.bS0 = m.upload(tables.s0);
        m.bSeqTab = m.upload(tables.seqDist);
        m.seqTabLen = (int)tables.seqDist.size();

        // concurrency target: resident simdgroups (GPU cores x simdgroups per core)
        int cores = gpuCoreCount();
        if (cores <= 0) cores = 16;
        m.concurrency = cores * envInt("LOLMETAL_SG_PER_CORE", 24);
        m.cellsPerMs = 2.5e4 * cores;  // M3 Max (40 cores), SCOPe40 --turbo: ~1.2e6 cells / ms
        m.cbMs = std::max(10, envInt("LOLMETAL_CB_MS", 200));
        if (envInt("LOLMETAL_STATS", 0)) {
            m.stats = m.alloc(64 * sizeof(uint32_t));
            std::memset(m.stats.contents, 0, 64 * sizeof(uint32_t));
        }
    }
}

LolAlignMetal::~LolAlignMetal() {
    if (impl_->stats) {  // LOLMETAL_STATS report (counter layout: kSt* in lolalign.metal)
        const uint32_t* w = (const uint32_t*)impl_->stats.contents;
        double s[32];
        for (int k = 0; k < 32; ++k) s[k] = (double)w[2 * k] + 4294967296.0 * (double)w[2 * k + 1];
        auto pct = [](double a, double b) { return b > 0 ? 100.0 * a / b : 0.0; };
        std::fprintf(stderr, "stats: refinement FwBw %.0f calls, cost %.4g, cheaper orientation %.4g (-%.1f%%), %.0f calls "
                             "transposable with gain\n", s[0], s[1], s[2], pct(s[1] - s[2], s[1]), s[3]);
        std::fprintf(stderr, "stats: seed FwBw %.0f calls, cost %.4g, cheaper orientation %.4g (-%.1f%%), %.0f calls "
                             "transposable with gain\n", s[4], s[5], s[6], pct(s[5] - s[6], s[5]), s[7]);
        static const char* cls[4] = {"R<=64 C<=64", "R<=64 C>64 ", "R>64  C<=64", "R>64  C>64 "};
        for (int k = 0; k < 4; ++k)
            std::fprintf(stderr, "stats:   %s: %5.1f%% of calls, %5.1f%% of cost, cheaper orientation -%.1f%%\n", cls[k],
                         pct(s[8 + k], s[0]), pct(s[12 + k], s[1]), pct(s[12 + k] - s[16 + k], s[12 + k]));
    }
    delete impl_;
}

std::string LolAlignMetal::deviceName() const { return impl_->dev.name.UTF8String; }

void LolAlignMetal::setCommandBufferMs(int ms) { impl_->cbMs = std::max(10, ms); }

void LolAlignMetal::setStructures(const LolStructures& queries, const LolStructures& targets) {
    Impl& m = *impl_;
    if (std::max(queries.maxLen, targets.maxLen) >= m.seqTabLen)
        throw std::runtime_error("seqDist table shorter than the longest structure");
    auto up = [&](const LolStructures& s, Impl::Set& d) {
        std::vector<int64_t> off(s.offset.begin(), s.offset.end());
        d = Impl::Set{};
        d.offset = m.upload(off); d.length = m.upload(s.length);
        d.x = m.upload(s.x); d.y = m.upload(s.y); d.z = m.upload(s.z);
        d.aa = m.upload(s.aa); d.ss = m.upload(s.ss);
        d.hLength = s.length;
    };
    up(queries, m.qset);
    if (&queries == &targets) m.tset = m.qset;
    else up(targets, m.tset);
    m.tset.dist = nil; m.tset.doff = nil; m.tset.self = nil;
    m.cacheTried = false;
    m.pool = nil;
    m.poolBytes = 0;
}

// Per-structure distance matrices and query self scores (distCacheKernel); skipped if they would
// take more than 15% of the GPU working set (or LOLGPU_DIST_CACHE=0).
void LolAlignMetal::Impl::buildCache() {
    if (cacheTried) return;
    cacheTried = true;
    if (const char* e = getenv("LOLGPU_DIST_CACHE"))
        if (atoi(e) == 0) return;
    auto offsets = [](const std::vector<int>& len, std::vector<int64_t>& off) {
        off.resize(len.size());
        int64_t t = 0;
        for (size_t k = 0; k < len.size(); ++k) { off[k] = t; t += (int64_t)len[k] * len[k]; }
        return t;
    };
    std::vector<int64_t> offQ, offT;
    const int64_t nQ = offsets(qset.hLength, offQ);
    const int64_t nT = offsets(tset.hLength, offT);
    const size_t bytes = 4 * (size_t)(nQ + nT) + 8 * (offQ.size() + offT.size()) + 8 * offQ.size();
    if ((double)bytes > 0.15 * (double)dev.recommendedMaxWorkingSetSize) {
        std::fprintf(stderr, "distance cache off (needs %.2f GB)\n", bytes / 1e9);
        return;
    }
    @autoreleasepool {
        id<MTLBuffer> dQ = alloc(4 * (size_t)nQ), dT = alloc(4 * (size_t)nT), self = alloc(8 * offQ.size());
        id<MTLBuffer> oQ = upload(offQ), oT = upload(offT);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        cb.label = @"distcache";  // names for Instruments (profiles separate the kernels by them)
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        enc.label = @"distcache";
        [enc setComputePipelineState:psCache];
        const int nm = tables.m3Max - tables.m3Min + 1;
        auto run = [&](const Set& s, id<MTLBuffer> off, id<MTLBuffer> out, id<MTLBuffer> selfB, int n, int cut) {
            LmCacheArgs a{};
            a.s = s.view(); a.doff = off.gpuAddress; a.out = out.gpuAddress; a.self = selfB ? selfB.gpuAddress : 0;
            a.subAA = bSubAA.gpuAddress; a.m3 = bM3.gpuAddress; a.s0 = bS0.gpuAddress; a.seqTab = bSeqTab.gpuAddress;
            a.n = n; a.cut = cut; a.subMin = tables.subMin; a.m3Min = tables.m3Min; a.nm = nm;
            NSMutableArray* res = [NSMutableArray arrayWithObjects:off, out, bSubAA, bM3, bS0, bSeqTab, nil];
            if (selfB) [res addObject:selfB];
            s.addTo(res);
            for (id<MTLBuffer> b in res) [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            const NSUInteger threads = 32 * (NSUInteger)std::max(1, std::min(n, 8192));
            [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        run(qset, oQ, dQ, self, (int)offQ.size(), 1);
        run(tset, oT, dT, nil, (int)offT.size(), 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error(std::string("distance cache kernel: ") + cb.error.localizedDescription.UTF8String);
        qset.dist = dQ; qset.doff = oQ; qset.self = self;
        tset.dist = dT; tset.doff = oT; tset.self = nil;
    }
}

namespace {
LmParams makeParams(const LolAlignMetal::Impl& m, bool fly) {
    const LolGpuParams& P = m.params;
    LmParams kp{};
    kp.multiDomain = P.multiDomain;
    kp.numStartAnchors = P.candidateSeeds;
    kp.seedNumber = P.refineSeeds;
    kp.nSlots = std::max(P.candidateSeeds, 2 * P.refineSeeds);
    kp.subMin = m.tables.subMin; kp.m3Min = m.tables.m3Min; kp.nm = m.tables.m3Max - m.tables.m3Min + 1;
    kp.maxSeqTab = m.seqTabLen;
    kp.fwbwMode = 1;
    // turbo: single-domain greedy-then-bulk with an iteration cap; multi-domain per-rectangle threshold
    // without a cap (docs/NOTES.md 26); same defaults and LOLGPU_* overrides as the CUDA backend
    const bool turboMd = P.turbo && P.multiDomain != 0;
    auto envF = [](const char* n, float d) { const char* e = getenv(n); return e ? (float)atof(e) : d; };
    kp.selMode = envInt("LOLGPU_SEL_MODE", P.turbo ? (turboMd ? 1 : 2) : 0);
    kp.selMargin = envF("LOLGPU_SEL_MARGIN", 0.1f);
    kp.selAbs = envF("LOLGPU_SEL_ABS", P.turbo ? P.turboBulk : 0.0f);
    kp.selStart = envF("LOLGPU_SEL_START", 0.9f);
    kp.selStep = envF("LOLGPU_SEL_STEP", 0.1f);
    kp.selSwitch = envInt("LOLGPU_SEL_SWITCH", P.turbo && !turboMd ? P.turboGreedy : 0);
    kp.rankFix = envInt("LOLGPU_RANK_FIX", P.turbo ? 1 : 0);
    kp.maxIter = envInt("LOLGPU_MAX_ITER", P.turbo && !turboMd ? P.turboMaxIter : 1000);
    kp.glue = envInt("LOLGPU_GLUE", P.turbo ? 1 : 0);
    kp.preScoreMin = envF("LOLGPU_PRESCORE", P.preScoreMin);
    kp.flyDist = fly ? 1 : 0;
    kp.aliasProb = 1;
    // seed ranking studies: refine only the candidate of rank LOLGPU_FORCE_SEED (0 = top-ranked)
    kp.forceSeed = envInt("LOLGPU_FORCE_SEED", -1);
    kp.escalateTheta = envF("LOLGPU_ESCALATE", P.escalateTheta);
    if (kp.forceSeed >= 0) {
        kp.seedNumber = 1;
        if (kp.forceSeed + (P.multiDomain ? 2 : 1) > kp.numStartAnchors)
            throw std::runtime_error("LOLGPU_FORCE_SEED beyond the candidate seeds");
    }
    auto ex = [](float go, float ge, float T) {
        const cpuexact::Consts c = cpuexact::makeConsts(go, ge, T, true);
        LmExConsts e{};
        e.expGo = c.expGo; e.expGe = c.expGe;
        for (int k = 0; k < 16; ++k) { e.vj[k] = c.vj[k]; e.wj[k] = c.wj[k]; e.expGeArr[k] = c.expGeArr[k]; }
        return e;
    };
    kp.exSeed = ex(-6.0f, -3.0f, 2.0f);
    kp.exLol = ex(-1.5f, -0.0f, 4.0f);
    return kp;
}
}  // namespace

std::shared_ptr<LolAlignMetal::Pending> LolAlignMetal::prepare(const std::vector<LolGpuPair>& pairs) {
    Impl& m = *impl_;
    const LolGpuParams& P = m.params;
    const int nSA = P.candidateSeeds;
    const int nSlots = std::max(nSA, 2 * P.refineSeeds);
    m.buildCache();
    const bool cached = m.qset.dist != nil;
    const ScratchSizes sizes{nSA, nSlots, true, m.maxK, envInt("LOLMETAL_SCRATCH_PAD", 0)};
    const int kMegaMaxKHost = m.maxK;  // cache or distances on the fly: no distance scratch
    if (m.poolBytes == 0) {
        size_t pool = P.memBudget;
        if (pool == 0) {
            // a quarter of the GPU working set (an upper bound: the pool grows to what the bands need)
            pool = (size_t)(0.25 * (double)m.dev.recommendedMaxWorkingSetSize);
        }
        m.poolBytes = pool & ~(size_t)1023;
        if (const char* e = getenv("LOLMETAL_VERBOSE"))
            if (atoi(e)) std::fprintf(stderr, "metal: %s, scratch pool %.2f GB, concurrency target %d simdgroups\n",
                                      m.dev.name.UTF8String, m.poolBytes / 1e9, m.concurrency);
    }
    auto pd = std::make_shared<Pending>();
    pd->kp = makeParams(m, !cached);
    const size_t n = pairs.size();
    pd->n = n;
    std::vector<size_t> bytes(n);
    std::vector<long long> cells(n);
    for (size_t k = 0; k < n; ++k) {
        const int Q = m.qset.hLength[pairs[k].q], T = m.tset.hLength[pairs[k].t];
        if (Q > 65536 || T > 65536) throw std::runtime_error("protein longer than 65,536 residues");
        // the kernels index a pair's matrices and scratch with 32-bit offsets (64-bit integer arithmetic is
        // several instructions on Apple GPUs): Q * T and the forward buffer must stay below 2^31 elements
        if ((double)Q * (double)std::max(T + 64 * kMegaMaxKHost, T) >= 2147483647.0)
            throw std::runtime_error("pair too large for 32-bit scratch offsets (" + std::to_string(Q) + " x " +
                                     std::to_string(T) + ")");
        bytes[k] = sizes.bytes(Q, T);
        cells[k] = (long long)Q * T;
    }
    // Pieces: the pairs by size (largest first) in slices of ~cbMs of estimated GPU time. A piece ends
    // when its slowest pair does, so the smallest pairs (LOLMETAL_FILL, default 20%) are held back and
    // shared out as fillers at the ends of the pieces: the pieces drain on short jobs. A piece's slot
    // size is its largest pair, so the slot memory follows the actual pair sizes.
    std::vector<int> byCells(n);
    for (size_t k = 0; k < n; ++k) byCells[k] = (int)k;
    // experiment (LOLMETAL_ORDER_QUERY=1): pairs grouped by query, so concurrent simdgroups share the
    // query's distance matrix in the caches (largest first within a query, no fillers)
    const bool byQuery = envInt("LOLMETAL_ORDER_QUERY", 0) != 0;
    std::sort(byCells.begin(), byCells.end(), [&](int a, int b) {
        if (byQuery && pairs[a].q != pairs[b].q) return pairs[a].q < pairs[b].q;
        return cells[a] != cells[b] ? cells[a] > cells[b] : bytes[a] > bytes[b];
    });
    const char* fe = getenv("LOLMETAL_FILL");
    const double fillFrac = byQuery ? 0.0 : std::min(0.9, std::max(0.0, fe ? atof(fe) : 0.2));
    const size_t nMain = n - (size_t)(fillFrac * (double)n);
    double mainCells = 0, fillCells = 0;
    for (size_t k = 0; k < n; ++k) (k < nMain ? mainCells : fillCells) += (double)cells[byCells[k]];
    const size_t poolB = m.poolBytes;
    const int W = m.warps;
    const int target = std::max(W, m.concurrency / W * W);
    const double pieceCells = m.cellsPerMs * m.cbMs * (mainCells > 0 ? mainCells / (mainCells + fillCells) : 1.0);
    pd->order.clear();
    pd->order.reserve(n);
    size_t f0 = nMain;  // next filler
    double mainDone = 0;
    for (size_t k = 0; k < nMain || f0 < n;) {
        const size_t p0 = pd->order.size();
        double c = 0;
        while (k < nMain && (c == 0 || c < pieceCells)) { c += (double)cells[byCells[k]]; pd->order.push_back(byCells[k++]); }
        mainDone += c;
        // fillers in proportion to the main work done so far (all of them with the last piece)
        const size_t fEnd = k >= nMain ? n
                          : nMain + (size_t)((double)(n - nMain) * (mainCells > 0 ? mainDone / mainCells : 1.0));
        while (f0 < fEnd) pd->order.push_back(byCells[f0++]);
        const size_t p1 = pd->order.size();
        if (p1 == p0) break;
        size_t S = 0;
        for (size_t q = p0; q < p1; ++q) S = std::max(S, bytes[pd->order[q]]);
        if (S * W > poolB)
            throw std::runtime_error("scratch pool too small for a pair needing " + std::to_string(S >> 20) + " MB");
        const int fit = std::max(W, (int)std::min<size_t>(poolB / S, (size_t)target) / W * W);
        const int slots = (int)std::min<size_t>((size_t)fit, (p1 - p0 + W - 1) / W * W);
        pd->pieces.push_back({p0, p1, S, std::max(slots, W)});
    }
    for (size_t k = 0; k < n; ++k) pd->cells += (double)cells[k];
    pd->jobs.resize(n);
    size_t o = 0;
    for (size_t k = 0; k < n; ++k) {
        const LolGpuPair& pr = pairs[pd->order[k]];
        const int Q = m.qset.hLength[pr.q], T = m.tset.hLength[pr.t];
        const Sz s = sizes(Q, T);
        LmJob& j = pd->jobs[k];
        j.q = pr.q; j.t = pr.t; j.Q = Q; j.T = T; j.sal = pr.sal; j.pad = 0;
        j.fOff = 0;
        j.iOff = (int64_t)s.f;
        j.bOff = (int64_t)(4 * (s.f + s.i));
        j.outOff = (int64_t)o;
        o += s.o;
    }
    pd->o = o;
    return pd;
}

void LolAlignMetal::launch(const std::shared_ptr<Pending>& pd) {
    Impl& m = *impl_;
    const size_t n = pd->n;
    if (n == 0) return;
    @autoreleasepool {
        // the pool grows to what the pieces need (allocating the whole budget up front costs seconds
        // of page zeroing and memory the rest of the system may need)
        size_t need = 0;
        for (const Pending::Piece& pc : pd->pieces) need = std::max(need, pc.slotBytes * (size_t)pc.slots);
        if (m.pool == nil || m.pool.length < need) {
            if (m.pool != nil && m.orderValue > 0) {  // earlier pieces may still use the old pool
                id<MTLCommandBuffer> w = [m.queue commandBuffer];
                [w encodeWaitForEvent:m.order value:m.orderValue];
                [w commit];
                [w waitUntilCompleted];
            }
            const size_t old = m.pool != nil ? m.pool.length : 0;
            m.pool = nil;
            m.pool = m.alloc(std::min(m.poolBytes, std::max(need, old * 2)));
        }
        pd->bJobs = m.upload(pd->jobs);
        pd->bOuts = m.alloc(n * sizeof(LmOut));
        pd->bLists = m.alloc(std::max<size_t>(pd->o, 1) * sizeof(uint16_t));
        pd->bCounters = m.alloc(pd->pieces.size() * sizeof(int));
        std::memset(pd->bCounters.contents, 0, pd->pieces.size() * sizeof(int));
        NSMutableArray* res = [NSMutableArray arrayWithObjects:m.pool, m.bSubAA, m.bM3, m.bS0, m.bSeqTab, pd->bJobs,
                                                               pd->bOuts, pd->bLists, pd->bCounters, nil];
        if (m.stats) [res addObject:m.stats];
        const size_t dumpStride = (size_t)pd->kp.numStartAnchors * 9;  // dumpStride() of lolalign.metal
        if (getenv("LOLMETAL_SEEDDUMP")) {
            pd->bDump = m.alloc(n * dumpStride * sizeof(float));
            [res addObject:pd->bDump];
        }
        m.qset.addTo(res);
        m.tset.addTo(res);
        // LOLMETAL_CAPTURE=file.gputrace (with MTL_CAPTURE_ENABLED=1): GPU capture of one piece,
        // for Xcode's shader profiler. A piece from the middle of the first batch (typical pair sizes).
        size_t capPiece = (size_t)-1;
        const char* capPath = getenv("LOLMETAL_CAPTURE");
        if (capPath && !m.captured && !pd->pieces.empty()) {
            capPiece = pd->pieces.size() / 2;
            m.captured = true;
        }
        for (size_t pi = 0; pi < pd->pieces.size(); ++pi) {
            const Pending::Piece& pc = pd->pieces[pi];
            if (pi == capPiece) {
                MTLCaptureDescriptor* cd = [MTLCaptureDescriptor new];
                cd.captureObject = m.queue;
                cd.destination = MTLCaptureDestinationGPUTraceDocument;
                cd.outputURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:capPath]];
                NSError* err = nil;
                if (![[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:cd error:&err])
                    std::fprintf(stderr, "GPU capture failed: %s (set MTL_CAPTURE_ENABLED=1)\n",
                                 err ? err.localizedDescription.UTF8String : "unknown");
            }
            id<MTLCommandBuffer> cb = [m.queue commandBuffer];
            cb.label = @"lolalign";
            // pieces share the scratch slots: each runs after the previous one (also across batches)
            if (m.orderValue > 0) [cb encodeWaitForEvent:m.order value:m.orderValue];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc.label = @"lolalign";
            [enc setComputePipelineState:m.psAlign];
            for (id<MTLBuffer> b in res) [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            LmArgs a{};
            a.qs = m.qset.view(); a.ts = m.tset.view(); a.kp = pd->kp;
            a.subAA = m.bSubAA.gpuAddress; a.m3 = m.bM3.gpuAddress; a.s0 = m.bS0.gpuAddress; a.seqTab = m.bSeqTab.gpuAddress;
            a.jobs = pd->bJobs.gpuAddress + pc.j0 * sizeof(LmJob);
            a.outs = pd->bOuts.gpuAddress + pc.j0 * sizeof(LmOut);
            a.pool = m.pool.gpuAddress;
            a.outLists = pd->bLists.gpuAddress;
            a.counter = pd->bCounters.gpuAddress + pi * sizeof(int);
            a.stats = m.stats ? m.stats.gpuAddress : 0;
            a.seedDump = pd->bDump ? pd->bDump.gpuAddress + pc.j0 * dumpStride * sizeof(float) : 0;
            a.slotBytes = (int64_t)pc.slotBytes;
            a.nJobs = (int)(pc.j1 - pc.j0);
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(pc.slots / m.warps, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * m.warps, 1, 1)];
            [enc endEncoding];
            [cb encodeSignalEvent:m.order value:++m.orderValue];
            [cb commit];
            pd->cbs.push_back(cb);
            if (pi == capPiece && [MTLCaptureManager sharedCaptureManager].isCapturing) {
                [cb waitUntilCompleted];
                [[MTLCaptureManager sharedCaptureManager] stopCapture];
                std::fprintf(stderr, "GPU capture of %zu pairs written to %s\n", pc.j1 - pc.j0, capPath);
            }
        }
    }
}

void LolAlignMetal::finish(const std::shared_ptr<Pending>& pd) {
    Impl& m = *impl_;
    lastMs_ = 0;
    if (pd->n == 0 || pd->cbs.empty()) return;
    [pd->cbs.back() waitUntilCompleted];
    double ms = 0, maxMs = 0;
    for (id<MTLCommandBuffer> cb : pd->cbs) {
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError)
            throw std::runtime_error(std::string("Metal command buffer failed: ") +
                                     (cb.error ? cb.error.localizedDescription.UTF8String : "unknown error"));
        const double t = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        ms += t;
        maxMs = std::max(maxMs, t);
    }
    lastMs_ = ms;
    if (envInt("LOLMETAL_VERBOSE", 0))
        std::fprintf(stderr, "\nmetal batch: %zu pairs, %zu command buffers (longest %.0f ms, mean %.0f ms), pool %.2f GB\n",
                     pd->n, pd->cbs.size(), maxMs, ms / pd->cbs.size(), m.pool.length / 1e9);
    // speed estimate for the piece size of later batches (only from batches large enough to fill the GPU)
    if (ms > 50 && pd->cells > 0) m.cellsPerMs = 0.5 * m.cellsPerMs + 0.5 * pd->cells / ms;
    pd->cbs.clear();
}

std::vector<LolGpuRaw> LolAlignMetal::results(const Pending& pd, size_t nPairs) const {
    std::vector<LolGpuRaw> results(nPairs);
    if (pd.n == 0) return results;
    const LmOut* outs = (const LmOut*)pd.bOuts.contents;
    const uint16_t* lists = (const uint16_t*)pd.bLists.contents;
    for (size_t k = 0; k < pd.n; ++k) {
        LolGpuRaw& r = results[pd.order[k]];
        const LmOut& jo = outs[k];
        r.qqLolSum = jo.qqLol; r.qqDiSum = jo.qqDi; r.maxLolScore = jo.maxLol; r.maxAA3Di = jo.maxAA3Di;
        r.preScore = jo.preScore; r.normSelf = jo.normSelf; r.anchorLength = jo.A; r.bestSlot = jo.best;
        r.fwbwCalls = jo.fwbwCalls; r.fwbwFlagged = jo.fwbwFlagged; r.fwbwFlags = jo.fwbwFlags;
        r.selScore = jo.selScore;
        if (pd.bDump) {
            const size_t st = (size_t)pd.kp.numStartAnchors * 9;
            const float* f = (const float*)pd.bDump.contents + k * st;
            r.seedFeatures.assign(f, f + st);
        }
        const uint16_t* l = lists + pd.jobs[k].outOff;
        r.aq.assign(l, l + jo.A);
        r.at.assign(l + jo.A, l + 2 * jo.A);
    }
    return results;
}

std::vector<LolGpuRaw> LolAlignMetal::align(const std::vector<LolGpuPair>& pairs) {
    const std::shared_ptr<Pending> pd = prepare(pairs);
    launch(pd);
    finish(pd);
    return results(*pd, pairs.size());
}

}  // namespace lolcuda
