// GPU LoL-align runner: all-vs-all (or --max-pairs) between two Foldseek databases.
// usage: lolgpu_run <foldseekDir> <queryDb> <targetDb> <out.tsv> [--trace trace.txt] [--multidomain 0|1]
//                   [--max-pairs N] [--pairs qt.tsv] [--chunk-pairs N] [--mem-gb G] [--refine-seeds N] [--candidate-seeds N] [--fast | --turbo | --hybrid | --serial-exact] [--pre-score S] [--graded S] [--batched]
// FwBw: bit-exact warp-parallel emulation of the CPU by default; --fast uses the own (more
// accurate, not bit-identical) scheme, --serial-exact the single-thread reference emulation.
// --turbo: --fast plus the faster refinement anchor selection (LolGpuParams::turbo).
// --pre-score S: fast modes skip the refinement of pairs whose best seed scores below S (e.g. 133).
// Output format identical to lolref_run (query target eval score seqId qcov dbcov qstart qend
// tstart tend alnlen cigar; 0-based positions).
#include "cpu_lolalign.h"
#include "foldseek_db.h"
#include "lol_tables.h"
#include "lolcuda/lolalign_gpu.h"

#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace lolref;
using namespace lolcuda;

static void pack(const FoldseekDb& db, const CpuLolAligner& enc, LolStructures& out) {
    std::vector<unsigned char> aa, ss;
    for (size_t i = 0; i < db.size(); ++i) {
        const Structure& s = db[i];
        enc.encode(s, aa, ss);
        out.add(s.x.data(), s.y.data(), s.z.data(), aa.data(), ss.data(), s.aa.data(), s.length());
    }
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s foldseekDir queryDb targetDb out.tsv [--trace f] [--multidomain 0|1] "
                             "[--max-pairs N] [--pairs qt.tsv] [--chunk-pairs N] [--mem-gb G] [--refine-seeds N] [--candidate-seeds N] [--fast | --turbo | --hybrid | --serial-exact] [--pre-score S] [--graded S] [--batched]\n", argv[0]);
        return 1;
    }
    const std::string fsDir = argv[1];
    std::string tracePath;
    long long maxPairs = -1;
    std::string pairFile;
    size_t chunkPairs = 1000000;
    LolGpuParams gp;
    for (int a = 5; a < argc; ++a) {
        if (!std::strcmp(argv[a], "--trace") && a + 1 < argc) tracePath = argv[++a];
        else if (!std::strcmp(argv[a], "--multidomain") && a + 1 < argc) gp.multiDomain = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--max-pairs") && a + 1 < argc) maxPairs = std::atoll(argv[++a]);
        else if (!std::strcmp(argv[a], "--pairs") && a + 1 < argc) pairFile = argv[++a];
        else if (!std::strcmp(argv[a], "--chunk-pairs") && a + 1 < argc) chunkPairs = (size_t)std::atoll(argv[++a]);
        else if (!std::strcmp(argv[a], "--fast")) gp.fwbwMode = LolGpuParams::FwBwMode::Fast;
        else if (!std::strcmp(argv[a], "--turbo")) { gp.fwbwMode = LolGpuParams::FwBwMode::Fast; gp.turbo = true; }
        else if (!std::strcmp(argv[a], "--hybrid")) gp.fwbwMode = LolGpuParams::FwBwMode::Hybrid;
        else if (!std::strcmp(argv[a], "--batched")) gp.pipeline = LolGpuParams::Pipeline::Batched;
        else if (!std::strcmp(argv[a], "--serial-exact") || !std::strcmp(argv[a], "--parity"))
            gp.fwbwMode = LolGpuParams::FwBwMode::Serial;
        else if (!std::strcmp(argv[a], "--mem-gb") && a + 1 < argc) gp.memBudget = (size_t)(std::atof(argv[++a]) * (1ull << 30));
        else if (!std::strcmp(argv[a], "--refine-seeds") && a + 1 < argc) gp.refineSeeds = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--candidate-seeds") && a + 1 < argc) gp.candidateSeeds = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--pre-score") && a + 1 < argc) gp.preScoreMin = (float)std::atof(argv[++a]);
        else if (!std::strcmp(argv[a], "--graded") && a + 1 < argc) gp.gradedMin = (float)std::atof(argv[++a]);
        else if (!std::strcmp(argv[a], "--pre-screen") && a + 1 < argc) gp.preScreenMin = (float)std::atof(argv[++a]);
    }
    gp.trace = !tracePath.empty();
    if (gp.trace && (gp.memBudget == 0 || gp.memBudget > (2ull << 30))) gp.memBudget = 2ull << 30;

    auto tl0 = std::chrono::steady_clock::now();
    FoldseekDb qdb(argv[2]);
    FoldseekDb tdb(argv[3]);
    LolParams cp;
    cp.multiDomain = gp.multiDomain;
    cp.refineSeeds = gp.refineSeeds;
    cp.candidateSeeds = gp.candidateSeeds;
    CpuLolAligner enc(fsDir, qdb.maxSeqLen(), tdb.maxSeqLen(), cp);

    LolTables tab;
    for (int a = 0; a < 21; ++a)
        for (int b = 0; b < 21; ++b) {
            tab.subAA[a][b] = (a < enc.aaAlphabetSize() && b < enc.aaAlphabetSize()) ? enc.aaScore(a, b) : 0;
            tab.m3di[a][b] = 0.0f;
        }
    float m3[20][20];
    get3DiTable(m3);
    for (int a = 0; a < 20; ++a)
        for (int b = 0; b < 20; ++b) tab.m3di[a][b] = m3[a][b];
    const int maxLen = std::max(qdb.maxSeqLen(), tdb.maxSeqLen());
    makeTables(tab, 2 * maxLen + 16);

    LolStructures qs, ts;
    pack(qdb, enc, qs);
    pack(tdb, enc, ts);
    LolAlignGpu gpu(tab, gp);
    // LOLGPU_BATCH_SETS=1: every chunk uploads only its own structures (prepare(pairs, qs, ts); the way
    // a search whose structures exceed the device memory runs); else all structures once
    const bool batchSets = getenv("LOLGPU_BATCH_SETS") && std::atoi(getenv("LOLGPU_BATCH_SETS")) != 0;
    if (!batchSets) gpu.setStructures(qs, ts);
    struct BatchSets {
        LolStructures q, t;
        std::vector<LolGpuPair> pairs;  // indices into q / t
    };
    auto makeBatch = [&](const std::vector<LolGpuPair>& pairs, BatchSets& b) {
        b.q = LolStructures(); b.t = LolStructures(); b.pairs = pairs;
        std::unordered_map<int, int> mq, mt;
        auto copy = [](const LolStructures& src, int i, LolStructures& dst) {
            const size_t o = (size_t)src.offset[i];
            dst.add(&src.x[o], &src.y[o], &src.z[o], &src.aa[o], &src.ss[o], &src.aaChar[o], src.length[i]);
        };
        for (LolGpuPair& pr : b.pairs) {
            auto iq = mq.find(pr.q);
            if (iq == mq.end()) { iq = mq.emplace(pr.q, (int)b.q.size()).first; copy(qs, pr.q, b.q); }
            auto it = mt.find(pr.t);
            if (it == mt.end()) { it = mt.emplace(pr.t, (int)b.t.size()).first; copy(ts, pr.t, b.t); }
            pr.q = iq->second; pr.t = it->second;
        }
    };
    BatchSets bcur, bnxt;
    auto prep = [&](const std::vector<LolGpuPair>& pairs, BatchSets& b) {
        if (!batchSets) return gpu.prepare(pairs);
        makeBatch(pairs, b);
        return gpu.prepare(b.pairs, b.q, b.t);
    };

    // Pairs are processed in chunks of whole queries (~chunkPairs pairs each) and written out after
    // every chunk, so memory stays bounded for exhaustive all-vs-all runs.
    const size_t nq = qdb.size(), nt = tdb.size();
    std::vector<std::pair<int, int>> pl;  // explicit pair list (--pairs / --max-pairs) or empty
    const bool allVsAll = pairFile.empty() && maxPairs < 0;
    if (!allVsAll) {
        pl = makePairs(qdb, tdb, pairFile, maxPairs);
        if (!pairFile.empty() && maxPairs != 0 && pl.empty()) {
            std::fprintf(stderr, "error: pair file '%s' resolved 0 pairs (check DB names / .lookup / .source symlinks)\n",
                         pairFile.c_str());
            return 1;
        }
    }
    const size_t nPairs = allVsAll ? nq * nt : pl.size();

    FILE* out = std::fopen(argv[4], "w");
    FILE* tr = gp.trace ? std::fopen(tracePath.c_str(), "w") : nullptr;
    long long calls = 0, flagged = 0, pairsFlagged = 0;
    unsigned flagsOr = 0;
    double tot = 0, fw = 0, mx = 0, kernelMs = 0, ph[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double alignS = 0, outS = 0;  // time in gpu.align() / in finalizing and writing the records
    double rc[5] = {0, 0, 0, 0, 0}, rcl[5] = {0, 0, 0, 0, 0}, rn[5] = {0, 0, 0, 0, 0};
    auto tl1 = std::chrono::steady_clock::now();
    auto t0 = std::chrono::steady_clock::now();
    size_t done = 0, plPos = 0, nextQuery = 0;
    // next chunk of whole queries (~chunkPairs pairs); false when all pairs are done
    auto nextChunk = [&](std::vector<LolGpuPair>& pairs) {
        pairs.clear();
        if (allVsAll) {
            while (nextQuery < nq && (pairs.empty() || pairs.size() + nt <= chunkPairs)) {
                for (size_t t = 0; t < nt; ++t) pairs.push_back(LolGpuPair{(int)nextQuery, (int)t, 3});
                ++nextQuery;
            }
        } else {
            while (plPos < pl.size()) {
                const int q = pl[plPos].first;
                size_t e = plPos;
                while (e < pl.size() && pl[e].first == q) ++e;  // keep a query's run of pairs together
                if (!pairs.empty() && pairs.size() + (e - plPos) > chunkPairs) break;
                for (; plPos < e; ++plPos) pairs.push_back(LolGpuPair{pl[plPos].first, pl[plPos].second, 3});
            }
        }
        for (LolGpuPair& pr : pairs) pr.sal = startAnchorLength(qs.length[pr.q], ts.length[pr.t]);
        return !pairs.empty();
    };
    const bool preOut = getenv("LOLGPU_PRESCORE_OUT") && std::atoi(getenv("LOLGPU_PRESCORE_OUT")) != 0;
    const bool screenOut = getenv("LOLGPU_SCREEN_OUT") && std::atoi(getenv("LOLGPU_SCREEN_OUT")) != 0;
    size_t nScreened = 0;
    // One TSV record; nothing for a pair removed by the pre-screen. Extra last column: the pre-score
    // (LOLGPU_PRESCORE_OUT=1) or the pre-screen score (LOLGPU_SCREEN_OUT=1).
    auto appendRecord = [&](std::string& s, const LolGpuPair& pr, const LolGpuRaw& rw) {
        if (rw.screened) return;
        const Structure& q = qdb[pr.q];
        const Structure& t = tdb[pr.t];
        LolRecord r = finalizeRecord(rw, q.aa.data(), q.length(), t.aa.data(), t.length(), gp.multiDomain);
        const char* fmt = (preOut || screenOut) ? "%s\t%s\t%.9g\t%d\t%.6g\t%.6g\t%.6g\t%d\t%d\t%d\t%d\t%d\t%s\t%.6g\n"
                                                : "%s\t%s\t%.9g\t%d\t%.6g\t%.6g\t%.6g\t%d\t%d\t%d\t%d\t%d\t%s\n";
        const double extra = preOut ? rw.preScore : rw.screen;  // ignored by the 13-column format
        auto print = [&](char* b, size_t n) {
            return std::snprintf(b, n, fmt, q.name.c_str(), t.name.c_str(), r.eval, r.score, r.seqId, r.qcov, r.dbcov,
                                 r.qStart, r.qEnd, r.dbStart, r.dbEnd, r.alnLength, r.backtrace.c_str(), extra);
        };
        char buf[512];
        const int n = print(buf, sizeof buf);
        if (n < (int)sizeof buf) {
            s.append(buf, n);
        } else {
            std::vector<char> big(n + 1);
            print(big.data(), big.size());
            s.append(big.data(), n);
        }
    };
    // Records are formatted by several threads (one contiguous block each) and written in pair order:
    // a single thread needed ~5 us per record, so writing a chunk outlasted the next chunk's kernel.
    const int outThreads = getenv("LOLGPU_OUT_THREADS") ? std::max(1, std::atoi(getenv("LOLGPU_OUT_THREADS")))
                                                         : (int)std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    auto writeChunk = [&](const std::vector<LolGpuPair>& pairs, const std::vector<LolGpuRaw>& raw) {
        if (tr) {  // trace output: serial, records and traces interleaved
            std::string s;
            for (size_t p = 0; p < pairs.size(); ++p) {
                s.clear();
                appendRecord(s, pairs[p], raw[p]);
                std::fputs(s.c_str(), out);
                const Structure& q = qdb[pairs[p].q];
                const Structure& t = tdb[pairs[p].t];
                std::fprintf(tr, "P %u %d %d %d\n", t.key, q.length(), t.length(), pairs[p].sal);
                std::fputs(formatTrace(raw[p]).c_str(), tr);
            }
        } else {
            const size_t n = pairs.size();
            const int nt = n < 4096 ? 1 : outThreads;
            std::vector<std::string> part(nt);
            auto work = [&](int k) {
                for (size_t p = n * k / nt; p < n * (k + 1) / nt; ++p) appendRecord(part[k], pairs[p], raw[p]);
            };
            std::vector<std::thread> th;
            for (int k = 1; k < nt; ++k) th.emplace_back(work, k);
            work(0);
            for (std::thread& x : th) x.join();
            for (const std::string& s : part) std::fwrite(s.data(), 1, s.size(), out);
        }
        for (size_t p = 0; p < pairs.size(); ++p) {
            if (raw[p].screened) { ++nScreened; continue; }  // removed by the pre-screen: not reported
            const LolGpuRaw& rr = raw[p];
            calls += rr.fwbwCalls; flagged += rr.fwbwFlagged; pairsFlagged += rr.fwbwFlagged > 0; flagsOr |= rr.fwbwFlags;
            tot += rr.cyclesTotal; fw += rr.cyclesFwbw; mx = std::max(mx, (double)rr.cyclesTotal);
            for (int k = 0; k < 8; ++k) ph[k] += rr.phase[k];
            for (int k = 0; k < 5; ++k) { rc[k] += rr.rectCyc[k]; rcl[k] += rr.rectCells[k]; rn[k] += rr.rectCnt[k]; }
        }
        std::fflush(out);
        done += pairs.size();
        if (nPairs > chunkPairs) {
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "\r%zu / %zu pairs (%.1f%%), %.0f pairs/s, ETA %.0f min   ", done, nPairs,
                         100.0 * done / nPairs, done / el, (nPairs - done) / (done / el) / 60.0);
        }
    };
    // Megakernel without trace: while the GPU runs chunk k, chunk k + 1 is prepared and launched (its
    // kernel follows k's on the compute stream without a gap, k's downloads overlap it), then the
    // records of chunk k are written while k + 1 runs (LOLGPU_OVERLAP=0: one chunk at a time).
    const bool overlap = !gp.trace && gp.pipeline == LolGpuParams::Pipeline::Mega &&
                         !(getenv("LOLGPU_OVERLAP") && std::atoi(getenv("LOLGPU_OVERLAP")) == 0);
    std::vector<LolGpuPair> cur, nxt;
    if (!overlap) {
        while (nextChunk(cur)) {
            const auto ta0 = std::chrono::steady_clock::now();
            std::vector<LolGpuRaw> raw;
            if (batchSets) {
                auto pd = prep(cur, bcur);
                gpu.launch(pd);
                gpu.finish(pd);
                raw = gpu.results(*pd, cur.size());
            } else {
                raw = gpu.align(cur);
            }
            const auto ta1 = std::chrono::steady_clock::now();
            alignS += std::chrono::duration<double>(ta1 - ta0).count();
            kernelMs += gpu.lastKernelMs();
            writeChunk(cur, raw);
            outS += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta1).count();
        }
    } else {
        bool have = nextChunk(cur);
        std::shared_ptr<LolAlignGpu::Pending> pcur;
        if (have) {
            const auto ta0 = std::chrono::steady_clock::now();
            pcur = prep(cur, bcur);
            gpu.launch(pcur);
            alignS += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
        }
        while (have) {
            const auto ta0 = std::chrono::steady_clock::now();
            const bool haveNext = nextChunk(nxt);
            std::shared_ptr<LolAlignGpu::Pending> pnext;
            std::exception_ptr err;  // a failing next chunk must not lose this chunk's records
            if (haveNext) {
                try {
                    pnext = prep(nxt, bnxt);
                    gpu.launch(pnext);
                } catch (...) {
                    err = std::current_exception();
                }
            }
            gpu.finish(pcur);
            kernelMs += gpu.lastKernelMs();
            const auto ta1 = std::chrono::steady_clock::now();
            alignS += std::chrono::duration<double>(ta1 - ta0).count();
            writeChunk(cur, gpu.results(*pcur, cur.size()));
            outS += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta1).count();
            if (err) std::rethrow_exception(err);
            pcur = pnext;
            cur.swap(nxt);
            std::swap(bcur, bnxt);
            have = haveNext;
        }
    }
    if (nPairs > chunkPairs) std::fprintf(stderr, "\n");
    auto t1 = std::chrono::steady_clock::now();
    std::fclose(out);
    if (tr) std::fclose(tr);
    if (getenv("LOLGPU_PROFILE") && tot == 0)
        std::fprintf(stderr, "LOLGPU_PROFILE: cycle counters compiled out (build with -DCMAKE_CUDA_FLAGS=-DLOL_PROFILE=1)\n");
    if (getenv("LOLGPU_PROFILE")) {
        int dev = 0, clk = 0, sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        const double warpSec = tot / (clk * 1e3);
        static const char* names[8] = {"setup", "seed FwBw", "seed cand", "LoL update", "refine FwBw",
                                       "selection", "bookkeeping", "final"};
        double phs = 0;
        for (double v : ph) phs += v;
        {
            double tc = 0, tl = 0, tn = 0;
            for (int k = 0; k < 5; ++k) { tc += rc[k]; tl += rcl[k]; tn += rn[k]; }
            static const char* cn[5] = {"<=16", "17-32", "33-64", "65-128", ">128"};
            std::fprintf(stderr, "refine FwBw by width: ");
            for (int k = 0; k < 5; ++k)
                std::fprintf(stderr, "[%s: calls %.1f%% cells %.1f%% time %.1f%%] ", cn[k], 100 * rn[k] / tn,
                             100 * rcl[k] / tl, 100 * rc[k] / tc);
            std::fprintf(stderr, "\n");
        }
        std::fprintf(stderr, "phases:");
        for (int k = 0; k < 8; ++k) std::fprintf(stderr, " %s %.1f%%", names[k], 100.0 * ph[k] / phs);
        std::fprintf(stderr, "\n");
        std::fprintf(stderr, "profile: sum of warp time %.1f s, fwbw share %.1f%%, longest pair %.3f s, "
                             "avg resident warps %.0f (%.1f per SM)\n", warpSec, 100.0 * fw / tot, mx / (clk * 1e3),
                     warpSec / (kernelMs / 1e3), warpSec / (kernelMs / 1e3) / sms);
    }
    if (gp.pipeline == LolGpuParams::Pipeline::Batched && getenv("LOLGPU_PROFILE")) {
        static const char* pn[7] = {"setup+seed", "prepare", "FwBw packed", "FwBw warp", "FwBw exact", "finish",
                                    "final"};
        std::fprintf(stderr, "batched phases (GPU ms):");
        for (int k = 0; k < 7; ++k) std::fprintf(stderr, " %s %.0f", pn[k], gpu.phaseMs()[k]);
        std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "fwbw numerics: %lld / %lld calls flagged in %lld pairs (flags 0x%x: 1 NaN, 2 huge, 4 Z, "
                         "8 P non-finite, 16 P>1)\n", flagged, calls, pairsFlagged, flagsOr);
    const double s = std::chrono::duration<double>(t1 - t0).count();
    if (getenv("LOLGPU_TIMING")) {
        if (overlap)  // the records of chunk k are written while chunk k + 1 runs
            std::fprintf(stderr, "timing (overlapped): kernel %.3f s, host waiting for the GPU %.3f s, records + output "
                                 "%.3f s (concurrent with the kernel), GPU idle between launches %.3f s\n", kernelMs / 1e3, alignS, outS,
                         gpu.idleMs() / 1e3);
        else
            std::fprintf(stderr, "timing: align() %.3f s (kernel %.3f s, host part %.3f s), records + output %.3f s\n",
                         alignS, kernelMs / 1e3, alignS - kernelMs / 1e3, outS);
    }
    if (nScreened) std::fprintf(stderr, "pre-screen: %zu of %zu pairs removed before the seed\n", nScreened, nPairs);
    std::fprintf(stderr, "%zu pairs: load %.2f s, GPU align %.3f s (kernel %.3f s) -> %.0f pairs/s\n", nPairs,
                 std::chrono::duration<double>(tl1 - tl0).count(), s, kernelMs / 1e3, nPairs / s);
    return 0;
}
