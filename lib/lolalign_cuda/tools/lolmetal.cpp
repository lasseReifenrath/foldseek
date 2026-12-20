// Metal (Apple GPU) LoL-align runner, the counterpart of lolgpu_run: all-vs-all (or --max-pairs /
// --pairs) between two Foldseek databases, same output format.
// usage: lolmetal_run <foldseekDir> <queryDb> <targetDb> <out.tsv> [--fast | --turbo] [--multidomain 0|1]
//                     [--max-pairs N] [--pairs qt.tsv] [--chunk-pairs N] [--mem-gb G] [--refine-seeds N]
//                     [--candidate-seeds N] [--pre-score S] [--escalate THETA] [--batch | --cb-ms MS]
// The Metal backend implements the fast modes only; --fast is the default.
// --escalate THETA: refine the other seeds only if the first one's result reaches eval THETA (opt-in;
//   0.02: ~1.55x, -0.5% superfamily on SCOPe40). --batch: 2 s command buffers for unattended runs
//   (~7% faster, the desktop lags); --cb-ms sets the length directly (default 200).
#include "cpu_lolalign.h"
#include "foldseek_db.h"
#include "lol_tables.h"
#include "lolcuda/lolalign_metal.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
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
        std::fprintf(stderr, "usage: %s foldseekDir queryDb targetDb out.tsv [--fast | --turbo] [--multidomain 0|1] "
                             "[--max-pairs N] [--pairs qt.tsv] [--chunk-pairs N] [--mem-gb G] [--refine-seeds N] "
                             "[--candidate-seeds N] [--pre-score S] [--escalate THETA] [--batch | --cb-ms MS]\n", argv[0]);
        return 1;
    }
    const std::string fsDir = argv[1];
    long long maxPairs = -1;
    std::string pairFile;
    size_t chunkPairs = 1000000;
    LolGpuParams gp;
    gp.fwbwMode = LolGpuParams::FwBwMode::Fast;
    int cbMs = 0;  // 0: backend default (200 ms)
    for (int a = 5; a < argc; ++a) {
        if (!std::strcmp(argv[a], "--multidomain") && a + 1 < argc) gp.multiDomain = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--max-pairs") && a + 1 < argc) maxPairs = std::atoll(argv[++a]);
        else if (!std::strcmp(argv[a], "--pairs") && a + 1 < argc) pairFile = argv[++a];
        else if (!std::strcmp(argv[a], "--chunk-pairs") && a + 1 < argc) chunkPairs = (size_t)std::atoll(argv[++a]);
        else if (!std::strcmp(argv[a], "--fast")) gp.turbo = false;
        else if (!std::strcmp(argv[a], "--turbo")) gp.turbo = true;
        else if (!std::strcmp(argv[a], "--mem-gb") && a + 1 < argc) gp.memBudget = (size_t)(std::atof(argv[++a]) * (1ull << 30));
        else if (!std::strcmp(argv[a], "--refine-seeds") && a + 1 < argc) gp.refineSeeds = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--candidate-seeds") && a + 1 < argc) gp.candidateSeeds = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--pre-score") && a + 1 < argc) gp.preScoreMin = (float)std::atof(argv[++a]);
        else if (!std::strcmp(argv[a], "--escalate") && a + 1 < argc) gp.escalateTheta = (float)std::atof(argv[++a]);
        else if (!std::strcmp(argv[a], "--batch")) cbMs = 2000;
        else if (!std::strcmp(argv[a], "--cb-ms") && a + 1 < argc) cbMs = std::atoi(argv[++a]);
        else {
            std::fprintf(stderr, "unknown or unsupported option %s (the Metal backend has the fast modes only)\n", argv[a]);
            return 1;
        }
    }

    try {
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
        LolAlignMetal gpu(tab, gp);
        if (cbMs > 0) gpu.setCommandBufferMs(cbMs);
        gpu.setStructures(qs, ts);
        std::fprintf(stderr, "device: %s\n", gpu.deviceName().c_str());

        const size_t nq = qdb.size(), nt = tdb.size();
        std::vector<std::pair<int, int>> pl;
        const bool allVsAll = pairFile.empty() && maxPairs < 0;
        if (!allVsAll) pl = makePairs(qdb, tdb, pairFile, maxPairs);
        const size_t nPairs = allVsAll ? nq * nt : pl.size();

        FILE* out = std::fopen(argv[4], "w");
        if (!out) { std::fprintf(stderr, "cannot write %s\n", argv[4]); return 1; }
        long long calls = 0, flagged = 0, pairsFlagged = 0;
        unsigned flagsOr = 0;
        double kernelMs = 0;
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
                    while (e < pl.size() && pl[e].first == q) ++e;
                    if (!pairs.empty() && pairs.size() + (e - plPos) > chunkPairs) break;
                    for (; plPos < e; ++plPos) pairs.push_back(LolGpuPair{pl[plPos].first, pl[plPos].second, 3});
                }
            }
            for (LolGpuPair& pr : pairs) pr.sal = startAnchorLength(qs.length[pr.q], ts.length[pr.t]);
            return !pairs.empty();
        };
        const bool preOut = getenv("LOLGPU_PRESCORE_OUT") && std::atoi(getenv("LOLGPU_PRESCORE_OUT")) != 0;
        // LOLMETAL_SEEDINFO=1: extra last column with the selection score of the chosen slot (seed studies)
        const bool selOut = getenv("LOLMETAL_SEEDINFO") && std::atoi(getenv("LOLMETAL_SEEDINFO")) != 0;
        // LOLMETAL_SEEDDUMP=file: binary records per pair (int32 q, int32 t, float features[...], see lolalign.metal)
        FILE* dump = getenv("LOLMETAL_SEEDDUMP") ? std::fopen(getenv("LOLMETAL_SEEDDUMP"), "wb") : nullptr;
        auto writeChunk = [&](const std::vector<LolGpuPair>& pairs, const std::vector<LolGpuRaw>& raw) {
            for (size_t p = 0; p < pairs.size(); ++p) {
                const Structure& q = qdb[pairs[p].q];
                const Structure& t = tdb[pairs[p].t];
                LolRecord r = finalizeRecord(raw[p], q.aa.data(), q.length(), t.aa.data(), t.length(), gp.multiDomain);
                if (preOut)
                    std::fprintf(out, "%s\t%s\t%.9g\t%d\t%.6g\t%.6g\t%.6g\t%d\t%d\t%d\t%d\t%d\t%s\t%.6g\n", q.name.c_str(),
                                 t.name.c_str(), r.eval, r.score, r.seqId, r.qcov, r.dbcov, r.qStart, r.qEnd, r.dbStart,
                                 r.dbEnd, r.alnLength, r.backtrace.c_str(), raw[p].preScore);
                else if (selOut)
                    std::fprintf(out, "%s\t%s\t%.9g\t%d\t%.6g\t%.6g\t%.6g\t%d\t%d\t%d\t%d\t%d\t%s\t%.9g\n", q.name.c_str(),
                                 t.name.c_str(), r.eval, r.score, r.seqId, r.qcov, r.dbcov, r.qStart, r.qEnd, r.dbStart,
                                 r.dbEnd, r.alnLength, r.backtrace.c_str(), raw[p].selScore);
                else
                    std::fprintf(out, "%s\t%s\t%.9g\t%d\t%.6g\t%.6g\t%.6g\t%d\t%d\t%d\t%d\t%d\t%s\n", q.name.c_str(),
                                 t.name.c_str(), r.eval, r.score, r.seqId, r.qcov, r.dbcov, r.qStart, r.qEnd, r.dbStart,
                                 r.dbEnd, r.alnLength, r.backtrace.c_str());
                const LolGpuRaw& rr = raw[p];
                if (dump) {
                    const int32_t qt[2] = {pairs[p].q, pairs[p].t};
                    std::fwrite(qt, sizeof(qt), 1, dump);
                    std::fwrite(rr.seedFeatures.data(), sizeof(float), rr.seedFeatures.size(), dump);
                }
                calls += rr.fwbwCalls; flagged += rr.fwbwFlagged; pairsFlagged += rr.fwbwFlagged > 0; flagsOr |= rr.fwbwFlags;
            }
            std::fflush(out);
            done += pairs.size();
            if (nPairs > chunkPairs) {
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "\r%zu / %zu pairs (%.1f%%), %.0f pairs/s, ETA %.0f min   ", done, nPairs,
                             100.0 * done / nPairs, done / el, (nPairs - done) / (done / el) / 60.0);
            }
        };
        // while the GPU runs chunk k, chunk k + 1 is prepared and queued; then chunk k's records are written
        std::vector<LolGpuPair> cur, nxt;
        bool have = nextChunk(cur);
        std::shared_ptr<LolAlignMetal::Pending> pcur;
        if (have) {
            pcur = gpu.prepare(cur);
            gpu.launch(pcur);
        }
        while (have) {
            const bool haveNext = nextChunk(nxt);
            std::shared_ptr<LolAlignMetal::Pending> pnext;
            if (haveNext) {
                pnext = gpu.prepare(nxt);
                gpu.launch(pnext);
            }
            gpu.finish(pcur);
            kernelMs += gpu.lastKernelMs();
            writeChunk(cur, gpu.results(*pcur, cur.size()));
            pcur = pnext;
            cur.swap(nxt);
            have = haveNext;
        }
        if (nPairs > chunkPairs) std::fprintf(stderr, "\n");
        auto t1 = std::chrono::steady_clock::now();
        std::fclose(out);
        if (dump) std::fclose(dump);
        std::fprintf(stderr, "fwbw numerics: %lld / %lld calls flagged in %lld pairs (flags 0x%x: 1 NaN, 2 huge, 4 Z, "
                             "8 P non-finite, 16 P>1, 32 precision)\n", flagged, calls, pairsFlagged, flagsOr);
        const double s = std::chrono::duration<double>(t1 - t0).count();
        std::fprintf(stderr, "%zu pairs: load %.2f s, GPU align %.3f s (GPU time %.3f s) -> %.0f pairs/s\n", nPairs,
                     std::chrono::duration<double>(tl1 - tl0).count(), s, kernelMs / 1e3, nPairs / s);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
