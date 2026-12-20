// CPU reference runner: all-vs-all LoL-align with Foldseek's CPU code.
// usage: lolref <foldseekDir> <queryDb> <targetDb> <out.tsv> [--dump trace.txt] [--threads N]
//               [--multidomain 0|1] [--max-pairs N] [--pairs qt.tsv]
// Output columns: query target eval score seqId qcov dbcov qstart qend tstart tend alnlen cigar
// (positions 0-based as in Matcher::result_t).
#include "cpu_lolalign.h"
#include "foldseek_db.h"
#include "lol_dump.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace lolref;

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s foldseekDir queryDb targetDb out.tsv [--dump f] [--threads N] "
                             "[--multidomain 0|1] [--max-pairs N] [--pairs qt.tsv]\n", argv[0]);
        return 1;
    }
    const std::string fsDir = argv[1];
    std::string dumpPath;
    int threads = 1;
    long long maxPairs = -1;
    std::string pairFile;
    LolParams p;
    for (int a = 5; a < argc; ++a) {
        if (!std::strcmp(argv[a], "--dump") && a + 1 < argc) dumpPath = argv[++a];
        else if (!std::strcmp(argv[a], "--threads") && a + 1 < argc) threads = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--multidomain") && a + 1 < argc) p.multiDomain = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--max-pairs") && a + 1 < argc) maxPairs = std::atoll(argv[++a]);
        else if (!std::strcmp(argv[a], "--pairs") && a + 1 < argc) pairFile = argv[++a];
    }
    if (!dumpPath.empty()) threads = 1;
    FoldseekDb qdb(argv[2]);
    FoldseekDb tdb(argv[3]);
    const std::vector<std::pair<int, int>> pl = makePairs(qdb, tdb, pairFile, maxPairs);
    const size_t nPairs = pl.size();

    std::vector<LolResult> res(nPairs);
    FILE* dump = dumpPath.empty() ? nullptr : std::fopen(dumpPath.c_str(), "w");
    auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(threads)
    {
        CpuLolAligner aln(fsDir, qdb.maxSeqLen(), tdb.maxSeqLen(), p);
        loldump::out = dump;
        size_t curQ = (size_t)-1;
#pragma omp for schedule(dynamic, 1)
        for (size_t pr = 0; pr < nPairs; ++pr) {
            const size_t qi = pl[pr].first, ti = pl[pr].second;
            if (qi != curQ) { aln.setQuery(qdb[qi]); curQ = qi; }
            res[pr] = aln.align(tdb[ti]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    if (dump) std::fclose(dump);
    FILE* out = std::fopen(argv[4], "w");
    for (size_t pr = 0; pr < nPairs; ++pr) {
        const LolResult& r = res[pr];
        std::fprintf(out, "%s\t%s\t%.9g\t%d\t%.6g\t%.6g\t%.6g\t%d\t%d\t%d\t%d\t%d\t%s\n", qdb[pl[pr].first].name.c_str(),
                     tdb[pl[pr].second].name.c_str(), r.eval, r.score, r.seqId, r.qcov, r.dbcov, r.qStart, r.qEnd,
                     r.dbStart, r.dbEnd, r.alnLength, r.backtrace.c_str());
    }
    std::fclose(out);
    const double s = std::chrono::duration<double>(t1 - t0).count();
    std::fprintf(stderr, "%zu pairs in %.3f s (%d threads, %.3f ms/pair/thread)\n", nPairs, s, threads,
                 1e3 * s * threads / std::max<size_t>(nPairs, 1));
    return 0;
}
