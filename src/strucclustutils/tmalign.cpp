#include "DBReader.h"
#include "DBWriter.h"
#include "IndexReader.h"
#include "Debug.h"
#include "Util.h"
#include "QueryMatcher.h"
#include "LocalParameters.h"
#include "Matcher.h"
#include "StructureUtil.h"
#include "StructureSmithWaterman.h"
#include "TMaligner.h"
#include "LoLAlign.h"
#include "Coordinate16.h"

#ifdef OPENMP
#include <omp.h>
#endif

#ifdef HAVE_LOLALIGN_GPU
#include "lolcuda/lolalign_gpu.h"
#include <chrono>
#endif

bool compareHitsByScore(const Matcher::result_t &first, const Matcher::result_t &second) {
    if (first.eval != second.eval) {
        return first.eval > second.eval;
    }
    if (first.score != second.score) {
        return first.score > second.score;
    }
    if (first.dbLen != second.dbLen) {
        return first.dbLen < second.dbLen;
    }
    return first.dbKey < second.dbKey;
}

#ifdef HAVE_LOLALIGN_GPU
// Start-anchor length the CPU loop below sets before LoLAlign::align
static int lolStartAnchorLength(int queryLen, int targetLen) {
    if (queryLen <= 15) {
        return 0;
    }
    if (targetLen <= 15) {
        return targetLen < 4 ? 0 : 1;
    }
    return 3;
}

// LoLalign of all prefilter hits on the GPU (lolalign_cuda, --lolalign-gpu 1-3). The structures of all
// queries with hits and all targets that occur are encoded as in the CPU path and uploaded once; the
// pairs are aligned in chunks of whole queries. Result entries, filters and order as in the CPU loop.
static void runLoLAlignGpu(LocalParameters &par, DBReader<unsigned int> &resultReader,
                           IndexReader &qdbr, IndexReader &tdbr, IndexReader &qcadbr, IndexReader &tcadbr,
                           IndexReader &qdbr3Di, IndexReader &tdbr3Di,
                           SubstitutionMatrix &subMatAA, SubstitutionMatrix &subMat3Di,
                           DBWriter &dbw, bool sameDB, Debug::Progress &progress) {
    using namespace lolcuda;
    const size_t nResults = resultReader.getSize();
    const auto tEnc0 = std::chrono::steady_clock::now();
    // Structures are encoded as in the CPU path (Sequence numeric alphabets, Coordinate16), in parallel
    // (one Sequence / Coordinate16 per thread), and appended to `out` in the order of `ids`.
    auto encodeSet = [&](IndexReader &seqR, IndexReader &caR, IndexReader &ssR, const std::vector<unsigned int> &ids,
                         LolStructures &out) {
        struct Enc {
            std::vector<float> xyz;
            std::vector<unsigned char> aa, ss;
            std::vector<char> seq;
            int len;
        };
        std::vector<Enc> enc(ids.size());
#pragma omp parallel
        {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
            Sequence seqAA(par.maxSeqLen, Parameters::DBTYPE_AMINO_ACIDS, (const BaseMatrix *) &subMatAA, 0, false, par.compBiasCorrection);
            Sequence seq3Di(par.maxSeqLen, Parameters::DBTYPE_AMINO_ACIDS, (const BaseMatrix *) &subMat3Di, 0, false, par.compBiasCorrection);
            Coordinate16 coords;
#pragma omp for schedule(dynamic, 64)
            for (size_t k = 0; k < ids.size(); k++) {
                const unsigned int id = ids[k];
                char *seq = seqR.sequenceReader->getData(id, thread_idx);
                const int len = static_cast<int>(seqR.sequenceReader->getSeqLen(id));
                const unsigned int key = seqR.sequenceReader->getDbKey(id);
                seqAA.mapSequence(id, key, seq, len);
                seq3Di.mapSequence(id, key, ssR.sequenceReader->getData(id, thread_idx), len);
                float *xyz = coords.read(caR.sequenceReader->getData(id, thread_idx), len, caR.sequenceReader->getEntryLen(id));
                Enc &e = enc[k];
                e.xyz.assign(xyz, xyz + 3 * len);
                e.aa.assign(seqAA.numSequence, seqAA.numSequence + len);
                e.ss.assign(seq3Di.numSequence, seq3Di.numSequence + len);
                e.seq.assign(seq, seq + len);
                e.len = len;
            }
        }
        for (const Enc &e : enc) {
            out.add(e.xyz.data(), e.xyz.data() + e.len, e.xyz.data() + 2 * e.len, e.aa.data(), e.ss.data(), e.seq.data(), e.len);
        }
    };
    // all queries with hits and all targets that occur, in order of first occurrence
    std::vector<int> qIdx(qdbr.sequenceReader->getSize(), -1);
    std::vector<int> tIdx(tdbr.sequenceReader->getSize(), -1);
    std::vector<unsigned int> qIds, tIds;
    size_t residues = 0;
    size_t maxQueryBytes = 0;  // largest structure set of one query with its hits (a chunk's overshoot)
    int maxLen = 0;
    for (size_t id = 0; id < nResults; id++) {
        char *data = resultReader.getData(id, 0);
        if (*data == '\0') {
            continue;
        }
        const unsigned int queryId = qdbr.sequenceReader->getId(resultReader.getDbKey(id));
        size_t queryBytes = 14 * qdbr.sequenceReader->getSeqLen(queryId) + 20;
        if (qIdx[queryId] < 0) {
            qIdx[queryId] = static_cast<int>(qIds.size());
            qIds.push_back(queryId);
            const int len = static_cast<int>(qdbr.sequenceReader->getSeqLen(queryId));
            residues += len;
            maxLen = std::max(maxLen, len);
        }
        while (*data != '\0') {
            char dbKeyBuffer[256];
            Util::parseKey(data, dbKeyBuffer);
            const unsigned int targetId = tdbr.sequenceReader->getId(static_cast<unsigned int>(strtoul(dbKeyBuffer, NULL, 10)));
            queryBytes += 14 * tdbr.sequenceReader->getSeqLen(targetId) + 12;
            if (tIdx[targetId] < 0) {
                tIdx[targetId] = static_cast<int>(tIds.size());
                tIds.push_back(targetId);
                const int len = static_cast<int>(tdbr.sequenceReader->getSeqLen(targetId));
                residues += len;
                maxLen = std::max(maxLen, len);
            }
            data = Util::skipLine(data);
        }
        maxQueryBytes = std::max(maxQueryBytes, queryBytes);
    }
    // All structures are uploaded once if they take at most 25% of the free device memory; otherwise every
    // chunk uploads its own (AFDB-sized searches; LOLGPU_CHUNK_STRUCT=1 forces it, 0 disables it).
    const size_t freeDev = deviceFreeBytes();
    const size_t setBytes = 14 * residues + 20 * (qIds.size() + tIds.size());
    bool perChunk = static_cast<double>(setBytes) > 0.25 * static_cast<double>(freeDev);
    if (const char *e = getenv("LOLGPU_CHUNK_STRUCT")) {
        perChunk = atoi(e) != 0;
    }
    // per-chunk mode: a chunk also ends when its structures exceed this
    const size_t chunkSetBytes = std::min<size_t>(static_cast<size_t>(1536) << 20, freeDev / 10);
    LolStructures qs, ts;
    if (perChunk == false) {
        encodeSet(qdbr, qcadbr, qdbr3Di, qIds, qs);
        encodeSet(tdbr, tcadbr, tdbr3Di, tIds, ts);
    }
    double tEncode = std::chrono::duration<double>(std::chrono::steady_clock::now() - tEnc0).count();
    LolTables tables;
    for (int a = 0; a < 21; a++) {
        for (int b = 0; b < 21; b++) {
            tables.subAA[a][b] = (a < subMatAA.alphabetSize && b < subMatAA.alphabetSize) ? subMatAA.subMatrix[a][b] : 0;
            tables.m3di[a][b] = 0.0f;
        }
    }
    {
        LoLAlign tmp(4, false, 1, 1);
        const float (*m3)[20] = tmp.get3DiMatrix();
        for (int a = 0; a < 20; a++) {
            for (int b = 0; b < 20; b++) {
                tables.m3di[a][b] = m3[a][b];
            }
        }
    }
    makeTables(tables, 2 * maxLen + 16);
    LolGpuParams gp;
    gp.multiDomain = par.multiDomain;
    gp.candidateSeeds = par.candidateSeeds;
    gp.refineSeeds = par.refineSeeds;
    if (par.lolalignGpu >= 2) {
        gp.fwbwMode = LolGpuParams::FwBwMode::Fast;
        gp.turbo = (par.lolalignGpu == 3);
        if (par.lolalignPreScore > 0.0f) {
            gp.preScoreMin = par.lolalignPreScore;
        }
        if (par.lolalignGraded > 0.0f) {
            gp.gradedMin = par.lolalignGraded;
        }
    }
    if (perChunk) {
        gp.batchSetBytes = chunkSetBytes + maxQueryBytes;  // pool reserve for the largest chunk
    }
    Debug(Debug::INFO) << "LoLalign on the GPU (" << (par.lolalignGpu == 1 ? "exact" : par.lolalignGpu == 2 ? "fast" : "turbo")
                       << "): " << qIds.size() << " queries, " << tIds.size() << " targets, structures "
                       << setBytes / 1e9 << " GB, " << (perChunk ? "uploaded per chunk" : "uploaded once") << "\n";
    LolAlignGpu gpu(tables, gp);
    if (perChunk == false) {
        gpu.setStructures(qs, ts);
    }

    struct QueryEntry {
        unsigned int queryKey;
        unsigned int queryId;
        int queryLen;
        size_t begin, end;  // range in keys
    };
    // a chunk of whole queries (~chunkPairs GPU pairs)
    struct Chunk {
        std::vector<QueryEntry> entries;
        std::vector<unsigned int> keys;
        std::vector<long long> pairOf;  // per key: index into pairs, -1 for an identity hit
        std::vector<LolGpuPair> pairs;  // indices into qs / ts, or into cq / ct (per-chunk mode)
        LolStructures cq, ct;           // per-chunk mode: this chunk's structures
        std::vector<unsigned int> cqIds, ctIds;
    };
    std::vector<int> qLoc(perChunk ? qdbr.sequenceReader->getSize() : 0, -1);  // per-chunk index (-1: not yet)
    std::vector<int> tLoc(perChunk ? tdbr.sequenceReader->getSize() : 0, -1);
    const size_t chunkPairs = 1000000;
    size_t id = 0;
    auto nextChunk = [&](Chunk &ch) {
        ch.entries.clear();
        ch.keys.clear();
        ch.pairOf.clear();
        ch.pairs.clear();
        ch.cq = LolStructures();
        ch.ct = LolStructures();
        ch.cqIds.clear();
        ch.ctIds.clear();
        size_t chBytes = 0;
        while (id < nResults && ch.pairs.size() < chunkPairs && chBytes < chunkSetBytes) {
            QueryEntry e;
            e.queryKey = resultReader.getDbKey(id);
            e.queryId = qdbr.sequenceReader->getId(e.queryKey);
            e.queryLen = static_cast<int>(qdbr.sequenceReader->getSeqLen(e.queryId));
            e.begin = ch.keys.size();
            char *data = resultReader.getData(id, 0);
            int qi = 0;
            if (perChunk && *data != '\0') {
                if (qLoc[e.queryId] < 0) {
                    qLoc[e.queryId] = static_cast<int>(ch.cqIds.size());
                    ch.cqIds.push_back(e.queryId);
                    chBytes += 14 * static_cast<size_t>(e.queryLen) + 20;
                }
                qi = qLoc[e.queryId];
            } else if (*data != '\0') {
                qi = qIdx[e.queryId];
            }
            while (*data != '\0') {
                char dbKeyBuffer[256];
                Util::parseKey(data, dbKeyBuffer);
                const unsigned int dbKey = static_cast<unsigned int>(strtoul(dbKeyBuffer, NULL, 10));
                const unsigned int targetId = tdbr.sequenceReader->getId(dbKey);
                ch.keys.push_back(dbKey);
                if (e.queryId == targetId && (par.includeIdentity || sameDB)) {
                    ch.pairOf.push_back(-1);
                } else {
                    int t;
                    if (perChunk) {
                        if (tLoc[targetId] < 0) {
                            tLoc[targetId] = static_cast<int>(ch.ctIds.size());
                            ch.ctIds.push_back(targetId);
                            chBytes += 14 * static_cast<size_t>(tdbr.sequenceReader->getSeqLen(targetId)) + 12;
                        }
                        t = tLoc[targetId];
                    } else {
                        t = tIdx[targetId];
                    }
                    const int targetLen = static_cast<int>(tdbr.sequenceReader->getSeqLen(targetId));
                    ch.pairOf.push_back(static_cast<long long>(ch.pairs.size()));
                    ch.pairs.push_back(LolGpuPair{qi, t, lolStartAnchorLength(e.queryLen, targetLen)});
                }
                data = Util::skipLine(data);
            }
            e.end = ch.keys.size();
            ch.entries.push_back(e);
            id++;
        }
        if (perChunk) {  // encode this chunk's structures, reset the index maps for the next chunk
            const auto te = std::chrono::steady_clock::now();
            encodeSet(qdbr, qcadbr, qdbr3Di, ch.cqIds, ch.cq);
            encodeSet(tdbr, tcadbr, tdbr3Di, ch.ctIds, ch.ct);
            for (unsigned int q : ch.cqIds) qLoc[q] = -1;
            for (unsigned int t : ch.ctIds) tLoc[t] = -1;
            tEncode += std::chrono::duration<double>(std::chrono::steady_clock::now() - te).count();
        }
        return !ch.entries.empty();
    };
    std::vector<Matcher::result_t> results;
    std::vector<Matcher::result_t> finalHits;
    std::string resultBuffer;
    char buffer[32768];
    auto writeChunk = [&](const Chunk &ch, const std::vector<LolGpuRaw> &raw) {
        results.resize(ch.keys.size());
#pragma omp parallel for schedule(dynamic, 16)
        for (size_t qe = 0; qe < ch.entries.size(); qe++) {
            const QueryEntry &e = ch.entries[qe];
            for (size_t k = e.begin; k < e.end; k++) {
                if (ch.pairOf[k] < 0) {
                    std::string backtrace = SSTR(e.queryLen);
                    backtrace.append(1, 'M');
                    results[k] = Matcher::result_t(ch.keys[k], 100, 1.0, 1.0, 1.0, 1.0, e.queryLen, 0, e.queryLen - 1,
                                                   e.queryLen, 0, e.queryLen - 1, e.queryLen, backtrace);
                    continue;
                }
                const LolGpuPair &pr = ch.pairs[ch.pairOf[k]];
                const LolStructures &sq = perChunk ? ch.cq : qs;
                const LolStructures &st = perChunk ? ch.ct : ts;
                const int Q = sq.length[pr.q], T = st.length[pr.t];
                const LolRecord r = finalizeRecord(raw[ch.pairOf[k]], &sq.aaChar[sq.offset[pr.q]], Q,
                                                   &st.aaChar[st.offset[pr.t]], T, par.multiDomain);
                results[k] = Matcher::result_t(ch.keys[k], r.score, r.qcov, r.dbcov, r.seqId, r.eval, r.alnLength,
                                               r.qStart, r.qEnd, r.qLen, r.dbStart, r.dbEnd, r.dbLen, r.backtrace);
            }
        }
        for (size_t qe = 0; qe < ch.entries.size(); qe++) {
            progress.updateProgress();
            const QueryEntry &e = ch.entries[qe];
            finalHits.clear();
            int passedNum = 0;
            int rejected = 0;
            for (size_t k = e.begin; k < e.end; k++) {
                if (passedNum >= par.maxAccept || rejected >= par.maxRejected) {
                    break;
                }
                const Matcher::result_t &r = results[k];
                bool hasCov = Util::hasCoverage(par.covThr, par.covMode, r.qcov, r.dbcov);
                bool hasSeqId = (r.seqId >= (par.seqIdThr - std::numeric_limits<float>::epsilon()));
                if (hasCov && hasSeqId) {
                    finalHits.push_back(r);
                    passedNum++;
                    rejected = 0;
                } else {
                    rejected++;
                }
            }
            SORT_SERIAL(finalHits.begin(), finalHits.end(), compareHitsByScore);
            resultBuffer.clear();
            for (size_t i = 0; i < finalHits.size(); i++) {
                size_t len = Matcher::resultToBuffer(buffer, finalHits[i], par.addBacktrace, false);
                resultBuffer.append(buffer, len);
            }
            dbw.writeData(resultBuffer.c_str(), resultBuffer.size(), e.queryKey, 0);
        }
    };
    // While the GPU aligns chunk k, chunk k + 1 is parsed, prepared and launched (its kernel follows k's
    // without a gap), then the records of chunk k are finalised and written while k + 1 runs (as in
    // lolgpu_run; megakernel pipeline only; LOLGPU_OVERLAP=0: one chunk at a time).
    const bool overlap = gp.pipeline == LolGpuParams::Pipeline::Mega &&
                         !(getenv("LOLGPU_OVERLAP") && atoi(getenv("LOLGPU_OVERLAP")) == 0);
    double tWait = 0.0, tHost = 0.0;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto secs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    Chunk cur, nxt;
    if (overlap == false) {
        while (nextChunk(cur)) {
            const auto t0 = now();
            std::vector<LolGpuRaw> raw;
            if (cur.pairs.empty() == false) {
                if (perChunk) {
                    auto pd = gpu.prepare(cur.pairs, cur.cq, cur.ct);
                    gpu.launch(pd);
                    gpu.finish(pd);
                    raw = gpu.results(*pd, cur.pairs.size());
                } else {
                    raw = gpu.align(cur.pairs);
                }
            }
            const auto t1 = now();
            writeChunk(cur, raw);
            tWait += secs(t0, t1);
            tHost += secs(t1, now());
        }
    } else {
        const auto t0 = now();
        bool have = nextChunk(cur);
        std::shared_ptr<LolAlignGpu::Pending> pcur;
        auto prep = [&](const Chunk &ch) {
            return perChunk ? gpu.prepare(ch.pairs, ch.cq, ch.ct) : gpu.prepare(ch.pairs);
        };
        if (have && cur.pairs.empty() == false) {
            pcur = prep(cur);
            gpu.launch(pcur);
        }
        tHost += secs(t0, now());
        while (have) {
            const auto t1 = now();
            const bool haveNext = nextChunk(nxt);
            std::shared_ptr<LolAlignGpu::Pending> pnext;
            if (haveNext && nxt.pairs.empty() == false) {
                pnext = prep(nxt);
                gpu.launch(pnext);
            }
            const auto t2 = now();
            std::vector<LolGpuRaw> raw;
            if (pcur) {
                gpu.finish(pcur);
                raw = gpu.results(*pcur, cur.pairs.size());
            }
            const auto t3 = now();
            writeChunk(cur, raw);
            tHost += secs(t1, t2) + secs(t3, now());
            tWait += secs(t2, t3);
            pcur = pnext;
            std::swap(cur, nxt);
            have = haveNext;
        }
    }
    Debug(Debug::INFO) << "LoLalign on the GPU: encoding " << tEncode << " s, waiting for the GPU " << tWait
                       << " s, other host work " << tHost << " s\n";
}
#endif

int runStructureAligner(int argc, const char **argv, const Command& command, bool runLoLAlign) {
    LocalParameters &par = LocalParameters::getLocalInstance();
    par.parseParameters(argc, argv, command, true, 0, MMseqsParameter::COMMAND_ALIGN);
    SubstitutionMatrix *subMat3Di = nullptr;
    SubstitutionMatrix *subMatAA  = nullptr;
    if (runLoLAlign) {
        subMat3Di = new SubstitutionMatrix(par.scoringMatrixFile.values.aminoacid().c_str(), 2.1, par.scoreBias);

        std::string blosum;
        for (size_t i = 0; i < par.substitutionMatrices.size(); i++) {
            if (par.substitutionMatrices[i].name == "blosum62.out")  {
                std::string matrixData((const char *)par.substitutionMatrices[i].subMatData, par.substitutionMatrices[i].subMatDataLen);
                std::string matrixName = par.substitutionMatrices[i].name;
                char *serializedMatrix = BaseMatrix::serialize(matrixName, matrixData);
                blosum.assign(serializedMatrix);
                free(serializedMatrix);
                break;
            }
        }
        float aaFactor = (par.alignmentType == LocalParameters::ALIGNMENT_TYPE_3DI_AA) ? 1.4 : 0.0;
        subMatAA = new SubstitutionMatrix(blosum.c_str(), aaFactor, par.scoreBias);
    }

    Debug(Debug::INFO) << "Query database: " << par.db1 << "\n";
    Debug(Debug::INFO) << "Target database: " << par.db2 << "\n";
    const bool touch = (par.preloadMode != Parameters::PRELOAD_MODE_MMAP);
    IndexReader qdbr(par.db1, par.threads, IndexReader::SEQUENCES,
                     touch ? IndexReader::PRELOAD_INDEX : 0);
    IndexReader qcadbr(
            par.db1,
            par.threads,
            IndexReader::makeUserDatabaseType(LocalParameters::INDEX_DB_CA_KEY_DB1),
            touch ? IndexReader::PRELOAD_INDEX : 0,
            DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA,
            "_ca"
    );

    IndexReader *qdbr3Di = NULL;

    if (runLoLAlign) {
        qdbr3Di = new IndexReader(StructureUtil::getIndexWithSuffix(par.db1, "_ss"), par.threads, IndexReader::SEQUENCES, touch ? IndexReader::PRELOAD_INDEX : 0);
    }

    IndexReader *tdbr = NULL;
    IndexReader *tcadbr = NULL;
    IndexReader *tdbr3Di = NULL;

    bool sameDB = false;
    uint16_t extended = DBReader<unsigned int>::getExtendedDbtype(FileUtil::parseDbType(par.db3.c_str()));
    bool alignmentIsExtended = extended & Parameters::DBTYPE_EXTENDED_INDEX_NEED_SRC;
    if (par.db1.compare(par.db2) == 0) {
        sameDB = true;
        tdbr = &qdbr;
        tcadbr = &qcadbr;
        if (runLoLAlign) {
            tdbr3Di = qdbr3Di;
        }
    } else {
        tdbr = new IndexReader(
                par.db2, par.threads,
                alignmentIsExtended ? IndexReader::SRC_SEQUENCES : IndexReader::SEQUENCES,
                (touch) ? (IndexReader::PRELOAD_INDEX | IndexReader::PRELOAD_DATA) : 0);
        tcadbr = new IndexReader(
                par.db2,
                par.threads,
                alignmentIsExtended
                ? IndexReader::makeUserDatabaseType(LocalParameters::INDEX_DB_CA_KEY_DB2)
                : IndexReader::makeUserDatabaseType(LocalParameters::INDEX_DB_CA_KEY_DB1),
                touch ? IndexReader::PRELOAD_INDEX : 0,
                DBReader<unsigned int>::USE_INDEX | DBReader<unsigned int>::USE_DATA,
                alignmentIsExtended ? "_seq_ca" : "_ca"
        );
        if (runLoLAlign) {
            tdbr3Di = new IndexReader(StructureUtil::getIndexWithSuffix(par.db2, "_ss"), par.threads, IndexReader::SEQUENCES, touch ? IndexReader::PRELOAD_INDEX : 0);
        }
    }

    DBReader<unsigned int> resultReader(par.db3.c_str(), par.db3Index.c_str(),
                                        par.threads,
                                        DBReader<unsigned int>::USE_DATA|DBReader<unsigned int>::USE_INDEX);
    resultReader.open(DBReader<unsigned int>::LINEAR_ACCCESS);

    int dbtype = Parameters::DBTYPE_ALIGNMENT_RES;
    if (alignmentIsExtended) {
        dbtype = DBReader<unsigned int>::setExtendedDbtype(dbtype,Parameters::DBTYPE_EXTENDED_INDEX_NEED_SRC);
    }
    if (runLoLAlign) {
        dbtype = DBReader<unsigned int>::setExtendedDbtype(dbtype, LocalParameters::DBTYPE_EXTENDED_LOLALIGN);
    }
    DBWriter dbw(par.db4.c_str(), par.db4Index.c_str(), 1, par.compressed, dbtype);
    dbw.open();

    Debug::Progress progress(resultReader.getSize());

    const bool lolalignGpu = runLoLAlign && par.lolalignGpu > 0;
#ifdef HAVE_LOLALIGN_GPU
    if (lolalignGpu) {
        runLoLAlignGpu(par, resultReader, qdbr, *tdbr, qcadbr, *tcadbr, *qdbr3Di, *tdbr3Di, *subMatAA, *subMat3Di,
                       dbw, sameDB, progress);
    }
#else
    if (lolalignGpu) {
        Debug(Debug::ERROR) << "--lolalign-gpu needs a Foldseek build with GPU LoLalign (-DENABLE_LOLALIGN_GPU=ON or -DLOLALIGN_GPU_DIR)\n";
        EXIT(EXIT_FAILURE);
    }
#endif

    std::vector<Coordinate16 *> tcoords;

    std::vector<LoLAlign *> lolaligner;
    std::vector<FwBwAligner *> fwbwAligner;
    std::vector<Sequence *> tSeqAAs;
    std::vector<Sequence *> tSeq3Dis;

    std::vector<TMaligner *> tmaligner;
    tcoords.resize(par.threads);

    // The forward-backward SIMD kernel processes columns in blocks of blockLen and pads each
    // block to a multiple of VECSIZE_FLOAT. A block length that is not a multiple of VECSIZE_FLOAT
    // overruns the per-block buffers (which are sized blockLen+1), so round the requested block
    // length up to the SIMD float width before using it.
    int blockLen = static_cast<int>(((par.blocklen + VECSIZE_FLOAT - 1) / VECSIZE_FLOAT) * VECSIZE_FLOAT);

    int max_targetLen = static_cast<int>(tdbr->sequenceReader->getMaxSeqLen() + 1);
    max_targetLen = ((max_targetLen + blockLen - 1) / blockLen) * blockLen;
        
    if (lolalignGpu) {
        // done above
    } else if (runLoLAlign){
        lolaligner.resize(par.threads);
        fwbwAligner.resize(par.threads);
        tSeqAAs.resize(par.threads);
        tSeq3Dis.resize(par.threads);
    } else {
        tmaligner.resize(par.threads);
    }
    

#pragma omp parallel if(lolalignGpu == false)
    if (lolalignGpu == false) {
        unsigned int thread_idx = 0;
#ifdef OPENMP
        thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
        if (runLoLAlign) {
            // max_targetLen is padded up to a multiple of par.blocklen (see above); the LoLAlign
            // buffers must be sized for this padded length because it is passed to initQuery as
            // maxTLen and used to bound the anchor arrays. Sizing with the unpadded target length
            // overflows anchorQuery/anchorTarget when blocklen > 16 pads past the real max length.
            lolaligner[thread_idx] = new LoLAlign(std::max(static_cast<int>(qdbr.sequenceReader->getMaxSeqLen() + 1),
                                                       max_targetLen), false, par.candidateSeeds, par.refineSeeds);
            fwbwAligner[thread_idx] = new FwBwAligner(-par.fwbwGapopen, -par.fwbwGapextend, par.temperature, 0, qdbr.sequenceReader->getMaxSeqLen() + 1, tdbr->sequenceReader->getMaxSeqLen() + 1, blockLen, 0);
            fwbwAligner[thread_idx]->scaled = par.lolalignFwbwScaled != 0;
            tSeqAAs[thread_idx] = new Sequence(par.maxSeqLen, Parameters::DBTYPE_AMINO_ACIDS, subMatAA, 0, false, par.compBiasCorrection);
            tSeq3Dis[thread_idx] = new Sequence(par.maxSeqLen, Parameters::DBTYPE_AMINO_ACIDS, subMat3Di, 0, false, par.compBiasCorrection);
           
        } else {
            tmaligner[thread_idx] = new TMaligner(std::max(qdbr.sequenceReader->getMaxSeqLen() + 1,
                                                        tdbr->sequenceReader->getMaxSeqLen() + 1),
                                                par.tmAlignFast, false, false);
        }
        tcoords[thread_idx] = new Coordinate16();
    }


    std::vector<Matcher::result_t> swResults;
    std::vector<Matcher::result_t> finalHits;
    std::vector<unsigned int> dbKeys;
    std::string resultBuffer;

    Sequence * qSeqAA = nullptr;
    Sequence * qSeq3Di = nullptr;

    if (runLoLAlign && lolalignGpu == false) {
        qSeqAA = new Sequence(par.maxSeqLen, qdbr.sequenceReader->getDbtype(), (const BaseMatrix *) subMatAA, 0, false, par.compBiasCorrection);
        qSeq3Di = new Sequence(par.maxSeqLen, qdbr3Di->getDbtype(), (const BaseMatrix *) subMat3Di, 0, false, par.compBiasCorrection);
    }

    for (size_t id = 0; id < (lolalignGpu ? 0 : resultReader.getSize()); id++) {
        progress.updateProgress();
        swResults.clear();
        finalHits.clear();
        dbKeys.clear();
        resultBuffer.clear();
        size_t queryKey = resultReader.getDbKey(id);
        char *data = resultReader.getData(id,0);
        if (*data == '\0') {
            dbw.writeData(resultBuffer.c_str(), resultBuffer.size(), queryKey, 0);
            continue;
        }

        unsigned int queryId = qdbr.sequenceReader->getId(queryKey);
        char *querySeq = qdbr.sequenceReader->getData(queryId, 0);
        int queryLen = static_cast<int>(qdbr.sequenceReader->getSeqLen(queryId));

        if (runLoLAlign) {
            char *query3diSeq = qdbr3Di->sequenceReader->getData(queryId, 0);
            qSeqAA->mapSequence(id, queryKey, querySeq, queryLen);
            qSeq3Di->mapSequence(id, queryKey, query3diSeq, queryLen);
        }
    
        char *qcadata = qcadbr.sequenceReader->getData(queryId, 0);
        size_t qCaLength = qcadbr.sequenceReader->getEntryLen(queryId);

        Coordinate16 qcoords; // gyuri // gg
        float* qdata = qcoords.read(qcadata, queryLen, qCaLength);

        while (*data != '\0') {
            char dbKeyBuffer[256];
            Util::parseKey(data, dbKeyBuffer);
            const unsigned int dbKey = static_cast<unsigned int>(strtoul(dbKeyBuffer, NULL, 10));
            dbKeys.push_back(dbKey);
            data = Util::skipLine(data);
        }

        swResults.resize(dbKeys.size());
#pragma omp parallel
        {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
            if (runLoLAlign) {
                lolaligner[thread_idx]->initQuery(qdata, &qdata[queryLen], &qdata[queryLen + queryLen], *qSeqAA, *qSeq3Di, queryLen, *subMatAA, max_targetLen, par.multiDomain);
                lolaligner[thread_idx]->setStartAnchorLength(3);
                if (queryLen <= 15) {
                       lolaligner[thread_idx]->setStartAnchorLength(0);
                }
            } else {
                tmaligner[thread_idx]->initQuery(qdata, &qdata[queryLen], &qdata[queryLen + queryLen],
                                             querySeq, queryLen);
            }
        }
        int passedNum = 0;
        int rejected = 0;
        size_t chunkSize = (par.maxAccept == INT_MAX &&
                            par.maxRejected == INT_MAX  ) ? dbKeys.size() : par.threads;
        for (size_t chunkStart = 0; chunkStart < dbKeys.size(); chunkStart += chunkSize) {
            if (passedNum >= par.maxAccept || rejected >= par.maxRejected) {
                break;
            }
            size_t chunkEnd = std::min(chunkStart + chunkSize, dbKeys.size());
#pragma omp parallel
            {
                unsigned int thread_idx = 0;
#ifdef OPENMP
                thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
                std::string backtrace;

#pragma omp for schedule(dynamic, 1)
                for (size_t i = chunkStart; i < chunkEnd; i++) {
                    Matcher::result_t tmpResult;
                    unsigned int targetId = tdbr->sequenceReader->getId(dbKeys[i]);
                    bool isIdentity = ((queryId == targetId)
                                       && (par.includeIdentity || sameDB));
                    if (isIdentity) {
                        backtrace.clear();
                        backtrace.append(SSTR(queryLen));
                        backtrace.append(1, 'M');
                        if (runLoLAlign) { 
                            tmpResult = Matcher::result_t(dbKeys[i], 10000, 1.0, 1.0, 1.0,
                                                      1.0, std::max(queryLen, queryLen), 0, queryLen - 1,
                                                      queryLen, 0, queryLen - 1, queryLen, backtrace);
                        }else{
                            tmpResult = Matcher::result_t(dbKeys[i], 100, 1.0, 1.0, 1.0,
                                                      1.0, std::max(queryLen, queryLen), 0, queryLen - 1,
                                                      queryLen, 0, queryLen - 1, queryLen, backtrace);
                        }
                    } else {
                        tmpResult.dbKey = dbKeys[i];
                        char *targetSeq = tdbr->sequenceReader->getData(targetId, thread_idx);
                        int targetLen = static_cast<int>(tdbr->sequenceReader->getSeqLen(targetId));
                        if (!Util::canBeCovered(par.covThr, par.covMode, queryLen, targetLen) && runLoLAlign == false) {
                            tmpResult.eval = -1.0f; // this should avoid that the hit is added
                            tmpResult.score = -1.0f;
                            tmpResult.seqId = -1.0f;
                            tmpResult.qcov = 0.0f;
                            tmpResult.dbcov = 0.0f;
                        } else {
                            if (runLoLAlign) {
                                tSeqAAs[thread_idx]->mapSequence(targetId, dbKeys[i], targetSeq, targetLen);

                                char *target3diSeq = tdbr3Di->sequenceReader->getData(targetId, thread_idx);
                                tSeq3Dis[thread_idx]->mapSequence(targetId, dbKeys[i], target3diSeq, targetLen);
                            }
                            char *tcadata = tcadbr->sequenceReader->getData(targetId, thread_idx);
                            size_t tCaLength = tcadbr->sequenceReader->getEntryLen(targetId);

                            float *tdata = tcoords[thread_idx]->read(tcadata, targetLen, tCaLength);

                            if (runLoLAlign) {
                                if (targetLen <= 15 && queryLen > 15) {
                                    lolaligner[thread_idx]->setStartAnchorLength(1);
                                    if (targetLen < 4) {
                                        lolaligner[thread_idx]->setStartAnchorLength(0);
                                    }
                                    tmpResult = lolaligner[thread_idx]->align(dbKeys[i], tdata, &tdata[targetLen], &tdata[targetLen + targetLen], *tSeqAAs[thread_idx], *tSeq3Dis[thread_idx], targetLen, *subMatAA, fwbwAligner[thread_idx], par.multiDomain);
                                    if (queryLen > 15) {
                                        lolaligner[thread_idx]->setStartAnchorLength(3);
                                    }
                                } else {
                                    tmpResult = lolaligner[thread_idx]->align(dbKeys[i], tdata, &tdata[targetLen], &tdata[targetLen + targetLen], *tSeqAAs[thread_idx], *tSeq3Dis[thread_idx], targetLen, *subMatAA, fwbwAligner[thread_idx], par.multiDomain);
                                }
                            } else {
                                float TMscore;
                                tmpResult = tmaligner[thread_idx]->align(dbKeys[i],
                                                                        tdata, &tdata[targetLen],
                                                                        &tdata[targetLen + targetLen],
                                                                        targetSeq, targetLen, TMscore);
                                // TM-align could not align
                                if (TMscore == std::numeric_limits<float>::min()) {
                                    tmpResult.eval = -1.0f; // this should avoid that the hit is added
                                    tmpResult.score = -1.0f;
                                    tmpResult.seqId = -1.0f;
                                    tmpResult.qcov = 0.0f;
                                    tmpResult.dbcov = 0.0f;
                                } else {
                                    float qTM = (float) tmpResult.score / 100000.0f;
                                    float tTM = tmpResult.eval;
                                    switch (par.tmAlignHitOrder) {
                                        case LocalParameters::TMALIGN_HIT_ORDER_AVG:
                                            tmpResult.eval = (qTM + tTM) / 2.0f;
                                            break;
                                        case LocalParameters::TMALIGN_HIT_ORDER_QUERY:
                                            tmpResult.eval = qTM;
                                            break;
                                        case LocalParameters::TMALIGN_HIT_ORDER_TARGET:
                                            tmpResult.eval = tTM;
                                            break;
                                        case LocalParameters::TMALIGN_HIT_ORDER_MIN:
                                            tmpResult.eval = std::min(qTM, tTM);
                                            break;
                                        case LocalParameters::TMALIGN_HIT_ORDER_MAX:
                                            tmpResult.eval = std::max(qTM, tTM);
                                            break;
                                    }
                                    tmpResult.score = static_cast<int>(qTM * 100.0f); // e.g. scaled
                                }
                            }
                        }
                    }

                    swResults[i] = tmpResult;
                }
            } // end parallel

            for (size_t i = chunkStart; i < chunkEnd; i++) {
                if (passedNum >= par.maxAccept || rejected >= par.maxRejected) {
                    break;
                }
                const Matcher::result_t &r = swResults[i];

                bool hasCov    = Util::hasCoverage(par.covThr, par.covMode, r.qcov, r.dbcov);
                bool hasSeqId  = (r.seqId >= (par.seqIdThr - std::numeric_limits<float>::epsilon()));
		        bool hasTMscore = (r.eval >= par.tmScoreThr);
                if(runLoLAlign){
			        hasTMscore = true;
		        }
                if (hasCov && hasSeqId && hasTMscore) {
                    finalHits.push_back(r);
                    passedNum++;
                    rejected = 0;
                } else {
                    rejected++;
                }
            }
        } // end chunk
        SORT_SERIAL(finalHits.begin(), finalHits.end(), compareHitsByScore);
        
        resultBuffer.clear();

        char buffer[32768];
        for (size_t i = 0; i < finalHits.size(); i++) {
            size_t len = Matcher::resultToBuffer(buffer, finalHits[i], par.addBacktrace, false);
            resultBuffer.append(buffer, len);
        }

        dbw.writeData(resultBuffer.c_str(), resultBuffer.size(), queryKey, 0);
    }

    dbw.close();
    resultReader.close();

    for (int i = 0; i < (lolalignGpu ? 0 : par.threads); i++) {
        if (runLoLAlign) {
            delete lolaligner[i];
            delete fwbwAligner[i];
            delete tSeqAAs[i];
            delete tSeq3Dis[i];
        } else {
            delete tmaligner[i];
        }
        
        delete tcoords[i];
    }

    if (sameDB == false) {
        delete tdbr;
        delete tcadbr;
        if (runLoLAlign) {
            delete tdbr3Di;
        }
    } 

    if (runLoLAlign) {
        delete subMat3Di;
        delete subMatAA;

        delete qdbr3Di;

        delete qSeqAA;
        delete qSeq3Di;
    }

    return EXIT_SUCCESS;
}


int tmalign(int argc, const char **argv, const Command &command) {
    return runStructureAligner(argc, argv, command, false);
}

int lolalign(int argc, const char **argv, const Command &command) {
    return runStructureAligner(argc, argv, command, true);
}
