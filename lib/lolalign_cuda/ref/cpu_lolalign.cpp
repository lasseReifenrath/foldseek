#include "cpu_lolalign.h"

#include "Fwbw.h"
#include "LoLAlign.h"
#include "Matcher.h"
#include "Parameters.h"
#include "Sequence.h"
#include "SubstitutionMatrix.h"
#include "Util.h"

#include <algorithm>

// Verbatim copy of mmseqs Matcher::compressAlignment (Matcher.cpp pulls in the DB layer).
// Note: starts in state 'M' with count 0, so a backtrace not starting with 'M' yields "0M...".
std::string Matcher::compressAlignment(const std::string& bt) {
    std::string ret;
    char state = 'M';
    size_t counter = 0;
    for (size_t i = 0; i < bt.size(); ++i) {
        if (bt[i] != state) {
            ret.append(SSTR(counter));
            ret.push_back(state);
            state = bt[i];
            counter = 1;
        } else {
            counter++;
        }
    }
    ret.append(SSTR(counter));
    ret.push_back(state);
    return ret;
}

namespace lolref {

int startAnchorLength(int queryLen, int targetLen) {
    int sal = queryLen <= 15 ? 1 : 3;
    if (targetLen <= 15) sal = targetLen < 4 ? 0 : 1;
    return sal;
}

std::string blosumPath(const std::string& d) { return d + "/lib/mmseqs/data/blosum62.out"; }
std::string mat3diPath(const std::string& d) { return d + "/data/mat3di.out"; }

struct CpuLolAligner::Impl {
    LolParams p;
    std::unique_ptr<SubstitutionMatrix> subMat3Di, subMatAA;
    std::unique_ptr<LoLAlign> lol;
    std::unique_ptr<FwBwAligner> fwbw;
    std::unique_ptr<Sequence> qAA, q3Di, tAA, t3Di;
    int maxTLen = 0;
    int queryLen = 0;
};

CpuLolAligner::CpuLolAligner(const std::string& foldseekDir, int maxQueryLen, int maxTargetLen, const LolParams& p)
    : impl_(new Impl) {
    Impl& m = *impl_;
    m.p = p;
    const int maxSeqLen = 65535;  // par.maxSeqLen default
    // tmalign.cpp: 3Di matrix with bit factor 2.1, BLOSUM62 with aaFactor 1.4 (alignment type 3Di+AA)
    m.subMat3Di.reset(new SubstitutionMatrix(mat3diPath(foldseekDir).c_str(), 2.1, 0.0));
    m.subMatAA.reset(new SubstitutionMatrix(blosumPath(foldseekDir).c_str(), 1.4, 0.0));
    // DBReader::getMaxSeqLen() is the largest index entry length (sequence + newline + null byte).
    // tmalign.cpp sizes LoLAlign with getMaxSeqLen() + 1 but passes maxTLen rounded up to the block
    // length, which LoLAlign uses to clear its anchor rows -> heap overflow by up to blocklen-1 ints
    // (docs/NOTES.md Q5). The reference sizes the buffers to the rounded length instead; capacity
    // does not influence results.
    const int dbMaxQ = maxQueryLen + 2, dbMaxT = maxTargetLen + 2;
    m.maxTLen = ((dbMaxT + 1 + p.blocklen - 1) / p.blocklen) * p.blocklen;
    m.lol.reset(new LoLAlign(std::max(std::max(dbMaxQ + 1, dbMaxT + 1), m.maxTLen), false, p.candidateSeeds,
                             p.refineSeeds));
    // gap/temperature arguments are irrelevant: LoLAlign calls resetParams before every use
    m.fwbw.reset(new FwBwAligner(-1.0f, -1.0f, 1.0f, 0, dbMaxQ + 1, dbMaxT + 1, p.blocklen, 0));
    m.qAA.reset(new Sequence(maxSeqLen, Parameters::DBTYPE_AMINO_ACIDS, m.subMatAA.get(), 0, false, true));
    m.q3Di.reset(new Sequence(maxSeqLen, Parameters::DBTYPE_AMINO_ACIDS, m.subMat3Di.get(), 0, false, true));
    m.tAA.reset(new Sequence(maxSeqLen, Parameters::DBTYPE_AMINO_ACIDS, m.subMatAA.get(), 0, false, true));
    m.t3Di.reset(new Sequence(maxSeqLen, Parameters::DBTYPE_AMINO_ACIDS, m.subMat3Di.get(), 0, false, true));
}

CpuLolAligner::~CpuLolAligner() = default;

void CpuLolAligner::setQuery(const Structure& q) {
    Impl& m = *impl_;
    const int L = q.length();
    m.queryLen = L;
    m.qAA->mapSequence(0, q.key, q.aa.c_str(), L);
    m.q3Di->mapSequence(0, q.key, q.ss.c_str(), L);
    m.lol->initQuery(const_cast<float*>(q.x.data()), const_cast<float*>(q.y.data()), const_cast<float*>(q.z.data()),
                     *m.qAA, *m.q3Di, L, *m.subMatAA, m.maxTLen, m.p.multiDomain);
}

LolResult CpuLolAligner::align(const Structure& t) {
    Impl& m = *impl_;
    const int L = t.length();
    m.tAA->mapSequence(0, t.key, t.aa.c_str(), L);
    m.t3Di->mapSequence(0, t.key, t.ss.c_str(), L);
    m.lol->setStartAnchorLength(startAnchorLength(m.queryLen, L));
    Matcher::result_t r = m.lol->align(t.key, const_cast<float*>(t.x.data()), const_cast<float*>(t.y.data()),
                                       const_cast<float*>(t.z.data()), *m.tAA, *m.t3Di, L, *m.subMatAA,
                                       m.fwbw.get(), m.p.multiDomain);
    LolResult o;
    o.dbKey = r.dbKey; o.eval = (float)r.eval; o.score = r.score; o.seqId = r.seqId;
    o.qcov = r.qcov; o.dbcov = r.dbcov;
    o.qStart = r.qStartPos; o.qEnd = r.qEndPos; o.dbStart = r.dbStartPos; o.dbEnd = r.dbEndPos;
    o.qLen = r.qLen; o.dbLen = r.dbLen; o.alnLength = r.alnLength; o.backtrace = r.backtrace;
    return o;
}

void CpuLolAligner::encode(const Structure& s, std::vector<unsigned char>& aaNum,
                           std::vector<unsigned char>& ssNum) const {
    const int L = s.length();
    impl_->tAA->mapSequence(0, s.key, s.aa.c_str(), L);
    impl_->t3Di->mapSequence(0, s.key, s.ss.c_str(), L);
    aaNum.assign(impl_->tAA->numSequence, impl_->tAA->numSequence + L);
    ssNum.assign(impl_->t3Di->numSequence, impl_->t3Di->numSequence + L);
}

short CpuLolAligner::aaScore(int a, int b) const { return impl_->subMatAA->subMatrix[a][b]; }
int CpuLolAligner::aaAlphabetSize() const { return impl_->subMatAA->alphabetSize; }

}  // namespace lolref
