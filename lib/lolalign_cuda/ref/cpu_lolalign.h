// CPU reference: Foldseek's LoLAlign driven exactly like runStructureAligner (tmalign.cpp)
// does for the `lolalign` module, without the mmseqs database layer.
#pragma once

#include "foldseek_db.h"

#include <memory>
#include <string>

namespace lolref {

struct LolResult {
    unsigned int dbKey = 0;
    float eval = 0;
    int score = 0;
    float seqId = 0, qcov = 0, dbcov = 0;
    int qStart = 0, qEnd = 0, dbStart = 0, dbEnd = 0;
    int qLen = 0, dbLen = 0, alnLength = 0;
    std::string backtrace;  // compressed CIGAR
};

struct LolParams {
    int multiDomain = 1;
    int candidateSeeds = 10;
    int refineSeeds = 3;
    int blocklen = 16;
};

// start-anchor length rule of runStructureAligner (incl. local tmalign.cpp changes):
// sal = 3; queryLen <= 15 -> 1; targetLen <= 15 -> 1; targetLen < 4 -> 0.
// (Upstream leaves sal at 0 for following targets of a short query; we assume the reset.)
int startAnchorLength(int queryLen, int targetLen);

// Path of a substitution matrix in the Foldseek tree.
std::string blosumPath(const std::string& foldseekDir);
std::string mat3diPath(const std::string& foldseekDir);

class CpuLolAligner {
public:
    // maxQueryLen / maxTargetLen: database maxima (sizes buffers like tmalign.cpp)
    CpuLolAligner(const std::string& foldseekDir, int maxQueryLen, int maxTargetLen, const LolParams& p);
    ~CpuLolAligner();
    void setQuery(const Structure& q);
    LolResult align(const Structure& t);

    // numeric alphabets as used by LoLAlign (for the GPU port)
    void encode(const Structure& s, std::vector<unsigned char>& aaNum, std::vector<unsigned char>& ssNum) const;
    // substitution scores as used by LoLAlign: subMatAA.subMatrix (aaFactor 1.4)
    short aaScore(int a, int b) const;
    int aaAlphabetSize() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lolref
