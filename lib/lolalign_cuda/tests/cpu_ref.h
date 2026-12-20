// Thin wrapper around the real mmseqs FwBwAligner (compiled from the Foldseek tree).
#pragma once

#include "Fwbw.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

namespace lolcuda_test {

struct CpuFwBw {
    std::vector<float> P;  // R x C
    float maxP = 0;
};

// Mirrors LoLAlign usage: FwBwAligner(go, ge, T, 0, rows, cols, blocklen, 0), resetParams,
// initScoreMatrix(full rectangle), runFwBw<false, 0>.
class CpuReference {
public:
    CpuReference(int maxRows, int maxCols, int blocklen)
        : maxRows_(maxRows), maxCols_(roundUp(maxCols + 1, 64) + 64),
          aln_(new FwBwAligner(-1.0f, -1.0f, 1.0f, 0, maxRows + 1, maxCols_, blocklen, 0)),
          S_(malloc_matrix<float>(maxRows + 1, maxCols_)) {}
    ~CpuReference() { free(S_); }

    CpuFwBw run(const float* S, int R, int C, float go, float ge, float T, bool keepP = true) {
        for (int i = 0; i < R; ++i) std::memcpy(S_[i], S + (size_t)i * C, C * sizeof(float));
        int gaps[4] = {0, R, 0, C};
        aln_->resetParams(go, ge, T);
        aln_->initScoreMatrix(S_, gaps);
        aln_->runFwBw<false, 0>();
        CpuFwBw out;
        out.maxP = aln_->maxP;
        if (keepP) {
            out.P.resize((size_t)R * C);
            float** P = aln_->getProbabiltyMatrix();
            for (int i = 0; i < R; ++i) std::memcpy(&out.P[(size_t)i * C], P[i], C * sizeof(float));
        }
        return out;
    }

private:
    static int roundUp(int x, int m) { return (x + m - 1) / m * m; }
    int maxRows_, maxCols_;
    std::unique_ptr<FwBwAligner> aln_;
    float** S_;
};

}  // namespace lolcuda_test
