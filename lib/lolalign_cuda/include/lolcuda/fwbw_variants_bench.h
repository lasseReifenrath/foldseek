// Microbenchmark / cross-check of forward-backward variants (see src/fwbw_variants_bench.cu).
#pragma once

#include <vector>

namespace lolcuda {

struct FwBwVariantResult {
    float ms = 0;
    int G = 0, K = 0, nChunks = 0;
    int fallbacks = 0;        // variant 2: jobs rerun with variant 0
    std::vector<float> maxP;  // per job
    std::vector<float> P;     // posteriors of the first min(nJobs, 8) jobs (if requested)
};

// hS8: 8 distinct R x C score matrices (job j uses matrix j % 8). variant 0: warp scan, 1: systolic,
// 2: warp scan with one scale per row (single chunk, falls back to 0).
FwBwVariantResult benchFwbwVariant(const float* hS8, int R, int C, int nJobs, int variant, float go, float ge, float T,
                                   bool writeP);

}  // namespace lolcuda
