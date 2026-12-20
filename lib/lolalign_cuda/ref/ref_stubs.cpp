// Minimal definitions required to link the trimmed Fwbw.cpp without the rest of mmseqs.
#include "StripedSmithWaterman.h"

#include <algorithm>

// Copied from mmseqs StripedSmithWaterman.cpp (only used by FwBwAligner::computeBacktrace).
float SmithWaterman::computeCov(unsigned int startPos, unsigned int endPos, unsigned int len) {
    return (std::min(len, std::max(startPos, endPos)) - std::min(startPos, endPos) + 1) / (float) len;
}

// ProfileStates is only used by Sequence in profile (HMM) mode, never by LoLAlign. Its .cpp needs
// generated library headers from an mmseqs build, so it is stubbed out here.
#include "ProfileStates.h"
#include <cstdio>
#include <cstdlib>

ProfileStates::ProfileStates(int, double*) {
    std::fprintf(stderr, "ProfileStates is not available in the lolalign_cuda CPU reference\n");
    std::abort();
}
ProfileStates::~ProfileStates() {}
