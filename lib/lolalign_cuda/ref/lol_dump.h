// Trace hooks compiled into the instrumented copy of Foldseek's LoLAlign.cpp
// (see cmake/instrument_lolalign.cmake). Disabled unless loldump::out is set.
//
// Record types (one per line, whitespace separated):
//   P dbKey queryLen targetLen sal                      start of LoLAlign::align
//   S maxP T                                            seed forward-backward (full matrix)
//   C slot i j maxP rescore                             candidate seed after diagonal rescoring
//   O idx0 idx1 ...                                     candidate order after indexSort (ascending)
//   R seedIter slot iter r0 r1 c0 c1 T maxP             refinement forward-backward on a rectangle
//   I seedIter slot iter maxPbase newAnchors anchorLen maxLol addSeq n q:t ...   end of iteration
//   F seedIter slot totalLolScore anchorLen             final slot score
//   B bestSlot maxLolScore                              chosen slot
#pragma once

#include <cstdio>

namespace loldump {

inline thread_local FILE* out = nullptr;

inline void iter(int seedIter, int slot, int iteration, float maxP, int newAnchors, int anchorLen, int maxLol,
                 bool addSeq, const int* aq, int Q, const int* at, int T) {
    if (!out) return;
    int n = 0;
    for (int i = 0; i < Q; ++i) n += aq[i] != 0;
    std::fprintf(out, "I %d %d %d %.9g %d %d %d %d %d", seedIter, slot, iteration, maxP, newAnchors, anchorLen,
                 maxLol, addSeq ? 1 : 0, n);
    int j = 0;
    for (int i = 0; i < Q; ++i) {
        if (aq[i] == 0) continue;
        while (j < T && at[j] == 0) ++j;
        std::fprintf(out, " %d:%d", i, j < T ? j : -1);
        ++j;
    }
    std::fputc('\n', out);
}

}  // namespace loldump

#define LOLDUMP(...)                                         \
    do {                                                     \
        if (loldump::out) std::fprintf(loldump::out, __VA_ARGS__); \
    } while (0)
