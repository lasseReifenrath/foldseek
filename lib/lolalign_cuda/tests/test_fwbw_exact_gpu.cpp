// Bit-exactness of the GPU forward-backward emulations (serial and warp-parallel) against the
// real mmseqs FwBwAligner on the host.
#include "cpu_ref.h"
#include "score_gen.h"
#include "lolcuda/fwbw_exact_api.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace lolcuda_test;

int main() {
    const int sizes[][2] = {{1, 1},   {3, 40},  {7, 9},    {16, 16},  {17, 33},  {33, 17}, {40, 300},
                            {150, 147}, {300, 40}, {257, 260}, {64, 129}, {100, 8},  {8, 100}, {500, 480}};
    const ScoreKind kinds[] = {ScoreKind::Uniform, ScoreKind::Diagonal, ScoreKind::TwoDomain, ScoreKind::RefineLike,
                               ScoreKind::Constant, ScoreKind::Extreme};
    CpuReference cpu(520, 520, 16);
    uint64_t seed = 99;
    size_t bad[2] = {0, 0}, total = 0, nanPayload = 0;
    int cases = 0;
    for (auto& sz : sizes) {
        for (ScoreKind kd : kinds) {
            for (int p = 0; p < 3; ++p) {
                const int R = sz[0], C = sz[1];
                const float go = p ? -1.5f : -6.0f, ge = p ? 0.0f : -3.0f, T = p == 0 ? 2.0f : (p == 1 ? 4.0f : 10.0f);
                std::vector<float> S = makeScores(kd, R, C, seed++);
                CpuFwBw ref = cpu.run(S.data(), R, C, go, ge, T);
                for (int m = 0; m < 2; ++m) {
                    std::vector<float> P((size_t)R * C);
                    const float mp = lolcuda::fwbwExactDense(S.data(), R, C, go, ge, T,
                                                             m ? lolcuda::ExactMode::Warp : lolcuda::ExactMode::Serial,
                                                             P.data());
                    size_t b = std::memcmp(&mp, &ref.maxP, 4) != 0;
                    size_t nanOnly = 0, shown = 0;
                    for (size_t q = 0; q < P.size(); ++q) {
                        if (std::memcmp(&P[q], &ref.P[q], 4) == 0) continue;
                        if (P[q] != P[q] && ref.P[q] != ref.P[q]) { ++nanOnly; continue; }
                        ++b;
                        if (shown++ < 2) std::printf("   cell %zu: gpu %a cpu %a\n", q, P[q], ref.P[q]);
                    }
                    nanPayload += nanOnly;
                    if (b && bad[m] < 1000)
                        std::printf("%s %dx%d %s T=%g: %zu cells differ (maxP %.9g vs %.9g)\n", m ? "warp" : "serial", R,
                                    C, kindName(kd), T, b, mp, ref.maxP);
                    bad[m] += b;
                }
                total += (size_t)R * C;
                ++cases;
            }
        }
    }
    std::printf("%d cases, %zu cells: serial mismatches %zu, warp mismatches %zu "
                "(NaN vs NaN with different bit pattern, not counted: %zu)\n", cases, total, bad[0], bad[1], nanPayload);
    return (bad[0] == 0 && bad[1] == 0) ? 0 : 1;
}
