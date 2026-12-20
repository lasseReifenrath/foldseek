// Compares the forward-backward variants (warp scan vs systolic groups): speed and agreement.
// usage: bench_variants [jobs per size] [R C]
#include "exact_ref.h"
#include "score_gen.h"
#include "lolcuda/fwbw_variants_bench.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace lolcuda_test;

int main(int argc, char** argv) {
    const int sizes[][2] = {{5, 5}, {12, 20}, {17, 47}, {30, 30}, {60, 60}, {100, 120}, {150, 150}, {300, 300}, {500, 500}};
    std::printf("%-9s %6s | %10s %10s | %4s %2s %3s | %10s %10s | %9s %9s\n", "size", "jobs", "scan ms", "sys ms",
                "G", "K", "nCh", "scan Gc/s", "sys Gc/s", "errScan", "errSys");
    for (auto& sz : sizes) {
        const int R = sz[0], C = sz[1];
        if (argc > 3 && (R != std::atoi(argv[2]) || C != std::atoi(argv[3]))) continue;
        const int jobs = argc > 1 ? std::atoi(argv[1]) : std::max(512, (int)(2.0e8 / ((double)R * C)));
        std::vector<float> S8((size_t)8 * R * C);
        for (int d = 0; d < 8; ++d) {
            auto S = makeScores(d % 2 ? ScoreKind::Diagonal : ScoreKind::RefineLike, R, C, 300 + d);
            for (auto& v : S) v *= 0.3f;  // refinement-like magnitudes
            std::memcpy(&S8[(size_t)d * R * C], S.data(), S.size() * 4);
        }
        const bool wp = !getenv("NOWRITE");
        auto a = lolcuda::benchFwbwVariant(S8.data(), R, C, jobs, 0, -1.5f, 0.0f, 4.0f, wp);
        const int vb = getenv("BVAR") ? std::atoi(getenv("BVAR")) : 1;  // second variant: 1 systolic, 2 row scale
        auto b = lolcuda::benchFwbwVariant(S8.data(), R, C, jobs, vb, -1.5f, 0.0f, 4.0f, wp);
        if (vb == 2) std::printf("  [variant 2 fallbacks: %d of %d]\n", b.fallbacks, jobs);
        double ea = 0, eb = 0;
        for (int d = 0; d < (wp ? std::min(jobs, 8) : 0); ++d) {
            auto ex = exactFwBw(&S8[(size_t)d * R * C], R, C, -1.5, 0.0, 4.0);
            for (size_t k = 0; k < (size_t)R * C; ++k) {
                ea = std::max(ea, std::fabs(a.P[(size_t)d * R * C + k] - ex.P[k]));
                eb = std::max(eb, std::fabs(b.P[(size_t)d * R * C + k] - ex.P[k]));
            }
        }
        const double cells = (double)R * C * jobs;
        char s[32];
        std::snprintf(s, sizeof s, "%dx%d", R, C);
        std::printf("%-9s %6d | %10.3f %10.3f | %4d %2d %3d | %10.2f %10.2f | %9.2e %9.2e\n", s, jobs, a.ms, b.ms, b.G,
                    b.K, b.nChunks, cells / (a.ms * 1e6), cells / (b.ms * 1e6), ea, eb);
    }
    return 0;
}
