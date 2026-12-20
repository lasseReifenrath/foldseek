// Finds / checks the g++ fusion choices of the bit-exact FwBwAligner emulation
// (include/lolcuda/fwbw_cpuexact.h) against the real CPU code: P must match bit for bit.
// usage: test_fwbw_exact [--sweep]
#include "cpu_ref.h"
#include "score_gen.h"
#include "lolcuda/fwbw_cpuexact.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace lolcuda_test;
namespace cx = lolcuda::cpuexact;

struct Dense { const float* S; int ld; float operator()(int i, int j) const { return S[(size_t)i * ld + j]; } };
struct Out { float* P; int ld; void operator()(int i, int j, float p) { P[(size_t)i * ld + j] = p; } };

struct Case { int R, C; ScoreKind kind; float go, ge, T; std::vector<float> S; };

static size_t mismatches(const std::vector<Case>& cases, CpuReference& cpu, const cx::Fusion& fu, size_t* total,
                         bool verbose) {
    size_t bad = 0, tot = 0;
    for (const Case& c : cases) {
        CpuReference fresh(c.R, c.C, 16);
        CpuFwBw ref = (getenv("FRESH") ? fresh : cpu).run(c.S.data(), c.R, c.C, c.go, c.ge, c.T);
        const int ld = ((c.C + 7) / 8) * 8;
        std::vector<float> zm((size_t)c.R * ld), aux(6 * (c.R + 2)), P((size_t)c.R * c.C);
        cx::Consts k = cx::makeConsts(c.go, c.ge, c.T, fu.scalarExpF);
        Dense d{c.S.data(), c.C};
        Out o{P.data(), c.C};
        const float maxP = cx::runFwbwExact(d, o, c.R, c.C, c.T, k, fu, cx::Scratch{zm.data(), ld, aux.data()});
        size_t b = 0;
        for (size_t q = 0; q < P.size(); ++q) {
            uint32_t a, r;
            std::memcpy(&a, &P[q], 4); std::memcpy(&r, &ref.P[q], 4);
            if (a != r && verbose && b < 4 && c.R * c.C < 600)
                std::printf("    cell (%zu,%zu): %.9g vs cpu %.9g (ulps %d)\n", q / c.C, q % c.C, P[q], ref.P[q], (int)(a - r));
            b += a != r;
        }
        if (std::memcmp(&maxP, &ref.maxP, 4) != 0) ++b;
        if (verbose && b) std::printf("  %dx%d %s go=%g: %zu/%zu cells differ (maxP %.9g vs %.9g)\n", c.R, c.C,
                                      kindName(c.kind), c.go, b, P.size(), maxP, ref.maxP);
        bad += b;
        tot += P.size();
    }
    *total = tot;
    return bad;
}

int main(int argc, char** argv) {
    const bool sweep = argc > 1 && !std::strcmp(argv[1], "--sweep");
    std::vector<Case> cases;
    const int sizes[][2] = {{1, 1}, {7, 9}, {16, 16}, {17, 33}, {40, 300}, {150, 147}, {300, 40}, {257, 260}};
    const ScoreKind kinds[] = {ScoreKind::Uniform, ScoreKind::Diagonal, ScoreKind::TwoDomain, ScoreKind::RefineLike};
    uint64_t seed = 7;
    for (auto& sz : sizes)
        for (ScoreKind kd : kinds)
            for (int p = 0; p < 2; ++p) {
                Case c{sz[0], sz[1], kd, p ? -1.5f : -6.0f, p ? 0.0f : -3.0f, p ? 4.0f : 2.0f, {}};
                c.S = makeScores(kd, c.R, c.C, seed++);
                cases.push_back(std::move(c));
            }
    CpuReference cpu(400, 400, 16);
    size_t tot = 0;
    if (sweep) {
        for (int zf = 0; zf < 3; ++zf)
            for (int ze = 0; ze < 2; ++ze)
                for (int po = 0; po < 2; ++po)
                    for (int ls = 0; ls < 2; ++ls)
                        for (int ef = 0; ef < 2; ++ef)
                            for (int lf = 0; lf < 2; ++lf) {
                                cx::Fusion fu;
                                fu.zf = zf; fu.ze = ze; fu.poly8 = po; fu.logSub = ls; fu.scalarExpF = ef; fu.scalarLogF = lf;
                                const size_t b = mismatches(cases, cpu, fu, &tot, false);
                                std::printf("zf=%d ze=%d poly8=%d logSub=%d expF=%d logF=%d : %zu / %zu\n", zf, ze, po, ls,
                                            ef, lf, b, tot);
                            }
        return 0;
    }
    cx::Fusion fu = cx::Fusion{};
    const size_t b = mismatches(cases, cpu, fu, &tot, true);
    std::printf("bit mismatches: %zu / %zu\n", b, tot);
    return b == 0 ? 0 : 1;
}
