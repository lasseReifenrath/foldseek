// CPU forward-backward: FwBwAligner (log-space blocks) vs. the scaled-mantissa version
// (ref/fwbw_scaled.h, row blocks) and its anti-diagonal band experiment (ref/fwbw_band.h), one core. Reports time per cell and the posterior differences.
// usage: bench_cpu_scaled [reps]
#include "cpu_ref.h"
#include "fwbw_band.h"
#include "fwbw_scaled.h"
#include "score_gen.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace lolcuda_test;

namespace {

double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

using LD = long double;
// Ground truth of the same model (same float inputs) in long double (x87: 15-bit exponent, so one
// scale per row suffices even for rows whose two domains differ by more than double's range).
std::vector<LD> truthP(const std::vector<float>& St, int R, int C, LD eGo, LD eGe) {
    auto run = [&](bool bwd, std::vector<LD>& out, std::vector<LD>& L) {
        std::vector<LD> pM(C + 1, 0), pE(C + 1, 0), pF(C + 1, 0), M(C + 1), E(C + 1), F(C + 1);
        LD Lp = 0;
        out.assign((size_t)R * C, 0); L.assign(R, 0);
        for (int il = 0; il < R; ++il) {
            const int i = bwd ? R - 1 - il : il;
            const LD one = exp2l(-Lp);
            M[0] = E[0] = F[0] = 0;
            LD mx = 0;
            for (int jl = 1; jl <= C; ++jl) {
                const int j = bwd ? C - jl : jl - 1;
                const LD eS = expl((LD)St[(size_t)i * C + j]);
                M[jl] = (pM[jl - 1] + pE[jl - 1] + pF[jl - 1] + one) * eS;
                F[jl] = pM[jl] * eGo + pF[jl] * eGe;
                E[jl] = M[jl - 1] * eGo + E[jl - 1] * eGe;
                mx = std::max<LD>(mx, std::max<LD>(M[jl], std::max<LD>(E[jl], F[jl])));
            }
            const LD f = mx > 0 ? 1.0 / mx : 1.0;
            const LD Li = Lp + (mx > 0 ? log2l(mx) : 0.0);
            for (int jl = 1; jl <= C; ++jl) {
                pM[jl] = M[jl] * f; pE[jl] = E[jl] * f; pF[jl] = F[jl] * f;
                const int j = bwd ? C - jl : jl - 1;
                out[(size_t)i * C + j] = pM[jl];
            }
            L[i] = Li; Lp = Li;
        }
    };
    std::vector<LD> fM, fL, bM, bL;
    run(false, fM, fL);
    run(true, bM, bL);
    LD zMax = -1e4000L;
    for (int i = 0; i < R; ++i) zMax = std::max<LD>(zMax, fL[i]);
    LD zs = 0;
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < C; ++j) zs += fM[(size_t)i * C + j] * exp2l(fL[i] - zMax);
    const LD log2Z = zMax + log2l(zs);
    std::vector<LD> P((size_t)R * C);
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < C; ++j) {
            const size_t k = (size_t)i * C + j;
            const LD eS = expl((LD)St[k]);
            P[k] = (fM[k] > 0 && bM[k] > 0) ? fM[k] * bM[k] / eS * exp2l(fL[i] + bL[i] - log2Z) : 0.0;
        }
    return P;
}

struct Case {
    ScoreKind kind;
    int R, C;
    bool refine;
};

}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    const Case cases[] = {
        {ScoreKind::Uniform, 150, 150, false},   {ScoreKind::Diagonal, 150, 150, false},
        {ScoreKind::TwoDomain, 300, 300, false}, {ScoreKind::Diagonal, 600, 500, false},
        {ScoreKind::Uniform, 1000, 1200, false}, {ScoreKind::RefineLike, 24, 40, true},
        {ScoreKind::RefineLike, 60, 70, true},   {ScoreKind::RefineLike, 150, 130, true},
        {ScoreKind::Diagonal, 200, 200, true},   {ScoreKind::Extreme, 100, 100, false},
        {ScoreKind::RefineLike, 16, 32, true},   {ScoreKind::Diagonal, 37, 300, false},
    };
    const int maxR = 1200, maxC = 1300;
    CpuReference ref(maxR, maxC, 16);
    float** S = malloc_matrix<float>(maxR + 1, maxC + 64);
    float** P = malloc_matrix<float>(maxR + 1, maxC + 64);
    lolscaled::Workspace ws;
    std::printf("%-10s %5s %5s %-6s %8s %8s %8s %7s %9s %9s %9s %3s %3s\n", "kind", "R", "C", "param", "ref", "rows",
                "band", "b/rows", "maxP true", "err rows", "err band", "flR", "flB");
    using Fn = unsigned (*)(float* const*, int, int, float, float, float* const*, float&, lolscaled::Workspace&);
    for (const Case& cs : cases) {
        const float go = cs.refine ? -1.5f : -6.0f, ge = cs.refine ? 0.0f : -3.0f, T = cs.refine ? 4.0f : 2.0f;
        const std::vector<float> raw = makeScores(cs.kind, cs.R, cs.C, 7);
        CpuFwBw r = ref.run(raw.data(), cs.R, cs.C, go, ge, T, true);
        double t0 = nowSec();
        for (int k = 0; k < reps; ++k) ref.run(raw.data(), cs.R, cs.C, go, ge, T, false);
        const double tRef = (nowSec() - t0) / reps;
        for (int i = 0; i < cs.R; ++i)
            for (int j = 0; j < cs.C; ++j) S[i][j] = raw[(size_t)i * cs.C + j] / T;
        const float eGo = (float)std::exp((double)(go / T)), eGe = (float)std::exp((double)(ge / T));
        std::vector<float> St((size_t)cs.R * cs.C);
        for (int i = 0; i < cs.R; ++i)
            for (int j = 0; j < cs.C; ++j) St[(size_t)i * cs.C + j] = S[i][j];
        const std::vector<LD> Pt = truthP(St, cs.R, cs.C, eGo, eGe);
        LD mT = 0;
        for (const LD v : Pt) mT = std::max<LD>(mT, v);
        auto runOne = [&](Fn fn, double& tm, double& err, unsigned& fl) {
            float maxP = 0;
            fl = fn(S, cs.R, cs.C, eGo, eGe, P, maxP, ws);
            LD e = 0;
            if (!fl)
                for (int i = 0; i < cs.R; ++i)
                    for (int j = 0; j < cs.C; ++j) e = std::max<LD>(e, fabsl((LD)P[i][j] - Pt[(size_t)i * cs.C + j]));
            err = fl ? NAN : (double)e;
            const double t1 = nowSec();
            for (int k = 0; k < reps; ++k) {
                for (int i = 0; i < cs.R; ++i)  // the division is part of initScoreMatrix in all versions
                    for (int j = 0; j < cs.C; ++j) S[i][j] = raw[(size_t)i * cs.C + j] / T;
                fn(S, cs.R, cs.C, eGo, eGe, P, maxP, ws);
            }
            tm = (nowSec() - t1) / reps;
        };
        double tRows, tBand, eRows, eBand;
        unsigned fRows, fBand;
        runOne(lolscaled::fwbwRows, tRows, eRows, fRows);
        runOne([](float* const* s, int r, int c, float go2, float ge2, float* const* p, float& mp, lolscaled::Workspace&) {
                   static lolscaled::BandWorkspace bw;
                   return lolscaled::fwbwBand(s, r, c, go2, ge2, p, mp, bw);
               }, tBand, eBand, fBand);
        const double cells = (double)cs.R * cs.C;
        std::printf("%-10s %5d %5d %-6s %8.2f %8.2f %8.2f %6.2fx %9.6f %9.2g %9.2g %3u %3u\n", kindName(cs.kind), cs.R, cs.C,
                    cs.refine ? "refine" : "seed", 1e9 * tRef / cells, 1e9 * tRows / cells, 1e9 * tBand / cells,
                    tRows / tBand, (double)mT, eRows, eBand, fRows, fBand);
    }
    free(S);
    free(P);
    return 0;
}
