// M1 parity test: GPU forward-backward posteriors vs. the mmseqs FwBwAligner (CPU).
//
// The float CPU implementation is itself only accurate to ~1e-3 near P = 1 (it stores
// log values per cell and uses polynomial exp/log), so both float implementations are
// compared against a double-precision arbiter (exact_ref.h). For every
// (size, score kind, parameter set) the test reports
//   eGpu   max |P_gpu   - P_exact|
//   eCpu   max |P_cpu16 - P_exact|        (CPU with the production blocklen 16)
//   dGC    max |P_gpu   - P_cpu16|
//   dMaxP  |maxP_gpu - maxP_exact|
//   flips  cells where (P > maxP - 0.1) differs between GPU and CPU16
// and fails if eGpu or dMaxP exceed max(tol, eCpu), i.e. the GPU must be accurate to tol or
// at least as accurate as the production CPU code. Cases where the CPU itself is garbage
// (eCpu > 0.05: dynamic range beyond float within one scaling block, see docs/NOTES.md) and
// "extreme" inputs (exp() near float overflow) are reported but not judged.
// It also checks that the single-warp kernel and the pipelined CTA kernel agree.
#include "cpu_ref.h"
#include "exact_ref.h"
#include "score_gen.h"
#include "lolcuda/cuda_check.h"
#include "lolcuda/fwbw_batch.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace lolcuda;
using namespace lolcuda_test;

namespace {

struct ParamSet { const char* name; float go, ge, T; };
const ParamSet kParams[] = {
    {"seed", -6.0f, -3.0f, 2.0f},
    {"refine", -1.5f, 0.0f, 4.0f},
};

struct Case {
    int R, C;
    ScoreKind kind;
    int param;
    uint64_t seed;
    std::vector<float> S;
};

struct GpuOut {
    std::vector<float> P, maxP, logZ;
};

GpuOut runGpu(const std::vector<Case>& cases, int largeChunkThreshold, int ctaWarps) {
    std::vector<FwBwJob> jobs(cases.size());
    size_t sTotal = 0;
    for (size_t n = 0; n < cases.size(); ++n) {
        const Case& c = cases[n];
        FwBwJob& jb = jobs[n];
        jb.rows = c.R; jb.cols = c.C;
        jb.go = kParams[c.param].go; jb.ge = kParams[c.param].ge; jb.T = kParams[c.param].T;
        jb.sOff = (long long)sTotal; jb.ldS = c.C;
        jb.pOff = (long long)sTotal; jb.ldP = c.C;
        sTotal += (size_t)c.R * c.C;
    }
    std::vector<float> hS(sTotal);
    for (size_t n = 0; n < cases.size(); ++n)
        std::memcpy(&hS[jobs[n].sOff], cases[n].S.data(), cases[n].S.size() * sizeof(float));

    FwBwPlan plan = planFwBw(jobs, largeChunkThreshold);
    FwBwDeviceBuffers buf;
    allocFwBwBuffers(plan, jobs, buf);
    float *dS, *dP, *dMaxP, *dLogZ;
    CUDA_CHECK(cudaMalloc(&dS, sTotal * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dP, sTotal * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dMaxP, jobs.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dLogZ, jobs.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dS, hS.data(), sTotal * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dP, 0xff, sTotal * sizeof(float)));  // NaN canary: every cell must be written
    runFwBw(plan, (int)jobs.size(), buf, dS, dP, dMaxP, dLogZ, ctaWarps);
    CUDA_CHECK(cudaDeviceSynchronize());
    GpuOut out;
    out.P.resize(sTotal); out.maxP.resize(jobs.size()); out.logZ.resize(jobs.size());
    CUDA_CHECK(cudaMemcpy(out.P.data(), dP, sTotal * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out.maxP.data(), dMaxP, jobs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out.logZ.data(), dLogZ, jobs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dS); cudaFree(dP); cudaFree(dMaxP); cudaFree(dLogZ);
    freeFwBwBuffers(buf);
    return out;
}

float maxAbsDiff(const float* a, const float* b, size_t n, size_t* nanCount = nullptr) {
    float m = 0.0f;
    size_t nans = 0;
    for (size_t k = 0; k < n; ++k) {
        if (std::isnan(a[k]) != std::isnan(b[k])) { ++nans; continue; }
        if (std::isnan(a[k])) continue;
        m = std::max(m, std::fabs(a[k] - b[k]));
    }
    if (nanCount) *nanCount = nans;
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    float tol = 1e-4f;
    if (argc > 1) tol = std::strtof(argv[1], nullptr);

    const int sizes[][2] = {
        {1, 1}, {1, 37}, {37, 1}, {5, 5}, {16, 16}, {17, 33}, {31, 257}, {64, 100},
        {150, 150}, {147, 153}, {300, 40}, {40, 300}, {256, 256}, {257, 511},
        {494, 494}, {700, 1300}, {1500, 900}, {200, 2100},
    };
    const ScoreKind kinds[] = {ScoreKind::Uniform, ScoreKind::Diagonal, ScoreKind::TwoDomain,
                               ScoreKind::RefineLike, ScoreKind::Constant, ScoreKind::Extreme};

    std::vector<Case> cases;
    uint64_t seed = 1;
    int maxR = 0, maxC = 0;
    for (auto& sz : sizes) {
        for (ScoreKind k : kinds) {
            for (int p = 0; p < 2; ++p) {
                Case c{sz[0], sz[1], k, p, seed++, {}};
                c.S = makeScores(k, c.R, c.C, c.seed);
                maxR = std::max(maxR, c.R); maxC = std::max(maxC, c.C);
                cases.push_back(std::move(c));
            }
        }
    }

    GpuOut gpu = runGpu(cases, /*largeChunkThreshold=*/2, /*ctaWarps=*/8);
    GpuOut gpuWarpOnly = runGpu(cases, /*largeChunkThreshold=*/1 << 30, 8);

    CpuReference cpu16(maxR, maxC, 16);
    int failures = 0;
    float worst = 0.0f, worstCpu = 0.0f, worstWarpCta = 0.0f;
    size_t off = 0;
    float worstCpuExact = 0.0f;
    std::printf("%-11s %-6s %10s %10s %10s %10s %10s %7s %9s %s\n", "size", "param", "kind", "eGpu", "eCpu",
                "dGC", "dMaxP", "flips", "maxP", "");
    for (size_t n = 0; n < cases.size(); ++n) {
        const Case& c = cases[n];
        const ParamSet& ps = kParams[c.param];
        const size_t cells = (size_t)c.R * c.C;
        CpuFwBw r16 = cpu16.run(c.S.data(), c.R, c.C, ps.go, ps.ge, ps.T);
        ExactFwBw ex = exactFwBw(c.S.data(), c.R, c.C, ps.go, ps.ge, ps.T);
        std::vector<float> exP(ex.P.begin(), ex.P.end());
        const float* g = &gpu.P[off];
        size_t nanMismatch = 0;
        const float eGpu = maxAbsDiff(g, exP.data(), cells, &nanMismatch);
        const float eCpu = maxAbsDiff(r16.P.data(), exP.data(), cells);
        const float dGC = maxAbsDiff(g, r16.P.data(), cells);
        const float dWC = maxAbsDiff(g, &gpuWarpOnly.P[off], cells);
        const float dMaxP = std::fabs(gpu.maxP[n] - (float)ex.maxP);
        const bool judged = c.kind != ScoreKind::Extreme && ex.finite && eCpu <= 0.05f;
        const float allowed = std::max(tol, eCpu);
        size_t flips = 0;
        for (size_t k = 0; k < cells; ++k) {
            const bool a = g[k] > gpu.maxP[n] - 0.1f;
            const bool b = r16.P[k] > r16.maxP - 0.1f;
            flips += (a != b);
        }
        const bool fail = (judged && (!(eGpu <= allowed) || nanMismatch > 0 || !(dMaxP <= allowed))) || dWC > 1e-5f;
        failures += fail;
        if (judged) {
            worst = std::max(worst, eGpu);
            worstCpuExact = std::max(worstCpuExact, eCpu);
            worstCpu = std::max(worstCpu, dGC);
        }
        worstWarpCta = std::max(worstWarpCta, dWC);
        char szs[32];
        std::snprintf(szs, sizeof szs, "%dx%d", c.R, c.C);
        std::printf("%-11s %-6s %10s %10.2e %10.2e %10.2e %10.2e %7zu %9.6f %s\n", szs, ps.name, kindName(c.kind),
                    eGpu, eCpu, dGC, dMaxP, flips, ex.maxP,
                    fail ? (nanMismatch ? "FAIL(nan)" : "FAIL") : (judged ? "" : "(not judged)"));
        off += cells;
    }
    std::printf("\ncases: %zu  failures: %d  tol: max(%.1e, eCpu) (judged cases)\n"
                "  worst |P_gpu - P_exact|   %.3e\n  worst |P_cpu16 - P_exact| %.3e\n"
                "  worst |P_gpu - P_cpu16|   %.3e\n  worst |P_warp - P_cta|    %.3e\n",
                cases.size(), failures, tol, worst, worstCpuExact, worstCpu, worstWarpCta);
    return failures == 0 ? 0 : 1;
}
