// Throughput benchmark: batched GPU FwBw vs. one CPU core (mmseqs FwBwAligner, blocklen 16).
// usage: bench_fwbw [R] [C] [nJobs] [param: seed|refine] [maxK] [ctaWarps] [largeChunkThreshold]
#include "cpu_ref.h"
#include "score_gen.h"
#include "lolcuda/cuda_check.h"
#include "lolcuda/fwbw_batch.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace lolcuda;
using namespace lolcuda_test;

int main(int argc, char** argv) {
    const int R = argc > 1 ? std::atoi(argv[1]) : 150;
    const int C = argc > 2 ? std::atoi(argv[2]) : 150;
    const int nJobs = argc > 3 ? std::atoi(argv[3]) : 4096;
    const bool refine = argc > 4 && std::string(argv[4]) == "refine";
    const int maxK = argc > 5 ? std::atoi(argv[5]) : 8;
    const int ctaWarps = argc > 6 ? std::atoi(argv[6]) : 8;
    const int largeThr = argc > 7 ? std::atoi(argv[7]) : -1;
    const float go = refine ? -1.5f : -6.0f, ge = refine ? 0.0f : -3.0f, T = refine ? 4.0f : 2.0f;

    // a handful of distinct matrices, reused round-robin
    const int distinct = 8;
    std::vector<float> hS((size_t)distinct * R * C);
    for (int d = 0; d < distinct; ++d) {
        auto S = makeScores(d % 2 ? ScoreKind::Diagonal : ScoreKind::Uniform, R, C, 100 + d);
        std::memcpy(&hS[(size_t)d * R * C], S.data(), S.size() * sizeof(float));
    }
    std::vector<FwBwJob> jobs(nJobs);
    for (int n = 0; n < nJobs; ++n) {
        jobs[n].rows = R; jobs[n].cols = C; jobs[n].go = go; jobs[n].ge = ge; jobs[n].T = T;
        jobs[n].sOff = (long long)(n % distinct) * R * C; jobs[n].ldS = C; jobs[n].pOff = -1;
    }
    FwBwPlan plan = planFwBw(jobs, largeThr, maxK);
    FwBwDeviceBuffers buf;
    allocFwBwBuffers(plan, jobs, buf);
    float *dS, *dMaxP, *dLogZ;
    CUDA_CHECK(cudaMalloc(&dS, hS.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dMaxP, nJobs * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dLogZ, nJobs * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dS, hS.data(), hS.size() * sizeof(float), cudaMemcpyHostToDevice));

    runFwBw(plan, nJobs, buf, dS, nullptr, dMaxP, dLogZ, ctaWarps);  // warm-up
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int reps = 5;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) runFwBw(plan, nJobs, buf, dS, nullptr, dMaxP, dLogZ, ctaWarps);
    cudaEventRecord(e1);
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    ms /= reps;
    const double cells = (double)R * C * nJobs;

    CpuReference cpu(R, C, 16);
    const int cpuJobs = std::max(1, std::min(nJobs, (int)(2.0e7 / ((double)R * C)) + 1));
    auto t0 = std::chrono::steady_clock::now();
    float sink = 0;
    for (int n = 0; n < cpuJobs; ++n) sink += cpu.run(&hS[(size_t)(n % distinct) * R * C], R, C, go, ge, T, false).maxP;
    auto t1 = std::chrono::steady_clock::now();
    const double cpuMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / cpuJobs;

    std::printf("R=%d C=%d jobs=%d param=%s K=%d chunks=%d (%s kernel)\n", R, C, nJobs, refine ? "refine" : "seed",
                jobs[0].K, jobs[0].nChunks, plan.largeJobs.empty() ? "warp" : "cta");
    std::printf("GPU: %.3f ms/batch  %.3f us/job  %.2f Gcell/s (fwd+bwd+posterior)\n", ms, 1e3 * ms / nJobs,
                cells / (ms * 1e-3) / 1e9);
    std::printf("CPU (1 core, blocklen 16): %.3f ms/job  %.2f ns/cell\n", cpuMs, cpuMs * 1e6 / ((double)R * C));
    std::printf("speedup vs 1 core: %.0fx   (checksum %g)\n", cpuMs / (ms / nJobs), (double)sink);
    freeFwBwBuffers(buf);
    cudaFree(dS); cudaFree(dMaxP); cudaFree(dLogZ);
    return 0;
}
