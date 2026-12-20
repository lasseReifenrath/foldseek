#include "lolcuda/fwbw_batch.h"
#include "lolcuda/fwbw_device.cuh"
#include "lolcuda/cuda_check.h"

#include <algorithm>

namespace lolcuda {

namespace {

struct DenseScore {
    const float* S;
    int ld;
    __device__ __forceinline__ float operator()(int i, int j) const { return S[(size_t)i * ld + j]; }
};

struct DenseSink {
    float* P;
    int ld;
    __device__ __forceinline__ void operator()(int i, int j, float p) const {
        if (P != nullptr) P[(size_t)i * ld + j] = p;
    }
};

__device__ FwBwScratch jobScratch(const FwBwJob& jb, float* fwd, int* fwdScale, float4* bnd) {
    return FwBwScratch{fwd + jb.fwdOff, fwdScale + jb.scaleOff, bnd + jb.bndOff};
}

template <int K>
__device__ void warpJob(const FwBwJob& jb, const float* S, float* P, const FwBwScratch& scr,
                        float& maxP, float& logZ) {
    DenseScore sc{S + jb.sOff, jb.ldS};
    DenseSink sk{jb.pOff >= 0 ? P + jb.pOff : nullptr, jb.ldP};
    fwbwWarp<K>(sc, sk, jb.rows, jb.cols, jb.nChunks, makeConsts(jb.go, jb.ge, jb.T), scr, maxP, logZ);
}

// One warp per job.
__global__ void fwbwWarpKernel(const FwBwJob* __restrict__ jobs, const int* __restrict__ idx, int n,
                               const float* __restrict__ S, float* P, float* fwd, int* fwdScale,
                               float4* bnd, float* outMaxP, float* outLogZ) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nw = (gridDim.x * blockDim.x) >> 5;
    for (int w = warp; w < n; w += nw) {
        const int id = idx[w];
        const FwBwJob jb = jobs[id];
        const FwBwScratch scr = jobScratch(jb, fwd, fwdScale, bnd);
        float mp = 0.0f, lz = 0.0f;
        switch (jb.K) {
            case 1: warpJob<1>(jb, S, P, scr, mp, lz); break;
            case 2: warpJob<2>(jb, S, P, scr, mp, lz); break;
            case 3: warpJob<3>(jb, S, P, scr, mp, lz); break;
            case 4: warpJob<4>(jb, S, P, scr, mp, lz); break;
            case 5: warpJob<5>(jb, S, P, scr, mp, lz); break;
            case 6: warpJob<6>(jb, S, P, scr, mp, lz); break;
            case 7: warpJob<7>(jb, S, P, scr, mp, lz); break;
            default: warpJob<8>(jb, S, P, scr, mp, lz); break;
        }
        if ((threadIdx.x & 31) == 0) { outMaxP[id] = mp; outLogZ[id] = lz; }
    }
}

constexpr int kMaxChunksCta = 128;
constexpr int kMaxWarpsCta = 32;

template <int K>
__device__ void ctaJob(const FwBwJob& jb, const float* S, float* P, const FwBwScratch& scr,
                       int* progress, float* redV, int* redS, float& maxP, float& logZ) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nWarps = blockDim.x >> 5;
    DenseScore sc{S + jb.sOff, jb.ldS};
    DenseSink sk{jb.pOff >= 0 ? P + jb.pOff : nullptr, jb.ldP};
    const FwBwConsts kc = makeConsts(jb.go, jb.ge, jb.T);

    for (int c = threadIdx.x; c < jb.nChunks; c += blockDim.x) progress[c] = 0;
    __syncthreads();
    PassResult r{0.0f, 0, 0.0f, 0u};
#if LOL_A100_TUNING
    fwbwPass<K>(sc, sk, jb.rows, jb.cols, jb.nChunks, kc, scr, GroupSync{progress}, warp, nWarps, false, 0, 0.0f, r);
#else
    fwbwPass<K, false>(sc, sk, jb.rows, jb.cols, jb.nChunks, kc, scr, GroupSync{progress}, warp, nWarps, 0, 0.0f, r);
#endif
    warpReduceScaled(r.zv, r.zs);
    if (lane == 0) { redV[warp] = r.zv; redS[warp] = r.zs; }
    __syncthreads();
    float zv = 0.0f; int zs = 0;
    for (int w = 0; w < nWarps; ++w) scaledAdd(zv, zs, redV[w], redS[w]);
    const float zl = log2f(zv);
    for (int c = threadIdx.x; c < jb.nChunks; c += blockDim.x) progress[c] = 0;
    __syncthreads();
#if LOL_A100_TUNING
    fwbwPass<K>(sc, sk, jb.rows, jb.cols, jb.nChunks, kc, scr, GroupSync{progress}, warp, nWarps, true, zs, zl, r);
#else
    fwbwPass<K, true>(sc, sk, jb.rows, jb.cols, jb.nChunks, kc, scr, GroupSync{progress}, warp, nWarps, zs, zl, r);
#endif
    const float mp = warpReduceMax(r.maxP);
    const bool ovf = warpAny(r.flags != 0u);
    __syncthreads();
    if (lane == 0) { redV[warp] = mp; redS[warp] = ovf ? 1 : 0; }
    __syncthreads();
    float m = 0.0f; bool o = !(zl > -3.0e38f && zl < 3.0e38f);
    for (int w = 0; w < nWarps; ++w) { m = fmaxf(m, redV[w]); o = o || redS[w] != 0; }
    maxP = o ? 0.0f : m;
    logZ = ((float)zs + zl) * 0.6931471805599453f;
    __syncthreads();
}

// One CTA per job, warps pipelined over column chunks.
__global__ void fwbwCtaKernel(const FwBwJob* __restrict__ jobs, const int* __restrict__ idx, int n,
                              const float* __restrict__ S, float* P, float* fwd, int* fwdScale,
                              float4* bnd, float* outMaxP, float* outLogZ) {
    __shared__ int progress[kMaxChunksCta];
    __shared__ float redV[kMaxWarpsCta];
    __shared__ int redS[kMaxWarpsCta];
    for (int b = blockIdx.x; b < n; b += gridDim.x) {
        const int id = idx[b];
        const FwBwJob jb = jobs[id];
        const FwBwScratch scr = jobScratch(jb, fwd, fwdScale, bnd);
        float mp = 0.0f, lz = 0.0f;
        switch (jb.K) {
            case 1: ctaJob<1>(jb, S, P, scr, progress, redV, redS, mp, lz); break;
            case 2: ctaJob<2>(jb, S, P, scr, progress, redV, redS, mp, lz); break;
            case 3: ctaJob<3>(jb, S, P, scr, progress, redV, redS, mp, lz); break;
            case 4: ctaJob<4>(jb, S, P, scr, progress, redV, redS, mp, lz); break;
            case 5: ctaJob<5>(jb, S, P, scr, progress, redV, redS, mp, lz); break;
            case 6: ctaJob<6>(jb, S, P, scr, progress, redV, redS, mp, lz); break;
            case 7: ctaJob<7>(jb, S, P, scr, progress, redV, redS, mp, lz); break;
            default: ctaJob<8>(jb, S, P, scr, progress, redV, redS, mp, lz); break;
        }
        if (threadIdx.x == 0) { outMaxP[id] = mp; outLogZ[id] = lz; }
    }
}

}  // namespace

FwBwPlan planFwBw(std::vector<FwBwJob>& jobs, int largeChunkThreshold, int maxK) {
    FwBwPlan plan;
    maxK = std::max(1, std::min(maxK, kMaxK));
    if (largeChunkThreshold < 0) {
        int dev = 0, sms = 1;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        // ~16 resident warps per SM keep the warp kernel busy
        largeChunkThreshold = jobs.size() >= (size_t)sms * 16 ? (1 << 30) : 2;
    }
    for (size_t n = 0; n < jobs.size(); ++n) {
        FwBwJob& jb = jobs[n];
        chooseLayout(jb.cols, maxK, jb.K, jb.nChunks);
        if (jb.nChunks > kMaxChunksCta) {
            throw std::runtime_error("FwBw rectangle too wide for CTA kernel");
        }
        const long long Cp = (long long)jb.nChunks * 32 * jb.K;
#if LOLCUDA_IDX32_GUARD  // fwbwPass: 32-bit scratch indices with LOL_A100_TUNING (see ScratchSizes)
        if ((long long)jb.rows * Cp >= (1LL << 31)) {
            throw std::runtime_error("FwBw rectangle too large for 32-bit scratch indices of the A100 build");
        }
#endif
        jb.fwdOff = (long long)plan.fwdElems;
        jb.scaleOff = (long long)plan.scaleElems;
        jb.bndOff = (long long)plan.bndElems;
        plan.fwdElems += (size_t)jb.rows * Cp;
        plan.scaleElems += (size_t)jb.rows * (Cp / jb.K);
        plan.bndElems += (size_t)jb.rows * std::max(jb.nChunks - 1, 0);
        if (jb.nChunks >= largeChunkThreshold) plan.largeJobs.push_back((int)n);
        else plan.smallJobs.push_back((int)n);
    }
    // largest first (LPT) for the CTA kernel
    std::sort(plan.largeJobs.begin(), plan.largeJobs.end(), [&](int a, int b) {
        return (long long)jobs[a].rows * jobs[a].cols > (long long)jobs[b].rows * jobs[b].cols;
    });
    std::sort(plan.smallJobs.begin(), plan.smallJobs.end(), [&](int a, int b) {
        return (long long)jobs[a].rows * jobs[a].cols > (long long)jobs[b].rows * jobs[b].cols;
    });
    return plan;
}

void allocFwBwBuffers(const FwBwPlan& plan, const std::vector<FwBwJob>& jobs, FwBwDeviceBuffers& buf) {
    CUDA_CHECK(cudaMalloc(&buf.fwd, std::max<size_t>(plan.fwdElems, 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.fwdScale, std::max<size_t>(plan.scaleElems, 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&buf.bnd, std::max<size_t>(plan.bndElems, 1) * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&buf.jobs, std::max<size_t>(jobs.size(), 1) * sizeof(FwBwJob)));
    CUDA_CHECK(cudaMalloc(&buf.smallIdx, std::max<size_t>(plan.smallJobs.size(), 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&buf.largeIdx, std::max<size_t>(plan.largeJobs.size(), 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(buf.jobs, jobs.data(), jobs.size() * sizeof(FwBwJob), cudaMemcpyHostToDevice));
    if (!plan.smallJobs.empty())
        CUDA_CHECK(cudaMemcpy(buf.smallIdx, plan.smallJobs.data(), plan.smallJobs.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (!plan.largeJobs.empty())
        CUDA_CHECK(cudaMemcpy(buf.largeIdx, plan.largeJobs.data(), plan.largeJobs.size() * sizeof(int), cudaMemcpyHostToDevice));
}

void freeFwBwBuffers(FwBwDeviceBuffers& buf) {
    cudaFree(buf.fwd); cudaFree(buf.fwdScale); cudaFree(buf.bnd);
    cudaFree(buf.jobs); cudaFree(buf.smallIdx); cudaFree(buf.largeIdx);
    buf = FwBwDeviceBuffers{};
}

void runFwBw(const FwBwPlan& plan, int nJobs, const FwBwDeviceBuffers& buf,
             const float* dS, float* dP, float* dMaxP, float* dLogZ, int ctaWarps, void* streamPtr) {
    (void)nJobs;
    cudaStream_t stream = static_cast<cudaStream_t>(streamPtr);
    int dev = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    float4* bnd = static_cast<float4*>(buf.bnd);
    if (!plan.smallJobs.empty()) {
        const int threads = 128;
        const int n = (int)plan.smallJobs.size();
        const int blocks = std::min((n + threads / 32 - 1) / (threads / 32), sms * 16);
        fwbwWarpKernel<<<blocks, threads, 0, stream>>>(buf.jobs, buf.smallIdx, n, dS, dP, buf.fwd,
                                                       buf.fwdScale, bnd, dMaxP, dLogZ);
        CUDA_CHECK(cudaGetLastError());
    }
    if (!plan.largeJobs.empty()) {
        ctaWarps = std::max(1, std::min(ctaWarps, kMaxWarpsCta));
        const int n = (int)plan.largeJobs.size();
        const int blocks = std::min(n, sms * 8);
        fwbwCtaKernel<<<blocks, ctaWarps * 32, 0, stream>>>(buf.jobs, buf.largeIdx, n, dS, dP, buf.fwd,
                                                            buf.fwdScale, bnd, dMaxP, dLogZ);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace lolcuda
