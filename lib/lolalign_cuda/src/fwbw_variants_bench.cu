// Microbenchmark / cross-check of the forward-backward variants on dense score matrices:
// variant 0 = row-synchronous warp scan (fwbw_device.cuh), 1 = systolic groups (fwbw_systolic.cuh).
#include "lolcuda/cuda_check.h"
#include "lolcuda/fwbw_systolic.cuh"
#include "lolcuda/fwbw_variants_bench.h"

#include <cstdlib>
#include <vector>

namespace lolcuda {

namespace {

struct DenseS {
    const float* S;
    int ld;
    __device__ __forceinline__ float operator()(int i, int j) const { return S[(size_t)i * ld + j]; }
};
struct DenseP {
    float* P;
    int ld;
    __device__ __forceinline__ void operator()(int i, int j, float p) const {
        if (P) P[(size_t)i * ld + j] = p;
    }
};

// one warp per job (variant 0)
__global__ void kWarp(const float* S, float* P, int R, int C, int nJobs, int K, int nCh, FwBwConsts kc, float* fwd,
                      int* fsc, float4* bnd, size_t fwdStride, size_t bndStride, float* maxP, int writeP) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= nJobs) return;
    DenseS sc{S + (size_t)(w % 8) * R * C, C};
    DenseP sk{writeP ? P + (size_t)w * R * C : nullptr, C};
    FwBwScratch scr{fwd + w * fwdStride, fsc + w * fwdStride, bnd + w * bndStride};
    float mp = 0, lz = 0;
    switch (K) {
        case 1: fwbwWarp<1>(sc, sk, R, C, nCh, kc, scr, mp, lz); break;
        case 2: fwbwWarp<2>(sc, sk, R, C, nCh, kc, scr, mp, lz); break;
        case 3: fwbwWarp<3>(sc, sk, R, C, nCh, kc, scr, mp, lz); break;
        case 4: fwbwWarp<4>(sc, sk, R, C, nCh, kc, scr, mp, lz); break;
        case 5: fwbwWarp<5>(sc, sk, R, C, nCh, kc, scr, mp, lz); break;
        case 6: fwbwWarp<6>(sc, sk, R, C, nCh, kc, scr, mp, lz); break;
        case 7: fwbwWarp<7>(sc, sk, R, C, nCh, kc, scr, mp, lz); break;
        default: fwbwWarp<8>(sc, sk, R, C, nCh, kc, scr, mp, lz); break;
    }
    if ((threadIdx.x & 31) == 0) maxP[w] = mp;
}

// one warp per job, one scale per row (variant 2), falls back to variant 0 on kFlagPrecision etc.
__global__ void kWarpU(const float* S, float* P, int R, int C, int nJobs, int K, FwBwConsts kc, float* fwd, int* fsc,
                       float4* bnd, size_t fwdStride, size_t bndStride, float* maxP, int writeP, int* fallbacks) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= nJobs) return;
    DenseS sc{S + (size_t)(w % 8) * R * C, C};
    DenseP sk{writeP ? P + (size_t)w * R * C : nullptr, C};
    float mp = 0, lz = 0;
    unsigned fl = 0;
    const bool ge0 = kc.log2Ge == 0.0f;
#define UCASE(KK) (ge0 ? fwbwWarpU<KK, true>(sc, sk, R, C, kc, fwd + w * fwdStride, fsc + w * fwdStride, mp, lz, &fl) \
                       : fwbwWarpU<KK, false>(sc, sk, R, C, kc, fwd + w * fwdStride, fsc + w * fwdStride, mp, lz, &fl))
    switch (K) {
        case 1: UCASE(1); break;
        case 2: UCASE(2); break;
        case 3: UCASE(3); break;
        case 4: UCASE(4); break;
        case 5: UCASE(5); break;
        case 6: UCASE(6); break;
        case 7: UCASE(7); break;
        default: UCASE(8); break;
    }
#undef UCASE
    if (fl) {
        if ((threadIdx.x & 31) == 0) atomicAdd(fallbacks, 1);
        FwBwScratch scr{fwd + w * fwdStride, fsc + w * fwdStride, bnd + w * bndStride};
        int K0, nCh0;
        chooseLayout(C, kMaxK, K0, nCh0);
        switch (K0) {
            case 1: fwbwWarp<1>(sc, sk, R, C, nCh0, kc, scr, mp, lz); break;
            case 2: fwbwWarp<2>(sc, sk, R, C, nCh0, kc, scr, mp, lz); break;
            case 3: fwbwWarp<3>(sc, sk, R, C, nCh0, kc, scr, mp, lz); break;
            case 4: fwbwWarp<4>(sc, sk, R, C, nCh0, kc, scr, mp, lz); break;
            default: fwbwWarp<8>(sc, sk, R, C, nCh0, kc, scr, mp, lz); break;
        }
    }
    if ((threadIdx.x & 31) == 0) maxP[w] = mp;
}

// 32/G groups per warp, one job per group (variant 1)
__global__ void kSys(const float* S, float* P, int R, int C, int nJobs, int G, int K, int nCh, FwBwConsts kc,
                     float* fwd, int* fsc, float4* bnd, int ld, size_t fwdStride, size_t bndStride, float* maxP,
                     int writeP) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int g = lane / G, gl = lane % G;
    const int job = warp * (32 / G) + g;
    if (job >= nJobs) return;  // whole groups exit together
    const unsigned gmask = (G == 32) ? 0xffffffffu : (((1u << G) - 1u) << (g * G));
    DenseS sc{S + (size_t)(job % 8) * R * C, C};
    DenseP sk{writeP ? P + (size_t)job * R * C : nullptr, C};
    SysScratch scr{fwd + job * fwdStride, fsc + job * fwdStride, ld, bnd + job * bndStride, R};
    unsigned fl = 0;
    const float mp = fwbwGroupDispatch(sc, sk, R, C, G, K, gl, gmask, nCh, kc, scr, fl);
    if (gl == 0) maxP[job] = mp;
}

}  // namespace

FwBwVariantResult benchFwbwVariant(const float* hS8, int R, int C, int nJobs, int variant, float go, float ge, float T,
                                   bool writeP) {
    float *dS, *dP = nullptr, *fwd, *dMax;
    int* fsc;
    float4* bnd;
    CUDA_CHECK(cudaMalloc(&dS, (size_t)8 * R * C * 4));
    CUDA_CHECK(cudaMemcpy(dS, hS8, (size_t)8 * R * C * 4, cudaMemcpyHostToDevice));
    if (writeP) CUDA_CHECK(cudaMalloc(&dP, (size_t)nJobs * R * C * 4));
    const FwBwConsts kc = makeConsts(go, ge, T);
    int K, nCh, G = 32;
    if (variant == 0 || variant == 2) chooseLayout(C, kMaxK, K, nCh);
    else chooseSysLayout(C, G, K, nCh);
    if (variant == 2 && getenv("U_K")) K = atoi(getenv("U_K"));
    if (variant == 2 && nCh > 1) variant = 0;  // single chunk only
    if (variant == 1 && getenv("SYS_G")) {  // override for layout experiments
        G = atoi(getenv("SYS_G"));
        K = getenv("SYS_K") ? atoi(getenv("SYS_K")) : kMaxK;
        nCh = (C + G * K - 1) / (G * K);
    }
    const int ld = nCh * G * K;
    const size_t fwdStride = variant != 1 ? (size_t)R * ld : sysFwdElems(R, G, K, nCh);
    int* dFallbacks;
    CUDA_CHECK(cudaMalloc(&dFallbacks, sizeof(int)));
    CUDA_CHECK(cudaMemset(dFallbacks, 0, sizeof(int)));
    const size_t bndStride = (size_t)R * (nCh > 1 ? nCh - 1 : 1);
    CUDA_CHECK(cudaMalloc(&fwd, fwdStride * nJobs * 4));
    CUDA_CHECK(cudaMalloc(&fsc, fwdStride * nJobs * 4));
    CUDA_CHECK(cudaMalloc(&bnd, bndStride * nJobs * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&dMax, nJobs * 4));
    auto launch = [&]() {
        if (variant == 2) {
            const int blocks = (nJobs * 32 + 127) / 128;
            kWarpU<<<blocks, 128>>>(dS, dP, R, C, nJobs, K, kc, fwd, fsc, bnd, fwdStride, bndStride, dMax,
                                    writeP ? 1 : 0, dFallbacks);
        } else if (variant == 0) {
            const int blocks = (nJobs * 32 + 127) / 128;
            kWarp<<<blocks, 128>>>(dS, dP, R, C, nJobs, K, nCh, kc, fwd, fsc, bnd, fwdStride, bndStride, dMax,
                                   writeP ? 1 : 0);
        } else {
            const int perWarp = 32 / G;
            const int warps = (nJobs + perWarp - 1) / perWarp;
            const int blocks = (warps * 32 + 127) / 128;
            kSys<<<blocks, 128>>>(dS, dP, R, C, nJobs, G, K, nCh, kc, fwd, fsc, bnd, ld, fwdStride, bndStride, dMax,
                                  writeP ? 1 : 0);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    const int reps = 3;
    for (int r = 0; r < reps; ++r) launch();
    cudaEventRecord(e1);
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    FwBwVariantResult res;
    res.ms = ms / reps;
    res.G = G; res.K = K; res.nChunks = nCh;
    CUDA_CHECK(cudaMemcpy(&res.fallbacks, dFallbacks, sizeof(int), cudaMemcpyDeviceToHost));
    res.fallbacks /= 4;  // launch() ran 1 + 3 times
    cudaFree(dFallbacks);
    res.maxP.resize(nJobs);
    CUDA_CHECK(cudaMemcpy(res.maxP.data(), dMax, nJobs * 4, cudaMemcpyDeviceToHost));
    if (writeP) {
        res.P.resize((size_t)R * C * std::min(nJobs, 8));
        CUDA_CHECK(cudaMemcpy(res.P.data(), dP, res.P.size() * 4, cudaMemcpyDeviceToHost));
    }
    cudaFree(dS); if (dP) cudaFree(dP); cudaFree(fwd); cudaFree(fsc); cudaFree(bnd); cudaFree(dMax);
    return res;
}

}  // namespace lolcuda
