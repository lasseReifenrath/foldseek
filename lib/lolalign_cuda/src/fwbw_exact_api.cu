#include "lolcuda/cuda_check.h"
#include "lolcuda/fwbw_cpuexact_par.cuh"
#include "lolcuda/fwbw_exact_api.h"

#include <vector>

namespace lolcuda {

cpuexact::Consts cpuexactConsts(float go, float ge, float T);

namespace {

struct Dense {
    const float* S;
    int ld;
    __device__ float operator()(int i, int j) const { return S[(size_t)i * ld + j]; }
};
struct Out {
    float* P;
    int ld;
    __device__ void operator()(int i, int j, float p) const { P[(size_t)i * ld + j] = p; }
};

__global__ void exactKernel(const float* S, float* P, int R, int C, float T, cpuexact::Consts k, int warpMode,
                            float* zm, int ldZm, float* zbuf, float* aux, float* maxP) {
    __shared__ float stage[32];
    Dense d{S, C};
    Out o{P, C};
    float mp;
    if (warpMode) {
        cpuexact::ParScratch scr{zm, ldZm, zbuf, aux, stage};
        mp = cpuexact::runFwbwExactWarp(d, o, R, C, T, k, scr);
    } else {
        mp = 0.0f;
        if (threadIdx.x == 0) {
            const cpuexact::Fusion fu;
            mp = cpuexact::runFwbwExact(d, o, R, C, T, k, fu, cpuexact::Scratch{zm, ldZm, aux});
        }
    }
    if (threadIdx.x == 0) *maxP = mp;
}

}  // namespace

float fwbwExactDense(const float* hS, int R, int C, float go, float ge, float T, ExactMode mode, float* hP) {
    const int ld = ((C + 7) / 8) * 8;
    const int nb = (C + 15) / 16;
    float *dS, *dP, *zm, *zbuf, *aux, *dMax;
    CUDA_CHECK(cudaMalloc(&dS, (size_t)R * C * 4));
    CUDA_CHECK(cudaMalloc(&dP, (size_t)R * C * 4));
    CUDA_CHECK(cudaMalloc(&zm, (size_t)R * ld * 4));
    CUDA_CHECK(cudaMalloc(&zbuf, (size_t)3 * R * nb * 4));
    CUDA_CHECK(cudaMalloc(&aux, (size_t)6 * (R + 2) * 4));
    CUDA_CHECK(cudaMalloc(&dMax, 4));
    CUDA_CHECK(cudaMemcpy(dS, hS, (size_t)R * C * 4, cudaMemcpyHostToDevice));
    // FwBwAligner keeps the gap terms of resetParams(go, ge, T)
    exactKernel<<<1, 32>>>(dS, dP, R, C, T, cpuexactConsts(go, ge, T), mode == ExactMode::Warp ? 1 : 0, zm, ld, zbuf,
                           aux, dMax);
    CUDA_CHECK(cudaGetLastError());
    float mp = 0;
    CUDA_CHECK(cudaMemcpy(hP, dP, (size_t)R * C * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&mp, dMax, 4, cudaMemcpyDeviceToHost));
    cudaFree(dS); cudaFree(dP); cudaFree(zm); cudaFree(zbuf); cudaFree(aux); cudaFree(dMax);
    return mp;
}

}  // namespace lolcuda
