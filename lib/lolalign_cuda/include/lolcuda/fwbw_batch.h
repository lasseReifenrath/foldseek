// Host API: batched forward-backward over many independent dense score rectangles.
// This is the M1 building block (standalone FwBw); later kernels call the device
// functions in fwbw_device.cuh directly with on-the-fly score functors.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lolcuda {

struct FwBwJob {
    // problem
    int rows = 0, cols = 0;
    float go = 0, ge = 0, T = 1;   // CPU convention: go/ge negative, not divided by T
    long long sOff = 0;            // offset of S[0][0] in the score buffer
    int ldS = 0;                   // row stride of S
    long long pOff = -1;           // offset of P[0][0] in the posterior buffer (-1: don't write)
    int ldP = 0;
    // layout (filled by planFwBw)
    int K = 0, nChunks = 0;
    long long fwdOff = 0, scaleOff = 0, bndOff = 0;
};

struct FwBwPlan {
    size_t fwdElems = 0, scaleElems = 0, bndElems = 0;  // scratch sizes (floats, ints, float4s)
    std::vector<int> smallJobs;  // processed one warp per job
    std::vector<int> largeJobs;  // processed one CTA (pipelined warps) per job
};

// Fills layout/scratch offsets and splits jobs into size classes.
// Jobs with nChunks >= largeChunkThreshold go to the pipelined CTA kernel, the rest run one
// warp per job. largeChunkThreshold < 0 selects automatically: the CTA kernel only pays off
// when there are too few jobs to fill the GPU with one warp each.
// maxK (1..8) bounds the columns per lane (see chooseLayout in fwbw_device.cuh).
FwBwPlan planFwBw(std::vector<FwBwJob>& jobs, int largeChunkThreshold = -1, int maxK = 8);

struct FwBwDeviceBuffers {
    float* fwd = nullptr;
    int* fwdScale = nullptr;
    void* bnd = nullptr;          // float4
    int* smallIdx = nullptr;
    int* largeIdx = nullptr;
    FwBwJob* jobs = nullptr;
};

// Runs all jobs. dS / dP: device score / posterior buffers; dMaxP / dLogZ: per job outputs.
// Buffers must be allocated by the caller according to the plan (see allocFwBwBuffers).
void runFwBw(const FwBwPlan& plan, int nJobs, const FwBwDeviceBuffers& buf,
             const float* dS, float* dP, float* dMaxP, float* dLogZ,
             int ctaWarps = 8, void* stream = nullptr);

void allocFwBwBuffers(const FwBwPlan& plan, const std::vector<FwBwJob>& jobs, FwBwDeviceBuffers& buf);
void freeFwBwBuffers(FwBwDeviceBuffers& buf);

}  // namespace lolcuda
