// Metal (Apple GPU) backend of GPU LoL-align: the megakernel of lolalign_gpu.h ported to Metal
// (src/metal/). Same tables, structures, pairs and raw results as the CUDA backend; fast modes only
// (LolGpuParams::FwBwMode::Fast, with turbo / pre-score), megakernel pipeline, no trace.
#pragma once

#include "lolcuda/lolalign_gpu.h"

#include <memory>
#include <string>
#include <vector>

namespace lolcuda {

class LolAlignMetal {
public:
    LolAlignMetal(const LolTables& tables, const LolGpuParams& params);
    ~LolAlignMetal();
    LolAlignMetal(const LolAlignMetal&) = delete;
    LolAlignMetal& operator=(const LolAlignMetal&) = delete;

    void setStructures(const LolStructures& queries, const LolStructures& targets);
    std::vector<LolGpuRaw> align(const std::vector<LolGpuPair>& pairs);
    // align() in stages, like LolAlignGpu: prepare() is host work only; launch() commits the command
    // buffer; finish() waits (lastKernelMs() is then that batch's GPU time); results() assembles the
    // outputs. Up to two batches may be in flight (launch the next before finishing the current).
    struct Pending;
    std::shared_ptr<Pending> prepare(const std::vector<LolGpuPair>& pairs);
    void launch(const std::shared_ptr<Pending>& pending);
    void finish(const std::shared_ptr<Pending>& pending);
    std::vector<LolGpuRaw> results(const Pending& pending, size_t nPairs) const;
    double lastKernelMs() const { return lastMs_; }
    std::string deviceName() const;
    // GPU time per command buffer (default 200 ms, LOLMETAL_CB_MS): shorter keeps the desktop responsive,
    // longer is faster (~7% at 2 s) for unattended runs
    void setCommandBufferMs(int ms);

    struct Impl;

private:
    Impl* impl_;
    double lastMs_ = 0;
};

}  // namespace lolcuda
