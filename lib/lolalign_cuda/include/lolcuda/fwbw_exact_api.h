// Host entry point for the bit-exact forward-backward emulations (tests / debugging).
#pragma once

namespace lolcuda {

enum class ExactMode { Serial, Warp };

// Runs FwBwAligner-identical forward-backward on the GPU for one dense R x C score matrix
// (row-major, raw scores). Writes P (R x C) and returns maxP. go/ge/T as passed to resetParams.
float fwbwExactDense(const float* hS, int R, int C, float go, float ge, float T, ExactMode mode, float* hP);

}  // namespace lolcuda
