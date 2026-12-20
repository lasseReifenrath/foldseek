// Synthetic score matrices for FwBw parity tests and benchmarks.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace lolcuda_test {

enum class ScoreKind {
    Uniform,     // i.i.d. uniform noise, mostly negative mean (non-homologous-like)
    Diagonal,    // one planted gapped path of strong matches (homologous-like)
    TwoDomain,   // two planted paths with different offsets and strengths (dynamic range)
    RefineLike,  // LoL-refinement-like: broad positive band, large magnitudes
    Constant,    // all cells equal
    Extreme,     // cells close to the exp() saturation limit
};

const char* kindName(ScoreKind k);

// Row-major R x C matrix of raw (not temperature-scaled) scores.
std::vector<float> makeScores(ScoreKind kind, int R, int C, uint64_t seed);

}  // namespace lolcuda_test
