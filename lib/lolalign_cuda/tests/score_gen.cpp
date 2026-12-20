#include "score_gen.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace lolcuda_test {

const char* kindName(ScoreKind k) {
    switch (k) {
        case ScoreKind::Uniform: return "uniform";
        case ScoreKind::Diagonal: return "diagonal";
        case ScoreKind::TwoDomain: return "twodomain";
        case ScoreKind::RefineLike: return "refine";
        case ScoreKind::Constant: return "constant";
        case ScoreKind::Extreme: return "extreme";
    }
    return "?";
}

namespace {

// Plants a gapped path starting at (i0, j0) with per-cell bonus drawn from [lo, hi].
void plantPath(std::vector<float>& S, int R, int C, int i0, int j0, int len, float lo, float hi,
               std::mt19937_64& rng) {
    std::uniform_real_distribution<float> bonus(lo, hi);
    std::uniform_int_distribution<int> gapDice(0, 29);
    int i = i0, j = j0;
    for (int n = 0; n < len && i < R && j < C; ++n) {
        S[(size_t)i * C + j] += bonus(rng);
        const int g = gapDice(rng);
        if (g == 0) i += 2;          // occasional deletion
        else if (g == 1) j += 2;     // occasional insertion
        ++i; ++j;
    }
}

}  // namespace

std::vector<float> makeScores(ScoreKind kind, int R, int C, uint64_t seed) {
    std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ull + 12345);
    std::vector<float> S((size_t)R * C, 0.0f);
    switch (kind) {
        case ScoreKind::Uniform: {
            // roughly the range of S0 = 1.4*BLOSUM + 2.1*3Di
            std::uniform_real_distribution<float> u(-20.0f, 12.0f);
            for (auto& v : S) v = u(rng);
            break;
        }
        case ScoreKind::Diagonal: {
            std::normal_distribution<float> n(-4.0f, 5.0f);
            for (auto& v : S) v = n(rng);
            const int off = std::uniform_int_distribution<int>(0, std::max(0, C / 4))(rng);
            plantPath(S, R, C, 0, off, std::min(R, C), 8.0f, 25.0f, rng);
            break;
        }
        case ScoreKind::TwoDomain: {
            std::normal_distribution<float> n(-5.0f, 4.0f);
            for (auto& v : S) v = n(rng);
            // domain 1: rows [0, R/2) near the right side, very strong
            plantPath(S, R, C, 0, C / 2, R / 2, 20.0f, 35.0f, rng);
            // domain 2: rows [R/2, R) starting at the left, weaker
            plantPath(S, R, C, R / 2, 0, R - R / 2, 10.0f, 30.0f, rng);
            break;
        }
        case ScoreKind::RefineLike: {
            // LoL-matrix-like: sum of anchor contributions, large positive band + negative background
            std::normal_distribution<float> n(-8.0f, 6.0f);
            const float slope = (float)C / std::max(R, 1);
            for (int i = 0; i < R; ++i) {
                for (int j = 0; j < C; ++j) {
                    const float d = std::fabs(j - slope * i);
                    float v = n(rng);
                    v += 60.0f * std::exp(-d * d / 18.0f);
                    S[(size_t)i * C + j] = v;
                }
            }
            break;
        }
        case ScoreKind::Constant: {
            std::fill(S.begin(), S.end(), 1.0f);
            break;
        }
        case ScoreKind::Extreme: {
            // exp(S/T) close to (but below) float overflow for T=2: S/T up to ~80
            std::uniform_real_distribution<float> u(-170.0f, 160.0f);
            for (auto& v : S) v = u(rng);
            break;
        }
    }
    return S;
}

}  // namespace lolcuda_test
