// Double-precision forward-backward used as an arbiter between the CPU (float, SIMD)
// and GPU implementations. Same model and the same exp saturation rule as mmseqs
// (exp(x) = inf for x >= 87.3, 0 for x <= -87.3), computed in log space.
#pragma once

#include <cmath>
#include <limits>
#include <vector>

namespace lolcuda_test {

struct ExactFwBw {
    std::vector<double> P;  // R x C
    double maxP = 0;
    double logZ = 0;
    bool finite = true;
};

namespace detail {
constexpr double kNegInf = -std::numeric_limits<double>::infinity();

inline double logAdd(double a, double b) {
    if (a == kNegInf) return b;
    if (b == kNegInf) return a;
    const double m = std::max(a, b);
    if (m == std::numeric_limits<double>::infinity()) return m;
    return m + std::log1p(std::exp(-std::fabs(a - b)));
}

// log of the saturating exp used by mmseqs
inline double logSatExp(double x) {
    if (std::fabs(x) >= 87.3) return x > 0 ? std::numeric_limits<double>::infinity() : kNegInf;
    return x;
}

// Returns log ZM for every cell (row-major) of the local 3-state recurrence on S/T, fully in
// log space (a row-wide scale factor is not enough: two well-separated domains differ by
// e^1000 within one row), traversing rows/cols in reverse when rev is set. The result is
// indexed in original coordinates.
inline std::vector<double> logZm(const float* S, int R, int C, double go, double ge, double T, bool rev,
                                 bool& finite) {
    const double lgo = go / T, lge = ge / T;
    std::vector<double> out((size_t)R * C);
    std::vector<double> pM(C + 1, kNegInf), pE(C + 1, kNegInf), pF(C + 1, kNegInf);
    std::vector<double> M(C + 1, kNegInf), E(C + 1, kNegInf), F(C + 1, kNegInf);
    for (int il = 0; il < R; ++il) {
        const int i = rev ? R - 1 - il : il;
        for (int jl = 1; jl <= C; ++jl) {
            const int j = rev ? C - jl : jl - 1;
            const double ls = logSatExp((double)S[(size_t)i * C + j] / T);
            const double d = logAdd(logAdd(pM[jl - 1], pE[jl - 1]), logAdd(pF[jl - 1], 0.0));
            M[jl] = d + ls;
            E[jl] = logAdd(M[jl - 1] + lgo, E[jl - 1] + lge);
            F[jl] = logAdd(pM[jl] + lgo, pF[jl] + lge);
            if (std::isnan(M[jl]) || M[jl] == std::numeric_limits<double>::infinity()) finite = false;
            out[(size_t)i * C + j] = M[jl];
        }
        std::swap(pM, M); std::swap(pE, E); std::swap(pF, F);
    }
    return out;
}
}  // namespace detail

inline ExactFwBw exactFwBw(const float* S, int R, int C, double go, double ge, double T) {
    ExactFwBw r;
    bool finite = true;
    std::vector<double> lf = detail::logZm(S, R, C, go, ge, T, false, finite);
    std::vector<double> lb = detail::logZm(S, R, C, go, ge, T, true, finite);
    double mx = detail::kNegInf;
    for (double v : lf) mx = std::max(mx, v);
    double sum = 0.0;
    for (double v : lf) sum += std::exp(v - mx);
    r.logZ = mx + std::log(sum);
    r.P.resize((size_t)R * C);
    for (size_t k = 0; k < r.P.size(); ++k) {
        const double s = detail::logSatExp((double)S[k] / T);
        const double p = (s == detail::kNegInf) ? 0.0 : std::exp(lf[k] + lb[k] - s - r.logZ);
        r.P[k] = p;
        if (p > r.maxP) r.maxP = p;
    }
    r.finite = finite && std::isfinite(r.logZ);
    return r;
}

}  // namespace lolcuda_test
