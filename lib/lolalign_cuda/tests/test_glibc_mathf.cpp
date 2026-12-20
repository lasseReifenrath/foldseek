// Exhaustive check: lolcuda::glibcmath::expf/logf == host libm expf/logf for all 2^32 inputs.
#include "lolcuda/glibc_mathf.h"

#include <cmath>
#include <cstdio>
#include <cstring>

int main() {
    long long be[2] = {0, 0}, bl[2] = {0, 0};
#pragma omp parallel for reduction(+ : be[:2], bl[:2])
    for (long long u = 0; u < (1ll << 32); ++u) {
        const uint32_t b = (uint32_t)u;
        float x;
        std::memcpy(&x, &b, 4);
        const float e = ::expf(x), l = ::logf(x);
        float v[4] = {lolcuda::glibcmath::expf<true>(x), lolcuda::glibcmath::expf<false>(x),
                      lolcuda::glibcmath::logf<true>(x), lolcuda::glibcmath::logf<false>(x)};
        for (int k = 0; k < 2; ++k) {
            if (std::memcmp(&v[k], &e, 4) && !(std::isnan(v[k]) && std::isnan(e))) be[k]++;
            if (std::memcmp(&v[2 + k], &l, 4) && !(std::isnan(v[2 + k]) && std::isnan(l))) bl[k]++;
        }
    }
    std::printf("expf mismatches: fma %lld, no-fma %lld | logf mismatches: fma %lld, no-fma %lld (of 2^32)\n",
                be[0], be[1], bl[0], bl[1]);
    return (be[0] == 0 && bl[0] == 0) ? 0 : 1;
}
