// Bit-exact ports of glibc's expf / logf (sysdeps/ieee754/flt-32/e_expf.c, e_logf.c, glibc >= 2.28,
// x86_64 FMA ifunc variant) for use in device code. The CPU reference resolves the scalar exp/log
// calls of Fwbw.cpp to these functions, so the parity mode needs the identical rounding.
// Tables (__exp2f_data, __logf_data) extracted from libm.so.6 of glibc 2.39; verified against the
// host libm over all 2^32 inputs by tests/test_glibc_mathf.cpp.
#pragma once

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define GM_HD __host__ __device__ __forceinline__
#else
#define GM_HD inline
#endif

namespace lolcuda {
namespace glibcmath {

#ifdef __CUDA_ARCH__
GM_HD double dfma(double a, double b, double c) { return ::fma(a, b, c); }
GM_HD double dmul(double a, double b) { return __dmul_rn(a, b); }
GM_HD double dadd(double a, double b) { return __dadd_rn(a, b); }
GM_HD double dsub(double a, double b) { return __dsub_rn(a, b); }
GM_HD uint64_t d2u(double d) { return (uint64_t)__double_as_longlong(d); }
GM_HD double u2d(uint64_t u) { return __longlong_as_double((long long)u); }
GM_HD uint32_t fbits(float f) { return __float_as_uint(f); }
GM_HD float bitsf(uint32_t u) { return __uint_as_float(u); }
#define GM_TABLE __constant__
#else
// host: compile with -ffp-contract=off (the FMAs below are explicit)
GM_HD double dfma(double a, double b, double c) { return __builtin_fma(a, b, c); }
GM_HD double dmul(double a, double b) { return a * b; }
GM_HD double dadd(double a, double b) { return a + b; }
GM_HD double dsub(double a, double b) { return a - b; }
GM_HD uint64_t d2u(double d) { uint64_t u; std::memcpy(&u, &d, 8); return u; }
GM_HD double u2d(uint64_t u) { double d; std::memcpy(&d, &u, 8); return d; }
GM_HD uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
GM_HD float bitsf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
#define GM_TABLE static const
#endif

GM_TABLE uint64_t kExp2fTab[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull};
// invc, logc pairs
GM_TABLE double kLogfTab[32] = {
    0x1.661ec79f8f3bep+0, -0x1.57bf7808caadep-2, 0x1.571ed4aaf883dp+0, -0x1.2bef0a7c06ddbp-2,
    0x1.49539f0f010b0p+0, -0x1.01eae7f513a67p-2, 0x1.3c995b0b80385p+0, -0x1.b31d8a68224e9p-3,
    0x1.30d190c8864a5p+0, -0x1.6574f0ac07758p-3, 0x1.25e227b0b8ea0p+0, -0x1.1aa2bc79c8100p-3,
    0x1.1bb4a4a1a343fp+0, -0x1.a4e76ce8c0e5ep-4, 0x1.12358f08ae5bap+0, -0x1.1973c5a611cccp-4,
    0x1.0953f419900a7p+0, -0x1.252f438e10c1ep-5, 0x1.0000000000000p+0, 0x0.0p+0,
    0x1.e608cfd9a47acp-1, 0x1.aa5aa5df25984p-5, 0x1.ca4b31f026aa0p-1, 0x1.c5e53aa362eb4p-4,
    0x1.b2036576afce6p-1, 0x1.526e57720db08p-3, 0x1.9c2d163a1aa2dp-1, 0x1.bc2860d224770p-3,
    0x1.886e6037841edp-1, 0x1.1058bc8a07ee1p-2, 0x1.767dcf5534862p-1, 0x1.4043057b6ee09p-2};

template <bool FMA = true>
GM_HD float expf(float x) {
    const double InvLn2N = 0x1.71547652b82fep+5, SHIFT = 0x1.8p+52;
    const double C0 = 0x1.c6af84b912394p-20, C1 = 0x1.ebfce50fac4f3p-13, C2 = 0x1.62e42ff0c52d6p-6;
    // the two inputs where libm's result differs from the table algorithm (hard rounding cases)
    if (fbits(x) == 0x4202422fu) return 0x1.f93e38p+46f;
    if (fbits(x) == 0xc27c65d9u) return 0x1.f45326p-92f;
    const double xd = (double)x;
    const uint32_t abstop = (fbits(x) >> 20) & 0x7ff;
    if (abstop >= (fbits(88.0f) >> 20)) {
        if (fbits(x) == fbits(-__builtin_inff())) return 0.0f;
        if (abstop >= (fbits(__builtin_inff()) >> 20)) return x + x;
        if (x > 0x1.62e42ep6f) return __builtin_inff();
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    double z = dmul(InvLn2N, xd);
    double kd = dadd(z, SHIFT);
    const uint64_t ki = d2u(kd);
    kd = dsub(kd, SHIFT);
    const double r = dsub(z, kd);
    uint64_t t = kExp2fTab[ki % 32];
    t += ki << (52 - 5);
    const double s = u2d(t);
    double y;
    if (FMA) {
        z = dfma(C0, r, C1);
        const double r2 = dmul(r, r);
        y = dfma(C2, r, 1.0);
        y = dfma(z, r2, y);
    } else {
        z = dadd(dmul(C0, r), C1);
        const double r2 = dmul(r, r);
        y = dadd(dmul(C2, r), 1.0);
        y = dadd(dmul(z, r2), y);
    }
    y = dmul(y, s);
    return (float)y;
}

template <bool FMA = true>
GM_HD float logf(float x) {
    const double Ln2 = 0x1.62e42fefa39efp-1;
    const double A0 = -0x1.00ea348b88334p-2, A1 = 0x1.5575b0be00b6ap-2, A2 = -0x1.ffffef20a4123p-2;
    const uint32_t OFF = 0x3f330000;
    uint32_t ix = fbits(x);
    if (ix == 0x3f800000) return 0.0f;
    if (ix - 0x00800000u >= 0x7f800000u - 0x00800000u) {
        if (ix * 2 == 0) return -__builtin_inff();
        if (ix == 0x7f800000) return x;
        if ((ix & 0x80000000u) || ix * 2 >= 0xff000000u) return (x - x) / (x - x);
        ix = fbits(x * 0x1p23f);
        ix -= 23u << 23;
    }
    const uint32_t tmp = ix - OFF;
    const int i = (int)((tmp >> (23 - 4)) % 16);
    const int k = (int32_t)tmp >> 23;
    const uint32_t iz = ix - (tmp & (0x1ffu << 23));
    const double invc = kLogfTab[2 * i], logc = kLogfTab[2 * i + 1];
    const double z = (double)bitsf(iz);
    double r, y0, y;
    const double kdd = (double)k;
    if (FMA) {
        r = dfma(z, invc, -1.0);
        y0 = dfma(kdd, Ln2, logc);
        const double r2 = dmul(r, r);
        y = dfma(A1, r, A2);
        y = dfma(A0, r2, y);
        y = dfma(y, r2, dadd(y0, r));
    } else {
        r = dsub(dmul(z, invc), 1.0);
        y0 = dadd(logc, dmul(kdd, Ln2));
        const double r2 = dmul(r, r);
        y = dadd(dmul(A1, r), A2);
        y = dadd(dmul(A0, r2), y);
        y = dadd(dmul(y, r2), dadd(y0, r));
    }
    return (float)y;
}

}  // namespace glibcmath
}  // namespace lolcuda
