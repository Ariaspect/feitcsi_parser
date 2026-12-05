// A comparator of the median networks on a block of lanes, with the target's min / max instructions (the compilers
// do not turn `b < a ? b : a` on vectors into them: they differ for NaN and signed zeros, which the networks never
// see -- a block holding a NaN takes the scalar path, and the values are magnitudes ratios >= +0).
#pragma once

#include <algorithm>

#if defined(__AVX512F__) || defined(__AVX__) || defined(__SSE2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace csi {

// (a[l], b[l]) = (min, max) for l < 8 doubles
inline void compare_swap8(double* a, double* b) {
#if defined(__AVX512F__) && (defined(__EVEX512__) || !defined(__clang__))
    const __m512d x = _mm512_loadu_pd(a), y = _mm512_loadu_pd(b);
    _mm512_storeu_pd(a, _mm512_min_pd(y, x));
    _mm512_storeu_pd(b, _mm512_max_pd(y, x));
#elif defined(__AVX__)
    for (int k = 0; k < 8; k += 4) {
        const __m256d x = _mm256_loadu_pd(a + k), y = _mm256_loadu_pd(b + k);
        _mm256_storeu_pd(a + k, _mm256_min_pd(y, x));
        _mm256_storeu_pd(b + k, _mm256_max_pd(y, x));
    }
#elif defined(__SSE2__)
    for (int k = 0; k < 8; k += 2) {
        const __m128d x = _mm_loadu_pd(a + k), y = _mm_loadu_pd(b + k);
        _mm_storeu_pd(a + k, _mm_min_pd(y, x));
        _mm_storeu_pd(b + k, _mm_max_pd(y, x));
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    for (int k = 0; k < 8; k += 2) {
        const float64x2_t x = vld1q_f64(a + k), y = vld1q_f64(b + k);
        vst1q_f64(a + k, vminq_f64(y, x));
        vst1q_f64(b + k, vmaxq_f64(y, x));
    }
#else
    for (int l = 0; l < 8; l++) {
        const double x = a[l], y = b[l];
        a[l] = y < x ? y : x;
        b[l] = y < x ? x : y;
    }
#endif
}

}  // namespace csi
