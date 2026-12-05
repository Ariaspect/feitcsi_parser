// Complex FFT for power-of-two lengths (every transform the series needs is one: the 4x-padded delay transform
// n_bins * 4, FarSense's autocorrelation 2^k >= 2 x window, the chirp-z convolution 2^k). Unnormalised in both
// directions (the caller scales an inverse by 1 / n, as numpy does).
//
// Radix-2 decimation in time. The batched form runs B transforms at once, interleaved: element k is the block
// [re of the B transforms, im of the B transforms] at z[k * 2B], so every butterfly is a B-wide vector operation. It
// takes two stages per pass over the data (the same butterflies in the same order, so the result is identical to one
// stage per pass), and skips the leading stages that only copy when the input is zero-padded to a power-of-two multiple
// of its length (the IFFT of a 256-bin frame padded to 1024 starts at its third stage).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace csi {

class FFT {
public:
    explicit FFT(size_t n);
    size_t size() const { return n_; }
    void forward(double* re, double* im) const { run(re, im, false); }   // X_k = sum x_j e^{-2 pi i jk / n}
    void inverse(double* re, double* im) const { run(re, im, true); }    // x_j = sum X_k e^{+2 pi i jk / n}

    // B interleaved transforms of inputs zero beyond their first `used` elements (whatever the buffer holds there),
    // which lets the leading copy-only stages go.
    template <int B> void forward_batch(double* z, size_t used) const { run_batch<B>(z, false, used); }
    template <int B> void inverse_batch(double* z, size_t used) const { run_batch<B>(z, true, used); }

    // The plan for n, built once per thread.
    static const FFT& plan(size_t n);

private:
    void run(double* re, double* im, bool inv) const;
    template <int B> void run_batch(double* z, bool inv, size_t used) const;
    size_t n_;
    int log2n_;
    std::vector<uint32_t> rev_;
    std::vector<double> wr_, wi_;   // e^{-2 pi i k / n}, k < n / 2
};

// cos and sin of 2 pi j / N for j < N, built once per thread and N (phase tables indexed by (k m) mod N).
struct PhaseLUT {
    std::vector<double> c, s;
    explicit PhaseLUT(size_t N);
    static const PhaseLUT& get(size_t N);
};

namespace detail {

// x1 *= w; (x0, x1) = (x0 + x1, x0 - x1) on B lanes (blocks of [re B][im B])
template <int B>
inline void butterfly(double* __restrict x0, double* __restrict x1, double wr, double wi) {
    double* __restrict r0 = x0;
    double* __restrict i0 = x0 + B;
    double* __restrict r1 = x1;
    double* __restrict i1 = x1 + B;
    double xr[B], xi[B];
    for (int l = 0; l < B; l++) {
        xr[l] = r1[l] * wr - i1[l] * wi;
        xi[l] = r1[l] * wi + i1[l] * wr;
    }
    for (int l = 0; l < B; l++) {
        r1[l] = r0[l] - xr[l];
        i1[l] = i0[l] - xi[l];
        r0[l] = r0[l] + xr[l];
        i0[l] = i0[l] + xi[l];
    }
}

// The two stages of a radix-2^2 pass on four elements (a, b, c, d) = x[k], x[k+h], x[k+2h], x[k+3h]: (a, b) and (c, d)
// with w1, then (a, c) with w2 and (b, d) with w3 -- the radix-2 butterflies in their order, kept in registers.
template <int B>
inline void butterfly4(double* __restrict a, double* __restrict b, double* __restrict c, double* __restrict d,
                       double w1r, double w1i, double w2r, double w2i, double w3r, double w3i) {
    for (int l = 0; l < B; l++) {
        double ar = a[l], ai = a[B + l], br = b[l], bi = b[B + l];
        double cr = c[l], ci = c[B + l], dr = d[l], di = d[B + l];
        double xr = br * w1r - bi * w1i, xi = br * w1i + bi * w1r;
        br = ar - xr; bi = ai - xi; ar = ar + xr; ai = ai + xi;
        xr = dr * w1r - di * w1i; xi = dr * w1i + di * w1r;
        dr = cr - xr; di = ci - xi; cr = cr + xr; ci = ci + xi;
        xr = cr * w2r - ci * w2i; xi = cr * w2i + ci * w2r;
        c[l] = ar - xr; c[B + l] = ai - xi; a[l] = ar + xr; a[B + l] = ai + xi;
        xr = dr * w3r - di * w3i; xi = dr * w3i + di * w3r;
        d[l] = br - xr; d[B + l] = bi - xi; b[l] = br + xr; b[B + l] = bi + xi;
    }
}

}  // namespace detail

template <int B>
void FFT::run_batch(double* z, bool inv, size_t used) const {
    const size_t n = n_;
    constexpr size_t S = 2 * B;   // doubles per element
    // leading stages that only copy: the input lives in the first n / 2^s elements
    int skip = 0;
    while (skip < log2n_ && (n >> (skip + 1)) >= used && used > 0) skip++;
    if (used > n) used = n;
    if (skip == 0) {
        std::memset(z + used * S, 0, (n - used) * S * sizeof(double));
        for (size_t i = 0; i < n; i++) {
            const size_t j = rev_[i];
            if (j > i)
                for (size_t q = 0; q < S; q++) std::swap(z[i * S + q], z[j * S + q]);
        }
    } else {
        // after the bit reversal the first `skip` stages turn each group of 2^skip elements into copies of its first
        // one, which is input element rev(group start) < n / 2^skip
        const size_t g = size_t(1) << skip, m = n >> skip;
        thread_local std::vector<double> head;
        head.assign(m * S, 0.0);
        std::memcpy(head.data(), z, used * S * sizeof(double));
        for (size_t q = 0; q < m; q++) {
            const double* src = head.data() + size_t(rev_[q * g]) * S;
            for (size_t r = 0; r < g; r++) std::memcpy(z + (q * g + r) * S, src, S * sizeof(double));
        }
    }
    const double sgn = inv ? -1.0 : 1.0;
    size_t half = size_t(1) << skip;
    // two stages per pass: lengths 2h and 4h on each group of 4h elements
    for (; half * 4 <= n; half *= 4) {
        const size_t t1 = n / (2 * half), t2 = n / (4 * half);
        for (size_t i = 0; i < n; i += 4 * half)
            for (size_t k = 0; k < half; k++) {
                double* a = z + (i + k) * S;
                double* b = a + half * S;
                double* c = b + half * S;
                double* d = c + half * S;
                detail::butterfly4<B>(a, b, c, d, wr_[k * t1], sgn * wi_[k * t1], wr_[k * t2], sgn * wi_[k * t2],
                                      wr_[(k + half) * t2], sgn * wi_[(k + half) * t2]);
            }
    }
    if (half * 2 <= n) {   // an odd stage left
        const size_t t1 = n / (2 * half);
        for (size_t i = 0; i < n; i += 2 * half)
            for (size_t k = 0; k < half; k++)
                detail::butterfly<B>(z + (i + k) * S, z + (i + k + half) * S, wr_[k * t1], sgn * wi_[k * t1]);
    }
}

}  // namespace csi
