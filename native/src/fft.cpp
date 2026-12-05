#include "fft.hpp"

#include <cmath>
#include <map>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace csi {

FFT::FFT(size_t n) : n_(n), log2n_(0) {
    if (n == 0 || (n & (n - 1))) throw std::invalid_argument("FFT length must be a power of two");
    while ((size_t{1} << log2n_) < n) log2n_++;
    rev_.resize(n);
    for (size_t i = 0; i < n; i++) {
        uint32_t r = 0;
        for (int b = 0; b < log2n_; b++)
            if (i & (size_t{1} << b)) r |= uint32_t{1} << (log2n_ - 1 - b);
        rev_[i] = r;
    }
    wr_.resize(n / 2 + 1);
    wi_.resize(n / 2 + 1);
    for (size_t k = 0; k < n / 2; k++) {
        const double a = 2.0 * std::numbers::pi * (double)k / (double)n;
        wr_[k] = std::cos(a);
        wi_[k] = -std::sin(a);
    }
}

PhaseLUT::PhaseLUT(size_t N) : c(N), s(N) {
    for (size_t j = 0; j < N; j++) {
        const double ph = 2.0 * std::numbers::pi * double(j) / double(N);
        c[j] = std::cos(ph);
        s[j] = std::sin(ph);
    }
}

const PhaseLUT& PhaseLUT::get(size_t N) {
    thread_local std::map<size_t, std::unique_ptr<PhaseLUT>> cache;
    auto it = cache.find(N);
    if (it == cache.end()) it = cache.emplace(N, std::make_unique<PhaseLUT>(N)).first;
    return *it->second;
}

const FFT& FFT::plan(size_t n) {
    thread_local std::map<size_t, std::unique_ptr<FFT>> cache;
    auto it = cache.find(n);
    if (it == cache.end()) it = cache.emplace(n, std::make_unique<FFT>(n)).first;
    return *it->second;
}

void FFT::run(double* re, double* im, bool inv) const {
    // one transform: the batched code on one lane, through an interleaved copy
    std::vector<double> z(2 * n_);
    for (size_t i = 0; i < n_; i++) {
        z[2 * i] = re[i];
        z[2 * i + 1] = im[i];
    }
    run_batch<1>(z.data(), inv, n_);
    for (size_t i = 0; i < n_; i++) {
        re[i] = z[2 * i];
        im[i] = z[2 * i + 1];
    }
}

}  // namespace csi
