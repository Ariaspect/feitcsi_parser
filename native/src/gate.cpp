#include "gate.hpp"

#include <cmath>

namespace csi {

namespace {
constexpr int GATE_PAD = 4;        // af8_env1.GATE_PAD: IFFT zero-padding
constexpr double GATE_TAPS = 1.5;  // af8_env1.GATE_TAPS: zeroed within +-this many taps of the peak
}  // namespace

Gate::Gate(int width, const std::vector<int>& p8)
    : W_(size_t(width)), L_(size_t(width) * GATE_PAD), m8_(p8.size()), p8_(p8), z_(L_ * 2 * B) {
    const long R = long(std::ceil(GATE_TAPS * GATE_PAD));
    for (long o = -R; o <= R; o++)
        if (std::fabs(double(o)) < GATE_TAPS * GATE_PAD) off_.push_back(o);
    fft_ = &FFT::plan(L_);
    lut_ = &PhaseLUT::get(L_);
    Eor_.resize(off_.size() * m8_);
    Eoi_.resize(off_.size() * m8_);
    for (size_t o = 0; o < off_.size(); o++)
        for (size_t q = 0; q < m8_; q++) {
            long v = (off_[o] * long(p8_[q])) % long(L_);
            if (v < 0) v += long(L_);
            Eor_[o * m8_ + q] = lut_->c[size_t(v)];
            Eoi_[o * m8_ + q] = -lut_->s[size_t(v)];
        }
}

void Gate::run(int nl, const double* h1r, const double* h1i, double* outr, double* outi) {
    constexpr size_t S = 2 * B;
    double* z = z_.data();
    fft_->inverse_batch<B>(z, W_);
    // the strongest tap of each frame (the first of equals), on the unscaled transform: 1 / L is a power of two, so
    // the order and the ties are those of numpy's scaled IFFT
    double pmax[B], pkd[B];
    for (int l = 0; l < B; l++) {
        pmax[l] = -1.0;
        pkd[l] = 0.0;
    }
    for (size_t t = 0; t < L_; t++) {   // branch-free, so the lanes vectorise
        const double* e = z + t * S;
        const double td = double(t);
        for (int l = 0; l < B; l++) {
            const double p = e[l] * e[l] + e[B + l] * e[B + l];
            const bool up = p > pmax[l];
            pmax[l] = up ? p : pmax[l];
            pkd[l] = up ? td : pkd[l];
        }
    }
    size_t pk[B];
    for (int l = 0; l < B; l++) pk[l] = size_t(pkd[l]);
    const double inv = 1.0 / double(L_);
    const size_t no = off_.size();
    double tr[16], ti[16];
    for (int l = 0; l < nl; l++) {
        for (size_t o = 0; o < no; o++) {
            long idx = (long(pk[l]) + off_[o]) % long(L_);
            if (idx < 0) idx += long(L_);
            tr[o] = z[size_t(idx) * S + l] * inv;
            ti[o] = z[size_t(idx) * S + B + l] * inv;
        }
        for (size_t q = 0; q < m8_; q++) {
            double sr = 0, si = 0;
            for (size_t o = 0; o < no; o++) {
                const double er = Eor_[o * m8_ + q], ei = Eoi_[o * m8_ + q];
                sr += tr[o] * er - ti[o] * ei;
                si += tr[o] * ei + ti[o] * er;
            }
            const size_t v = (pk[l] * size_t(p8_[q])) % L_;
            const double cr = lut_->c[v], ci = -lut_->s[v];
            outr[size_t(l) * m8_ + q] = h1r[size_t(l) * m8_ + q] - (cr * sr - ci * si);
            outi[size_t(l) * m8_ + q] = h1i[size_t(l) * m8_ + q] - (cr * si + ci * sr);
        }
    }
}

}  // namespace csi
