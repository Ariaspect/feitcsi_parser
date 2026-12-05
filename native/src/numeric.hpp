// Small numeric pieces with numpy's exact semantics where the Python reference depends on them: Python's round (half
// to even), numpy's pairwise float sum, (nan)median as numpy's order statistic, np.interp, np.percentile (linear),
// numpy's complex division (Smith's method, the scalar loop numpy runs on every platform).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace csi {

inline constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

// int(round(x)) in Python: round half to even (the default FE_TONEAREST mode), then an integer.
inline long pyround(double x) { return std::lrint(x); }

// numpy's add.reduce over a contiguous 1-D double array (pairwise, 8 accumulators, blocks of 128, starting at -0.0).
inline double pairwise_sum(const double* a, size_t n) {
    if (n < 8) {
        double r = -0.0;
        for (size_t i = 0; i < n; i++) r += a[i];
        return r;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

// numpy's median of n NaN-free values (reorders v): the middle order statistic, the mean of the two for even n.
inline double median_inplace(double* v, size_t n) {
    if (n == 0) return NaN;
    size_t h = n / 2;
    std::nth_element(v, v + h, v + n);
    double hi = v[h];
    if (n % 2) return hi;
    double lo = *std::max_element(v, v + h);
    return (lo + hi) / 2.0;
}

// np.nanmedian: NaNs left out (all NaN -> NaN). Reorders v.
inline double nanmedian_inplace(double* v, size_t n) {
    size_t k = 0;
    for (size_t i = 0; i < n; i++)
        if (!std::isnan(v[i])) v[k++] = v[i];
    return median_inplace(v, k);
}

// np.percentile(v, q) with the default linear method (reorders v; NaN-free, n >= 1).
inline double percentile_inplace(double* v, size_t n, double q) {
    double vi = (double)(n - 1) * (q / 100.0);
    double prev = std::floor(vi);
    size_t ip, in;
    if (vi >= (double)(n - 1)) {
        ip = in = n - 1;
    } else {
        ip = (size_t)prev;
        in = ip + 1;
    }
    std::sort(v, v + n);
    double a = v[ip], b = v[in], gamma = vi - prev;
    double d = b - a;
    return gamma >= 0.5 ? b - d * (1 - gamma) : a + d * gamma;
}

// numpy complex division a / b (Smith's method, as numpy's CDOUBLE_divide loop).
inline void cdiv(double ar, double ai, double br, double bi, double& qr, double& qi) {
    double abr = std::fabs(br), abi = std::fabs(bi);
    if (abr >= abi) {
        if (abr == 0 && abi == 0) {
            qr = ar / abr;
            qi = ai / abr;
            return;
        }
        double rat = bi / br, scl = 1.0 / (br + bi * rat);
        qr = (ar + ai * rat) * scl;
        qi = (ai - ar * rat) * scl;
    } else {
        double rat = br / bi, scl = 1.0 / (bi + br * rat);
        qr = (ar * rat + ai) * scl;
        qi = (ai * rat - ar) * scl;
    }
}

// np.interp(x, xp, fp) for ascending x and xp (xp may repeat), fp finite: numpy's slope formula and edge rules.
inline void interp_sorted(const double* x, size_t nx, const double* xp, const double* fp, size_t np_, double* out,
                          size_t out_stride = 1) {
    size_t j = 0;
    const double left = fp[0], right = fp[np_ - 1];
    for (size_t i = 0; i < nx; i++) {
        const double xv = x[i];
        double r;
        if (xv > xp[np_ - 1]) {
            r = right;
        } else if (xv < xp[0]) {
            r = left;
        } else {
            while (j + 1 < np_ && xp[j + 1] <= xv) j++;
            if (j == np_ - 1 || xp[j] == xv) {
                r = fp[j];
            } else {
                const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
                r = slope * (xv - xp[j]) + fp[j];
                if (std::isnan(r)) {
                    r = slope * (xv - xp[j + 1]) + fp[j + 1];
                    if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
                }
            }
        }
        out[i * out_stride] = r;
    }
}

// Complex samples x columns, column-major (a column's samples contiguous: the time loops vectorise), real and
// imaginary parts in separate arrays.
struct CMat {
    size_t n = 0, m = 0;
    std::vector<double> re, im;
    CMat() = default;
    CMat(size_t n_, size_t m_) : n(n_), m(m_), re(n_ * m_), im(n_ * m_) {}
    double* cr(size_t j) { return re.data() + j * n; }
    double* ci(size_t j) { return im.data() + j * n; }
    const double* cr(size_t j) const { return re.data() + j * n; }
    const double* ci(size_t j) const { return im.data() + j * n; }
};

}  // namespace csi
