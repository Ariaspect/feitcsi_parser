// tfm_phys_fast.series_grid in C++. The arithmetic follows the Python stage by stage (backend/tfm_phys_fast.py, af8.py,
// tfm_series.py, farsense.py, breath_components.py, doppler.py); where numpy's evaluation order is part of the result
// (pairwise sums, complex division, medians, np.interp, np.percentile) it is reproduced, elsewhere values agree to
// floating-point rounding. Grids are column-major: one subcarrier's samples contiguous.
#include "series.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "eigen.hpp"
#include "fft.hpp"
#include "median.hpp"
#include "numeric.hpp"
#include "pool.hpp"
#include "prof.hpp"
#include "simd.hpp"

namespace csi {

namespace {

constexpr double PI = std::numbers::pi;

// af8 / af8_env1
constexpr double P90_LAG = 2.0, REVISIT_HZ = 10.0, PERIOD_REFINE = 1.0;
constexpr int REVISIT_FIRST = 10, REVISIT_LAST = 30;   // REVISIT_LAGS, seconds
constexpr double HIGHPASS = 1.0;
constexpr int FAN_DIRECTIONS = 2;
// tfm_series FarSense settings, farsense.MIN_WINDOW_SAMPLES
constexpr double FS_WINDOW = 10.0, FS_HOP = 2.0, FS_BAND_LO = 10.0, FS_BAND_HI = 30.0, FS_SAVGOL_S = 1.0;
constexpr int FS_SAVGOL_ORDER = 3, FS_THETA = 200, FS_FFT = 8192, MIN_WINDOW_SAMPLES = 16;
constexpr double FS_KEEP = 0.65, FS_MAX_GAP = 0.5, FS_MOTION_HI = 1e9, FS_MIN_PEAK = -1.0;
// breath_components, tfm_series.BS_HOP
constexpr double BS_HOP = 4.0, BS_WINDOW = 20.0, BS_BAND_LO = 0.15, BS_BAND_HI = 0.6, BS_REF_LO = 0.05,
                 BS_REF_HI = 2.0, BS_GUARD = 0.05, BS_RES = 0.01;
constexpr int BS_COMPONENTS = 8;
constexpr double GAP_FACTOR = 2.0;   // doppler.DEFAULT_GAP_FACTOR

using Clock = std::chrono::steady_clock;
using Row = std::array<double, N_SEC>;

Row nan_row() {
    Row r;
    r.fill(NaN);
    return r;
}

// ------------------------------------------------------------------------------------------------ medians of a row
constexpr int LANES = 8;

// out[t] = nanmedian over columns j of |x[t+L, j] - x[t, j]| / (den[t+L, j] + den[t, j]), t < n - L
// (af8._step / tfm_series._step_n with the magnitudes given).
void step_median(const CMat& x, const std::vector<double>& den, size_t L, double* out) {
    PROF("steps.median");
    const size_t n = x.n, m = x.m;
    if (L >= n) return;
    const size_t nt = n - L;
    const MedianNet& net = median_net(int(m));
    std::vector<double> buf(m * LANES), one(m);
    double* v = buf.data();
    size_t t0 = 0;
    for (; t0 + LANES <= nt; t0 += LANES) {
        bool bad = false;
        for (size_t j = 0; j < m; j++) {
            const double *xr = x.cr(j) + t0, *xi = x.ci(j) + t0, *a = den.data() + j * n + t0;
            double* vj = v + j * LANES;
            for (int l = 0; l < LANES; l++) {
                const double dr = xr[l + L] - xr[l], di = xi[l + L] - xi[l];
                vj[l] = std::sqrt(dr * dr + di * di) / (a[l + L] + a[l]);
            }
            for (int l = 0; l < LANES; l++) bad |= std::isnan(vj[l]);
        }
        if (bad) {
            for (int l = 0; l < LANES; l++) {
                for (size_t j = 0; j < m; j++) one[j] = v[j * LANES + l];
                out[t0 + l] = nanmedian_inplace(one.data(), m);
            }
            continue;
        }
        for (auto [a, b] : net.ce) compare_swap8(v + a * LANES, v + b * LANES);
        const double *lo = v + net.lo * LANES, *hi = v + net.hi * LANES;
        if (net.lo == net.hi)
            for (int l = 0; l < LANES; l++) out[t0 + l] = lo[l];
        else
            for (int l = 0; l < LANES; l++) out[t0 + l] = (lo[l] + hi[l]) / 2.0;
    }
    for (; t0 < nt; t0++) {
        for (size_t j = 0; j < m; j++) {
            const double dr = x.cr(j)[t0 + L] - x.cr(j)[t0], di = x.ci(j)[t0 + L] - x.ci(j)[t0];
            one[j] = std::sqrt(dr * dr + di * di) / (den[j * n + t0 + L] + den[j * n + t0]);
        }
        out[t0] = nanmedian_inplace(one.data(), m);
    }
}

// The step's median over time (np.nanmedian(_step(...))).
double step_time_median(const CMat& x, const std::vector<double>& den, size_t L, std::vector<double>& work) {
    const size_t nt = x.n - L;
    work.resize(nt);
    step_median(x, den, L, work.data());
    return nanmedian_inplace(work.data(), nt);
}

// The step series at lag L: step_median's output, n - L samples (none if L >= n).
std::vector<double> step_series(const CMat& x, const std::vector<double>& den, size_t L) {
    std::vector<double> d(x.n > L ? x.n - L : 0);
    step_median(x, den, L, d.data());
    return d;
}

// True if the median over time of the step at lag L (step_median, then np.nanmedian) is certainly above `bound`,
// decided by counting instead of taking medians: a sample's median over the columns is above the bound if more than
// half of its columns are, and the median over time is if more than half of the samples are. A column counts only if
// |dx|^2 > bound^2 den^2 with a 1e-12 relative margin -- far above the rounding of the step itself -- and a NaN never
// counts, so "true" is never wrong; "false" means the lag must be computed. Stops as soon as either answer is settled.
bool step_above(const CMat& x, const std::vector<double>& den, size_t L, double bound) {
    if (!(bound > 1e-100) || !std::isfinite(bound)) return false;   // bound^2 must not lose precision
    const size_t n = x.n, m = x.m, nt = n - L;
    const size_t need_t = nt / 2 + 1, need_j = m / 2 + 1;
    const double thr = bound * bound * (1 + 1e-12);
    size_t above = 0, done = 0;
    for (size_t t0 = 0; t0 < nt; t0 += LANES) {
        const size_t lanes = std::min(size_t(LANES), nt - t0);
        double cnt[LANES] = {};
        if (lanes == LANES) {
            for (size_t j = 0; j < m; j++) {
                const double *__restrict xr = x.cr(j) + t0, *__restrict xi = x.ci(j) + t0,
                                         *__restrict a = den.data() + j * n + t0;
                for (int l = 0; l < LANES; l++) {
                    const double dr = xr[l + L] - xr[l], di = xi[l + L] - xi[l], d = a[l + L] + a[l];
                    cnt[l] += (dr * dr + di * di > thr * (d * d)) ? 1.0 : 0.0;
                }
            }
        } else {
            for (size_t j = 0; j < m; j++)
                for (size_t l = 0; l < lanes; l++) {
                    const double dr = x.cr(j)[t0 + l + L] - x.cr(j)[t0 + l], di = x.ci(j)[t0 + l + L] - x.ci(j)[t0 + l];
                    const double d = den[j * n + t0 + l + L] + den[j * n + t0 + l];
                    cnt[l] += (dr * dr + di * di > thr * (d * d)) ? 1.0 : 0.0;
                }
        }
        for (size_t l = 0; l < lanes; l++) above += cnt[l] >= double(need_j);
        done += lanes;
        if (above >= need_t) return true;
        if (above + (nt - done) < need_t) return false;
    }
    return false;
}

std::vector<double> magnitudes(const CMat& x) {
    std::vector<double> A(x.n * x.m);
    for (size_t i = 0; i < A.size(); i++) A[i] = std::sqrt(x.re[i] * x.re[i] + x.im[i] * x.im[i]);
    return A;
}

// G (p x p, row-major) += X^T X over rows [a, b) of the row-major X (n x p): every element summed over the rows in
// order, a row's products at once (the inner loop vectorises), the upper triangle mirrored.
void gram_add(const double* X, size_t p, size_t a, size_t b, double* G) {
    for (size_t t = a; t < b; t++) {
        const double* __restrict x = X + t * p;
        for (size_t i = 0; i < p; i++) {
            const double xi = x[i];
            double* __restrict g = G + i * p;
            for (size_t j = i; j < p; j++) g[j] += xi * x[j];
        }
    }
    for (size_t i = 0; i < p; i++)
        for (size_t j = 0; j < i; j++) G[i * p + j] = G[j * p + i];
}

// The row-major (n x 2m) [Re | Im] copy of a complex grid.
std::vector<double> rows_re_im(const CMat& z) {
    const size_t n = z.n, m = z.m, p = 2 * m;
    std::vector<double> X(n * p);
    for (size_t j = 0; j < m; j++) {
        const double *r = z.cr(j), *i = z.ci(j);
        for (size_t t = 0; t < n; t++) {
            X[t * p + j] = r[t];
            X[t * p + m + j] = i[t];
        }
    }
    return X;
}

// tfm_series.per_sec: the mean of the finite samples in each second, sample i at (i + t0) / fs s.
Row per_sec(const double* v, size_t len, long t0, double fs) {
    double s[N_SEC] = {};
    long c[N_SEC] = {};
    for (size_t i = 0; i < len; i++) {
        const long sec = long(double(long(i) + t0) / fs);
        if (std::isfinite(v[i]) && sec < N_SEC && sec >= 0) {
            s[sec] += v[i];
            c[sec]++;
        }
    }
    Row out;
    for (int k = 0; k < N_SEC; k++) out[k] = c[k] > 0 ? s[k] / double(c[k]) : NaN;
    return out;
}

Row step_channel(const CMat& x, const std::vector<double>& den, size_t L, double fs) {
    const std::vector<double> d = step_series(x, den, L);
    return per_sec(d.data(), d.size(), long(L), fs);
}

// ------------------------------------------------------------------------------------------------ resampling
// af8.resample: the uniform grid's times (doppler.uniform_grid's rate), the samples inside a dropout, fs.
struct Uniform {
    std::vector<double> gt;
    std::vector<uint8_t> fab;
    double fs = 0;
};

Uniform uniform_times(const std::vector<double>& tt) {
    const size_t nf = tt.size();
    std::vector<double> dt;
    dt.reserve(nf);
    for (size_t i = 0; i + 1 < nf; i++)
        if (tt[i + 1] - tt[i] > 0) dt.push_back(tt[i + 1] - tt[i]);
    if (dt.empty()) throw std::runtime_error("frames carry no positive time deltas");
    std::vector<double> w = dt;
    const double step = median_inplace(w.data(), w.size());
    Uniform u;
    u.fs = 1.0 / step;
    const size_t n = size_t(std::floor((tt[nf - 1] - tt[0]) * u.fs)) + 1;
    u.gt.resize(n);
    for (size_t i = 0; i < n; i++) u.gt[i] = tt[0] + double(i) / u.fs;
    w = dt;
    const double gl = percentile_inplace(w.data(), w.size(), 95.0) * GAP_FACTOR;
    u.fab.assign(n, 0);
    for (size_t i = 0; i + 1 < nf; i++) {
        const double width = tt[i + 1] - tt[i];
        if (!(width > gl)) continue;
        const double a = tt[i], b = tt[i] + width;
        auto lo = std::upper_bound(u.gt.begin(), u.gt.end(), a);
        for (auto it = lo; it != u.gt.end() && *it < b; ++it) u.fab[size_t(it - u.gt.begin())] = 1;
    }
    return u;
}

CMat resample(const CMat& r, const std::vector<double>& tt, const Uniform& u) {
    PROF("resample");
    CMat g(u.gt.size(), r.m);
    for (size_t j = 0; j < r.m; j++) {
        interp_sorted(u.gt.data(), u.gt.size(), tt.data(), r.cr(j), r.n, g.cr(j));
        interp_sorted(u.gt.data(), u.gt.size(), tt.data(), r.ci(j), r.n, g.ci(j));
    }
    return g;
}

CMat ratio(const CMat& num, const CMat& den) {
    CMat r(num.n, num.m);
    for (size_t i = 0; i < r.re.size(); i++) cdiv(num.re[i], num.im[i], den.re[i], den.im[i], r.re[i], r.im[i]);
    return r;
}

// ------------------------------------------------------------------------------------------------ swing period
// af8.swing_period: the revisit lag on the ~10 Hz grid, refined to the sample with the smallest median step
// (np.argmin over the refine's lags). `steps`: the step series at the returned lag, the sT channel's.
int swing_period(const CMat& g, const std::vector<double>& A, double fs, std::vector<double>& steps) {
    PROF("steps.swing_period");
    const size_t n = g.n, m = g.m;
    const long sub = std::max(1L, pyround(fs / REVISIT_HZ));
    const size_t nh = (n + size_t(sub) - 1) / size_t(sub);
    CMat h(nh, m);
    std::vector<double> Ah(nh * m);
    for (size_t j = 0; j < m; j++)
        for (size_t t = 0; t < nh; t++) {
            h.cr(j)[t] = g.cr(j)[t * sub];
            h.ci(j)[t] = g.ci(j)[t * sub];
            Ah[j * nh + t] = A[j * n + t * sub];
        }
    const double f2 = fs / double(sub);
    std::vector<double> taus, D, work;
    for (int tau = REVISIT_FIRST; tau <= REVISIT_LAST; tau++) {
        const long L = pyround(double(tau) * f2);
        if (L >= long(nh)) break;
        taus.push_back(double(tau));
        D.push_back(step_time_median(h, Ah, size_t(L), work));
    }
    if (D.empty()) throw std::runtime_error("window too short for the revisit curve");
    // nanargmax((peak - D) / peak), peak the running maximum (NaN once NaN, as np.maximum.accumulate)
    double peak = D[0];
    long best = -1;
    double bestv = 0;
    for (size_t i = 0; i < D.size(); i++) {
        if (i > 0) peak = (std::isnan(peak) || std::isnan(D[i])) ? NaN : std::max(peak, D[i]);
        const double q = (peak - D[i]) / peak;
        if (std::isnan(q)) continue;
        if (best < 0 || q > bestv) {
            best = long(i);
            bestv = q;
        }
    }
    if (best < 0) throw std::runtime_error("revisit curve all NaN");
    const double t0 = taus[size_t(best)];
    const long lo = std::max(1L, long((t0 - PERIOD_REFINE) * fs));
    const long hi = std::min(long(n) - 1, long((t0 + PERIOD_REFINE) * fs));
    std::vector<double> cur;
    auto exact = [&](long L) {   // the median step at L, its series left in cur
        cur = step_series(g, A, size_t(L));
        work.assign(cur.begin(), cur.end());
        return nanmedian_inplace(work.data(), work.size());
    };
    // Every lag in order (np.argmin: the first smallest, the first NaN if there is one).
    auto every_lag = [&]() {
        long arg = lo;
        double vmin = 0;
        for (long L = lo; L <= hi; L++) {
            const double v = exact(L);
            if (std::isnan(v)) {
                steps.swap(cur);
                return int(L);
            }
            if (L == lo || v < vmin) {
                arg = L;
                vmin = v;
                steps.swap(cur);
            }
        }
        return int(arg);
    };
    // From the coarse lag outwards, a lag is computed only if step_above cannot show it is above the smallest so far.
    // A skipped lag is certainly above the minimum, so the first smallest is computed and kept (equals are resolved to
    // the earlier lag). A NaN median step (every column 0 / 0) is never skipped; when one turns up, every lag in order.
    const long L0 = std::clamp(pyround(t0 * fs), lo, hi);
    std::vector<long> order{L0};
    for (long d = 1; L0 - d >= lo || L0 + d <= hi; d++) {
        if (L0 - d >= lo) order.push_back(L0 - d);
        if (L0 + d <= hi) order.push_back(L0 + d);
    }
    long arg = -1;
    double vmin = 0;
    for (long L : order) {
        if (arg >= 0 && step_above(g, A, size_t(L), vmin)) continue;
        const double v = exact(L);
        if (std::isnan(v)) return every_lag();
        if (arg < 0 || v < vmin || (v == vmin && L < arg)) {
            arg = L;
            vmin = v;
            steps.swap(cur);
        }
    }
    return int(arg);
}

// ------------------------------------------------------------------------------------------------ moving averages
// np.mean(axis=0) of a complex column: numpy's complex true_divide by n multiplies by 1 / n.
void col_mean(const CMat& x, std::vector<double>& mr, std::vector<double>& mi, size_t t0 = 0, size_t len = SIZE_MAX) {
    len = std::min(len, x.n - t0);
    mr.assign(x.m, 0);
    mi.assign(x.m, 0);
    const double inv = 1.0 / double(len);
    for (size_t j = 0; j < x.m; j++) {
        double sr = 0, si = 0;
        const double *r = x.cr(j) + t0, *i = x.ci(j) + t0;
        for (size_t t = 0; t < len; t++) {
            sr += r[t];
            si += i[t];
        }
        mr[j] = sr * inv;
        mi[j] = si * inv;
    }
}

// tfm_phys_fast._ma on one column: the k-sample moving average ("same" alignment) from a running sum.
void moving_average(const double* x, size_t n, size_t k, double* out, std::vector<double>& S) {
    S.resize(n + 1);
    S[0] = 0;
    for (size_t i = 0; i < n; i++) S[i + 1] = S[i] + x[i];
    const long off = (long(k) - 1) / 2;
    const double inv = 1.0 / double(k);
    for (size_t i = 0; i < n; i++) {
        const long a = std::min(long(i) + off + 1, long(n)), b = std::max(long(i) + off - long(k) + 1, 0L);
        out[i] = (S[size_t(a)] - S[size_t(b)]) * inv;
    }
}

// x - x's mean per column (complex), returned with the mean.
CMat centred(const CMat& x, std::vector<double>& mr, std::vector<double>& mi) {
    col_mean(x, mr, mi);
    CMat z(x.n, x.m);
    for (size_t j = 0; j < x.m; j++)
        for (size_t t = 0; t < x.n; t++) {
            z.cr(j)[t] = x.cr(j)[t] - mr[j];
            z.ci(j)[t] = x.ci(j)[t] - mi[j];
        }
    return z;
}

// ------------------------------------------------------------------------------------------------ fan subspace
// tfm_phys_fast.fast_subspace then z - (z V) V^H + mu: the grid with its two strongest 1-s high-passed directions
// projected out. The 31 x 31 Hermitian covariance C is decomposed as its 62 x 62 real form [[Cr, -Ci], [Ci, Cr]], whose
// top four eigenvectors span C's top two; the row-vector projection z V V^H is conj(Q) applied to the column.
CMat subspace_residual(const CMat& x, double fs) {
    PROF("subspace");
    const size_t n = x.n, m = x.m;
    std::vector<double> mr, mi;
    CMat z = centred(x, mr, mi);
    const size_t k = size_t(std::max(1L, pyround(HIGHPASS * fs)));
    if (k > n) throw std::runtime_error("window shorter than the high-pass");
    CMat hp(n, m);
    std::vector<double> S, ma(n);
    for (size_t j = 0; j < m; j++) {
        moving_average(z.cr(j), n, k, ma.data(), S);
        for (size_t t = 0; t < n; t++) hp.cr(j)[t] = z.cr(j)[t] - ma[t];
        moving_average(z.ci(j), n, k, ma.data(), S);
        for (size_t t = 0; t < n; t++) hp.ci(j)[t] = z.ci(j)[t] - ma[t];
    }
    // C = hp^H hp / n from the Gram of [Re | Im]: Cr = Gr'r + Gi'i, Ci = Gr'i - Gi'r
    const size_t M2 = 2 * m;
    std::vector<double> B(M2 * M2), w(M2), Gm(M2 * M2, 0.0);
    {
        const std::vector<double> Xr = rows_re_im(hp);
        gram_add(Xr.data(), M2, 0, n, Gm.data());
    }
    const double inv = 1.0 / double(n);
    for (size_t a = 0; a < m; a++)
        for (size_t b = 0; b < m; b++) {
            const double cr = (Gm[a * M2 + b] + Gm[(m + a) * M2 + (m + b)]) * inv;
            const double ci = (Gm[a * M2 + (m + b)] - Gm[(m + a) * M2 + b]) * inv;   // C[a, b] = cr + i ci
            B[a * M2 + b] = cr;
            B[(m + a) * M2 + (m + b)] = cr;
            B[(m + a) * M2 + b] = ci;
            B[a * M2 + (m + b)] = -ci;
        }
    // U = the top K eigenvectors; [pr; pi] = U U^T [zr; -zi]; res = (zr - pr + mur) + i (zi + pi + mui)
    const size_t K = 2 * FAN_DIRECTIONS;
    std::vector<double> U(M2 * K);
    {
        PROF("subspace.eigh");
        eigh_top(B.data(), M2, K, w.data(), U.data());
    }
    std::vector<double> c(K * n, 0.0);
    for (size_t j = 0; j < m; j++) {
        const double *zr = z.cr(j), *zi = z.ci(j);
        for (size_t q = 0; q < K; q++) {
            const double ur = U[j * K + q], ui = U[(m + j) * K + q];
            double* cq = c.data() + q * n;
            for (size_t t = 0; t < n; t++) cq[t] += ur * zr[t] - ui * zi[t];
        }
    }
    CMat res(n, m);
    for (size_t j = 0; j < m; j++) {
        double *rr = res.cr(j), *ri = res.ci(j);
        const double *zr = z.cr(j), *zi = z.ci(j);
        for (size_t t = 0; t < n; t++) {
            rr[t] = zr[t];
            ri[t] = zi[t];
        }
        for (size_t q = 0; q < K; q++) {
            const double ur = U[j * K + q], ui = U[(m + j) * K + q];
            const double* cq = c.data() + q * n;
            for (size_t t = 0; t < n; t++) {
                rr[t] -= ur * cq[t];
                ri[t] += ui * cq[t];
            }
        }
        for (size_t t = 0; t < n; t++) {
            rr[t] += mr[j];
            ri[t] += mi[j];
        }
    }
    return res;
}

// ------------------------------------------------------------------------------------------------ plf, swing share
// The plf's step lag: 0.25 s, the s025 channel's.
size_t plf_lag(double fs) { return size_t(std::max(1L, pyround(0.25 * fs))); }

// tfm_series._plf: the phase-locked fraction of the 0.25-s motion energy at the swing period, from that energy's step
// series e (step_series(x, |x|, plf_lag(fs))).
Row plf(std::vector<double> e, int T, double fs) {
    PROF("plf");
    const size_t L = plf_lag(fs);
    const size_t n = e.size();
    for (auto& v : e)
        if (std::isnan(v)) v = 0.0;
    // np.convolve(e, ones(k) / k, "same")
    const long k = std::max(1L, pyround(0.5 * fs));
    const double kv = 1.0 / double(k);
    const long nl = k / 2;
    std::vector<double> es(n);
    for (long i = 0; i < long(n); i++) {
        double s = 0;
        const long a = std::max(0L, i - nl), b = std::min(long(n) - 1, i - nl + k - 1);
        for (long q = a; q <= b; q++) s += e[size_t(q)] * kv;
        es[size_t(i)] = s;
    }
    std::vector<double> num(n, 0.0), den(n, 0.0);
    for (int j : {-2, -1, 1, 2}) {
        const long s = long(j) * T;
        const long a = std::max(0L, -s), b = std::min(long(n), long(n) - s);
        for (long i = a; i < b; i++) {
            const double p = es[size_t(i)], q = es[size_t(i + s)], w = p + q;
            num[size_t(i)] += w * (1 - std::fabs(p - q) / (w + 1e-12));
            den[size_t(i)] += w;
        }
    }
    double ps[N_SEC] = {}, pd[N_SEC] = {};
    for (size_t i = 0; i < n; i++) {
        const long sec = long(double(long(i) + long(L)) / fs);
        if (den[i] > 0 && sec < N_SEC) {
            ps[sec] += num[i];
            pd[sec] += den[i];
        }
    }
    Row out;
    for (int s = 0; s < N_SEC; s++) out[s] = pd[s] > 0 ? ps[s] / pd[s] : NaN;
    return out;
}

// The share of lp's change locked to the swing phase (lp's sample t at phase (t + a0) mod T), above the chance share of
// independent cycles, clipped to [0, 1].
double phase_share(CMat& lp, size_t a0, int T) {
    const size_t n2 = lp.n, m = lp.m;
    std::vector<double> mr, mi;
    col_mean(lp, mr, mi);
    for (size_t j = 0; j < m; j++)
        for (size_t t = 0; t < n2; t++) {
            lp.cr(j)[t] -= mr[j];
            lp.ci(j)[t] -= mi[j];
        }
    if (n2 < size_t(2 * T)) return 0.0;
    std::vector<double> cnt(T, 0.0), sr(size_t(T) * m, 0.0), si(size_t(T) * m, 0.0);
    std::vector<int> ph(n2);
    for (size_t t = 0; t < n2; t++) {
        ph[t] = int((t + a0) % size_t(T));
        cnt[ph[t]] += 1.0;
    }
    double tot = 0, rs = 0;
    for (size_t j = 0; j < m; j++) {
        const double *r = lp.cr(j), *i = lp.ci(j);
        for (size_t t = 0; t < n2; t++) {
            sr[size_t(ph[t]) * m + j] += r[t];
            si[size_t(ph[t]) * m + j] += i[t];
            tot += r[t] * r[t] + i[t] * i[t];
        }
    }
    if (!(tot > 0)) return 0.0;
    for (int p = 0; p < T; p++) {
        const double inv = 1.0 / cnt[p];
        double s = 0;
        for (size_t j = 0; j < m; j++) {
            const double ar = sr[size_t(p) * m + j] * inv, ai = si[size_t(p) * m + j] * inv;
            s += ar * ar + ai * ai;
        }
        rs += cnt[p] * s;
    }
    const double r = rs / tot;
    std::vector<double> ic(n2);
    for (size_t t = 0; t < n2; t++) ic[t] = 1.0 / cnt[ph[t]];
    const double c = pairwise_sum(ic.data(), n2) / double(n2);
    return std::clamp((r - c) / (1 - c), 0.0, 1.0);
}

// tfm_phys_fast.swing_alpha with band False and True, (a, ab): the swing-locked share of the slow change (the 6-s
// average) and of the breathing-band change (the 1-s average minus the 6-s one). Both from one centring and 6-s average.
std::pair<double, double> swing_alphas(const CMat& x, int T, double fs) {
    PROF("swing_alpha");
    const size_t n = x.n, m = x.m;
    const size_t k = size_t(std::max(1L, pyround(6.0 * fs)));
    if (n < k) throw std::runtime_error("window shorter than the swing-share average");
    std::vector<double> mr, mi;
    const CMat xz = centred(x, mr, mi);
    const size_t k1 = size_t(std::max(1L, pyround(1.0 * fs)));
    const size_t a0 = k / 2, n2 = n - 2 * (k / 2);
    CMat slow(n2, m), band(n2, m);
    std::vector<double> S, ma(n), mb(n);
    for (size_t j = 0; j < m; j++)
        for (int part = 0; part < 2; part++) {
            const double* src = part ? xz.ci(j) : xz.cr(j);
            double* ds = part ? slow.ci(j) : slow.cr(j);
            double* db = part ? band.ci(j) : band.cr(j);
            moving_average(src, n, k, ma.data(), S);
            moving_average(src, n, k1, mb.data(), S);
            for (size_t t = 0; t < n2; t++) {
                ds[t] = ma[a0 + t];
                db[t] = mb[a0 + t] - ma[a0 + t];
            }
        }
    return {phase_share(slow, a0, T), phase_share(band, a0, T)};
}

// x - w x's swing-phase average (tfm_phys.sync_average: per sample, the mean over the window's cycles at n mod T).
CMat minus_sync(const CMat& x, int T, double w) {
    PROF("minus_sync");
    const size_t n = x.n, m = x.m;
    std::vector<double> cnt(T, 0.0);
    for (size_t t = 0; t < n; t++) cnt[t % size_t(T)] += 1.0;
    CMat out(n, m);
    std::vector<double> ar(T), ai(T);
    for (size_t j = 0; j < m; j++) {
        std::fill(ar.begin(), ar.end(), 0.0);
        std::fill(ai.begin(), ai.end(), 0.0);
        const double *r = x.cr(j), *i = x.ci(j);
        for (size_t t = 0; t < n; t++) {
            const bool fin = std::isfinite(r[t]) && std::isfinite(i[t]);
            ar[t % size_t(T)] += fin ? r[t] : 0.0;
            ai[t % size_t(T)] += fin ? i[t] : 0.0;
        }
        for (int p = 0; p < T; p++) {
            const double inv = 1.0 / cnt[p];
            ar[p] *= inv;
            ai[p] *= inv;
        }
        for (size_t t = 0; t < n; t++) {
            out.cr(j)[t] = r[t] - w * ar[t % size_t(T)];
            out.ci(j)[t] = i[t] - w * ai[t % size_t(T)];
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ FarSense
// Savitzky-Golay weights (farsense.savgol): the centre row of the cubic least-squares fit on positions -h..h, and the
// fitted values at the first / last h positions of a fit on 0..w-1 (np.polyfit + np.polyval, as the projection).
struct Savgol {
    size_t win = 0, half = 0;
    std::vector<double> centre;        // win
    std::vector<double> head, tail;    // half x win
};

// rows of V (V^T V)^-1 V^T for V the Vandermonde of `pos` (order+1 columns), at the given positions
std::vector<double> hat_rows(const std::vector<long double>& pos, int order, const std::vector<long double>& at) {
    const int P = order + 1;
    const size_t w = pos.size();
    std::vector<long double> G(P * P, 0.0L);
    for (size_t i = 0; i < w; i++) {
        long double pw[8];
        pw[0] = 1;
        for (int p = 1; p < P; p++) pw[p] = pw[p - 1] * pos[i];
        for (int a = 0; a < P; a++)
            for (int b = 0; b < P; b++) G[a * P + b] += pw[a] * pw[b];
    }
    // invert G (Gauss-Jordan, partial pivoting)
    std::vector<long double> Inv(P * P, 0.0L);
    for (int i = 0; i < P; i++) Inv[i * P + i] = 1;
    for (int c = 0; c < P; c++) {
        int piv = c;
        for (int r = c + 1; r < P; r++)
            if (std::fabs(G[r * P + c]) > std::fabs(G[piv * P + c])) piv = r;
        for (int q = 0; q < P; q++) {
            std::swap(G[c * P + q], G[piv * P + q]);
            std::swap(Inv[c * P + q], Inv[piv * P + q]);
        }
        const long double d = G[c * P + c];
        for (int q = 0; q < P; q++) {
            G[c * P + q] /= d;
            Inv[c * P + q] /= d;
        }
        for (int r = 0; r < P; r++) {
            if (r == c) continue;
            const long double f = G[r * P + c];
            for (int q = 0; q < P; q++) {
                G[r * P + q] -= f * G[c * P + q];
                Inv[r * P + q] -= f * Inv[c * P + q];
            }
        }
    }
    std::vector<double> out(at.size() * w);
    for (size_t r = 0; r < at.size(); r++) {
        long double pa[8];
        pa[0] = 1;
        for (int p = 1; p < P; p++) pa[p] = pa[p - 1] * at[r];
        long double coef[8];
        for (int b = 0; b < P; b++) {
            coef[b] = 0;
            for (int a = 0; a < P; a++) coef[b] += pa[a] * Inv[a * P + b];
        }
        for (size_t i = 0; i < w; i++) {
            long double pw = 1, s = 0;
            for (int b = 0; b < P; b++) {
                s += coef[b] * pw;
                pw *= pos[i];
            }
            out[r * w + i] = double(s);
        }
    }
    return out;
}

const Savgol& savgol_weights(size_t win, int order) {
    thread_local std::map<std::pair<size_t, int>, std::unique_ptr<Savgol>> cache;
    auto key = std::make_pair(win, order);
    auto it = cache.find(key);
    if (it != cache.end()) return *it->second;
    auto s = std::make_unique<Savgol>();
    s->win = win;
    s->half = win / 2;
    std::vector<long double> pos(win), span(win), at_head(s->half), at_tail(s->half);
    for (size_t i = 0; i < win; i++) {
        pos[i] = (long double)(long(i) - long(s->half));
        span[i] = (long double)i;
    }
    s->centre = hat_rows(pos, order, {0.0L});
    for (size_t i = 0; i < s->half; i++) {
        at_head[i] = (long double)i;
        at_tail[i] = (long double)(win - s->half + i);
    }
    s->head = hat_rows(span, order, at_head);
    s->tail = hat_rows(span, order, at_tail);
    return *cache.emplace(key, std::move(s)).first->second;
}

// farsense.savgol on one real column (window <= n).
void savgol(const double* x, size_t n, const Savgol& s, double* out) {
    const size_t w = s.win, h = s.half;
    // out[t] = sum_i x[t - h + i] c[i], summed over i in order for every t at once (the t loop vectorises)
    double* o = out + h;
    const size_t m = n - 2 * h;
    std::fill(o, o + m, 0.0);
    for (size_t i = 0; i < w; i++) {
        const double c = s.centre[i];
        const double* xs = x + i;
        for (size_t t = 0; t < m; t++) o[t] += xs[t] * c;
    }
    for (size_t r = 0; r < h; r++) {
        double a = 0, b = 0;
        const double *xh = x, *xt = x + (n - w);
        for (size_t i = 0; i < w; i++) {
            a += s.head[r * w + i] * xh[i];
            b += s.tail[r * w + i] * xt[i];
        }
        out[r] = a;
        out[n - h + r] = b;
    }
}

// Cut points between window edges and each window's first / one-past-last stretch (tfm_phys_fast._edges).
void edges(const std::vector<size_t>& starts, size_t win, size_t n, std::vector<size_t>& cut, std::vector<size_t>& i0,
           std::vector<size_t>& i1) {
    cut.assign({0, n});
    for (size_t s : starts) {
        cut.push_back(s);
        cut.push_back(s + win);
    }
    std::sort(cut.begin(), cut.end());
    cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
    while (!cut.empty() && cut.back() > n) cut.pop_back();
    i0.resize(starts.size());
    i1.resize(starts.size());
    for (size_t i = 0; i < starts.size(); i++) {
        i0[i] = size_t(std::lower_bound(cut.begin(), cut.end(), starts[i]) - cut.begin());
        i1[i] = size_t(std::lower_bound(cut.begin(), cut.end(), starts[i] + win) - cut.begin());
    }
}

// farsense.first_peak(r, fs, FS_BAND, positive_only=True): the first local maximum above zero in the breathing lags.
struct Peak {
    double lag_refined = NaN, height = NaN;
};

Peak first_peak(const std::vector<double>& r, double fs) {
    const long n = long(r.size());
    const long lag_lo = std::max(1L, pyround(fs * 60.0 / FS_BAND_HI));
    const long lag_hi = std::min(n - 2, pyround(fs * 60.0 / FS_BAND_LO));
    Peak out;
    for (long k = lag_lo; k <= lag_hi; k++) {
        if (r[k] > r[k - 1] && r[k] >= r[k + 1] && r[k] > 0) {
            const double e0 = 1.0 - double(k - 1) / double(n), e1 = 1.0 - double(k) / double(n),
                         e2 = 1.0 - double(k + 1) / double(n);
            const double a = r[k - 1] / e0, b = r[k] / e1, c = r[k + 1] / e2;
            const double denom = a - 2.0 * b + c;
            out.lag_refined = double(k) + (denom < 0 ? 0.5 * (a - c) / denom : 0.0);
            out.height = r[k];
            return out;
        }
    }
    return out;
}

// presence.fractional_motion: per sample pair, the subcarriers' mean |dz| / (mid magnitude + 1e-9), NaN if none finite.
std::vector<double> fractional_motion(const CMat& z) {
    PROF("fs.frac");
    const size_t n = z.n, m = z.m;
    std::vector<double> sum(n > 0 ? n - 1 : 0, 0.0), cnt(sum.size(), 0.0);
    for (size_t j = 0; j < m; j++) {
        const double *r = z.cr(j), *i = z.ci(j);
        for (size_t t = 0; t + 1 < n; t++) {
            const double ma = std::sqrt(r[t] * r[t] + i[t] * i[t]), mb = std::sqrt(r[t + 1] * r[t + 1] + i[t + 1] * i[t + 1]);
            const double dr = r[t + 1] - r[t], di = i[t + 1] - i[t];
            const double v = std::sqrt(dr * dr + di * di) / (0.5 * (mb + ma) + 1e-9);
            if (std::isfinite(v)) {
                sum[t] += v;
                cnt[t] += 1;
            }
        }
    }
    for (size_t t = 0; t < sum.size(); t++) sum[t] = cnt[t] > 0 ? sum[t] / cnt[t] : NaN;
    return sum;
}

// tfm_phys_fast.farsense_pk (= tfm_series._fs_windows): the FarSense breathing peak (and rate) of 10-s windows every
// 2 s, each held 2 s at the window's centre second.
std::pair<Row, Row> farsense_pk(const CMat& z, const std::vector<uint8_t>& fab, double fs, bool want_rpm) {
    PROF("fs");
    const size_t n = z.n, nsc = z.m, nc = 2 * nsc;
    const long win_l = std::min(std::max(long(MIN_WINDOW_SAMPLES), pyround(FS_WINDOW * fs)), long(n));
    const long hop = std::max(1L, pyround(FS_HOP * fs));
    const long lag_hi = pyround(fs * 60.0 / FS_BAND_LO);
    bool finite = true;
    for (size_t i = 0; i < z.re.size(); i++) finite &= std::isfinite(z.re[i]) && std::isfinite(z.im[i]);
    if (win_l < MIN_WINDOW_SAMPLES || lag_hi + 1 >= win_l || win_l > FS_FFT || !finite ||
        FS_BAND_HI / 60.0 >= fs / 2.0)
        throw std::runtime_error("FarSense: window outside the fast path (tfm_series._fs_windows)");
    const size_t win = size_t(win_l);
    // Savitzky-Golay smoothing of the real and imaginary planes, then [Re | Im] columns minus their means
    long sw = pyround(FS_SAVGOL_S * fs);
    if (sw % 2 == 0) sw += 1;
    const long floor_w = (FS_SAVGOL_ORDER + 2) % 2 ? FS_SAVGOL_ORDER + 2 : FS_SAVGOL_ORDER + 3;
    sw = std::max(sw, floor_w);
    std::vector<double> X(n * nc);   // column-major
        for (size_t j = 0; j < nsc; j++) {
        double *xr = X.data() + j * n, *xi = X.data() + (nsc + j) * n;
        if (sw > long(n)) {
            std::copy(z.cr(j), z.cr(j) + n, xr);
            std::copy(z.ci(j), z.ci(j) + n, xi);
        } else {
            const Savgol& sg = savgol_weights(size_t(sw), FS_SAVGOL_ORDER);
            savgol(z.cr(j), n, sg, xr);
            savgol(z.ci(j), n, sg, xi);
        }
    }
    for (size_t c = 0; c < nc; c++) {
        double* x = X.data() + c * n;
        double s = 0;
        for (size_t t = 0; t < n; t++) s += x[t];
        const double mu = s / double(n);
        for (size_t t = 0; t < n; t++) x[t] -= mu;
    }
    std::vector<size_t> starts;
    for (size_t s = 0; s + win <= n; s += size_t(hop)) starts.push_back(s);
    // the band's bins of the FS_FFT-point DFT
    std::vector<long> kb;
    for (long i = 0; i <= FS_FFT / 2; i++) {
        const double f = double(i) * fs / double(FS_FFT);
        if (f >= FS_BAND_LO / 60.0 && f <= FS_BAND_HI / 60.0) kb.push_back(i);
    }
    const size_t nk = kb.size();
    const PhaseLUT& L = PhaseLUT::get(FS_FFT);
    const size_t MASK = FS_FFT - 1;
    // in-band DFT of each stretch between window edges, at absolute phase: P = [cos; sin] rows x columns
    std::vector<size_t> cut, i0, i1;
    edges(starts, win, n, cut, i0, i1);
    const size_t nseg = cut.size() - 1;
    // (sample by sample, every column at once: each sum still runs over the stretch's samples in order)
    std::vector<double> Xr(n * nc);   // row-major copy
    for (size_t c = 0; c < nc; c++)
        for (size_t t = 0; t < n; t++) Xr[t * nc + c] = X[c * n + t];
    std::vector<double> seg(nseg * 2 * nk * nc, 0.0);
    for (size_t sgi = 0; sgi < nseg; sgi++) {
        PROF("fs.stretch_dft");
        const size_t a = cut[sgi], b = cut[sgi + 1];
        double* P = seg.data() + sgi * 2 * nk * nc;
        // a block of KB band bins at a time: their sums stay in L1 while the stretch's rows stream past
        constexpr size_t KB = 4;
        for (size_t k0 = 0; k0 < nk; k0 += KB) {
            const size_t k1 = std::min(nk, k0 + KB);
            for (size_t t = a; t < b; t++) {
                const double* __restrict xr = Xr.data() + t * nc;
                for (size_t k = k0; k < k1; k++) {
                    const size_t idx = size_t(kb[k]) * t & MASK;
                    const double cv = L.c[idx], sv = L.s[idx];
                    double* __restrict pc = P + k * nc;
                    double* __restrict ps = P + (nk + k) * nc;
                    for (size_t c = 0; c < nc; c++) {
                        pc[c] += cv * xr[c];
                        ps[c] += sv * xr[c];
                    }
                }
            }
        }
    }
    // the window mean's DFT per unit (pairwise sums, as numpy's .sum(1))
    std::vector<double> Dwr(nk), Dwi(nk), tmp_c(win), tmp_s(win);
    for (size_t k = 0; k < nk; k++) {
        for (size_t q = 0; q < win; q++) {
            const size_t idx = size_t(kb[k]) * q & MASK;
            tmp_c[q] = L.c[idx];
            tmp_s[q] = L.s[idx];
        }
        Dwr[k] = pairwise_sum(tmp_c.data(), win);
        Dwi[k] = -pairwise_sum(tmp_s.data(), win);
    }
    // projection angles; the energy's basis in float32 as the Python's matmul
    const int half = (FS_THETA + 1) / 2;
    std::vector<double> cth(FS_THETA), sth(FS_THETA), cc(FS_THETA), ss(FS_THETA), cs(FS_THETA);
    for (int t = 0; t < FS_THETA; t++) {
        const double th = double(t) * (2.0 * PI / double(FS_THETA));
        cth[t] = std::cos(th);
        sth[t] = std::sin(th);
        cc[t] = cth[t] * cth[t];
        ss[t] = sth[t] * sth[t];
        cs[t] = cth[t] * sth[t];
    }
    std::vector<float> b0(half), b1(half), b2(half);
    for (int t = 0; t < half; t++) {
        b0[t] = float(cc[t]);
        b1[t] = float(ss[t]);
        b2[t] = float(cs[t]);
    }
    std::vector<double> frac;
    if (want_rpm) frac = fractional_motion(z);

    const size_t nw = starts.size();
    std::vector<uint8_t> unknown(nw, 0);
    std::vector<double> acf(nw, NaN), rp(nw, NaN);
    std::vector<double> Pw(2 * nk * nc), Fr(nk * nc), Fi(nk * nc), mu(nc);
    std::vector<float> peak(nsc * half), e(half);
    std::vector<double> bnr(nsc), patt(win * nsc);
    std::vector<int> best(nsc);
    size_t n2 = 1;
    while (n2 < 2 * win) n2 <<= 1;
    const FFT& fft = FFT::plan(n2);
    constexpr size_t SL = 2 * LANES;
    std::vector<double> bz(n2 * SL), spec(n2 / 2 + 1), rr(n2), ri(n2), rmsc(win), sel_w;
    for (size_t w = 0; w < nw; w++) {
        const size_t st = starts[w];
        size_t nfab = 0;
        for (size_t t = st; t < st + win; t++) nfab += fab[t];
        if (double(nfab) / double(win) > FS_MAX_GAP) {
            unknown[w] = 1;
            continue;
        }
        std::copy(seg.begin() + ptrdiff_t(i0[w] * 2 * nk * nc), seg.begin() + ptrdiff_t((i0[w] + 1) * 2 * nk * nc),
                  Pw.begin());
        for (size_t j = i0[w] + 1; j < i1[w]; j++) {
            const double* P = seg.data() + j * 2 * nk * nc;
            for (size_t q = 0; q < Pw.size(); q++) Pw[q] += P[q];
        }
        for (size_t c = 0; c < nc; c++) {
            const double* x = X.data() + c * n + st;
            double s = 0;
            for (size_t t = 0; t < win; t++) s += x[t];
            mu[c] = s / double(win);
        }
        for (size_t k = 0; k < nk; k++) {
            const size_t idx = size_t(kb[k]) * st & MASK;
            const double C = L.c[idx], S = L.s[idx];
            for (size_t c = 0; c < nc; c++) {
                const double pc = Pw[k * nc + c], psn = Pw[(nk + k) * nc + c];
                Fr[k * nc + c] = (pc * C + psn * S) - Dwr[k] * mu[c];
                Fi[k * nc + c] = (pc * S - psn * C) - Dwi[k] * mu[c];
            }
        }
        // per subcarrier: the in-band energy at each angle (float32), its maximum over the band
        PROF("fs.window");
        std::fill(peak.begin(), peak.end(), -std::numeric_limits<float>::infinity());
        for (size_t k = 0; k < nk; k++)
            for (size_t j = 0; j < nsc; j++) {
                const double ar = Fr[k * nc + j], ai = Fi[k * nc + j], brr = Fr[k * nc + nsc + j],
                             bii = Fi[k * nc + nsc + j];
                const float c0 = float(ar * ar + ai * ai), c1 = float(brr * brr + bii * bii),
                            c2 = float(2.0 * (ar * brr + ai * bii));
                // numpy's float32 matmul (OpenBLAS sgemm): a fused multiply-add chain over the three terms. With an
                // FMA instruction (aarch64, x86 with FMA) that is the float fma itself; without one, a float product
                // is exact in double, so each fma is the double sum rounded to float (the same value but when that
                // rounds twice onto a float midpoint, ~2^-28 of the time).
                float* __restrict pk = peak.data() + j * half;
#if defined(__FMA__) || defined(__aarch64__)
                for (int t = 0; t < half; t++)
                    pk[t] = std::max(pk[t], std::fma(c2, b2[t], std::fma(c1, b1[t], c0 * b0[t])));
#else
                const double d0 = c0, d1 = c1, d2 = c2;
                for (int t = 0; t < half; t++) {
                    const float e0 = float(d0 * double(b0[t]));
                    const float e1 = float(d1 * double(b1[t]) + double(e0));
                    const float en = float(d2 * double(b2[t]) + double(e1));
                    pk[t] = std::max(pk[t], en);
                }
#endif
            }
        // BNR per angle, the best angle, the projected pattern
        for (size_t j = 0; j < nsc; j++) {
            const double *x = X.data() + j * n + st, *y = X.data() + (nsc + j) * n + st;
            const double mx = mu[j], my = mu[nsc + j];
            double exx = 0, eyy = 0, exy = 0;
            for (size_t t = 0; t < win; t++) {
                const double a = x[t] - mx, b = y[t] - my;
                exx += a * a;
                eyy += b * b;
                exy += a * b;
            }
            int bt = 0;
            double bv = 0;
            for (int t = 0; t < FS_THETA; t++) {
                const double total = exx * cc[t] + eyy * ss[t] + 2.0 * exy * cs[t];
                const double one_sided = double(FS_FFT) * total / 2.0;
                const double pk = double(peak[j * half + (t < half ? t : t - half)]);
                double v = one_sided > 0 ? pk / one_sided : 0.0;
                if (!std::isfinite(v)) v = 0.0;
                if (t == 0 || v > bv) {
                    bt = t;
                    bv = v;
                }
            }
            best[j] = bt;
            bnr[j] = bv;
            double* p = patt.data() + j * win;
            const double c = cth[bt], s = sth[bt];
            for (size_t t = 0; t < win; t++) p[t] = (x[t] - mx) * c + (y[t] - my) * s;
        }
        // farsense.combine_autocorrelations: the BNR-weighted sum of the selected columns' normalised
        // autocorrelations, as one inverse transform of the weighted power spectra
        double eps = -std::numeric_limits<double>::infinity();
        for (double v : bnr) eps = std::max(eps, v);
        std::vector<size_t> sel;
        for (size_t j = 0; j < nsc; j++)
            if (std::isfinite(bnr[j]) && bnr[j] > 0 && bnr[j] > FS_KEEP * eps) sel.push_back(j);
        Peak pk;
        PROF("fs.combine");
        if (!sel.empty()) {
            std::fill(spec.begin(), spec.end(), 0.0);
            for (size_t s0 = 0; s0 < sel.size(); s0 += LANES) {
                const size_t nl = std::min(size_t(LANES), sel.size() - s0);
                for (size_t l = 0; l < size_t(LANES); l++) {
                    const double* p = patt.data() + sel[s0 + std::min(l, nl - 1)] * win;   // spare lanes: a copy
                    for (size_t t = 0; t < win; t++) {
                        bz[t * SL + l] = p[t];
                        bz[t * SL + LANES + l] = 0.0;
                    }
                }
                fft.forward_batch<LANES>(bz.data(), win);
                for (size_t l = 0; l < nl; l++) {
                    double ac = 0;
                    const size_t h2 = n2 / 2;
                    auto pw = [&](size_t k) {
                        const double a = bz[k * SL + l], b = bz[k * SL + LANES + l];
                        return a * a + b * b;
                    };
                    for (size_t k = 1; k < h2; k++) ac += pw(k);
                    double ac0 = (pw(0) + 2.0 * ac + pw(h2)) / double(n2);
                    if (ac0 <= 0) ac0 = 1.0;
                    const double wgt = bnr[sel[s0 + l]] / ac0;
                    for (size_t k = 0; k <= h2; k++) spec[k] += pw(k) * wgt;
                }
            }
            // irfft of the real, even spectrum
            for (size_t k = 0; k <= n2 / 2; k++) {
                rr[k] = spec[k];
                ri[k] = 0.0;
            }
            for (size_t k = n2 / 2 + 1; k < n2; k++) {
                rr[k] = spec[n2 - k];
                ri[k] = 0.0;
            }
            fft.inverse(rr.data(), ri.data());
            const double inv = 1.0 / double(n2);
            for (size_t t = 0; t < win; t++) rmsc[t] = rr[t] * inv;
            pk = first_peak(rmsc, fs);
            sel_w.resize(sel.size());
            for (size_t q = 0; q < sel.size(); q++) sel_w[q] = bnr[sel[q]];
            const double wsum = pairwise_sum(sel_w.data(), sel_w.size());
            const double pn = wsum > 0 ? pk.height / wsum : NaN;
            acf[w] = pn;
            if (want_rpm) {
                const size_t a = st, b = std::min(frac.size(), st + win - 1);
                std::vector<double> sf(frac.begin() + ptrdiff_t(a), frac.begin() + ptrdiff_t(b));
                const double level = sf.empty() ? NaN : nanmedian_inplace(sf.data(), sf.size());
                if (std::isfinite(level) && level <= FS_MOTION_HI && std::isfinite(pk.lag_refined) && pn >= FS_MIN_PEAK)
                    rp[w] = 60.0 * fs / pk.lag_refined;
            }
        } else {
            std::fill(rmsc.begin(), rmsc.end(), 0.0);
            pk = first_peak(rmsc, fs);
            acf[w] = NaN;   // no weights: pn is NaN
        }
    }
    // each window held FS_HOP one-second columns from its centre second
    const long h = pyround(FS_HOP);
    const long mlen = h * long(nw) - (h - 1);
    Row A = nan_row(), B = nan_row();
    for (long i = 0; i < mlen; i++) {
        const size_t wi = size_t(i / h);
        const long c = long(double(i) + FS_WINDOW / 2);
        if (c >= N_SEC) continue;
        A[size_t(c)] = unknown[wi] ? NaN : acf[wi];
        B[size_t(c)] = rp[wi];
    }
    return {A, B};
}

// ------------------------------------------------------------------------------------------------ breathing lines
// The chirp-z pieces for the n-point DFT of a W-sample series at the reference band's bins (tfm_phys_fast._czt_setup).
struct CZT {
    size_t M = 0, K = 0, sh = 0;
    std::vector<double> pre_r, pre_i, V_r, V_i, post_r, post_i, fk;
    std::vector<size_t> band;
    std::vector<double> hann;
};

const CZT& czt_setup(size_t W, size_t n, double fs) {
    thread_local std::map<std::tuple<size_t, size_t, double>, std::unique_ptr<CZT>> cache;
    auto key = std::make_tuple(W, n, fs);
    auto it = cache.find(key);
    if (it != cache.end()) return *it->second;
    if (cache.size() >= 8) cache.clear();
    auto z = std::make_unique<CZT>();
    const double val = 1.0 / (double(n) * (1.0 / fs));   // np.fft.rfftfreq
    long k0 = -1, k1 = -1;
    for (size_t k = 0; k <= n / 2; k++) {
        const double f = double(k) * val;
        if (f >= BS_REF_LO && f <= BS_REF_HI) {
            if (k0 < 0) k0 = long(k);
            k1 = long(k);
        }
    }
    const size_t K = size_t(k1 - k0 + 1);
    size_t M = 1;
    while (M < 2 * W + K - 2) M <<= 1;
    z->M = M;
    z->K = K;
    z->sh = W - 1;
    const long two_n = 2 * long(n);
    auto ang = [&](long j) { return PI * double((j * j) % two_n) / double(n); };
    z->pre_r.resize(W);
    z->pre_i.resize(W);
    for (size_t t = 0; t < W; t++) {
        const double a = ang(long(t));
        z->pre_r[t] = std::cos(a);
        z->pre_i[t] = -std::sin(a);
    }
    z->V_r.assign(M, 0.0);
    z->V_i.assign(M, 0.0);
    long q = 0;
    for (long j = k0 - (long(W) - 1); j < k0 + long(K); j++, q++) {
        const double a = ang(j);
        z->V_r[size_t(q)] = std::cos(a);
        z->V_i[size_t(q)] = std::sin(a);
    }
    FFT::plan(M).forward(z->V_r.data(), z->V_i.data());
    z->post_r.resize(K);
    z->post_i.resize(K);
    z->fk.resize(K);
    for (size_t k = 0; k < K; k++) {
        const double a = ang(k0 + long(k));
        z->post_r[k] = std::cos(a);
        z->post_i[k] = -std::sin(a);
        z->fk[k] = double(size_t(k0) + k) * val;
        if (z->fk[k] >= BS_BAND_LO && z->fk[k] <= BS_BAND_HI) z->band.push_back(k);
    }
    z->hann.resize(W);   // np.hanning
    for (size_t t = 0; t < W; t++) {
        const double nn = double(1 - long(W) + 2 * long(t));
        z->hann[t] = W > 1 ? 0.5 + 0.5 * std::cos(PI * nn / double(W - 1)) : 1.0;
    }
    return *cache.emplace(key, std::move(z)).first->second;
}

// tfm_phys_fast._prominences on 8 columns of Y (W x 8, column-major): (ln prominence, Hz) per column.
void prominences(std::vector<double>& Y, size_t W, double fs, double* v, double* fr) {
    PROF("bs.prominences");
    const size_t n = std::max(W, size_t(std::ceil(fs / BS_RES)));
    const CZT& z = czt_setup(W, n, fs);
    // linear detrend (least squares on t = 0..W-1) and the Hann window
    const double tm = double(W - 1) / 2.0;
    double stt = 0;
    for (size_t t = 0; t < W; t++) stt += (double(t) - tm) * (double(t) - tm);
    constexpr size_t SL = 2 * LANES;
    std::vector<double> bz(z.M * SL, 0.0);
    for (int c = 0; c < BS_COMPONENTS; c++) {
        double* y = Y.data() + size_t(c) * W;
        double sy = 0;
        for (size_t t = 0; t < W; t++) sy += y[t];
        const double ym = sy / double(W);
        double sty = 0;
        for (size_t t = 0; t < W; t++) sty += (double(t) - tm) * (y[t] - ym);
        const double slope = sty / stt, icpt = ym - slope * tm;
        for (size_t t = 0; t < W; t++) {
            const double d = (y[t] - (slope * double(t) + icpt)) * z.hann[t];
            bz[t * SL + size_t(c)] = d * z.pre_r[t];
            bz[t * SL + LANES + size_t(c)] = d * z.pre_i[t];
        }
    }
    const FFT& fft = FFT::plan(z.M);
    fft.forward_batch<LANES>(bz.data(), W);
    for (size_t k = 0; k < z.M; k++) {
        const double vr = z.V_r[k], vi = z.V_i[k];
        double *re = bz.data() + k * SL, *im = re + LANES;
        for (int l = 0; l < LANES; l++) {
            const double a = re[l], b = im[l];
            re[l] = a * vr - b * vi;
            im[l] = a * vi + b * vr;
        }
    }
    fft.inverse_batch<LANES>(bz.data(), z.M);
    const double inv = 1.0 / double(z.M);
    std::vector<double> ps(z.K), ref;
    for (int c = 0; c < BS_COMPONENTS; c++) {
        for (size_t k = 0; k < z.K; k++) {
            const double cr = bz[(z.sh + k) * SL + size_t(c)] * inv, ci = bz[(z.sh + k) * SL + LANES + size_t(c)] * inv;
            const double pr = z.post_r[k] * cr - z.post_i[k] * ci, pi = z.post_r[k] * ci + z.post_i[k] * cr;
            ps[k] = pr * pr + pi * pi;
        }
        size_t ib = z.band[0];
        for (size_t b : z.band)
            if (ps[b] > ps[ib]) ib = b;
        ref.clear();
        for (size_t k = 0; k < z.K; k++)
            if (std::fabs(z.fk[k] - z.fk[ib]) > BS_GUARD) ref.push_back(ps[k]);
        v[c] = std::log(ps[ib] / (median_inplace(ref.data(), ref.size()) + 1e-30));
        fr[c] = z.fk[ib];
    }
}

// tfm_phys_fast.bs_lines: the strongest breathing prominence of the top principal components of [Re, Im] on 20-s
// windows every 4 s (bs_all) and its frequency (bs_f). Each window's covariance is summed from stretch Grams.
std::pair<Row, Row> bs_lines(const CMat& z, double fs) {
    PROF("bs");
    const size_t n = z.n, m = z.m, nc = 2 * m;
    const long W_l = pyround(BS_WINDOW * fs), st = pyround(BS_HOP * fs);
    Row a = nan_row(), f = nan_row();
    if (long(n) < W_l || m < size_t(BS_COMPONENTS)) return {a, f};
    const size_t W = size_t(W_l);
    std::vector<double> X(n * nc);
    for (size_t j = 0; j < m; j++) {
        std::copy(z.cr(j), z.cr(j) + n, X.data() + j * n);
        std::copy(z.ci(j), z.ci(j) + n, X.data() + (m + j) * n);
    }
    for (size_t c = 0; c < nc; c++) {
        double* x = X.data() + c * n;
        double s = 0;
        for (size_t t = 0; t < n; t++) s += x[t];
        const double mu = s / double(n);
        for (size_t t = 0; t < n; t++) x[t] -= mu;
    }
    std::vector<size_t> starts;
    for (size_t s = 0; s + W <= n; s += size_t(st)) starts.push_back(s);
    std::vector<size_t> cut, i0, i1;
    edges(starts, W, n, cut, i0, i1);
    const size_t nseg = cut.size() - 1;
    std::vector<double> Gs(nseg * nc * nc, 0.0), Xrow(n * nc);
    for (size_t c = 0; c < nc; c++)
        for (size_t t = 0; t < n; t++) Xrow[t * nc + c] = X[c * n + t];
    {
        PROF("bs.gram");
        for (size_t g = 0; g < nseg; g++) gram_add(Xrow.data(), nc, cut[g], cut[g + 1], Gs.data() + g * nc * nc);
    }
    std::vector<double> C(nc * nc), w(nc), V(nc * nc), mu(nc), Y(W * BS_COMPONENTS);
    for (size_t i = 0; i < starts.size(); i++) {
        const size_t s0 = starts[i];
        const long c = pyround((double(s0) + double(W) / 2.0) / fs);
        if (c >= N_SEC) continue;
        for (size_t p = 0; p < nc; p++) {
            const double* x = X.data() + p * n + s0;
            double s = 0;
            for (size_t t = 0; t < W; t++) s += x[t];
            mu[p] = s / double(W);
        }
        std::copy(Gs.begin() + ptrdiff_t(i0[i] * nc * nc), Gs.begin() + ptrdiff_t((i0[i] + 1) * nc * nc), C.begin());
        for (size_t g = i0[i] + 1; g < i1[i]; g++) {
            const double* Gm = Gs.data() + g * nc * nc;
            for (size_t q = 0; q < nc * nc; q++) C[q] += Gm[q];
        }
        for (size_t p = 0; p < nc; p++)
            for (size_t q = 0; q < nc; q++) C[p * nc + q] -= double(W) * (mu[p] * mu[q]);
        {
            PROF("bs.eigh");
            eigh_top(C.data(), nc, BS_COMPONENTS, w.data(), V.data());
        }
        // the top components: Xc @ V[:, ::-1][:, :8]
        PROF("bs.project");
        std::fill(Y.begin(), Y.end(), 0.0);
        for (int q = 0; q < BS_COMPONENTS; q++) {
            double* y = Y.data() + size_t(q) * W;
            for (size_t p = 0; p < nc; p++) {
                const double vp = V[p * BS_COMPONENTS + size_t(q)], mp = mu[p];
                const double* x = X.data() + p * n + s0;
                for (size_t t = 0; t < W; t++) y[t] += (x[t] - mp) * vp;
            }
        }
        double v[BS_COMPONENTS], fr[BS_COMPONENTS];
        prominences(Y, W, fs, v, fr);   // (profiled inside)
        int arg = 0;
        for (int q = 1; q < BS_COMPONENTS; q++)
            if (v[q] > v[arg] || (std::isnan(v[q]) && !std::isnan(v[arg]))) arg = q;
        a[size_t(c)] = v[arg];
        f[size_t(c)] = fr[arg];
    }
    return {a, f};
}

}  // namespace

// ------------------------------------------------------------------------------------------------ the series
Series series(const WindowGrid& G, Timings* tm, Pool* pool) {
    Timings local;
    Timings& T_ = tm ? *tm : local;
    const auto t_start = Clock::now();
    // Each task adds its own time to its stage, so the stages are CPU seconds whether the tasks of a phase run one
    // after another or on the pool's threads.
    auto timed = [](double& slot, auto&& f) {
        const auto a = Clock::now();
        f();
        slot += std::chrono::duration<double>(Clock::now() - a).count();
    };
    auto phase = [&](std::vector<std::function<void()>> tasks) {
        if (pool && pool->size() > 1) pool->run(tasks);
        else
            for (auto& t : tasks) t();
    };
    Series out;
    auto& X = out.X;
    Uniform u;
    CMat g;
    timed(T_.decode, [&] {
        u = uniform_times(G.tt);
        g = resample(ratio(G.h1, G.h0), G.tt, u);
        for (size_t i = 0; i < g.re.size(); i++)
            if (!std::isfinite(g.re[i]) || !std::isfinite(g.im[i]))
                throw std::runtime_error("the resampled ratio is not finite");
    });
    const double fs = u.fs;
    std::vector<double> A;
    timed(T_.steps, [&] { A = magnitudes(g); });

    // Phase 1: everything that does not need the swing period. (d[i]: task i's seconds, added to its stage after the
    // phase, so no two threads write one counter.)
    double d[6] = {};
    int T = 0;
    Row pk, bs_all;
    CMat res, resg;
    std::vector<double> Ar, e025;
    phase({
        [&] {
            timed(d[0], [&] {   // the swing period, and sT from the refine's step series at it
                std::vector<double> sT;
                T = swing_period(g, A, fs, sT);
                X[ST] = per_sec(sT.data(), sT.size(), long(T), fs);
            });
        },
        [&] {
            timed(d[1], [&] {   // s025 (its step series kept: plf_g's), s2, s5, lgrow
                const size_t L025 = plf_lag(fs);
                e025 = step_series(g, A, L025);
                X[S025] = per_sec(e025.data(), e025.size(), long(L025), fs);
                X[S2] = step_channel(g, A, size_t(std::max(1L, pyround(2.0 * fs))), fs);
                const Row s5 = step_channel(g, A, size_t(std::max(1L, pyround(5.0 * fs))), fs);
                for (int s = 0; s < N_SEC; s++)
                    X[LGROW][s] = (s5[s] > 0 && X[S025][s] > 0) ? std::log(s5[s] / X[S025][s]) : NaN;
            });
        },
        [&] { timed(d[2], [&] { std::tie(pk, X[RPM]) = farsense_pk(g, u.fab, fs, true); }); },
        [&] { timed(d[3], [&] { std::tie(bs_all, X[BS_F]) = bs_lines(g, fs); }); },
        [&] {
            timed(d[4], [&] {
                const CMat gg = resample(ratio(G.gated, G.h0), G.tt, u);
                resg = subspace_residual(gg, fs);
                Ar = magnitudes(resg);
                X[G15_RES] = step_channel(resg, Ar, size_t(pyround(P90_LAG * fs)), fs);
            });
        },
        [&] { timed(d[5], [&] { res = subspace_residual(g, fs); }); },
    });
    T_.steps += d[0] + d[1];
    T_.farsense += d[2];
    T_.bs += d[3];
    T_.reflection += d[4];
    T_.plf += d[5];
    // Phase 2: the swing period's plf channels and shares.
    double a = 0, ab = 0, e[3] = {};
    phase({
        [&] { timed(e[0], [&] { X[PLF_RES] = plf(step_series(res, magnitudes(res), plf_lag(fs)), T, fs); }); },
        [&] { timed(e[1], [&] { X[PLF_G] = plf(std::move(e025), T, fs); }); },
        [&] { timed(e[2], [&] { std::tie(a, ab) = swing_alphas(g, T, fs); }); },
    });
    T_.plf += e[0] + e[1];
    T_.swing += e[2];
    const double w = std::max(a, ab);
    X[SWING_AB].fill(ab);
    // Phase 3: what removes the swing (w x the swing-phase average); with no swing seen, pk_w / bs_w are pk / bs_all.
    // u_g15v removes a x resg's swing-phase average: with a = 0 that is resg itself (but for the sign of a zero, which
    // no step sees), so u_g15v is g15_res.
    CMat gw;
    if (w != 0) timed(T_.swing, [&] { gw = minus_sync(g, T, w); });
    double f[3] = {};
    std::vector<std::function<void()>> last;
    if (a == 0)
        X[U_G15V] = X[G15_RES];
    else
        last.push_back([&] {
            timed(f[0], [&] {
                X[U_G15V] = step_channel(minus_sync(resg, T, a), Ar, size_t(pyround(P90_LAG * fs)), fs);
            });
        });
    if (w == 0) {
        X[PK_W] = pk;
        X[BS_W] = bs_all;
    } else {
        last.push_back([&] { timed(f[1], [&] { X[PK_W] = farsense_pk(gw, u.fab, fs, false).first; }); });
        last.push_back([&] { timed(f[2], [&] { X[BS_W] = bs_lines(gw, fs).first; }); });
    }
    phase(std::move(last));
    T_.reflection += f[0];
    T_.farsense += f[1];
    T_.bs += f[2];
    const size_t K = G.tt.size();
    const double span = K > 1 ? G.tt[K - 1] - G.tt[0] : 0.0;
    out.T = T;
    out.fs = fs;
    out.T_s = double(T) / fs;
    out.swing_a = a;
    out.swing_ab = ab;
    out.w = w;
    out.rate_hz = span > 0 ? double(K - 1) / span : NaN;
    out.frames = K;
    out.samples = g.n;
    T_.series_wall += std::chrono::duration<double>(Clock::now() - t_start).count();
    return out;
}

}  // namespace csi
