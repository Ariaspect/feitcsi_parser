// Unit tests of the numeric building blocks, on randomised and boundary inputs: the FFT against a long-double DFT, the
// eigensolvers against their defining equations, the median network against std::nth_element, and the numpy
// semantics (round half to even, interp, percentile, complex division). `make test` builds and runs it (exit 1 on a
// failure).
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "eigen.hpp"
#include "fft.hpp"
#include "median.hpp"
#include "numeric.hpp"
#include "simd.hpp"

using namespace csi;

static int failures = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            failures++;                                     \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
        }                                                   \
    } while (0)

static std::mt19937_64 rng(12345);
static double gauss() { return std::normal_distribution<double>()(rng); }

static void test_fft() {
    for (size_t n = 1; n <= 4096; n <<= 1)
        for (bool inv : {false, true}) {
            const FFT& f = FFT::plan(n);
            for (size_t used : {n, std::max<size_t>(1, n / 2), std::max<size_t>(1, n / 4), size_t(1), (n * 3) / 8 + 1}) {
                if (used > n) continue;
                constexpr int B = 8;
                std::vector<double> z(n * 2 * B), x(n * 2 * B, 0.0);
                for (size_t k = 0; k < used; k++)
                    for (int l = 0; l < 2 * B; l++) x[k * 2 * B + l] = gauss();
                for (size_t k = 0; k < n * 2 * B; k++) z[k] = k < used * 2 * B ? x[k] : 1e300;   // garbage past used
                if (inv) f.inverse_batch<B>(z.data(), used);
                else f.forward_batch<B>(z.data(), used);
                double err = 0, scale = 0;
                const size_t kstep = n <= 256 ? 1 : 13;   // (a long-double DFT is O(n^2): spot-check the long ones)
                for (int l = 0; l < B; l += n <= 256 ? 1 : 7)
                    for (size_t k = 0; k < n; k += kstep) {
                        long double sr = 0, si = 0;
                        for (size_t j = 0; j < used; j++) {
                            const long double a = (inv ? 2 : -2) * 3.14159265358979323846264338327950288L *
                                                  (long double)((j * k) % n) / (long double)n;
                            const long double xr = x[j * 2 * B + l], xi = x[j * 2 * B + B + l];
                            sr += xr * std::cos(a) - xi * std::sin(a);
                            si += xr * std::sin(a) + xi * std::cos(a);
                        }
                        err = std::max(err, double(std::fabs(sr - z[k * 2 * B + l]) + std::fabs(si - z[k * 2 * B + B + l])));
                        scale = std::max(scale, double(std::fabs(sr) + std::fabs(si)));
                    }
                CHECK(err <= 1e-13 * std::max(1.0, scale) * std::log2(double(n) + 1), "fft n=%zu used=%zu inv=%d err %g",
                      n, used, int(inv), err);
            }
        }
    // the one-transform form equals the batched one
    const FFT& f = FFT::plan(64);
    std::vector<double> re(64), im(64), z(128);
    for (int k = 0; k < 64; k++) {
        re[k] = z[2 * k] = gauss();
        im[k] = z[2 * k + 1] = gauss();
    }
    f.forward(re.data(), im.data());
    f.forward_batch<1>(z.data(), 64);
    for (int k = 0; k < 64; k++) CHECK(re[k] == z[2 * k] && im[k] == z[2 * k + 1], "scalar vs batch at %d", k);
}

static void check_eigen(const std::vector<double>& A, size_t n, const char* what) {
    std::vector<double> w(n), V(n * n);
    eigh_sym(A.data(), n, w.data(), V.data());
    double anorm = 0;
    for (double a : A) anorm = std::max(anorm, std::fabs(a));
    anorm = std::max(anorm, 1e-300);
    double res = 0, orth = 0;
    for (size_t c = 0; c < n; c++) {
        if (c > 0) CHECK(w[c - 1] <= w[c], "%s: eigenvalues not ascending", what);
        for (size_t i = 0; i < n; i++) {
            double av = 0;
            for (size_t j = 0; j < n; j++) av += A[i * n + j] * V[j * n + c];
            res = std::max(res, std::fabs(av - w[c] * V[i * n + c]));
        }
        for (size_t d = 0; d < n; d++) {
            double dot = 0;
            for (size_t i = 0; i < n; i++) dot += V[i * n + c] * V[i * n + d];
            orth = std::max(orth, std::fabs(dot - (c == d ? 1.0 : 0.0)));
        }
    }
    CHECK(res <= 1e-12 * anorm * double(n), "%s n=%zu: |AV - VL| %g", what, n, res);
    CHECK(orth <= 1e-12 * double(n), "%s n=%zu: |V'V - I| %g", what, n, orth);
    // the top-k form: same eigenvalues, and the same invariant subspace where the gap below it is clear
    for (size_t k : {size_t(1), std::min<size_t>(n, 4), std::min<size_t>(n, 8)}) {
        std::vector<double> wk(k), Vk(n * k);
        eigh_top(A.data(), n, k, wk.data(), Vk.data());
        for (size_t q = 0; q < k; q++) CHECK(std::fabs(wk[q] - w[n - 1 - q]) <= 1e-12 * anorm * double(n), "%s top-%zu eigenvalue %zu", what, k, q);
        double kres = 0;
        for (size_t q = 0; q < k; q++)
            for (size_t i = 0; i < n; i++) {
                double av = 0;
                for (size_t j = 0; j < n; j++) av += A[i * n + j] * Vk[j * k + q];
                kres = std::max(kres, std::fabs(av - wk[q] * Vk[i * k + q]));
            }
        CHECK(kres <= 1e-12 * anorm * double(n), "%s n=%zu top-%zu: |AV - VL| %g", what, n, k, kres);
    }
}

static void test_eigen() {
    for (size_t n : {1, 2, 3, 5, 8, 31, 62, 64}) {
        std::vector<double> A(n * n);
        for (size_t i = 0; i < n; i++)   // random symmetric
            for (size_t j = 0; j <= i; j++) A[i * n + j] = A[j * n + i] = gauss();
        check_eigen(A, n, "random");
        std::vector<double> X(3 * n * n, 0.0), G(n * n, 0.0);   // a covariance (positive semi-definite, rank-deficient)
        for (auto& x : X) x = gauss();
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++)
                for (size_t t = 0; t < std::min<size_t>(3, n); t++) G[i * n + j] += X[t * n + i] * X[t * n + j];
        check_eigen(G, n, "rank<=3");
        std::vector<double> D(n * n, 0.0), Z(n * n, 0.0);   // diagonal with repeats; zero
        for (size_t i = 0; i < n; i++) D[i * n + i] = double(i % 3);
        check_eigen(D, n, "diagonal");
        check_eigen(Z, n, "zero");
    }
}

static void test_median_net() {
    for (int m = 1; m <= 70; m++) {
        const MedianNet& net = median_net(m);
        for (int trial = 0; trial < 200; trial++) {
            std::vector<double> v(static_cast<size_t>(m));
            for (auto& x : v) x = trial % 3 == 0 ? double(rng() % 4) : gauss();   // ties too
            std::vector<double> w = v;
            for (auto [a, b] : net.ce) {
                if (w[size_t(b)] < w[size_t(a)]) std::swap(w[size_t(a)], w[size_t(b)]);
            }
            const double got = (w[size_t(net.lo)] + w[size_t(net.hi)]) / 2.0;
            std::vector<double> u = v;
            const double want = median_inplace(u.data(), u.size());
            CHECK(got == want, "median net m=%d: %g vs %g", m, got, want);
        }
    }
    // the SIMD compare-swap
    double a[8], b[8];
    for (int l = 0; l < 8; l++) {
        a[l] = gauss();
        b[l] = gauss();
    }
    double a0[8], b0[8];
    std::copy(a, a + 8, a0);
    std::copy(b, b + 8, b0);
    compare_swap8(a, b);
    for (int l = 0; l < 8; l++) CHECK(a[l] == std::min(a0[l], b0[l]) && b[l] == std::max(a0[l], b0[l]), "compare_swap8 lane %d", l);
}

static void test_numpy_semantics() {
    // Python's round: half to even
    const double xs[] = {0.5, 1.5, 2.5, -0.5, -1.5, 41.5, 42.5, 0.49999999999999994, 2.0000000000000004};
    const long want[] = {0, 2, 2, 0, -2, 42, 42, 0, 2};
    for (size_t i = 0; i < std::size(xs); i++) CHECK(pyround(xs[i]) == want[i], "pyround(%.17g) = %ld", xs[i], pyround(xs[i]));
    // pairwise sum: exact on integers, and the block structure for n < 8 / <= 128 / larger
    for (size_t n : {0, 1, 7, 8, 9, 128, 129, 1000}) {
        std::vector<double> v(n);
        for (size_t i = 0; i < n; i++) v[i] = double(i);
        CHECK(pairwise_sum(v.data(), n) == double(n * (n ? n - 1 : 0) / 2), "pairwise_sum n=%zu", n);
    }
    CHECK(std::signbit(pairwise_sum(nullptr, 0)), "empty sum is -0.0 as numpy's");
    // median / nanmedian
    double m1[] = {3, 1, 2};
    CHECK(median_inplace(m1, 3) == 2, "median odd");
    double m2[] = {4, 1, 3, 2};
    CHECK(median_inplace(m2, 4) == 2.5, "median even");
    double m3[] = {NaN, 5, NaN, 1};
    CHECK(nanmedian_inplace(m3, 4) == 3, "nanmedian");
    double m4[] = {NaN, NaN};
    CHECK(std::isnan(nanmedian_inplace(m4, 2)), "nanmedian all NaN");
    // percentile (linear): numpy.percentile([1, 2, 3, 4, 5], 95) = 4.8; of [1, 10] at 95 = 9.55
    double p1[] = {5, 1, 4, 2, 3};
    CHECK(std::fabs(percentile_inplace(p1, 5, 95.0) - 4.8) < 1e-12, "percentile 5");
    double p2[] = {10, 1};
    CHECK(std::fabs(percentile_inplace(p2, 2, 95.0) - 9.55) < 1e-12, "percentile 2");
    double p3[] = {7};
    CHECK(percentile_inplace(p3, 1, 95.0) == 7, "percentile 1");
    // interp: below / above the range, exact knots, repeated knots (the last of equal xp)
    const double xp[] = {0, 1, 1, 2}, fp[] = {0, 10, 20, 30};
    const double x[] = {-1, 0, 0.5, 1, 1.5, 2, 3};
    const double wantv[] = {0, 0, 5, 20, 25, 30, 30};
    double out[7];
    interp_sorted(x, 7, xp, fp, 4, out);
    for (int i = 0; i < 7; i++) CHECK(out[i] == wantv[i], "interp at %g: %g vs %g", x[i], out[i], wantv[i]);
    // complex division (Smith): exact cases and both branches
    double qr, qi;
    cdiv(1, 0, 0, 1, qr, qi);
    CHECK(qr == 0 && qi == -1, "1 / i");
    cdiv(3, 4, 3, 4, qr, qi);
    CHECK(qr == 1 && qi == 0, "z / z");
    cdiv(1, 1, 0, 0, qr, qi);
    CHECK(std::isinf(qr) && std::isinf(qi), "x / 0 is inf as numpy's");
    for (int t = 0; t < 1000; t++) {
        const double ar = gauss(), ai = gauss(), br = gauss(), bi = gauss();
        cdiv(ar, ai, br, bi, qr, qi);
        const double d = br * br + bi * bi;
        CHECK(std::fabs(qr - (ar * br + ai * bi) / d) <= 1e-12 * (1 + std::fabs(qr)) &&
                  std::fabs(qi - (ai * br - ar * bi) / d) <= 1e-12 * (1 + std::fabs(qi)),
              "cdiv random");
    }
}

int main() {
    test_fft();
    test_eigen();
    test_median_net();
    test_numpy_semantics();
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "ok", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
