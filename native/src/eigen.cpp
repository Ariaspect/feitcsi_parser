#include "eigen.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace csi {

namespace {

// Householder reduction to tridiagonal form (d: diagonal, e: subdiagonal in e[1..n-1]), V the transformation. V is
// stored transposed (element (i, j) at V[j * n + i]): JAMA's inner loops run down a column, which is then contiguous.
// The input is symmetric, so its transpose is itself; callers read the result through the same accessor.
// With `hv` non-null the transformation is not accumulated: V keeps the Householder vectors (vector i + 1 in rows
// 0..i of column i + 1) and hv their h (hv[i + 1]), for apply_reflectors.
void tred2(size_t n, double* V, double* d, double* e, double* hv = nullptr) {
    auto v = [&](size_t i, size_t j) -> double& { return V[j * n + i]; };
    for (size_t j = 0; j < n; j++) d[j] = v(n - 1, j);
    for (size_t i = n - 1; i > 0; i--) {
        double scale = 0.0, h = 0.0;
        for (size_t k = 0; k < i; k++) scale += std::fabs(d[k]);
        if (scale == 0.0) {
            e[i] = d[i - 1];
            for (size_t j = 0; j < i; j++) {
                d[j] = v(i - 1, j);
                v(i, j) = 0.0;
                v(j, i) = 0.0;
            }
        } else {
            for (size_t k = 0; k < i; k++) {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            double f = d[i - 1];
            double g = std::sqrt(h);
            if (f > 0) g = -g;
            e[i] = scale * g;
            h = h - f * g;
            d[i - 1] = f - g;
            for (size_t j = 0; j < i; j++) e[j] = 0.0;
            for (size_t j = 0; j < i; j++) {
                f = d[j];
                v(j, i) = f;
                g = e[j] + v(j, j) * f;
                const double* __restrict col = &v(0, j);
                for (size_t k = j + 1; k <= i - 1; k++) g += col[k] * d[k];
                double* __restrict ek = e;
                for (size_t k = j + 1; k <= i - 1; k++) ek[k] += col[k] * f;
                e[j] = g;
            }
            f = 0.0;
            for (size_t j = 0; j < i; j++) {
                e[j] /= h;
                f += e[j] * d[j];
            }
            const double hh = f / (h + h);
            for (size_t j = 0; j < i; j++) e[j] -= hh * d[j];
            for (size_t j = 0; j < i; j++) {
                f = d[j];
                g = e[j];
                for (size_t k = j; k <= i - 1; k++) v(k, j) -= (f * e[k] + g * d[k]);
                d[j] = v(i - 1, j);
                v(i, j) = 0.0;
            }
        }
        d[i] = h;
    }
    if (hv) {
        for (size_t i = 0; i < n; i++) {
            hv[i] = d[i];
            d[i] = v(i, i);
        }
        e[0] = 0.0;
        return;
    }
    for (size_t i = 0; i + 1 < n; i++) {
        v(n - 1, i) = v(i, i);
        v(i, i) = 1.0;
        const double h = d[i + 1];
        if (h != 0.0) {
            for (size_t k = 0; k <= i; k++) d[k] = v(k, i + 1) / h;
            for (size_t j = 0; j <= i; j++) {
                double g = 0.0;
                for (size_t k = 0; k <= i; k++) g += v(k, i + 1) * v(k, j);
                for (size_t k = 0; k <= i; k++) v(k, j) -= g * d[k];
            }
        }
        for (size_t k = 0; k <= i; k++) v(k, i + 1) = 0.0;
    }
    for (size_t j = 0; j < n; j++) {
        d[j] = v(n - 1, j);
        v(n - 1, j) = 0.0;
    }
    v(n - 1, n - 1) = 1.0;
    e[0] = 0.0;
}

struct Rot {
    size_t i;
    double c, s;
};

// Implicit QL on the tridiagonal (d, e), accumulating into V -- or, with V null, recording the plane rotations in
// `rot` (V G_1 G_2 ... is the accumulated form); eigenvalues sorted ascending with their vectors, `order` the sort's
// permutation (position p holds what was column order[p]).
void tql2(size_t n, double* V, double* d, double* e, std::vector<Rot>* rot, std::vector<size_t>* order) {
    auto v = [&](size_t i, size_t j) -> double& { return V[i * n + j]; };
    for (size_t i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    double f = 0.0, tst1 = 0.0;
    const double eps = std::ldexp(1.0, -52);
    for (size_t l = 0; l < n; l++) {
        tst1 = std::max(tst1, std::fabs(d[l]) + std::fabs(e[l]));
        size_t m = l;
        while (m < n) {
            if (std::fabs(e[m]) <= eps * tst1) break;
            m++;
        }
        if (m > l) {
            int iter = 0;
            do {
                iter++;
                double g = d[l];
                double p = (d[l + 1] - g) / (2.0 * e[l]);
                double r = std::hypot(p, 1.0);
                if (p < 0) r = -r;
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                const double dl1 = d[l + 1];
                double h = g - d[l];
                for (size_t i = l + 2; i < n; i++) d[i] -= h;
                f = f + h;
                p = d[m];
                double c = 1.0, c2 = c, c3 = c;
                const double el1 = e[l + 1];
                double s = 0.0, s2 = 0.0;
                for (size_t ii = m; ii-- > l;) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[ii];
                    h = c * p;
                    r = std::hypot(p, e[ii]);
                    e[ii + 1] = s * r;
                    s = e[ii] / r;
                    c = p / r;
                    p = c * d[ii] - s * g;
                    d[ii + 1] = h + s * (c * g + s * d[ii]);
                    if (V)
                        for (size_t k = 0; k < n; k++) {
                            h = v(k, ii + 1);
                            v(k, ii + 1) = s * v(k, ii) + c * h;
                            v(k, ii) = c * v(k, ii) - s * h;
                        }
                    else
                        rot->push_back({ii, c, s});
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
            } while (std::fabs(e[l]) > eps * tst1 && iter < 64);
        }
        d[l] = d[l] + f;
        e[l] = 0.0;
    }
    if (order) {
        order->resize(n);
        for (size_t i = 0; i < n; i++) (*order)[i] = i;
    }
    for (size_t i = 0; i + 1 < n; i++) {
        size_t k = i;
        double p = d[i];
        for (size_t j = i + 1; j < n; j++)
            if (d[j] < p) {
                k = j;
                p = d[j];
            }
        if (k != i) {
            d[k] = d[i];
            d[i] = p;
            if (V)
                for (size_t j = 0; j < n; j++) std::swap(v(j, i), v(j, k));
            if (order) std::swap((*order)[i], (*order)[k]);
        }
    }
}

}  // namespace

void eigh_sym(const double* A, size_t n, double* w, double* V) {
    std::copy(A, A + n * n, V);
    std::vector<double> e(n);
    tred2(n, V, w, e.data());
    for (size_t i = 0; i < n; i++)   // tred2 leaves V transposed
        for (size_t j = 0; j < i; j++) std::swap(V[i * n + j], V[j * n + i]);
    tql2(n, V, w, e.data(), nullptr, nullptr);
}

// Y (n x k, row-major) <- Q Y for the Q tred2 would have accumulated: Q = H_{n-1} ... H_1, so the reflectors go on in
// the order tred2's accumulation takes them, each as it does it (g = u'y, then y_j -= g (u_j / h)).
void apply_reflectors(size_t n, const double* V, const double* hv, size_t k, double* Y) {
    std::vector<double> g(k);
    for (size_t i = 0; i + 1 < n; i++) {
        const double h = hv[i + 1];
        if (h == 0.0) continue;
        const double* u = V + (i + 1) * n;   // rows 0..i of column i + 1 (tred2's storage is transposed)
        std::fill(g.begin(), g.end(), 0.0);
        for (size_t r = 0; r <= i; r++) {
            const double ur = u[r];
            const double* __restrict y = Y + r * k;
            for (size_t q = 0; q < k; q++) g[q] += ur * y[q];
        }
        for (size_t r = 0; r <= i; r++) {
            const double dr = u[r] / h;
            double* __restrict y = Y + r * k;
            for (size_t q = 0; q < k; q++) y[q] -= g[q] * dr;
        }
    }
}

void eigh_top(const double* A, size_t n, size_t k, double* w, double* Vk) {
    thread_local std::vector<double> Q, d, e, Y, hv;
    thread_local std::vector<Rot> rot;
    thread_local std::vector<size_t> order;
    Q.assign(A, A + n * n);
    d.resize(n);
    e.resize(n);
    hv.resize(n);
    rot.clear();
    tred2(n, Q.data(), d.data(), e.data(), hv.data());
    tql2(n, nullptr, d.data(), e.data(), &rot, &order);
    // the k unit vectors of the largest eigenvalues, back through the rotations (last first), then through Q
    Y.assign(n * k, 0.0);
    for (size_t q = 0; q < k; q++) {
        Y[order[n - 1 - q] * k + q] = 1.0;
        w[q] = d[n - 1 - q];
    }
    for (size_t r = rot.size(); r-- > 0;) {
        const size_t i = rot[r].i;
        const double c = rot[r].c, s = rot[r].s;
        double* __restrict y0 = Y.data() + i * k;
        double* __restrict y1 = y0 + k;
        for (size_t q = 0; q < k; q++) {
            const double a = y0[q], b = y1[q];
            y0[q] = c * a + s * b;
            y1[q] = -s * a + c * b;
        }
    }
    apply_reflectors(n, Q.data(), hv.data(), k, Y.data());
    std::copy(Y.begin(), Y.end(), Vk);
}

}  // namespace csi
