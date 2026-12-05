// Symmetric eigendecomposition (Householder tridiagonalisation + implicit QL, EISPACK tred2 / tql2 as in JAMA), in place
// of LAPACK's eigh for the small matrices the series decomposes: the 62 x 62 [Re, Im] covariance of the breathing lines
// and the 31 x 31 Hermitian high-pass covariance (as its 62 x 62 real form).
#pragma once

#include <cstddef>
#include <vector>

namespace csi {

// A (n x n, row-major, symmetric; read in full) -> eigenvalues ascending in w, eigenvectors as the columns of V
// (row-major n x n). Workspace is the caller's.
void eigh_sym(const double* A, size_t n, double* w, double* V);

// The k eigenvectors of the largest eigenvalues only (Vk: n x k row-major, the largest first; w: their eigenvalues,
// descending). The same tridiagonalisation and QL iterations as eigh_sym, but the QL rotations are applied to those k
// unit vectors, then the Householder reflectors, instead of either being accumulated into an n x n matrix.
void eigh_top(const double* A, size_t n, size_t k, double* w, double* Vk);

}  // namespace csi
