#pragma once
// The only place that knows which BLAS library is used. Kernels include this header instead of cblas.h.

#include <cblas.h>

#include <climits>
#include <cstddef>
#include <stdexcept>
#include <string>

// OpenBLAS uses 32-bit integers for sizes (the LP64 interface).
using blas_int = int;

inline blas_int to_blas_int(std::size_t n)
{
    if (n > static_cast<std::size_t>(INT_MAX))
    {
        throw std::length_error("extent too large for the 32-bit BLAS interface");
    }
    return static_cast<blas_int>(n);
}

// Number of threads that one BLAS call may use. The setting is global: it holds for every kernel until changed.
// Note: in an OpenMP build of OpenBLAS this also changes omp_get_max_threads(), so every OpenMP region in our code
// states num_threads(...) explicitly.
void blas_set_threads(int threads);

// Version, CPU code path and threading model of the BLAS library, for --info and the CSV column `library`.
std::string blas_description();
