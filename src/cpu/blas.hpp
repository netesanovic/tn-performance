#pragma once
// The only place that knows which BLAS library is used. Kernels include this header instead of cblas.h.

#include <cblas.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

// OpenBLAS's integer type for sizes: 32-bit in the usual LP64 build, 64-bit in an ILP64 build.
using blas_int = blasint;

inline blas_int to_blas_int(std::size_t n)
{
    if (n > static_cast<std::size_t>(std::numeric_limits<blas_int>::max()))
    {
        throw std::length_error("extent too large for the BLAS integer type");
    }
    return static_cast<blas_int>(n);
}

// Number of threads that one BLAS call may use. The setting is global: it holds for every kernel until changed.
// Note: in an OpenMP build of OpenBLAS this also changes omp_get_max_threads(), so every OpenMP region in our code
// states num_threads(...) explicitly.
void blas_set_threads(int threads);

// Version, CPU code path and threading model of the BLAS library, for --info and the CSV column `library`.
std::string blas_description();
