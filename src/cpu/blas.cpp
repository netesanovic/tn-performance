#include "cpu/blas.hpp"

#include <string>

// cblas.h comes from OpenBLAS only if it defines OPENBLAS_VERSION (through openblas_config.h).
// Another cblas.h would compile but not match the library we link.
#if !defined(OPENBLAS_VERSION)
#error "cblas.h is not the OpenBLAS header; check the include path found by CMake (TN_CBLAS_INCLUDE)"
#endif

void blas_set_threads(int threads)
{
    openblas_set_num_threads(threads);
}

std::string blas_description()
{
    const int parallel = openblas_get_parallel();
    const char *threading = parallel == 2 ? "OpenMP" : parallel == 1 ? "pthreads" : "sequential";
    std::string config = openblas_get_config();
    // The configuration string starts with "OpenBLAS <version>" and lists the build options.
    while (!config.empty() && config.front() == ' ')
    {
        config.erase(config.begin());
    }
    return config + "; core " + openblas_get_corename() + "; threading " + threading;
}
