#include "memory.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

#include <omp.h>

#if defined(TN_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace
{
constexpr std::size_t alignment = 64; // one cache line, and the width of an AVX-512 register

#if defined(TN_HAVE_CUDA)
void check_cuda(cudaError_t status, const char *what)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(status));
    }
}
#endif

// SplitMix64 finaliser: turns a counter into well-mixed 64 random bits.
std::uint64_t mix(std::uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Uniform in [-1, 1): the top 53 bits give a double in [0, 1).
double random_value(std::uint64_t seed_hash, std::uint64_t index)
{
    const double unit = static_cast<double>(mix(seed_hash + index) >> 11) * 0x1.0p-53;
    return 2.0 * unit - 1.0;
}
} // namespace

Buffer::Buffer(Space space, std::size_t n) : space_(space), n_(n)
{
    if (n == 0)
    {
        return;
    }
    if (n > SIZE_MAX / sizeof(double))
    {
        throw std::length_error("buffer size overflows size_t");
    }
    const std::size_t bytes = n * sizeof(double);

    switch (space)
    {
    case Space::host:
        // Allocation only. The pages stay untouched until the first write.
        data_ = static_cast<double *>(::operator new(bytes, std::align_val_t(alignment)));
        break;
    case Space::host_pinned:
    case Space::device:
#if defined(TN_HAVE_CUDA)
    {
        void *p = nullptr;
        if (space == Space::host_pinned)
        {
            check_cuda(cudaMallocHost(&p, bytes), "cudaMallocHost");
        }
        else
        {
            check_cuda(cudaMalloc(&p, bytes), "cudaMalloc");
        }
        data_ = static_cast<double *>(p);
        break;
    }
#else
        throw std::runtime_error("this build has no CUDA support (configure with -DTN_ENABLE_CUDA=ON)");
#endif
    }
}

Buffer::~Buffer()
{
    if (data_ == nullptr)
    {
        return;
    }
    switch (space_)
    {
    case Space::host:
        ::operator delete(data_, std::align_val_t(alignment));
        break;
    case Space::host_pinned:
    case Space::device:
#if defined(TN_HAVE_CUDA)
    {
        // A destructor must not throw, so errors are only reported.
        const cudaError_t status = space_ == Space::host_pinned ? cudaFreeHost(data_) : cudaFree(data_);
        if (status != cudaSuccess)
        {
            std::fprintf(stderr, "warning: freeing GPU memory failed: %s\n", cudaGetErrorString(status));
        }
        break;
    }
#else
        break; // cannot happen: the constructor throws for these spaces
#endif
    }
}

void copy(Buffer &dst, const Buffer &src)
{
    if (dst.size() != src.size())
    {
        throw std::invalid_argument("copy: buffers differ in size");
    }
    if (dst.size() == 0)
    {
        return;
    }
    const std::size_t bytes = dst.size() * sizeof(double);
    if (dst.space() == Space::host && src.space() == Space::host)
    {
        std::memcpy(dst.data(), src.data(), bytes);
        return;
    }
#if defined(TN_HAVE_CUDA)
    // cudaMemcpyDefault derives the direction from the pointers (unified virtual addressing).
    check_cuda(cudaMemcpy(dst.data(), src.data(), bytes, cudaMemcpyDefault), "cudaMemcpy");
#else
    throw std::runtime_error("copy: GPU memory in a build without CUDA");
#endif
}

void synchronise(Space space)
{
#if defined(TN_HAVE_CUDA)
    if (space == Space::device)
    {
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }
#else
    (void)space;
#endif
}

std::string gpu_name()
{
#if defined(TN_HAVE_CUDA)
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    return properties.name;
#else
    throw std::runtime_error("this build has no CUDA support");
#endif
}

void fill_random(double *T, std::size_t n_outer, std::size_t slice, std::uint64_t seed, int threads, RowMap map)
{
    const std::uint64_t seed_hash = mix(seed);
#pragma omp parallel num_threads(threads)
    {
        const Range rows = touch_range(n_outer, map, omp_get_num_threads(), omp_get_thread_num());
        for (std::size_t o = rows.begin; o < rows.end; ++o)
        {
            double *row = T + o * slice;
            for (std::size_t s = 0; s < slice; ++s)
            {
                row[s] = random_value(seed_hash, o * slice + s);
            }
        }
    }
}

void fill_value(double *T, std::size_t n_outer, std::size_t slice, double value, int threads, RowMap map)
{
#pragma omp parallel num_threads(threads)
    {
        const Range rows = touch_range(n_outer, map, omp_get_num_threads(), omp_get_thread_num());
        for (std::size_t o = rows.begin; o < rows.end; ++o)
        {
            double *row = T + o * slice;
            for (std::size_t s = 0; s < slice; ++s)
            {
                row[s] = value;
            }
        }
    }
}
