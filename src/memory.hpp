#pragma once
// Memory buffers in host or GPU memory, copies between them, and parallel initialisation.
// Shared by .cpp (C++20) and .cu files: keep this header valid C++17.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>

enum class Space
{
    host,        // 64-byte aligned and not initialised, so the first write decides the NUMA placement
    host_pinned, // cudaMallocHost: staging buffers for host-device transfers
    device       // cudaMalloc
};

// Owns n doubles in one memory space. Throws on failure and never touches the memory itself.
class Buffer
{
  public:
    Buffer(Space space, std::size_t n);
    ~Buffer();
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;

    double *data() const { return data_; }
    std::size_t size() const { return n_; }
    Space space() const { return space_; }

  private:
    Space space_;
    std::size_t n_;
    double *data_ = nullptr;
};

void copy(Buffer &dst, const Buffer &src); // same size, any pair of spaces, blocking
void synchronise(Space space);             // waits for the GPU if space is device, otherwise does nothing
std::string gpu_name();                    // name of the current GPU; throws in a build without CUDA

// The contiguous block `part` of [0, n) when [0, n) is split into `parts` blocks: the first n % parts blocks get one
// element more than the others. This is the split GCC's libgomp uses for schedule(static) without a chunk size, so
// with GCC a kernel that calls static_range and one that uses `omp for schedule(static)` divide a loop the same way.
// (The OpenMP standard leaves this split to the implementation; other runtimes may differ.)
struct Range
{
    std::size_t begin, end;
};

inline Range static_range(std::size_t n, int parts, int part)
{
    assert(parts > 0 && part >= 0 && part < parts);
    const auto p = static_cast<std::size_t>(parts), t = static_cast<std::size_t>(part);
    const std::size_t q = n / p, rem = n % p;
    const std::size_t begin = t * q + std::min(t, rem);
    return {begin, begin + q + (t < rem ? 1 : 0)};
}

// How a tensor's rows line up with the CPU kernels' work, which is split over the rows of A: every slice i has `work`
// rows of A and `rows` rows of this tensor. The default {1, 1} means the tensor's rows are the work rows (A, and B for
// ijl). B for ilj uses {nk, nl}: nk rows of A_i, nl rows of B_i.
struct RowMap
{
    std::size_t work = 1, rows = 1;
};

// The rows of a tensor with n_rows rows that thread `part` first-touches: the image of the thread's share of the work
// rows (static_range), mapped slice by slice and proportionally inside a slice. The ranges are contiguous and cover
// all rows. For ilj B, a thread touches only rows of slices it reads.
inline Range touch_range(std::size_t n_rows, RowMap map, int parts, int part)
{
    const std::size_t slices = n_rows / map.rows;
    const Range work = static_range(slices * map.work, parts, part);
    const std::size_t begin = work.begin / map.work * map.rows + work.begin % map.work * map.rows / map.work;
    const std::size_t end = work.end / map.work * map.rows + work.end % map.work * map.rows / map.work;
    return {begin, end};
}

// Host memory only. The tensor is split into n_outer rows of `slice` elements each, and each thread initialises the
// rows touch_range gives it. For A and B the driver uses rows along the last mode (indexed by all other modes), so each
// thread first-touches the pages it will work on (with thread binding; pages that straddle two threads' rows go to one
// of them).
// The random values lie in [-1, 1) and depend only on the seed and the element index, not on the thread count.
void fill_random(double *T, std::size_t n_outer, std::size_t slice, std::uint64_t seed, int threads, RowMap map = {});
void fill_value(double *T, std::size_t n_outer, std::size_t slice, double value, int threads, RowMap map = {});
