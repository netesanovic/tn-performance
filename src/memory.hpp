#pragma once
// Memory buffers in host or GPU memory, copies between them, and parallel initialisation.
// Shared by .cpp (C++20) and .cu files: keep this header valid C++17.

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

// Host memory only. The tensor is split into n_outer slices of `slice` elements each (the outermost mode),
// and the slices are distributed over the threads with schedule(static): for A and B the same partition as the
// kernels use, so each thread first-touches the pages it will work on (with libgomp's static schedule and thread
// binding; pages that straddle two threads' slices go to one of them).
// The random values lie in [-1, 1) and depend only on the seed and the element index, not on the thread count.
void fill_random(double *T, std::size_t n_outer, std::size_t slice, std::uint64_t seed, int threads);
void fill_value(double *T, std::size_t n_outer, std::size_t slice, double value, int threads);
