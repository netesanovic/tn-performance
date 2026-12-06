#pragma once
// The contract between the driver and every implementation ("backend") of a contraction.
// Shared by .cpp (C++20) and .cu files: keep this header valid C++17.

#include "memory.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

// Which contraction, named after the layout of B. All tensors are row-major (last index contiguous).
enum class Spec
{
    ijl, // A_ijk = sum_l B_ijl C_lk (control case: one matrix product, no transpose needed)
    ilj  // A_ikj = sum_l B_ilj C_lk (main case: the contracted mode l lies in the middle of B)
};

const char *to_string(Spec spec);

// Extents of the four modes. A has ni*nj*nk elements, B has ni*nj*nl, C has nl*nk.
struct Extents
{
    std::size_t ni, nj, nk, nl;

    std::size_t size_A() const { return ni * nj * nk; }
    std::size_t size_B() const { return ni * nj * nl; }
    std::size_t size_C() const { return nl * nk; }
    // One multiply and one add for every (i, j, k, l).
    double flops() const { return 2.0 * static_cast<double>(size_A()) * static_cast<double>(nl); }
};

// Breakdown of the last run in seconds. A phase that a kernel does not have stays 0.
struct Timings
{
    double transpose_B = 0.0;
    double gemm = 0.0;
    double transpose_A = 0.0;
    std::vector<double> busy; // CPU: work time per thread, without the final barrier; empty if not measured
};

// One implementation, prepared for one spec and one set of extents.
// Constructor = setup (workspace, plans, handles), destructor = teardown. Neither is ever timed.
//
// Rules for every kernel:
// - run() overwrites A completely and never reads its old contents.
// - run() does not allocate and does not copy between host and device.
// - Every OpenMP region states num_threads(...) explicitly.
// - CPU kernels divide their work as the driver's first touch does: the rows of A (all modes but the last, ni*nj rows
//   for ijl, ni*nk for ilj) split with static_range, or, with GCC's libgomp, `omp for collapse(2) schedule(static)`
//   over (i, row). Not over i alone: unless the thread count divides ni, that split drifts away from the first touch
//   by many slices.
// - A kernel that calls BLAS sets the BLAS thread count in its constructor (blas_set_threads): the setting is
//   global, so otherwise it inherits whatever the previous kernel chose.
// - GPU kernels use the default stream and do not synchronise inside run(); the driver does that.
class Kernel
{
  public:
    virtual ~Kernel() = default;

    // A = contraction of B and C. The pointers live in the backend's Space and do not overlap.
    virtual void run(const double *B, const double *C, double *A) = 0;

    // Read after synchronise() and outside the timed region.
    virtual const Timings &timings() { return timings_; }

    // The code path this kernel compiled to, if it has several (e.g. "transpose avx512-8x8"); empty otherwise.
    // Goes to the CSV column `variant`, so rows from different paths are never mixed up.
    virtual const char *variant() const { return ""; }

  protected:
    Timings timings_;
};

using KernelPtr = std::unique_ptr<Kernel>;
using KernelFactory = KernelPtr (*)(Spec spec, const Extents &n, int threads);

struct Backend
{
    const char *name;      // value of --backend
    Space space;           // where A, B and C must live: Space::host or Space::device
    bool sequential;       // always runs on one CPU thread (the baseline)
    KernelFactory create;  // returns nullptr if the backend does not support the spec (yet)
};

const std::vector<Backend> &backends();          // everything in this build, baseline first
const Backend &find_backend(const std::string &name); // throws, listing the available names

// Wall-clock time in seconds from a monotonic, high-resolution clock. Use it for every timing,
// including the phases inside kernels (omp_get_wtime has only about 1 ms resolution on MinGW).
double wall_time();

// Number of CPU threads a backend uses when the program has `threads` available.
int threads_for(const Backend &backend, int threads);

// Factories. Each is defined in its own source file; only the ones listed in backends.cpp are linked.
// CPU track
KernelPtr make_baseline(Spec spec, const Extents &n, int threads); // always sequential
KernelPtr make_ttgt_cpu(Spec spec, const Extents &n, int threads);
KernelPtr make_direct_cpu(Spec spec, const Extents &n, int threads);
KernelPtr make_batched_cpu(Spec spec, const Extents &n, int threads);
// GPU track (threads is ignored)
KernelPtr make_ttgt_gpu(Spec spec, const Extents &n, int threads);
KernelPtr make_direct_gpu(Spec spec, const Extents &n, int threads);
KernelPtr make_batched_gpu(Spec spec, const Extents &n, int threads);
KernelPtr make_cutensor(Spec spec, const Extents &n, int threads);
