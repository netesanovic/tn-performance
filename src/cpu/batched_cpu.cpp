// Loop over GEMM: for every i, one matrix product on the contiguous slices B_i and A_i. No transposes are needed for
// either spec, because the free mode i is outermost in A and B. Parallel over i, each dgemm on one thread.
//
//   ijl: A_i (nj x nk) = B_i (nj x nl) * C (nl x nk)
//   ilj: A_i (nk x nj) = C^T (nk x nl) * B_i (nl x nj)
//
// Work is handed out in whole slices, so with p threads the efficiency is at most ni / (p * ceil(ni / p)):
// choose ni as a multiple of p in scaling runs. thread_busy_s in the CSV shows the imbalance.

#include "cpu/blas.hpp"
#include "kernel.hpp"

#include <algorithm>

#include <omp.h>

namespace
{
class BatchedCpu final : public Kernel
{
  public:
    BatchedCpu(Spec spec, const Extents &n, int threads)
        : spec_(spec), ni_(n.ni), slice_B_(n.nj * n.nl), slice_A_(n.nj * n.nk), nj_(to_blas_int(n.nj)),
          nk_(to_blas_int(n.nk)), nl_(to_blas_int(n.nl)), threads_(threads)
    {
        timings_.busy.assign(static_cast<std::size_t>(threads), 0.0);
        blas_set_threads(1); // the parallelism is over i, so every dgemm runs on one thread
    }

    void run(const double *B, const double *C, double *A) override
    {
        // Threads that do not join the region (OMP_DYNAMIC, thread limits) must not keep an old busy time.
        std::fill(timings_.busy.begin(), timings_.busy.end(), 0.0);
        const double start = wall_time();
        // One parallel region; the spec is tested once per region, not once per dgemm.
#pragma omp parallel num_threads(threads_)
        {
            const double t0 = wall_time();
            if (spec_ == Spec::ijl)
            {
#pragma omp for schedule(static) nowait
                for (std::size_t i = 0; i < ni_; ++i)
                {
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nj_, nk_, nl_, 1.0, B + i * slice_B_, nl_,
                                C, nk_, 0.0, A + i * slice_A_, nk_);
                }
            }
            else
            {
#pragma omp for schedule(static) nowait
                for (std::size_t i = 0; i < ni_; ++i)
                {
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nk_, nj_, nl_, 1.0, C, nk_, B + i * slice_B_,
                                nj_, 0.0, A + i * slice_A_, nj_);
                }
            }
            // Work time of this thread, before the implicit barrier at the end of the region.
            timings_.busy[static_cast<std::size_t>(omp_get_thread_num())] = wall_time() - t0;
        }
        timings_.gemm = wall_time() - start; // all of the work is matrix products
    }

  private:
    Spec spec_;
    std::size_t ni_, slice_B_, slice_A_;
    blas_int nj_, nk_, nl_;
    int threads_;
};
} // namespace

KernelPtr make_batched_cpu(Spec spec, const Extents &n, int threads)
{
    return std::make_unique<BatchedCpu>(spec, n, threads);
}
