// Loop over GEMM: for every i, one matrix product on the contiguous slices B_i and A_i. No transposes are needed for
// either spec, because the free mode i is outermost in A and B. Each dgemm runs on one thread.
//
//   ijl: A_i (nj x nk) = B_i (nj x nl) * C (nl x nk)
//   ilj: A_i (nk x nj) = C^T (nk x nl) * B_i (nl x nj)
//
// Work is split in rows of A, not in whole slices. The m rows of all ni slices (m = nj for ijl, nk for ilj) form one
// range of ni*m rows, divided over the threads with static_range. A thread's rows cover at most a partial slice at each
// end and whole slices in between; it calls one dgemm per (partial) slice, on a block of consecutive rows of A_i:
//
//   ijl: rows j0..j1 of A_i = rows j0..j1 of B_i * C
//   ilj: rows k0..k1 of A_i = columns k0..k1 of C, transposed, * B_i
//
// So every thread gets the same number of rows (up to one) for any ni, also when ni < threads; only when ni*m is below
// the thread count do some threads get none. If ni is a multiple of the thread count, the split is exactly whole
// slices per thread. The rows of A, and for ijl the rows of B, are the rows the driver first-touches with the same
// split. For ilj, every thread that covers part of slice i reads all of B_i: up to ni + p - 1 slice reads of B
// instead of ni, which matters only when ni is small compared with the thread count p.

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
        : spec_(spec), ni_(n.ni), nj_(n.nj), nk_(n.nk), nl_(n.nl), m_(spec == Spec::ijl ? n.nj : n.nk),
          blas_nj_(to_blas_int(n.nj)), blas_nk_(to_blas_int(n.nk)), blas_nl_(to_blas_int(n.nl)), threads_(threads)
    {
        timings_.busy.assign(static_cast<std::size_t>(threads), 0.0);
        blas_set_threads(1); // the parallelism is over rows of A, so every dgemm runs on one thread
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
            const Range rows = static_range(ni_ * m_, omp_get_num_threads(), omp_get_thread_num());
            if (spec_ == Spec::ijl)
            {
                for (std::size_t row = rows.begin; row < rows.end;)
                {
                    const Block b = block_at(row, rows.end); // rows j = b.first .. b.first + b.count - 1 of slice b.i
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, b.count, blas_nk_, blas_nl_, 1.0,
                                B + (b.i * nj_ + b.first) * nl_, blas_nl_, C, blas_nk_, 0.0,
                                A + (b.i * nj_ + b.first) * nk_, blas_nk_);
                    row += static_cast<std::size_t>(b.count);
                }
            }
            else
            {
                for (std::size_t row = rows.begin; row < rows.end;)
                {
                    const Block b = block_at(row, rows.end); // rows k = b.first .. b.first + b.count - 1 of slice b.i
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, b.count, blas_nj_, blas_nl_, 1.0, C + b.first,
                                blas_nk_, B + b.i * nl_ * nj_, blas_nj_, 0.0, A + (b.i * nk_ + b.first) * nj_,
                                blas_nj_);
                    row += static_cast<std::size_t>(b.count);
                }
            }
            // Work time of this thread, before the implicit barrier at the end of the region.
            timings_.busy[static_cast<std::size_t>(omp_get_thread_num())] = wall_time() - t0;
        }
        timings_.gemm = wall_time() - start; // all of the work is matrix products
    }

  private:
    // The rows of one slice that a thread handles in one dgemm: rows first .. first + count - 1 of slice i.
    struct Block
    {
        std::size_t i, first;
        blas_int count;
    };

    // The block that starts at global row `row` (row = i * m + first) and ends at the end of slice i or at `end`,
    // whichever comes first. count <= m, which fits blas_int (checked in the constructor).
    Block block_at(std::size_t row, std::size_t end) const
    {
        const std::size_t i = row / m_, first = row % m_;
        return {i, first, static_cast<blas_int>(std::min(m_ - first, end - row))};
    }

    Spec spec_;
    std::size_t ni_, nj_, nk_, nl_;
    std::size_t m_; // rows of A_i: nj for ijl, nk for ilj
    blas_int blas_nj_, blas_nk_, blas_nl_;
    int threads_;
};
} // namespace

KernelPtr make_batched_cpu(Spec spec, const Extents &n, int threads)
{
    return std::make_unique<BatchedCpu>(spec, n, threads);
}
