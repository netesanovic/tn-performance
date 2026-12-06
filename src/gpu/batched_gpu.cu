#include "gpu/gpu_util.hpp"
#include "kernel.hpp"

#include <cublas_v2.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{

int to_cublas_int(std::size_t value, const char *name)
{
    if (value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::runtime_error(std::string("batched-gpu: extent ") + name +
                                 " exceeds 32-bit cuBLAS int");
    }
    return static_cast<int>(value);
}

long long to_cublas_stride(std::size_t value, const char *name)
{
    if (value > static_cast<std::size_t>(std::numeric_limits<long long>::max()))
    {
        throw std::runtime_error(std::string("batched-gpu: stride ") + name +
                                 " exceeds 64-bit cuBLAS stride");
    }
    return static_cast<long long>(value);
}

class BatchedGpu final : public Kernel
{
  public:
    BatchedGpu(Spec spec, const Extents &n)
        : spec_(spec), ni_(to_cublas_int(n.ni, "ni")), nj_(to_cublas_int(n.nj, "nj")),
          nk_(to_cublas_int(n.nk, "nk")), nl_(to_cublas_int(n.nl, "nl")),
          stride_B_(to_cublas_stride(n.nj * n.nl, "B")),
          stride_A_(to_cublas_stride(n.nj * n.nk, "A"))
    {
        // Enforce strict IEEE-754 double precision on default stream (no TF32).
        TN_CUBLAS_CHECK(cublasSetMathMode(handle_.get(), CUBLAS_DEFAULT_MATH));
    }

    void run(const double *B, const double *C, double *A) override
    {
        const double alpha = 1.0;
        const double beta = 0.0;

        ev_start_.record();
        if (spec_ == Spec::ilj)
        {
            // Column-major view: A_i^T (nj x nk) = B_i^T (nj x nl) * C (nl x nk)
            TN_CUBLAS_CHECK(cublasDgemmStridedBatched(
                handle_.get(), CUBLAS_OP_N, CUBLAS_OP_T, nj_, nk_, nl_, &alpha, B, nj_, stride_B_,
                C, nk_, 0, &beta, A, nj_, stride_A_, ni_));
        }
        else
        {
            // Column-major view: A_i^T (nk x nj) = C^T (nk x nl) * B_i^T (nl x nj)
            TN_CUBLAS_CHECK(cublasDgemmStridedBatched(
                handle_.get(), CUBLAS_OP_N, CUBLAS_OP_N, nk_, nj_, nl_, &alpha, C, nk_, 0, B, nl_,
                stride_B_, &beta, A, nk_, stride_A_, ni_));
        }
        ev_stop_.record();
        has_run_ = true;
    }

    const Timings &timings() override
    {
        timings_.transpose_B = 0.0;
        timings_.transpose_A = 0.0;
        timings_.gemm = has_run_ ? tn_gpu::CudaEvent::elapsed_s(ev_start_, ev_stop_) : 0.0;
        return timings_;
    }

  private:
    Spec spec_;
    int ni_;
    int nj_;
    int nk_;
    int nl_;
    long long stride_B_;
    long long stride_A_;
    tn_gpu::CublasHandle handle_;
    tn_gpu::CudaEvent ev_start_;
    tn_gpu::CudaEvent ev_stop_;
    bool has_run_ = false;
};

} // namespace

KernelPtr make_batched_gpu(Spec spec, const Extents &n, int /*threads*/)
{
    return std::make_unique<BatchedGpu>(spec, n);
}
