#include "gpu/gpu_util.hpp"
#include "kernel.hpp"

#include <algorithm>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{

constexpr int kTile = 32;
constexpr int kBlockRows = 8;

int to_cublas_int(std::size_t value, const char *name)
{
    if (value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::runtime_error(std::string("ttgt-gpu: extent ") + name +
                                 " exceeds 32-bit cuBLAS int");
    }
    return static_cast<int>(value);
}

// Batched 2D transpose: for each slice i in [0, ni),
// out[i, col, row] = in[i, row, col] where in is (ni, rows, cols) and out is (ni, cols, rows).
__global__ void batched_transpose_kernel(const double *__restrict__ in,
                                         double *__restrict__ out,
                                         std::size_t ni,
                                         std::size_t rows,
                                         std::size_t cols)
{
    __shared__ double tile[kTile][kTile + 1];

    const std::size_t row_base = static_cast<std::size_t>(blockIdx.y) * kTile;
    const std::size_t col_base = static_cast<std::size_t>(blockIdx.x) * kTile;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const std::size_t slice_elems = rows * cols;

    for (std::size_t i = static_cast<std::size_t>(blockIdx.z); i < ni;
         i += static_cast<std::size_t>(gridDim.z))
    {
        const double *in_slice = in + i * slice_elems;
        double *out_slice = out + i * slice_elems;

        // Coalesced read from (row, col) into shared memory
        const std::size_t in_col = col_base + tx;
        if (in_col < cols)
        {
#pragma unroll
            for (int o = 0; o < kTile; o += kBlockRows)
            {
                const std::size_t in_row = row_base + ty + o;
                if (in_row < rows)
                {
                    tile[ty + o][tx] = in_slice[in_row * cols + in_col];
                }
            }
        }

        __syncthreads();

        // Coalesced write to transposed coordinates (out_row = col, out_col = row)
        const std::size_t out_col = row_base + tx;
        if (out_col < rows)
        {
#pragma unroll
            for (int o = 0; o < kTile; o += kBlockRows)
            {
                const std::size_t out_row = col_base + ty + o;
                if (out_row < cols)
                {
                    out_slice[out_row * rows + out_col] = tile[tx][ty + o];
                }
            }
        }

        __syncthreads();
    }
}

void launch_batched_transpose(const double *in,
                              double *out,
                              std::size_t ni,
                              std::size_t rows,
                              std::size_t cols)
{
    if (ni == 0 || rows == 0 || cols == 0)
    {
        return;
    }

    const unsigned int gx = static_cast<unsigned int>((cols + kTile - 1) / kTile);
    const unsigned int gy = static_cast<unsigned int>((rows + kTile - 1) / kTile);
    const unsigned int gz = static_cast<unsigned int>(std::min<std::size_t>(ni, 65535));

    const dim3 block(kTile, kBlockRows, 1);
    const dim3 grid(gx, gy, gz);

    batched_transpose_kernel<<<grid, block>>>(in, out, ni, rows, cols);
    TN_CUDA_CHECK(cudaGetLastError());
}

class TtgtGpu final : public Kernel
{
  public:
    TtgtGpu(Spec spec, const Extents &n)
        : spec_(spec), ni_(n.ni), nj_(n.nj), nk_(n.nk), nl_(n.nl),
          m_gemm_(to_cublas_int(n.ni * n.nj, "ni*nj")),
          nk_blas_(to_cublas_int(n.nk, "nk")),
          nl_blas_(to_cublas_int(n.nl, "nl"))
    {
        TN_CUBLAS_CHECK(cublasSetMathMode(handle_.get(), CUBLAS_DEFAULT_MATH));

        if (spec_ == Spec::ilj)
        {
            d_B_tilde_ = std::make_unique<Buffer>(Space::device, n.size_B());
            d_A_tilde_ = std::make_unique<Buffer>(Space::device, n.size_A());
        }
    }

    void run(const double *B, const double *C, double *A) override
    {
        const double alpha = 1.0;
        const double beta = 0.0;

        if (spec_ == Spec::ilj)
        {
            ev0_.record();
            // B (ni, nl, nj) -> B_tilde (ni, nj, nl)
            launch_batched_transpose(B, d_B_tilde_->data(), ni_, nl_, nj_);
            ev1_.record();

            // Column-major view: A_tilde^T (nk x ni*nj) = C^T (nk x nl) * B_tilde^T (nl x ni*nj)
            TN_CUBLAS_CHECK(cublasDgemm(handle_.get(), CUBLAS_OP_N, CUBLAS_OP_N, nk_blas_, m_gemm_,
                                        nl_blas_, &alpha, C, nk_blas_, d_B_tilde_->data(), nl_blas_,
                                        &beta, d_A_tilde_->data(), nk_blas_));
            ev2_.record();

            // A_tilde (ni, nj, nk) -> A (ni, nk, nj)
            launch_batched_transpose(d_A_tilde_->data(), A, ni_, nj_, nk_);
            ev3_.record();
        }
        else
        {
            ev1_.record();
            // ijl needs no transpose: A^T (nk x ni*nj) = C^T (nk x nl) * B^T (nl x ni*nj)
            TN_CUBLAS_CHECK(cublasDgemm(handle_.get(), CUBLAS_OP_N, CUBLAS_OP_N, nk_blas_, m_gemm_,
                                        nl_blas_, &alpha, C, nk_blas_, B, nl_blas_, &beta, A,
                                        nk_blas_));
            ev2_.record();
        }

        has_run_ = true;
    }

    const Timings &timings() override
    {
        if (!has_run_)
        {
            timings_.transpose_B = 0.0;
            timings_.gemm = 0.0;
            timings_.transpose_A = 0.0;
            return timings_;
        }

        if (spec_ == Spec::ilj)
        {
            timings_.transpose_B = tn_gpu::CudaEvent::elapsed_s(ev0_, ev1_);
            timings_.gemm = tn_gpu::CudaEvent::elapsed_s(ev1_, ev2_);
            timings_.transpose_A = tn_gpu::CudaEvent::elapsed_s(ev2_, ev3_);
        }
        else
        {
            timings_.transpose_B = 0.0;
            timings_.gemm = tn_gpu::CudaEvent::elapsed_s(ev1_, ev2_);
            timings_.transpose_A = 0.0;
        }
        return timings_;
    }

  private:
    Spec spec_;
    std::size_t ni_;
    std::size_t nj_;
    std::size_t nk_;
    std::size_t nl_;
    int m_gemm_;
    int nk_blas_;
    int nl_blas_;
    std::unique_ptr<Buffer> d_B_tilde_;
    std::unique_ptr<Buffer> d_A_tilde_;
    tn_gpu::CublasHandle handle_;
    tn_gpu::CudaEvent ev0_;
    tn_gpu::CudaEvent ev1_;
    tn_gpu::CudaEvent ev2_;
    tn_gpu::CudaEvent ev3_;
    bool has_run_ = false;
};

} // namespace

KernelPtr make_ttgt_gpu(Spec spec, const Extents &n, int /*threads*/)
{
    return std::make_unique<TtgtGpu>(spec, n);
}
