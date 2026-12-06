#include "gpu/gpu_util.hpp"
#include "kernel.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <memory>

namespace
{

constexpr int kTile = 16;

// Transpose-free shared-memory tiled kernel for ilj:
//   A[i, k, j] = sum_l B[i, l, j] * C[l, k]
// B is (ni, nl, nj), C is (nl, nk), A is (ni, nk, nj), all row-major.
__global__ void direct_ilj_kernel(const double *__restrict__ B,
                                  const double *__restrict__ C,
                                  double *__restrict__ A,
                                  std::size_t ni,
                                  std::size_t nj,
                                  std::size_t nk,
                                  std::size_t nl)
{
    __shared__ double tile_B[kTile][kTile + 1];
    __shared__ double tile_C[kTile][kTile + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const std::size_t j_base = static_cast<std::size_t>(blockIdx.x) * kTile;
    const std::size_t k_base = static_cast<std::size_t>(blockIdx.y) * kTile;
    const std::size_t j = j_base + tx;
    const std::size_t k = k_base + ty;

    const std::size_t slice_B = nl * nj;
    const std::size_t slice_A = nk * nj;

    for (std::size_t i = static_cast<std::size_t>(blockIdx.z); i < ni;
         i += static_cast<std::size_t>(gridDim.z))
    {
        const double *B_i = B + i * slice_B;
        double *A_i = A + i * slice_A;

        double acc = 0.0;

        for (std::size_t l_base = 0; l_base < nl; l_base += kTile)
        {
            const std::size_t l_row = l_base + ty;

            // Coalesced load of B_i[l_base + ty, j_base + tx] along contiguous j
            tile_B[ty][tx] = (l_row < nl && j < nj) ? B_i[l_row * nj + j] : 0.0;

            // Coalesced load of C[l_base + ty, k_base + tx] along contiguous k
            const std::size_t k_load = k_base + tx;
            tile_C[ty][tx] = (l_row < nl && k_load < nk) ? C[l_row * nk + k_load] : 0.0;

            __syncthreads();

#pragma unroll
            for (int t = 0; t < kTile; ++t)
            {
                acc += tile_C[t][ty] * tile_B[t][tx];
            }

            __syncthreads();
        }

        if (k < nk && j < nj)
        {
            A_i[k * nj + j] = acc;
        }
    }
}

// Shared-memory tiled kernel for ijl:
//   A[m, k] = sum_l B[m, l] * C[l, k], where m = i * nj + j in [0, ni * nj).
// B is (M, nl), C is (nl, nk), A is (M, nk), all row-major.
__global__ void direct_ijl_kernel(const double *__restrict__ B,
                                  const double *__restrict__ C,
                                  double *__restrict__ A,
                                  std::size_t M,
                                  std::size_t nk,
                                  std::size_t nl)
{
    __shared__ double tile_B[kTile][kTile + 1];
    __shared__ double tile_C[kTile][kTile + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * kTile + tx;
    const std::size_t m_stride = static_cast<std::size_t>(gridDim.y) * kTile;

    for (std::size_t m_base = static_cast<std::size_t>(blockIdx.y) * kTile; m_base < M;
         m_base += m_stride)
    {
        const std::size_t m = m_base + ty;
        double acc = 0.0;

        for (std::size_t l_base = 0; l_base < nl; l_base += kTile)
        {
            // Coalesced load of B[m, l_base + tx] along contiguous l
            const std::size_t l_col = l_base + tx;
            tile_B[ty][tx] = (m < M && l_col < nl) ? B[m * nl + l_col] : 0.0;

            // Coalesced load of C[l_base + ty, k] along contiguous k
            const std::size_t l_row = l_base + ty;
            tile_C[ty][tx] = (l_row < nl && k < nk) ? C[l_row * nk + k] : 0.0;

            __syncthreads();

#pragma unroll
            for (int t = 0; t < kTile; ++t)
            {
                acc += tile_B[ty][t] * tile_C[t][tx];
            }

            __syncthreads();
        }

        if (m < M && k < nk)
        {
            A[m * nk + k] = acc;
        }
    }
}

class DirectGpu final : public Kernel
{
  public:
    DirectGpu(Spec spec, const Extents &n)
        : spec_(spec), ni_(n.ni), nj_(n.nj), nk_(n.nk), nl_(n.nl)
    {
    }

    void run(const double *B, const double *C, double *A) override
    {
        if (ni_ == 0 || nj_ == 0 || nk_ == 0)
        {
            return;
        }

        const dim3 block(kTile, kTile, 1);

        ev_start_.record();

        if (spec_ == Spec::ilj)
        {
            const unsigned int gx = static_cast<unsigned int>((nj_ + kTile - 1) / kTile);
            const unsigned int gy = static_cast<unsigned int>((nk_ + kTile - 1) / kTile);
            const unsigned int gz = static_cast<unsigned int>(std::min<std::size_t>(ni_, 65535));
            const dim3 grid(gx, gy, gz);

            direct_ilj_kernel<<<grid, block>>>(B, C, A, ni_, nj_, nk_, nl_);
        }
        else
        {
            const std::size_t M = ni_ * nj_;
            const unsigned int gx = static_cast<unsigned int>((nk_ + kTile - 1) / kTile);
            const unsigned int gy =
                static_cast<unsigned int>(std::min<std::size_t>((M + kTile - 1) / kTile, 65535));
            const dim3 grid(gx, gy, 1);

            direct_ijl_kernel<<<grid, block>>>(B, C, A, M, nk_, nl_);
        }

        TN_CUDA_CHECK(cudaGetLastError());
        ev_stop_.record();
        has_run_ = true;
    }

    // The whole contraction is one kernel, reported as the gemm phase (as direct-cpu does).
    const Timings &timings() override
    {
        timings_.transpose_B = 0.0;
        timings_.transpose_A = 0.0;
        timings_.gemm = has_run_ ? tn_gpu::CudaEvent::elapsed_s(ev_start_, ev_stop_) : 0.0;
        return timings_;
    }

  private:
    Spec spec_;
    std::size_t ni_;
    std::size_t nj_;
    std::size_t nk_;
    std::size_t nl_;
    tn_gpu::CudaEvent ev_start_;
    tn_gpu::CudaEvent ev_stop_;
    bool has_run_ = false;
};

} // namespace

KernelPtr make_direct_gpu(Spec spec, const Extents &n, int /*threads*/)
{
    return std::make_unique<DirectGpu>(spec, n);
}
