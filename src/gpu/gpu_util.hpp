#pragma once
// Shared by .cu (C++17/20) and .cpp (C++20) files: keep this header valid C++17.

#include <cstdio>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace tn_gpu
{

inline void check_cuda(cudaError_t err, const char *expr, const char *file, int line)
{
    if (err != cudaSuccess)
    {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                                 ": CUDA call `" + expr + "` failed: " + cudaGetErrorString(err));
    }
}

inline const char *cublas_status_string(cublasStatus_t status)
{
    switch (status)
    {
    case CUBLAS_STATUS_SUCCESS:          return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED:  return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED:     return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE:    return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH:    return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR:    return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR:   return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED:    return "CUBLAS_STATUS_NOT_SUPPORTED";
    default:                             return "CUBLAS_STATUS_UNKNOWN";
    }
}

inline void check_cublas(cublasStatus_t status, const char *expr, const char *file, int line)
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                                 ": cuBLAS call `" + expr + "` failed: " +
                                 cublas_status_string(status));
    }
}

#define TN_CUDA_CHECK(call) ::tn_gpu::check_cuda((call), #call, __FILE__, __LINE__)
#define TN_CUBLAS_CHECK(call) ::tn_gpu::check_cublas((call), #call, __FILE__, __LINE__)

class CublasHandle
{
  public:
    CublasHandle() { TN_CUBLAS_CHECK(cublasCreate(&handle_)); }

    ~CublasHandle()
    {
        if (handle_ != nullptr)
        {
            cublasStatus_t st = cublasDestroy(handle_);
            if (st != CUBLAS_STATUS_SUCCESS)
            {
                std::fprintf(stderr, "cublasDestroy failed: %s\n", cublas_status_string(st));
            }
        }
    }

    CublasHandle(const CublasHandle &) = delete;
    CublasHandle &operator=(const CublasHandle &) = delete;

    cublasHandle_t get() const { return handle_; }

  private:
    cublasHandle_t handle_ = nullptr;
};

class CudaEvent
{
  public:
    CudaEvent() { TN_CUDA_CHECK(cudaEventCreate(&event_)); }

    ~CudaEvent()
    {
        if (event_ != nullptr)
        {
            cudaError_t err = cudaEventDestroy(event_);
            if (err != cudaSuccess)
            {
                std::fprintf(stderr, "cudaEventDestroy failed: %s\n", cudaGetErrorString(err));
            }
        }
    }

    CudaEvent(const CudaEvent &) = delete;
    CudaEvent &operator=(const CudaEvent &) = delete;

    void record(cudaStream_t stream = nullptr) const
    {
        TN_CUDA_CHECK(cudaEventRecord(event_, stream));
    }

    // Call only after synchronise() outside the timed region. Returns seconds.
    static double elapsed_s(const CudaEvent &start, const CudaEvent &stop)
    {
        float ms = 0.0f;
        TN_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, stop.event_));
        return static_cast<double>(ms) * 1.0e-3;
    }

    cudaEvent_t get() const { return event_; }

  private:
    cudaEvent_t event_ = nullptr;
};

} // namespace tn_gpu
