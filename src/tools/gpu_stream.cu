#include "gpu/gpu_util.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#ifndef TN_GIT_COMMIT
#define TN_GIT_COMMIT "unknown"
#endif

namespace
{

constexpr int kBlockSize = 256;

__global__ void write_kernel(double *__restrict__ a, std::size_t n, double val)
{
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride)
    {
        a[i] = val;
    }
}

__global__ void copy_kernel(const double *__restrict__ a, double *__restrict__ b, std::size_t n)
{
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride)
    {
        b[i] = a[i];
    }
}

__global__ void triad_kernel(double *__restrict__ a,
                             const double *__restrict__ b,
                             const double *__restrict__ c,
                             double scalar,
                             std::size_t n)
{
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride)
    {
        a[i] = b[i] + scalar * c[i];
    }
}

__global__ void read_sum_kernel(const double *__restrict__ a,
                                double *__restrict__ block_sums,
                                std::size_t n)
{
    __shared__ double sdata[kBlockSize];
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    double sum = 0.0;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride)
    {
        sum += a[i];
    }
    sdata[threadIdx.x] = sum;
    __syncthreads();

    for (int s = kBlockSize / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        block_sums[blockIdx.x] = sdata[0];
    }
}

// 8 independent FP64 FMA chains per thread to saturate FP64 pipes without Tensor Cores.
__global__ void fma_peak_kernel(double *__restrict__ out, int iters, double mul, double add)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    double a0 = 1.01 + 1e-6 * (tid & 255);
    double a1 = 1.02 + 1e-6 * (tid & 255);
    double a2 = 1.03 + 1e-6 * (tid & 255);
    double a3 = 1.04 + 1e-6 * (tid & 255);
    double a4 = 1.05 + 1e-6 * (tid & 255);
    double a5 = 1.06 + 1e-6 * (tid & 255);
    double a6 = 1.07 + 1e-6 * (tid & 255);
    double a7 = 1.08 + 1e-6 * (tid & 255);

#pragma unroll 4
    for (int i = 0; i < iters; ++i)
    {
        a0 = fma(a0, mul, add);
        a1 = fma(a1, mul, add);
        a2 = fma(a2, mul, add);
        a3 = fma(a3, mul, add);
        a4 = fma(a4, mul, add);
        a5 = fma(a5, mul, add);
        a6 = fma(a6, mul, add);
        a7 = fma(a7, mul, add);
    }

    out[tid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

struct DeviceBuf
{
    double *ptr = nullptr;
    std::size_t count = 0;

    explicit DeviceBuf(std::size_t n) : count(n)
    {
        TN_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(double)));
    }
    ~DeviceBuf()
    {
        if (ptr != nullptr)
        {
            cudaFree(ptr);
        }
    }
    DeviceBuf(const DeviceBuf &) = delete;
    DeviceBuf &operator=(const DeviceBuf &) = delete;
};

std::string get_host_name()
{
    char buf[256] = {};
    if (gethostname(buf, sizeof(buf) - 1) != 0)
    {
        return "unknown";
    }
    std::string s(buf);
    const std::size_t dot = s.find('.');
    return (dot == std::string::npos) ? s : s.substr(0, dot);
}

std::string get_env_or(const char *name, const char *fallback)
{
    const char *v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::string(v) : std::string(fallback);
}

std::string sanitize_csv(std::string s)
{
    for (std::size_t i = 0; i < s.size(); ++i)
    {
        if (s[i] == ',')
        {
            s[i] = ' ';
        }
    }
    return s;
}

void check_sample_elements(const double *d_ptr, std::size_t n, double expected, const char *label)
{
    const std::size_t indices[3] = {0, n / 2, n - 1};
    for (int k = 0; k < 3; ++k)
    {
        double got = 0.0;
        TN_CUDA_CHECK(cudaMemcpy(&got, d_ptr + indices[k], sizeof(double), cudaMemcpyDeviceToHost));
        if (!std::isfinite(got) || std::fabs(got - expected) > 1e-12)
        {
            throw std::runtime_error(std::string("gpu_stream verification failed in ") + label);
        }
    }
}

void write_row(std::FILE *out,
               const std::string &host,
               const std::string &partition,
               const std::string &job_id,
               const char *kernel,
               int threads,
               const std::string &workgroups,
               std::size_t working_set_bytes,
               int rep,
               double value,
               const char *unit)
{
    std::fprintf(out, "%s,%s,%s,%s,gpu_stream,%s,%d,%s,%zu,%d,%.9g,%s\n",
                 host.c_str(), partition.c_str(), job_id.c_str(), TN_GIT_COMMIT, kernel, threads,
                 workgroups.c_str(), working_set_bytes, rep, value, unit);
}

std::vector<std::size_t> parse_sizes_mb(const std::string &arg)
{
    std::vector<std::size_t> out;
    std::size_t start = 0;
    while (start <= arg.size())
    {
        const std::size_t sep = arg.find(',', start);
        const std::string tok =
            (sep == std::string::npos) ? arg.substr(start) : arg.substr(start, sep - start);
        if (tok.empty())
        {
            throw std::invalid_argument("empty size in --sizes-mb");
        }
        const unsigned long long mb = std::stoull(tok);
        if (mb == 0)
        {
            throw std::invalid_argument("sizes must be positive");
        }
        out.push_back(static_cast<std::size_t>(mb) * 1024ULL * 1024ULL);
        if (sep == std::string::npos)
        {
            break;
        }
        start = sep + 1;
    }
    return out;
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        int warmup = 2;
        int reps = 20;
        std::string kernel_filter = "all";
        std::string csv_path;
        // Default: 1 MB up to 2 GB per array (fits both A100 80 GB and MIG 1g.10gb).
        std::vector<std::size_t> sizes = {
            1ULL << 20, 4ULL << 20, 16ULL << 20, 64ULL << 20, 256ULL << 20, 1024ULL << 20,
            2048ULL << 20};

        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            auto next_val = [&]() -> std::string {
                if (i + 1 >= argc)
                {
                    throw std::invalid_argument(arg + " requires a value");
                }
                return std::string(argv[++i]);
            };

            if (arg == "--warmup")
                warmup = std::stoi(next_val());
            else if (arg == "--reps")
                reps = std::stoi(next_val());
            else if (arg == "--kernel")
                kernel_filter = next_val();
            else if (arg == "--sizes-mb")
                sizes = parse_sizes_mb(next_val());
            else if (arg == "--csv")
                csv_path = next_val();
            else if (arg == "--help" || arg == "-h")
            {
                std::printf("Usage: tn_gpu_stream [--sizes-mb 1,64,2048] [--reps 20] "
                            "[--warmup 2] [--kernel all|copy|read|write|triad|fma] [--csv PATH]\n");
                return 0;
            }
            else
            {
                throw std::invalid_argument("unknown option: " + arg);
            }
        }

        cudaDeviceProp prop;
        TN_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

        const std::string host = get_host_name();
        const std::string partition = get_env_or("SLURM_JOB_PARTITION", "local");
        const std::string job_id = get_env_or("SLURM_JOB_ID", "0");
        const std::string gpu_name = sanitize_csv(prop.name);
        const int sm_count = prop.multiProcessorCount;
        const int grid_blocks = sm_count * 8;

        std::FILE *out = stdout;
        bool write_header = true;
        if (!csv_path.empty())
        {
            if (std::FILE *probe = std::fopen(csv_path.c_str(), "r"))
            {
                std::fseek(probe, 0, SEEK_END);
                write_header = (std::ftell(probe) == 0);
                std::fclose(probe);
            }
            out = std::fopen(csv_path.c_str(), "a");
            if (out == nullptr)
            {
                throw std::runtime_error("cannot open CSV file: " + csv_path);
            }
        }

        if (write_header)
        {
            std::fprintf(out, "host,partition,job_id,git_commit,tool,kernel,threads,workgroups,"
                              "working_set_bytes,rep,value,unit\n");
        }

        tn_gpu::CudaEvent ev_start;
        tn_gpu::CudaEvent ev_stop;

        const bool run_stream = (kernel_filter == "all" || kernel_filter == "copy" ||
                                 kernel_filter == "read" || kernel_filter == "write" ||
                                 kernel_filter == "triad");

        if (run_stream)
        {
            std::size_t max_bytes = 0;
            for (std::size_t i = 0; i < sizes.size(); ++i)
            {
                if (sizes[i] > max_bytes)
                {
                    max_bytes = sizes[i];
                }
            }
            const std::size_t max_n = max_bytes / sizeof(double);
            DeviceBuf d_a(max_n);
            DeviceBuf d_b(max_n);
            DeviceBuf d_c(max_n);
            DeviceBuf d_block_sums(static_cast<std::size_t>(grid_blocks));

            for (std::size_t si = 0; si < sizes.size(); ++si)
            {
                const std::size_t bytes = sizes[si];
                const std::size_t n = bytes / sizeof(double);

                // 1. Write-only (8 B/elem)
                if (kernel_filter == "all" || kernel_filter == "write")
                {
                    for (int r = -warmup; r < reps; ++r)
                    {
                        ev_start.record();
                        write_kernel<<<grid_blocks, kBlockSize>>>(d_a.ptr, n, 3.0);
                        TN_CUDA_CHECK(cudaGetLastError());
                        ev_stop.record();
                        TN_CUDA_CHECK(cudaDeviceSynchronize());
                        if (r >= 0)
                        {
                            const double s = tn_gpu::CudaEvent::elapsed_s(ev_start, ev_stop);
                            const double gbps = static_cast<double>(bytes) / (s * 1.0e9);
                            write_row(out, host, partition, job_id, "write", sm_count, gpu_name,
                                      bytes, r, gbps, "GB/s");
                        }
                    }
                    check_sample_elements(d_a.ptr, n, 3.0, "write");
                }

                // 2. Read-only sum (8 B/elem)
                if (kernel_filter == "all" || kernel_filter == "read")
                {
                    write_kernel<<<grid_blocks, kBlockSize>>>(d_a.ptr, n, 1.5);
                    TN_CUDA_CHECK(cudaDeviceSynchronize());

                    for (int r = -warmup; r < reps; ++r)
                    {
                        ev_start.record();
                        read_sum_kernel<<<grid_blocks, kBlockSize>>>(d_a.ptr, d_block_sums.ptr, n);
                        TN_CUDA_CHECK(cudaGetLastError());
                        ev_stop.record();
                        TN_CUDA_CHECK(cudaDeviceSynchronize());
                        if (r >= 0)
                        {
                            const double s = tn_gpu::CudaEvent::elapsed_s(ev_start, ev_stop);
                            const double gbps = static_cast<double>(bytes) / (s * 1.0e9);
                            write_row(out, host, partition, job_id, "read", sm_count, gpu_name,
                                      bytes, r, gbps, "GB/s");
                        }
                    }

                    std::vector<double> h_sums(static_cast<std::size_t>(grid_blocks));
                    TN_CUDA_CHECK(cudaMemcpy(h_sums.data(), d_block_sums.ptr,
                                             h_sums.size() * sizeof(double),
                                             cudaMemcpyDeviceToHost));
                    double total = 0.0;
                    for (std::size_t k = 0; k < h_sums.size(); ++k)
                    {
                        total += h_sums[k];
                    }
                    const double expected = 1.5 * static_cast<double>(n);
                    if (std::fabs(total - expected) / expected > 1e-10)
                    {
                        throw std::runtime_error("gpu_stream verification failed in read");
                    }
                }

                // 3. Copy (16 B/elem, no WA counted)
                if (kernel_filter == "all" || kernel_filter == "copy")
                {
                    write_kernel<<<grid_blocks, kBlockSize>>>(d_a.ptr, n, 2.0);
                    TN_CUDA_CHECK(cudaDeviceSynchronize());

                    for (int r = -warmup; r < reps; ++r)
                    {
                        ev_start.record();
                        copy_kernel<<<grid_blocks, kBlockSize>>>(d_a.ptr, d_b.ptr, n);
                        TN_CUDA_CHECK(cudaGetLastError());
                        ev_stop.record();
                        TN_CUDA_CHECK(cudaDeviceSynchronize());
                        if (r >= 0)
                        {
                            const double s = tn_gpu::CudaEvent::elapsed_s(ev_start, ev_stop);
                            const double gbps = static_cast<double>(2 * bytes) / (s * 1.0e9);
                            write_row(out, host, partition, job_id, "copy", sm_count, gpu_name,
                                      2 * bytes, r, gbps, "GB/s");
                        }
                    }
                    check_sample_elements(d_b.ptr, n, 2.0, "copy");
                }

                // 4. Triad (24 B/elem, no WA counted)
                if (kernel_filter == "all" || kernel_filter == "triad")
                {
                    write_kernel<<<grid_blocks, kBlockSize>>>(d_b.ptr, n, 2.0);
                    write_kernel<<<grid_blocks, kBlockSize>>>(d_c.ptr, n, 3.0);
                    TN_CUDA_CHECK(cudaDeviceSynchronize());

                    for (int r = -warmup; r < reps; ++r)
                    {
                        ev_start.record();
                        triad_kernel<<<grid_blocks, kBlockSize>>>(d_a.ptr, d_b.ptr, d_c.ptr, 0.5,
                                                                  n);
                        TN_CUDA_CHECK(cudaGetLastError());
                        ev_stop.record();
                        TN_CUDA_CHECK(cudaDeviceSynchronize());
                        if (r >= 0)
                        {
                            const double s = tn_gpu::CudaEvent::elapsed_s(ev_start, ev_stop);
                            const double gbps = static_cast<double>(3 * bytes) / (s * 1.0e9);
                            write_row(out, host, partition, job_id, "triad", sm_count, gpu_name,
                                      3 * bytes, r, gbps, "GB/s");
                        }
                    }
                    check_sample_elements(d_a.ptr, n, 3.5, "triad");
                }
            }
        }

        // 5. FP64 FMA peak in registers (no Tensor Cores)
        if (kernel_filter == "all" || kernel_filter == "fma")
        {
            const int total_threads = grid_blocks * kBlockSize;
            const int iters = 32768;
            // 8 FMAs * 2 FLOPs per FMA = 16 FLOPs per thread per iteration.
            const double total_flops =
                static_cast<double>(total_threads) * static_cast<double>(iters) * 16.0;
            DeviceBuf d_out(static_cast<std::size_t>(total_threads));

            for (int r = -warmup; r < reps; ++r)
            {
                ev_start.record();
                fma_peak_kernel<<<grid_blocks, kBlockSize>>>(d_out.ptr, iters, 0.999999, 1.0e-6);
                TN_CUDA_CHECK(cudaGetLastError());
                ev_stop.record();
                TN_CUDA_CHECK(cudaDeviceSynchronize());
                if (r >= 0)
                {
                    const double s = tn_gpu::CudaEvent::elapsed_s(ev_start, ev_stop);
                    const double gflops = total_flops / (s * 1.0e9);
                    write_row(out, host, partition, job_id, "fma", sm_count, gpu_name, 0, r, gflops,
                              "GFlop/s");
                }
            }

            double sample = 0.0;
            TN_CUDA_CHECK(cudaMemcpy(&sample, d_out.ptr, sizeof(double), cudaMemcpyDeviceToHost));
            if (!std::isfinite(sample) || sample < 7.0 || sample > 9.0)
            {
                throw std::runtime_error("gpu_stream verification failed in fma");
            }
        }

        if (out != stdout)
        {
            std::fclose(out);
        }
        return 0;
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "tn_gpu_stream error: %s\n", e.what());
        return 1;
    }
}
