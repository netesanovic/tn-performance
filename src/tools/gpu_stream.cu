#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifndef TN_GIT_COMMIT
#define TN_GIT_COMMIT "unknown"
#endif

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__,   \
                         __LINE__, #call, cudaGetErrorString(err__));          \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

namespace {

constexpr int kBlockSize = 256;

__global__ void k_write(double2* __restrict__ a, size_t n2, double val) {
    const double2 v = make_double2(val, val);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; idx < n2; idx += stride) {
        a[idx] = v;
    }
}

__global__ void k_read(const double2* __restrict__ a, size_t n2,
                       double* __restrict__ out) {
    double sum = 0.0;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; idx < n2; idx += stride) {
        double2 v = a[idx];
        sum += v.x + v.y;
    }
    __shared__ double smem[kBlockSize];
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int offset = kBlockSize / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            smem[threadIdx.x] += smem[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[blockIdx.x] = smem[0];
    }
}

__global__ void k_copy(const double2* __restrict__ a, double2* __restrict__ b,
                       size_t n2) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; idx < n2; idx += stride) {
        b[idx] = a[idx];
    }
}

__global__ void k_triad(const double2* __restrict__ a,
                        const double2* __restrict__ b, double2* __restrict__ c,
                        size_t n2, double scalar) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; idx < n2; idx += stride) {
        double2 va = a[idx];
        double2 vb = b[idx];
        c[idx] = make_double2(va.x + scalar * vb.x, va.y + scalar * vb.y);
    }
}

// Non-Tensor-Core FP64 FMA throughput kernel (8 independent accumulator chains).
// With a = 0.99999 and b = 0.00001, values stay bounded near 1.0 (no overflow/subnormals).
__global__ void k_fma_fp64(double* __restrict__ out, int iters, double a,
                           double b) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double base = 1.0 + 1e-6 * static_cast<double>(tid & 1023U);
    double r0 = base + 0.1;
    double r1 = base + 0.2;
    double r2 = base + 0.3;
    double r3 = base + 0.4;
    double r4 = base + 0.5;
    double r5 = base + 0.6;
    double r6 = base + 0.7;
    double r7 = base + 0.8;

    #pragma unroll 8
    for (int i = 0; i < iters; ++i) {
        r0 = fma(r0, a, b);
        r1 = fma(r1, a, b);
        r2 = fma(r2, a, b);
        r3 = fma(r3, a, b);
        r4 = fma(r4, a, b);
        r5 = fma(r5, a, b);
        r6 = fma(r6, a, b);
        r7 = fma(r7, a, b);
    }

    if (threadIdx.x == 0) {
        out[blockIdx.x] = (r0 + r1) + (r2 + r3) + (r4 + r5) + (r6 + r7);
    }
}

struct Options {
    int warmup = 2;
    int reps = 20;
    int fma_iters = 65536;
    std::string kernel = "all";
    std::string csv_path;
    std::vector<size_t> sizes_mb = {1, 4, 16, 64, 256, 512, 1024, 2048};
};

std::vector<size_t> parse_sizes(const std::string& s) {
    std::vector<size_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(static_cast<size_t>(std::stoull(item)));
        }
    }
    return out;
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " [--kernel all|read|write|copy|triad|fma]"
              << " [--sizes-mb 1,4,16,64,256,512,1024,2048]"
              << " [--warmup 2] [--reps 20] [--fma-iters 65536]"
              << " [--csv path.csv]\n";
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if (arg == "--warmup") {
            opt.warmup = std::stoi(need_val(arg));
        } else if (arg == "--reps") {
            opt.reps = std::stoi(need_val(arg));
        } else if (arg == "--fma-iters") {
            opt.fma_iters = std::stoi(need_val(arg));
        } else if (arg == "--kernel") {
            opt.kernel = need_val(arg);
        } else if (arg == "--sizes-mb") {
            opt.sizes_mb = parse_sizes(need_val(arg));
        } else if (arg == "--csv") {
            opt.csv_path = need_val(arg);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            std::exit(EXIT_FAILURE);
        }
    }
    return opt;
}

double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return (v.size() % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

template <typename Fn>
std::vector<double> time_kernel(int warmup, int reps, Fn&& launch) {
    for (int w = 0; w < warmup; ++w) {
        launch();
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> times_ms;
    times_ms.reserve(reps);
    for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        times_ms.push_back(static_cast<double>(ms));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return times_ms;
}

void write_rows(std::ofstream& csv, const std::string& device,
                const std::string& kernel, size_t size_mb, size_t elements,
                double traffic_bytes, double total_flops,
                const std::vector<double>& times_ms) {
    std::vector<double> bw_vals;
    std::vector<double> gf_vals;
    bw_vals.reserve(times_ms.size());
    gf_vals.reserve(times_ms.size());

    for (size_t r = 0; r < times_ms.size(); ++r) {
        double ms = times_ms[r];
        double sec = ms * 1e-3;
        double gb_s = (traffic_bytes > 0.0 && sec > 0.0) ? (traffic_bytes / sec) * 1e-9 : 0.0;
        double gflops = (total_flops > 0.0 && sec > 0.0) ? (total_flops / sec) * 1e-9 : 0.0;
        bw_vals.push_back(gb_s);
        gf_vals.push_back(gflops);

        if (csv.is_open()) {
            csv << TN_GIT_COMMIT << ","
                << "\"" << device << "\","
                << kernel << ","
                << size_mb << ","
                << elements << ","
                << r << ","
                << std::fixed << std::setprecision(6) << ms << ","
                << std::setprecision(3) << gb_s << ","
                << std::setprecision(3) << gflops << "\n";
        }
    }

    std::printf("%-6s size=%4zu MB  median_ms=%8.3f  median_GB/s=%8.2f  median_GFLOP/s=%9.2f\n",
                kernel.c_str(), size_mb, median_val(times_ms),
                median_val(bw_vals), median_val(gf_vals));
}

}  // namespace

int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const std::string device_name(prop.name);
    const int sm_count = prop.multiProcessorCount;

    std::printf("tn_gpu_stream commit=%s device=\"%s\" sms=%d warmup=%d reps=%d\n",
                TN_GIT_COMMIT, device_name.c_str(), sm_count, opt.warmup, opt.reps);

    std::ofstream csv;
    if (!opt.csv_path.empty()) {
        csv.open(opt.csv_path);
        if (!csv.is_open()) {
            std::cerr << "Failed to open CSV file: " << opt.csv_path << "\n";
            return EXIT_FAILURE;
        }
        csv << "git_commit,device,kernel,size_mb,elements,rep,time_ms,gb_s,gflops\n";
    }

    auto want = [&](const std::string& k) {
        return opt.kernel == "all" || opt.kernel == k;
    };

    const bool run_stream =
        want("write") || want("read") || want("copy") || want("triad");

    if (run_stream) {
        const int stream_blocks = sm_count * 64;
        double* d_sink = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sink, static_cast<size_t>(stream_blocks) * sizeof(double)));

        for (size_t size_mb : opt.sizes_mb) {
            size_t req_bytes = size_mb * 1024ULL * 1024ULL;
            size_t n = (req_bytes / sizeof(double)) & ~size_t(1);  // even for double2
            size_t n2 = n / 2;
            size_t arr_bytes = n * sizeof(double);
            int num_arrays = want("triad") ? 3 : (want("copy") ? 2 : 1);

            size_t free_mem = 0, total_mem = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
            if (static_cast<size_t>(num_arrays) * arr_bytes + (64ULL << 20) > free_mem) {
                std::fprintf(stderr, "Skipping size=%zu MB (%d arrays need %.2f GB, free %.2f GB)\n",
                             size_mb, num_arrays,
                             (num_arrays * static_cast<double>(arr_bytes)) / 1e9,
                             static_cast<double>(free_mem) / 1e9);
                continue;
            }

            double2 *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
            CUDA_CHECK(cudaMalloc(&d_a, arr_bytes));
            if (num_arrays >= 2) CUDA_CHECK(cudaMalloc(&d_b, arr_bytes));
            if (num_arrays >= 3) CUDA_CHECK(cudaMalloc(&d_c, arr_bytes));

            // Initialize arrays once on device
            k_write<<<stream_blocks, kBlockSize>>>(d_a, n2, 1.5);
            if (d_b) k_write<<<stream_blocks, kBlockSize>>>(d_b, n2, 2.5);
            if (d_c) k_write<<<stream_blocks, kBlockSize>>>(d_c, n2, 0.0);
            CUDA_CHECK(cudaDeviceSynchronize());

            const double ab = static_cast<double>(arr_bytes);
            if (want("write")) {
                auto ts = time_kernel(opt.warmup, opt.reps, [&] {
                    k_write<<<stream_blocks, kBlockSize>>>(d_a, n2, 3.14);
                });
                write_rows(csv, device_name, "write", size_mb, n, 1.0 * ab, 0.0, ts);
            }
            if (want("read")) {
                auto ts = time_kernel(opt.warmup, opt.reps, [&] {
                    k_read<<<stream_blocks, kBlockSize>>>(d_a, n2, d_sink);
                });
                write_rows(csv, device_name, "read", size_mb, n, 1.0 * ab, 0.0, ts);
            }
            if (want("copy")) {
                auto ts = time_kernel(opt.warmup, opt.reps, [&] {
                    k_copy<<<stream_blocks, kBlockSize>>>(d_a, d_b, n2);
                });
                write_rows(csv, device_name, "copy", size_mb, n, 2.0 * ab, 0.0, ts);
            }
            if (want("triad")) {
                auto ts = time_kernel(opt.warmup, opt.reps, [&] {
                    k_triad<<<stream_blocks, kBlockSize>>>(d_a, d_b, d_c, n2, 2.0);
                });
                write_rows(csv, device_name, "triad", size_mb, n, 3.0 * ab, 0.0, ts);
            }

            CUDA_CHECK(cudaFree(d_a));
            if (d_b) CUDA_CHECK(cudaFree(d_b));
            if (d_c) CUDA_CHECK(cudaFree(d_c));
        }

        CUDA_CHECK(cudaFree(d_sink));
    }

    if (want("fma")) {
        const int fma_blocks = sm_count * 16;
        double* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(fma_blocks) * sizeof(double)));

        const double total_threads = static_cast<double>(fma_blocks) * kBlockSize;
        // 8 chains * 2 FLOPs per FMA * fma_iters
        const double total_flops = total_threads * 16.0 * static_cast<double>(opt.fma_iters);

        auto ts = time_kernel(opt.warmup, opt.reps, [&] {
            k_fma_fp64<<<fma_blocks, kBlockSize>>>(d_out, opt.fma_iters, 0.99999, 0.00001);
        });
        write_rows(csv, device_name, "fma", 0, static_cast<size_t>(total_threads),
                   0.0, total_flops, ts);

        CUDA_CHECK(cudaFree(d_out));
    }

    return EXIT_SUCCESS;
}
