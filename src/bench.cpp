// Timed runs of one contraction with one backend, and the CSV output.

#include "build_info.hpp"
#include "driver.hpp"
#if defined(TN_HAVE_BLAS)
#include "cpu/blas.hpp"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
std::string env_or(const char *name, const char *fallback)
{
    const char *value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? value : fallback;
}

// CSV fields must not contain commas, quotes or line breaks; we replace them instead of quoting.
std::string field(std::string text)
{
    for (char &c : text)
    {
        if (c == ',')
            c = ';';
        else if (c == '"')
            c = '\'';
        else if (c == '\n' || c == '\r')
            c = ' ';
    }
    return text;
}

std::string number(double value)
{
    char text[32];
    std::snprintf(text, sizeof text, "%.9g", value);
    return text;
}

std::string number(const std::optional<double> &value)
{
    return value ? number(*value) : "";
}

std::string joined(const std::vector<double> &values)
{
    std::string text;
    for (std::size_t t = 0; t < values.size(); ++t)
    {
        text += (t == 0 ? "" : ";") + number(values[t]);
    }
    return text;
}

std::string first_line_starting_with(const char *path, const std::string &prefix)
{
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line))
    {
        if (line.rfind(prefix, 0) == 0)
        {
            return line;
        }
    }
    return "";
}

const char *csv_header = "host,partition,job_id,git_commit,compiler,flags,modules,library,device,source,"
                         "backend,variant,case,dims,threads,places,bind,serial_init,seed,warmup,rep,flops,"
                         "total_s,upload_s,download_s,transpose_B_s,gemm_s,transpose_A_s,thread_busy_s";
} // namespace

// ---- CSV output ----

CsvOutput::CsvOutput(const std::string &path) : path_(path)
{
    if (path_.empty())
    {
        file_ = stdout;
        return;
    }
    std::error_code error;
    if (std::filesystem::is_directory(path_, error))
    {
        throw std::runtime_error("'" + path_ + "' is a folder; --csv needs a file name");
    }
    if (std::filesystem::exists(path_, error) && std::filesystem::file_size(path_, error) > 0)
    {
        std::ifstream existing(path_);
        if (!existing)
        {
            throw std::runtime_error("cannot read '" + path_ + "' to check its CSV columns");
        }
        std::string first_line;
        std::getline(existing, first_line);
        if (!first_line.empty() && first_line.back() == '\r')
        {
            first_line.pop_back();
        }
        if (first_line != csv_header)
        {
            throw std::runtime_error("'" + path_ + "' has other CSV columns than this version writes; use a new file");
        }
        header_needed_ = false;
    }
    file_ = std::fopen(path_.c_str(), "a");
    if (file_ == nullptr)
    {
        throw std::runtime_error("cannot open '" + path_ + "' for appending (does the folder exist?)");
    }
}

CsvOutput::~CsvOutput()
{
    // A destructor must not throw, so a late write error is only reported.
    if (file_ != nullptr && file_ != stdout && std::fclose(file_) != 0)
    {
        std::fprintf(stderr, "warning: closing '%s' failed; the CSV file may be incomplete\n", path_.c_str());
    }
}

void CsvOutput::write(const RunConfig &config, const Backend &backend, const RunInfo &info,
                      const std::vector<Sample> &samples)
{
    // GPU rows also record the CUDA compiler and its flags.
    const bool gpu = backend.space == Space::device;
    std::string compiler = compiler_name(), flags = build_flags();
    if (gpu && *cuda_compiler() != '\0')
    {
        compiler += std::string(" + ") + cuda_compiler();
        flags += std::string(" | CUDA: ") + cuda_flags();
    }

    // The same for every row of this run.
    const std::string fixed =
        field(host_name()) + "," + field(env_or("SLURM_JOB_PARTITION", "")) + "," + field(env_or("SLURM_JOB_ID", "")) +
        "," + field(git_commit()) + "," + field(compiler) + "," + field(flags) + "," +
        field(env_or("LOADEDMODULES", "")) + "," + field(library_info()) + "," +
        field(gpu ? gpu_name() : cpu_model()) + ",cpp," + field(backend.name) + "," + field(info.variant) + "," +
        field(info.case_name) + "," +
        field(info.dims) + "," + std::to_string(info.threads) + "," + field(env_or("OMP_PLACES", "")) + "," +
        field(env_or("OMP_PROC_BIND", "")) + "," + (config.serial_init ? "1" : "0") + "," +
        std::to_string(config.seed) + "," + std::to_string(config.warmup);

    if (header_needed_)
    {
        std::fprintf(file_, "%s\n", csv_header);
        header_needed_ = (file_ == stdout); // stdout gets a header for every run
    }
    char flops[32];
    std::snprintf(flops, sizeof flops, "%.0f", info.flops);
    for (const Sample &s : samples)
    {
        std::fprintf(file_, "%s,%d,%s,%s,%s,%s,%s,%s,%s,%s\n", fixed.c_str(), s.rep, flops,
                     number(s.total_s).c_str(), number(s.upload_s).c_str(), number(s.download_s).c_str(),
                     number(s.phases.transpose_B).c_str(), number(s.phases.gemm).c_str(),
                     number(s.phases.transpose_A).c_str(), joined(s.phases.busy).c_str());
    }
    if (std::fflush(file_) != 0 || std::ferror(file_))
    {
        throw std::runtime_error("writing the CSV output failed");
    }
}

// ---- One contraction ----

void run_contraction(const RunConfig &config, Spec spec, const Extents &n)
{
    const Backend &backend = find_backend(config.backend);
    CsvOutput csv(config.csv); // before any measurement: a bad path fails here
    const bool on_gpu = backend.space == Space::device;
    const int threads = threads_for(backend, config.threads);
    // CPU tensors are first-touched by as many threads as the kernel uses, so a sequential kernel finds all its data
    // on its own NUMA node. GPU staging buffers are filled with all threads; their placement is not measured.
    const int init_threads = config.serial_init ? 1 : (on_gpu ? config.threads : threads);

    // ---- Setup (untimed) ----
    // The tensors live where the backend needs them. CPU backends get them directly; GPU backends get device
    // buffers that are uploaded from pinned host buffers in every repetition.
    Buffer B(backend.space, n.size_B());
    Buffer C(backend.space, n.size_C());
    Buffer A(backend.space, n.size_A());
    std::unique_ptr<Buffer> h_B, h_C, h_A;
    double *init_B = B.data(), *init_C = C.data(), *init_A = A.data();
    if (on_gpu)
    {
        h_B = std::make_unique<Buffer>(Space::host_pinned, n.size_B());
        h_C = std::make_unique<Buffer>(Space::host_pinned, n.size_C());
        h_A = std::make_unique<Buffer>(Space::host_pinned, n.size_A());
        init_B = h_B->data();
        init_C = h_C->data();
        init_A = h_A->data();
    }
    // First touch of A and B in rows (all modes but the last), following the split of the rows of A that every CPU
    // kernel must use (see kernel.hpp). For ilj, B_i has nl rows per nk rows of A_i, mapped by touch_range. C is read
    // whole by every thread, so no partition matches it; it is spread over the threads in row blocks.
    const std::size_t row_A = spec == Spec::ijl ? n.nk : n.nj;
    const std::size_t row_B = spec == Spec::ijl ? n.nl : n.nj;
    const RowMap map_B = spec == Spec::ijl ? RowMap{} : RowMap{n.nk, n.nl};
    fill_random(init_B, n.size_B() / row_B, row_B, config.seed, init_threads, map_B);
    fill_random(init_C, n.nl, n.nk, config.seed + 1, init_threads);
    fill_value(init_A, n.size_A() / row_A, row_A, 0.0, init_threads);

    KernelPtr kernel = backend.create(spec, n, threads);
    if (!kernel)
    {
        throw std::runtime_error(std::string("backend '") + backend.name + "' does not support spec " +
                                 to_string(spec) + " yet");
    }

    // ---- Timed repetitions; negative rep numbers are warm-up runs and are not recorded ----
    std::vector<Sample> samples;
    for (int rep = -config.warmup; rep < config.reps; ++rep)
    {
        Sample s;
        s.rep = rep;
        if (on_gpu)
        {
            const double t0 = wall_time();
            copy(B, *h_B);
            copy(C, *h_C);
            synchronise(Space::device);
            s.upload_s = wall_time() - t0;
        }

        synchronise(backend.space);
        const double t0 = wall_time();
        kernel->run(B.data(), C.data(), A.data()); // the only work inside the timed region
        synchronise(backend.space);
        s.total_s = wall_time() - t0;

        if (on_gpu)
        {
            const double t1 = wall_time();
            copy(*h_A, A);
            s.download_s = wall_time() - t1;
        }
        s.phases = kernel->timings();
        if (rep >= 0)
        {
            samples.push_back(std::move(s));
        }
    }

    // ---- Output (untimed) ----
    const RunInfo info{.variant = kernel->variant(),
                       .case_name = to_string(spec),
                       .dims = dims_string(n),
                       .flops = n.flops(),
                       .threads = threads};
    csv.write(config, backend, info, samples);

    std::vector<double> totals;
    for (const Sample &s : samples)
    {
        totals.push_back(s.total_s);
    }
    std::sort(totals.begin(), totals.end());
    const std::size_t mid = totals.size() / 2;
    const double median = totals.size() % 2 == 1 ? totals[mid] : 0.5 * (totals[mid - 1] + totals[mid]);
    // A quick look only; the analysis uses the CSV rows.
    std::fprintf(stderr, "%s%s%s %s %s threads=%d: median %.6g s, %.3f GFlop/s over %d reps\n", backend.name,
                 info.variant.empty() ? "" : " ", info.variant.c_str(), info.case_name.c_str(), info.dims.c_str(),
                 threads, median,
                 median > 0.0 ? info.flops / median * 1e-9 : 0.0, config.reps);
}

// ---- Build and machine information ----

std::string dims_string(const Extents &n)
{
    return std::to_string(n.ni) + "x" + std::to_string(n.nj) + "x" + std::to_string(n.nk) + "x" +
           std::to_string(n.nl);
}

std::string host_name()
{
    const std::string slurm_node = env_or("SLURMD_NODENAME", "");
    if (!slurm_node.empty())
    {
        return slurm_node;
    }
    std::ifstream file("/proc/sys/kernel/hostname"); // Linux
    std::string name;
    if (std::getline(file, name) && !name.empty())
    {
        return name;
    }
    return env_or("HOSTNAME", env_or("COMPUTERNAME", "unknown").c_str());
}

std::string cpu_model()
{
    const std::string line = first_line_starting_with("/proc/cpuinfo", "model name"); // Linux
    const std::size_t colon = line.find(':');
    if (colon != std::string::npos && colon + 2 <= line.size())
    {
        return line.substr(colon + 2);
    }
    return env_or("PROCESSOR_IDENTIFIER", "unknown"); // Windows
}

const char *git_commit()
{
    return TN_GIT_COMMIT;
}

const char *compiler_name()
{
    return TN_COMPILER;
}

const char *build_flags()
{
    return TN_BUILD_FLAGS;
}

const char *cuda_compiler()
{
    return TN_CUDA_COMPILER;
}

const char *cuda_flags()
{
    return TN_CUDA_FLAGS;
}

const char *library_info()
{
#if defined(TN_HAVE_BLAS)
    static const std::string description = blas_description();
    return description.c_str();
#else
    return "none";
#endif
}
