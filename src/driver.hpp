#pragma once
// The program's run modes, called by main.cpp. Only .cpp files include this header, so C++20 is fine here.

#include "kernel.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

struct RunConfig
{
    std::string backend = "baseline";
    std::string csv;          // file to append to; empty: print to stdout
    int threads = 1;          // set by main from omp_get_max_threads(), i.e. OMP_NUM_THREADS
    int warmup = 2;           // at least 1, so that thread start-up is never timed
    int reps = 10;
    std::uint64_t seed = 1;
    bool serial_init = false; // initialise with one thread (NUMA first-touch experiment)
};

// What one run measured, as it appears in the CSV.
struct RunInfo
{
    std::string variant;   // Kernel::variant(): code path of the backend, if it has several
    std::string case_name; // "ilj" or "ijl"; later also "chain-left" and "chain-right"
    std::string dims;      // e.g. "64x64x32x32"
    double flops = 0.0;    // exact count of the whole case
    int threads = 1;       // CPU threads the kernel used
};

// One repetition, written as one CSV row.
struct Sample
{
    int rep = 0;
    double total_s = 0.0;             // the kernel alone, without host-device transfers
    std::optional<double> upload_s;   // GPU backends only
    std::optional<double> download_s; // GPU backends only
    Timings phases;
};

// CSV output. It is opened before any measurement, so that a bad path fails at once. An existing file is appended
// to only if its header matches the columns of this program; otherwise use a new file.
class CsvOutput
{
  public:
    explicit CsvOutput(const std::string &path); // empty path: stdout
    ~CsvOutput();
    CsvOutput(const CsvOutput &) = delete;
    CsvOutput &operator=(const CsvOutput &) = delete;

    void write(const RunConfig &config, const Backend &backend, const RunInfo &info,
               const std::vector<Sample> &samples);

  private:
    std::string path_;
    std::FILE *file_ = nullptr;
    bool header_needed_ = true;
};

int run_verify(int threads); // returns the number of failures
void run_contraction(const RunConfig &config, Spec spec, const Extents &n);

// TT chain G_1 ... G_d with d >= 2 cores; core q has shape (r_{q-1}, n_q, r_q).
struct ChainDims
{
    std::vector<std::size_t> n; // n_1 ... n_d
    std::vector<std::size_t> r; // r_0 ... r_d (size d + 1)
};

// One merge step: contract neighbouring blocks [first, split] and [split + 1, last] (1-based).
struct Merge
{
    int first = 0;
    int split = 0;
    int last = 0;
};
using ChainOrder = std::vector<Merge>; // d - 1 merges in execution order

ChainDims parse_chain_dims(const std::string &text);
std::string chain_dims_string(const ChainDims &dims);
ChainOrder parse_order(const std::string &text, const ChainDims &dims);

int verify_chains(int threads); // returns the number of failures
void run_chain(const RunConfig &config, const ChainDims &dims, const std::string &order_text);

// Facts about this binary and machine, shared by --info and the CSV output (defined in bench.cpp).
std::string dims_string(const Extents &n); // "NIxNJxNKxNL"
std::string host_name();
std::string cpu_model();
const char *git_commit();
const char *compiler_name();
const char *build_flags();
const char *cuda_compiler(); // empty in a build without CUDA
const char *cuda_flags();    // empty in a build without CUDA
const char *library_info();
