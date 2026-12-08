// Command line of tn_bench. See README.md or run `tn_bench --help`.

#include "driver.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <omp.h>

namespace
{
const char *usage = R"(usage:
  tn_bench --info                     build, machine and backends
  tn_bench --list                     backends in this build
  tn_bench --verify                   check every backend against the baseline; exit code 1 on failure
  tn_bench --backend NAME --dims NIxNJxNKxNL [options]
options:
  --spec ilj|ijl     contraction (default ilj): ilj is A_ikj = B_ilj C_lk, ijl is A_ijk = B_ijl C_lk
  --reps N           timed repetitions (default 10)
  --warmup N         untimed repetitions first (default 2, at least 1)
  --seed N           seed of the random input (default 1)
  --csv FILE         append the results to FILE instead of printing them
  --serial-init      initialise the tensors with one thread (NUMA first-touch experiment)
The number of threads is taken from OMP_NUM_THREADS.
)";

template <typename T> T parse_number(std::string_view text, const char *what)
{
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || end != text.data() + text.size())
    {
        throw std::invalid_argument(std::string("invalid ") + what + ": '" + std::string(text) + "'");
    }
    return value;
}

std::size_t checked_product(std::size_t a, std::size_t b)
{
    if (b != 0 && a > SIZE_MAX / b)
    {
        throw std::invalid_argument("--dims: tensor size overflows size_t");
    }
    return a * b;
}

Extents parse_dims(std::string_view text)
{
    std::vector<std::size_t> values;
    while (true)
    {
        const std::size_t x = text.find('x');
        values.push_back(parse_number<std::size_t>(text.substr(0, x), "extent in --dims"));
        if (x == std::string_view::npos)
        {
            break;
        }
        text.remove_prefix(x + 1);
    }
    if (values.size() != 4)
    {
        throw std::invalid_argument("--dims needs four extents: NIxNJxNKxNL");
    }
    for (std::size_t v : values)
    {
        if (v == 0)
        {
            throw std::invalid_argument("--dims: extents must be at least 1");
        }
    }
    const Extents n{.ni = values[0], .nj = values[1], .nk = values[2], .nl = values[3]};
    checked_product(checked_product(n.ni, n.nj), std::max(n.nk, n.nl)); // sizes of A and B
    checked_product(n.nl, n.nk);                                        // size of C
    return n;
}

Spec parse_spec(std::string_view text)
{
    if (text == "ilj")
        return Spec::ilj;
    if (text == "ijl")
        return Spec::ijl;
    throw std::invalid_argument("--spec must be ilj or ijl, not '" + std::string(text) + "'");
}

void print_info(int threads)
{
    std::printf("git commit:   %s\n", git_commit());
    std::printf("compiler:     %s, C++ %ld\n", compiler_name(), static_cast<long>(__cplusplus));
    std::printf("flags:        %s\n", build_flags());
    std::printf("host:         %s\n", host_name().c_str());
    std::printf("cpu:          %s\n", cpu_model().c_str());
    std::printf("threads:      %d (OMP_PLACES=%s, OMP_PROC_BIND=%s)\n", threads,
                std::getenv("OMP_PLACES") ? std::getenv("OMP_PLACES") : "unset",
                std::getenv("OMP_PROC_BIND") ? std::getenv("OMP_PROC_BIND") : "unset");
    std::printf("BLAS:         %s\n", library_info());
#if defined(TN_HAVE_CUDA)
    std::string gpu;
    try
    {
        gpu = gpu_name();
    }
    catch (const std::exception &error) // e.g. --info on a node without a GPU
    {
        gpu = std::string("none usable (") + error.what() + ")";
    }
    std::printf("CUDA:         %s, %s\n", cuda_compiler(), cuda_flags());
    std::printf("GPU:          %s\n", gpu.c_str());
#else
    std::printf("CUDA:         disabled\n");
#endif
    std::printf("backends:    ");
    for (const Backend &backend : backends())
    {
        std::printf(" %s", backend.name);
    }
    std::printf("\n");
}

int run(int argc, char **argv)
{
    std::vector<std::string_view> args(argv + 1, argv + argc);
    if (args.empty())
    {
        std::fputs(usage, stderr);
        return 1;
    }

    RunConfig config;
    config.threads = omp_get_max_threads();
    bool info = false, list = false, verify = false, have_backend = false;
    Spec spec = Spec::ilj;
    std::string_view dims;
    std::string chain_dims;
    std::string order = "left";

    for (std::size_t a = 0; a < args.size(); ++a)
    {
        const std::string_view arg = args[a];
        auto value = [&]() -> std::string_view {
            if (a + 1 >= args.size())
            {
                throw std::invalid_argument(std::string(arg) + " needs a value");
            }
            return args[++a];
        };

        if (arg == "--help" || arg == "-h")
        {
            std::fputs(usage, stdout);
            return 0;
        }
        else if (arg == "--info")
            info = true;
        else if (arg == "--list")
            list = true;
        else if (arg == "--verify")
            verify = true;
        else if (arg == "--backend")
        {
            config.backend = std::string(value());
            have_backend = true;
        }
        else if (arg == "--spec")
            spec = parse_spec(value());
        else if (arg == "--dims")
            dims = value();
        else if (arg == "--chain-dims")
            chain_dims = std::string(value());
        else if (arg == "--order")
            order = std::string(value());
	else if (arg == "--reps")
            config.reps = parse_number<int>(value(), "--reps");
        else if (arg == "--warmup")
            config.warmup = parse_number<int>(value(), "--warmup");
        else if (arg == "--seed")
            config.seed = parse_number<std::uint64_t>(value(), "--seed");
        else if (arg == "--csv")
            config.csv = std::string(value());
        else if (arg == "--serial-init")
            config.serial_init = true;
        else
            throw std::invalid_argument("unknown option '" + std::string(arg) + "' (see --help)");
    }
    if (config.reps < 1 || config.warmup < 1)
    {
        // At least one warm-up run, so that starting the OpenMP threads is never inside a timed run.
        throw std::invalid_argument("--reps and --warmup must be at least 1");
    }

    if (info)
    {
        print_info(config.threads);
    }
    if (list)
    {
        for (const Backend &backend : backends())
        {
            std::printf("%s\n", backend.name);
        }
    }
    if (verify && run_verify(config.threads) > 0)
    {
        return 1;
    }
    if (have_backend)
    {
        if (!dims.empty() && !chain_dims.empty())
        {
            throw std::invalid_argument("use either --dims or --chain-dims, not both");
        }
        if (!chain_dims.empty())
        {
            run_chain(config, parse_chain_dims(chain_dims), order);
        }
        else if (!dims.empty())
        {
            run_contraction(config, spec, parse_dims(dims));
        }
        else
        {
            throw std::invalid_argument(
                "--backend needs --dims NIxNJxNKxNL or --chain-dims r0xn1xr1x...");
        }
    }
    else if (!info && !list && !verify)
    {
        throw std::invalid_argument("nothing to do (see --help)");
    }
    return 0;
}
} // namespace

int main(int argc, char **argv)
{
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
