// The list of backends in this build. To add one: write its file, add it to CMakeLists.txt,
// and add one line here in your own block (inside the #if of the library it needs).

#include "kernel.hpp"

#include <chrono>
#include <stdexcept>
#include <string>

const char *to_string(Spec spec)
{
    return spec == Spec::ijl ? "ijl" : "ilj";
}

const std::vector<Backend> &backends()
{
    static const std::vector<Backend> table = {
        // ---- CPU track ----
        {.name = "baseline", .space = Space::host, .sequential = true, .create = make_baseline},
        {.name = "direct-cpu", .space = Space::host, .sequential = false, .create = make_direct_cpu},
#if defined(TN_HAVE_BLAS)
        {.name = "ttgt-cpu", .space = Space::host, .sequential = false, .create = make_ttgt_cpu},
        {.name = "batched-cpu", .space = Space::host, .sequential = false, .create = make_batched_cpu},
#endif
        // ---- GPU track ----
// ---- GPU track ----
#if defined(TN_HAVE_CUDA)
        {.name = "batched-gpu", .space = Space::device, .sequential = false, .create = make_batched_gpu},
	{.name = "ttgt-gpu", .space = Space::device, .sequential = false, .create = make_ttgt_gpu},
	{.name = "direct-gpu", .space = Space::device, .sequential = false, .create = make_direct_gpu},
#endif
    };
    return table;
}

const Backend &find_backend(const std::string &name)
{
    for (const Backend &backend : backends())
    {
        if (name == backend.name)
        {
            return backend;
        }
    }
    std::string available;
    for (const Backend &backend : backends())
    {
        available += std::string(" ") + backend.name;
    }
    throw std::invalid_argument("unknown backend '" + name + "'. Available in this build:" + available);
}

double wall_time()
{
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

int threads_for(const Backend &backend, int threads)
{
    // GPU backends use one host thread to launch work.
    return (backend.sequential || backend.space == Space::device) ? 1 : threads;
}
