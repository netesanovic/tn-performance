// Entry point of the benchmark program. So far it only reports the build configuration.

#include <cstdio>
#include <cstring>

#include <omp.h>

static void print_info()
{
#if defined(__VERSION__)
    std::printf("compiler:    %s\n", __VERSION__);
#endif
    std::printf("C++ std:     %ld\n", static_cast<long>(__cplusplus));
    std::printf("max threads: %d\n", omp_get_max_threads());
#if defined(TN_HAVE_CUDA)
    std::printf("CUDA:        enabled\n");
#else
    std::printf("CUDA:        disabled\n");
#endif
}

int main(int argc, char **argv)
{
    if (argc == 2 && std::strcmp(argv[1], "--info") == 0)
    {
        print_info();
        return 0;
    }
    std::fprintf(stderr, "usage: %s --info\n", argv[0]);
    return 1;
}
