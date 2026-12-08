// --verify: checks the baseline against cases computed by hand, then every other backend against the baseline.

#include "driver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <span>
#include <vector>

namespace
{
// Two correct kernels that sum in different orders (blocking, SIMD partial sums, FMA) differ by at most
// 2 * gamma_nl * rho in this norm, with gamma_nl ~ nl * u (u = 2^-53) and rho = ||(|B| |C|)|| / ||A|| (Higham, ch. 3).
// For inputs uniform in [-1, 1), rho is about 0.75 * sqrt(nl) on average, so the bound is about 1.5 * u * nl^1.5:
// below 1e-12 for nl <= 330. That is an expected value, not a guarantee for every seed; for the cases and seeds below
// the exact bound is at most 8.8e-13. Keep every random case at nl <= 330. Typical differences are around 1e-16 to
// 1e-15. A single wrong term is far above 1e-12.
constexpr double tolerance = 1e-12;
const double not_a_number = std::numeric_limits<double>::quiet_NaN();

// Relative error in the Frobenius norm. A NaN anywhere makes the result NaN, which fails the check.
double relative_error(std::span<const double> result, std::span<const double> reference)
{
    long double diff = 0.0L, norm = 0.0L;
    for (std::size_t e = 0; e < reference.size(); ++e)
    {
        const long double d = static_cast<long double>(result[e]) - reference[e];
        diff += d * d;
        norm += static_cast<long double>(reference[e]) * reference[e];
    }
    const long double error = norm > 0.0L ? std::sqrt(diff / norm) : std::sqrt(diff);
    return static_cast<double>(error);
}

void print_row(const char *backend, Spec spec, const std::string &dims, int threads, const char *error,
               const char *result)
{
    std::printf("%-14s %-4s %-14s %7d  %-11s %s\n", backend, to_string(spec), dims.c_str(), threads, error, result);
}

// ---- Hand-computed cases for the baseline ----
// Small integer inputs: every product and sum is exact in any order, so the comparison is exact.
struct HandCase
{
    const char *label;
    Extents n;
    std::vector<double> B, C, expected_ijl, expected_ilj;
};

std::vector<HandCase> hand_cases()
{
    return {
        // B_i = [[1,2],[3,4]], C = [[5,6],[7,8]], and slice i = 1 is twice slice i = 0 (checks the stride over i).
        //   ijl: A_i = B_i C   with B_i indexed (j, l)  ->  [[19,22],[43,50]]
        //   ilj: A_i = C^T B_i with B_i indexed (l, j)  ->  [[26,38],[30,44]] indexed (k, j)
        {"2x2x2x2 hand",
         {.ni = 2, .nj = 2, .nk = 2, .nl = 2},
         {1, 2, 3, 4, 2, 4, 6, 8},
         {5, 6, 7, 8},
         {19, 22, 43, 50, 38, 44, 86, 100},
         {26, 38, 30, 44, 52, 76, 60, 88}},
        // All four extents differ, so mixing up nj, nk and nl changes the result.
        // In flat storage order B[e] = (7e mod 11) - 5 and C[e] = (5e mod 9) - 4; expected values from numpy.einsum.
        {"2x3x4x5 hand",
         {.ni = 2, .nj = 3, .nk = 4, .nl = 5},
         {-5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0},
         {-4, 1, -3, 2, -2, 3, -1, 4, 0, -4, 1, -3, 2, -2, 3, -1, 4, 0, -4, 1},
         {30, -1, 22, 0, 8, 17, -19, 17, 30, -20, -16, -21, -14, -24, 20, -26, -14, 16, 1, 13, -14, 12, -7, 19},
         {24, -20, 24, -12, 7, 15, 15, -2, -30, -3, 7, 6, -20, 46, -20, 9, -5, 3, 2, 7, -10, 4, -8, 13}},
    };
}

// The inputs are followed by NaN padding and A starts as all NaN. A wrong stride then either reads padding (NaN in
// the result) or writes outside the logical part of A (padding no longer NaN), so both kinds of index error fail.
bool check_by_hand(const HandCase &c, Spec spec)
{
    const std::vector<double> &expected = spec == Spec::ijl ? c.expected_ijl : c.expected_ilj;
    if (c.B.size() != c.n.size_B() || c.C.size() != c.n.size_C() || expected.size() != c.n.size_A())
    {
        return false; // the case itself is inconsistent
    }
    auto padded = [](const std::vector<double> &values) {
        std::vector<double> v(std::max<std::size_t>(64, 3 * values.size()), not_a_number);
        std::copy(values.begin(), values.end(), v.begin());
        return v;
    };
    const std::vector<double> B = padded(c.B), C = padded(c.C);
    std::vector<double> A(std::max<std::size_t>(64, 3 * expected.size()), not_a_number);

    make_baseline(spec, c.n, 1)->run(B.data(), C.data(), A.data());

    for (std::size_t e = 0; e < A.size(); ++e)
    {
        const bool ok = e < expected.size() ? A[e] == expected[e] : std::isnan(A[e]);
        if (!ok)
        {
            return false;
        }
    }
    return true;
}
} // namespace

int run_verify(int threads)
{
    std::printf("%-14s %-4s %-14s %7s  %-11s %s\n", "backend", "spec", "dims", "threads", "rel. error", "result");
    int passed = 0, failures = 0, skipped = 0;

    for (const HandCase &c : hand_cases())
    {
        for (Spec spec : {Spec::ijl, Spec::ilj})
        {
            const bool ok = check_by_hand(c, spec);
            print_row("baseline", spec, c.label, 1, "exact", ok ? "PASS" : "FAIL");
            (ok ? passed : failures) += 1;
        }
    }
    if (failures > 0)
    {
        // A wrong reference makes every other comparison meaningless, and it may read outside the tensors.
        std::printf("verify: the baseline itself is wrong; other backends were not checked\n");
        return failures;
    }

    // Random cases, all with nl <= 330 (see the tolerance above). They cover: extents of 1 in every mode, nk = 1 and
    // nl = 1 alone, sizes that leave remainders of 1 to 7 for SIMD widths of 4 and 8, nk >= 32 and nj >= 64 for tiled
    // kernels, nl = 300 for kernels that block over l, and 3x64x40x48 with every extent a multiple of 8 and at least
    // 32, so that tiles of 32 split into 8 x 8 blocks without remainder, and 2x101x101x131 with more than 96 rows of A
    // per slice for both specs together with two blocks of l, and 1x136x7x130 with several column blocks and two
    // blocks of l at once, and 8x136x100x130 where, with many threads, segments of more than 6 rows meet several
    // column and l blocks (direct-cpu's packed panels). 70001x15x3x5 exceeds the CUDA grid limit of 65535 blocks in y
    // and z: ilj has 70001 slices, ijl 65626 row tiles of 16 rows, the last one partial, so it runs the grid-stride
    // loops of the GPU kernels, with edge tiles, and a cuBLAS batch of more than 65535; the rank sweep needs these
    // paths. It is cheap: 32 MFLOP, 42 MB for B.
    const std::vector<Extents> cases = {
        {.ni = 7, .nj = 5, .nk = 3, .nl = 9},      {.ni = 1, .nj = 1, .nk = 1, .nl = 1},
        {.ni = 1, .nj = 17, .nk = 13, .nl = 5},    {.ni = 33, .nj = 1, .nk = 8, .nl = 3},
        {.ni = 12, .nj = 8, .nk = 1, .nl = 1},     {.ni = 5, .nj = 7, .nk = 1, .nl = 9},
        {.ni = 5, .nj = 7, .nk = 9, .nl = 1},      {.ni = 3, .nj = 6, .nk = 10, .nl = 14},
        {.ni = 16, .nj = 31, .nk = 29, .nl = 64},  {.ni = 65, .nj = 33, .nk = 17, .nl = 129},
        {.ni = 3, .nj = 131, .nk = 67, .nl = 70},  {.ni = 2, .nj = 70, .nk = 66, .nl = 300},
        {.ni = 3, .nj = 64, .nk = 40, .nl = 48},   {.ni = 2, .nj = 101, .nk = 101, .nl = 131},
        {.ni = 1, .nj = 136, .nk = 7, .nl = 130},   {.ni = 8, .nj = 136, .nk = 100, .nl = 130},
        {.ni = 70001, .nj = 15, .nk = 3, .nl = 5},
    };
    // Parallel backends run with one thread and with all threads; some races only show with several threads.
    std::vector<int> thread_counts = {1};
    if (threads > 1)
    {
        thread_counts.push_back(threads);
    }

    for (Spec spec : {Spec::ilj, Spec::ijl})
    {
        for (const Extents &n : cases)
        {
            // Inputs and reference result on the host.
            Buffer h_B(Space::host, n.size_B()), h_C(Space::host, n.size_C());
            Buffer reference(Space::host, n.size_A()), h_A(Space::host, n.size_A());
            Buffer nans(Space::host, n.size_A());
            fill_random(h_B.data(), n.ni, n.size_B() / n.ni, 1, threads);
            fill_random(h_C.data(), n.nl, n.nk, 2, threads);
            fill_value(nans.data(), n.ni, n.size_A() / n.ni, not_a_number, threads);
            make_baseline(spec, n, 1)->run(h_B.data(), h_C.data(), reference.data());

            for (const Backend &backend : backends())
            {
                if (backend.create == make_baseline)
                {
                    continue;
                }
                int last_threads = 0;
                for (int t : thread_counts)
                {
                    const int kernel_threads = threads_for(backend, t);
                    if (kernel_threads == last_threads)
                    {
                        continue; // sequential and GPU backends run once
                    }
                    last_threads = kernel_threads;

                    KernelPtr kernel = backend.create(spec, n, kernel_threads);
                    if (!kernel)
                    {
                        print_row(backend.name, spec, dims_string(n), kernel_threads, "-",
                                  "SKIP (spec not supported)");
                        ++skipped;
                        break;
                    }
                    Buffer B(backend.space, n.size_B()), C(backend.space, n.size_C()), A(backend.space, n.size_A());
                    copy(B, h_B);
                    copy(C, h_C);
                    copy(A, nans); // run() must overwrite every element of A

                    // Run twice: a kernel that accumulates into A or keeps state between runs fails the second time.
                    kernel->run(B.data(), C.data(), A.data());
                    kernel->run(B.data(), C.data(), A.data());
                    synchronise(backend.space);
                    copy(h_A, A);

                    const double error =
                        relative_error({h_A.data(), h_A.size()}, {reference.data(), reference.size()});
                    const bool ok = error < tolerance; // false for NaN
                    char error_text[16];
                    std::snprintf(error_text, sizeof error_text, "%.3g", error);
                    print_row(backend.name, spec, dims_string(n), kernel_threads, error_text, ok ? "PASS" : "FAIL");
                    (ok ? passed : failures) += 1;
                }
            }
        }
    }
    std::printf("verify: %d passed, %d failed, %d skipped (tolerance %.0e)\n", passed, failures, skipped, tolerance);
    return failures;
}
