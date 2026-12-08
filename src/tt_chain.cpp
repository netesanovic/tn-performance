#include "driver.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{

std::size_t parse_positive_size(const std::string &token, const std::string &full)
{
    if (token.empty())
    {
        throw std::invalid_argument("invalid --chain-dims '" + full + "': empty extent");
    }
    std::size_t pos = 0;
    unsigned long long val = 0;
    try
    {
        val = std::stoull(token, &pos, 10);
    }
    catch (const std::exception &)
    {
        throw std::invalid_argument("invalid --chain-dims '" + full + "': bad integer '" + token +
                                    "'");
    }
    if (pos != token.size() || val == 0)
    {
        throw std::invalid_argument("invalid --chain-dims '" + full +
                                    "': extents must be positive integers");
    }
    return static_cast<std::size_t>(val);
}

// Extent mapping for merging block [first, split] with block [split + 1, last] (1-based).
// Every merge is a single row-major Spec::ijl contraction with no transpose.
Extents merge_extents(const ChainDims &dims, const Merge &m)
{
    std::size_t ni = dims.r[static_cast<std::size_t>(m.first - 1)];
    for (int q = m.first; q < m.split; ++q)
    {
        ni *= dims.n[static_cast<std::size_t>(q - 1)];
    }
    const std::size_t nj = dims.n[static_cast<std::size_t>(m.split - 1)];
    const std::size_t nl = dims.r[static_cast<std::size_t>(m.split)];

    std::size_t nk = dims.r[static_cast<std::size_t>(m.last)];
    for (int q = m.split + 1; q <= m.last; ++q)
    {
        nk *= dims.n[static_cast<std::size_t>(q - 1)];
    }

    return Extents{.ni = ni, .nj = nj, .nk = nk, .nl = nl};
}

double block_size_double(const ChainDims &dims, int a, int b)
{
    double s = static_cast<double>(dims.r[static_cast<std::size_t>(a - 1)]);
    for (int q = a; q <= b; ++q)
    {
        s *= static_cast<double>(dims.n[static_cast<std::size_t>(q - 1)]);
    }
    s *= static_cast<double>(dims.r[static_cast<std::size_t>(b)]);
    return s;
}

double merge_flops_double(const ChainDims &dims, int a, int m, int b)
{
    const double left = block_size_double(dims, a, m);
    const double right = block_size_double(dims, m + 1, b);
    const double bond = static_cast<double>(dims.r[static_cast<std::size_t>(m)]);
    return 2.0 * (left / bond) * right;
}

void build_best_order(int a, int b, const std::vector<std::vector<int>> &split_table,
                      ChainOrder &out)
{
    if (a == b)
    {
        return;
    }
    const int m = split_table[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
    build_best_order(a, m, split_table, out);
    build_best_order(m + 1, b, split_table, out);
    out.push_back(Merge{.first = a, .split = m, .last = b});
}

struct BracketParser
{
    const std::string &s;
    int d = 0;
    std::size_t pos = 0;
    int next_core = 1;
    ChainOrder order{};

    std::pair<int, int> parse_atom()
    {
        if (pos >= s.size())
        {
            throw std::invalid_argument("invalid --order '" + s + "': unexpected end of string");
        }
        if (s[pos] == '(')
        {
            ++pos;
            const auto range = parse_pair();
            if (pos >= s.size() || s[pos] != ')')
            {
                throw std::invalid_argument("invalid --order '" + s + "': missing ')'");
            }
            ++pos;
            return range;
        }
        if (s[pos] >= '1' && s[pos] <= '9')
        {
            const int core = s[pos] - '0';
            ++pos;
            if (core != next_core)
            {
                throw std::invalid_argument("invalid --order '" + s +
                                            "': cores must appear in order 1..d");
            }
            ++next_core;
            return {core, core};
        }
        throw std::invalid_argument("invalid --order '" + s + "': unexpected character '" +
                                    std::string(1, s[pos]) + "'");
    }

    std::pair<int, int> parse_pair()
    {
        const auto left = parse_atom();
        const auto right = parse_atom();
        if (left.second + 1 != right.first)
        {
            throw std::invalid_argument("invalid --order '" + s + "': non-adjacent merge");
        }
        order.push_back(Merge{.first = left.first, .split = left.second, .last = right.second});
        return {left.first, right.second};
    }
};

struct StepPlan
{
    Merge merge;
    Extents extents;
    KernelPtr kernel;
    const double *left_ptr = nullptr;
    const double *right_ptr = nullptr;
    double *out_ptr = nullptr;
};

struct ChainPlan
{
    std::vector<std::unique_ptr<Buffer>> cores;
    std::vector<std::unique_ptr<Buffer>> intermediates; // intermediates.back() is final output T
    std::vector<StepPlan> steps;
    double total_flops = 0.0;
};

ChainPlan build_chain_plan(const Backend &backend, const ChainDims &dims, const ChainOrder &order,
                           int threads)
{
    const std::size_t d = dims.n.size();
    ChainPlan plan;
    plan.cores.reserve(d);
    plan.intermediates.reserve(d - 1);
    plan.steps.reserve(d - 1);

    std::map<std::pair<int, int>, double *> block_ptr;

    for (std::size_t q = 0; q < d; ++q)
    {
        const std::size_t elems = dims.r[q] * dims.n[q] * dims.r[q + 1];
        plan.cores.push_back(std::make_unique<Buffer>(backend.space, elems));
        const int core_id = static_cast<int>(q + 1);
        block_ptr[{core_id, core_id}] = plan.cores.back()->data();
    }

    for (const Merge &m : order)
    {
        const Extents ext = merge_extents(dims, m);
        KernelPtr kernel = backend.create(Spec::ijl, ext, threads);
        if (!kernel)
        {
            return {}; // backend does not support Spec::ijl
        }

        auto it_l = block_ptr.find({m.first, m.split});
        auto it_r = block_ptr.find({m.split + 1, m.last});
        if (it_l == block_ptr.end() || it_r == block_ptr.end())
        {
            throw std::runtime_error("tt_chain: internal error resolving block pointers");
        }

        plan.intermediates.push_back(std::make_unique<Buffer>(backend.space, ext.size_A()));
        double *out_ptr = plan.intermediates.back()->data();
        block_ptr[{m.first, m.last}] = out_ptr;

        plan.total_flops += ext.flops();
        plan.steps.push_back(StepPlan{
            .merge = m,
            .extents = ext,
            .kernel = std::move(kernel),
            .left_ptr = it_l->second,
            .right_ptr = it_r->second,
            .out_ptr = out_ptr,
        });
    }

    return plan;
}

void touch_host_value(double *ptr, std::size_t n, double value, int threads)
{
#pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t i = 0; i < n; ++i)
    {
        ptr[i] = value;
    }
}

double relative_frobenius_error(const double *got, const double *ref, std::size_t n)
{
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(got[i]))
        {
            return std::numeric_limits<double>::infinity();
        }
        const double d = got[i] - ref[i];
        diff_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    const double denom = std::sqrt(ref_sq);
    return denom > 0.0 ? std::sqrt(diff_sq) / denom : std::sqrt(diff_sq);
}

} // namespace

ChainDims parse_chain_dims(const std::string &text)
{
    std::vector<std::size_t> vals;
    std::size_t start = 0;
    while (start <= text.size())
    {
        const std::size_t sep = text.find('x', start);
        const std::string tok =
            (sep == std::string::npos) ? text.substr(start) : text.substr(start, sep - start);
        vals.push_back(parse_positive_size(tok, text));
        if (sep == std::string::npos)
        {
            break;
        }
        start = sep + 1;
    }

    if (vals.size() < 5 || (vals.size() % 2) == 0)
    {
        throw std::invalid_argument(
            "invalid --chain-dims '" + text +
            "': expected 2d+1 extents (r0xn1xr1x...xndxrd) with d >= 2");
    }

    const std::size_t d = (vals.size() - 1) / 2;
    ChainDims dims;
    dims.n.reserve(d);
    dims.r.reserve(d + 1);
    for (std::size_t q = 0; q < d; ++q)
    {
        dims.r.push_back(vals[2 * q]);
        dims.n.push_back(vals[2 * q + 1]);
    }
    dims.r.push_back(vals[2 * d]);
    return dims;
}

std::string chain_dims_string(const ChainDims &dims)
{
    std::string out = std::to_string(dims.r[0]);
    for (std::size_t q = 0; q < dims.n.size(); ++q)
    {
        out += "x" + std::to_string(dims.n[q]) + "x" + std::to_string(dims.r[q + 1]);
    }
    return out;
}

ChainOrder parse_order(const std::string &text, const ChainDims &dims)
{
    const int d = static_cast<int>(dims.n.size());
    if (d < 2 || dims.r.size() != dims.n.size() + 1)
    {
        throw std::invalid_argument("tt_chain: ChainDims must have d >= 2 cores and d + 1 ranks");
    }

    ChainOrder order;
    order.reserve(static_cast<std::size_t>(d - 1));

    if (text == "left")
    {
        for (int m = 1; m < d; ++m)
        {
            order.push_back(Merge{.first = 1, .split = m, .last = m + 1});
        }
        return order;
    }

    if (text == "right")
    {
        for (int m = d - 1; m >= 1; --m)
        {
            order.push_back(Merge{.first = m, .split = m, .last = d});
        }
        return order;
    }

    if (text == "best")
    {
        const std::size_t sz = static_cast<std::size_t>(d + 1);
        std::vector<std::vector<double>> dp(sz, std::vector<double>(sz, 0.0));
        std::vector<std::vector<int>> split(sz, std::vector<int>(sz, 0));

        for (int len = 2; len <= d; ++len)
        {
            for (int a = 1; a + len - 1 <= d; ++a)
            {
                const int b = a + len - 1;
                double best_cost = std::numeric_limits<double>::infinity();
                int best_m = a;
                for (int m = a; m < b; ++m)
                {
                    const double cost = dp[static_cast<std::size_t>(a)][static_cast<std::size_t>(m)] +
                                        dp[static_cast<std::size_t>(m + 1)][static_cast<std::size_t>(b)] +
                                        merge_flops_double(dims, a, m, b);
                    if (cost < best_cost)
                    {
                        best_cost = cost;
                        best_m = m;
                    }
                }
                dp[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = best_cost;
                split[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = best_m;
            }
        }

        build_best_order(1, d, split, order);
        return order;
    }

    if (d > 9)
    {
        throw std::invalid_argument("invalid --order '" + text +
                                    "': bracket notation supports at most 9 cores");
    }

    BracketParser parser{.s = text, .d = d, .pos = 0, .next_core = 1, .order = {}};
    const auto full = parser.parse_pair();
    if (parser.pos != text.size() || full.first != 1 || full.second != d || parser.next_core != d + 1)
    {
        throw std::invalid_argument("invalid --order '" + text +
                                    "': expected 'left', 'right', 'best', or full bracketing of 1.." +
                                    std::to_string(d));
    }
    return parser.order;
}

void run_chain(const RunConfig &config, const ChainDims &dims, const std::string &order_text)
{
    const Backend &backend = find_backend(config.backend);
    const ChainOrder order = parse_order(order_text, dims);
    const int threads = threads_for(backend, config.threads);
    const int init_threads = config.serial_init ? 1 : threads;

    CsvOutput csv(config.csv); // validate CSV path/header before allocating or running

    ChainPlan plan = build_chain_plan(backend, dims, order, threads);
    if (plan.steps.empty())
    {
        throw std::runtime_error("backend '" + std::string(backend.name) +
                                 "' does not support Spec::ijl needed for TT chains");
    }

    const bool on_gpu = (backend.space == Space::device);
    const std::size_t d = dims.n.size();

    std::vector<std::unique_ptr<Buffer>> h_cores;
    std::unique_ptr<Buffer> h_out;

    if (on_gpu)
    {
        h_cores.reserve(d);
        for (std::size_t q = 0; q < d; ++q)
        {
            const std::size_t n_outer = dims.r[q];
            const std::size_t slice = dims.n[q] * dims.r[q + 1];
            h_cores.push_back(std::make_unique<Buffer>(Space::host_pinned, n_outer * slice));
            fill_random(h_cores.back()->data(), n_outer, slice, config.seed + q, init_threads);
        }
        h_out = std::make_unique<Buffer>(Space::host_pinned, plan.intermediates.back()->size());
    }
    else
    {
        for (std::size_t q = 0; q < d; ++q)
        {
            const std::size_t n_outer = dims.r[q];
            const std::size_t slice = dims.n[q] * dims.r[q + 1];
            fill_random(plan.cores[q]->data(), n_outer, slice, config.seed + q, init_threads);
        }
        for (std::unique_ptr<Buffer> &buf : plan.intermediates)
        {
            touch_host_value(buf->data(), buf->size(), 0.0, init_threads);
        }
    }

    std::vector<Sample> samples;
    samples.reserve(static_cast<std::size_t>(config.reps));

    for (int rep = -config.warmup; rep < config.reps; ++rep)
    {
        Sample sample;
        sample.rep = rep;

        if (on_gpu)
        {
            const double t0 = wall_time();
            for (std::size_t q = 0; q < d; ++q)
            {
                copy(*plan.cores[q], *h_cores[q]);
            }
            synchronise(backend.space);
            sample.upload_s = wall_time() - t0;
        }

        synchronise(backend.space);
        const double t0 = wall_time();
        for (StepPlan &step : plan.steps)
        {
            step.kernel->run(step.left_ptr, step.right_ptr, step.out_ptr);
        }
        synchronise(backend.space);
        sample.total_s = wall_time() - t0;

        if (on_gpu)
        {
            const double td = wall_time();
            copy(*h_out, *plan.intermediates.back());
            synchronise(backend.space);
            sample.download_s = wall_time() - td;
        }

        for (StepPlan &step : plan.steps)
        {
            const Timings &ph = step.kernel->timings();
            sample.phases.transpose_B += ph.transpose_B;
            sample.phases.gemm += ph.gemm;
            sample.phases.transpose_A += ph.transpose_A;
        }

        if (rep >= 0)
        {
            samples.push_back(std::move(sample));
        }
    }

    RunInfo info;
    info.variant = plan.steps.front().kernel->variant();
    info.case_name = "chain-" + order_text;
    info.dims = chain_dims_string(dims);
    info.flops = plan.total_flops;
    info.threads = threads;

    csv.write(config, backend, info, samples);
}

int verify_chains(int threads)
{
    struct ChainTest
    {
        std::string dims_text;
        std::vector<std::string> orders;
    };

    // Small uneven 3-core and 4-core chains where contraction orders differ in FLOPs & intermediates.
    const std::vector<ChainTest> tests = {
        {"1x4x3x5x7x6x1", {"left", "right", "best"}},
        {"1x3x2x4x5x3x2x4x1", {"left", "right", "(12)(34)", "best"}},
    };

    const std::string base_name = "baseline";
    const Backend &base_backend = find_backend(base_name);
    constexpr double kTol = 1.0e-12;
    int failures = 0;

    for (const ChainTest &tc : tests)
    {
        const ChainDims dims = parse_chain_dims(tc.dims_text);
        const std::size_t d = dims.n.size();

        // Build host reference inputs
        std::vector<std::unique_ptr<Buffer>> ref_cores;
        ref_cores.reserve(d);
        for (std::size_t q = 0; q < d; ++q)
        {
            const std::size_t n_outer = dims.r[q];
            const std::size_t slice = dims.n[q] * dims.r[q + 1];
            ref_cores.push_back(std::make_unique<Buffer>(Space::host, n_outer * slice));
            fill_random(ref_cores.back()->data(), n_outer, slice, 100 + q, 1);
        }

        // Compute reference output using baseline in left-to-right order
        const ChainOrder ref_order = parse_order("left", dims);
        ChainPlan ref_plan = build_chain_plan(base_backend, dims, ref_order, 1);
        for (std::size_t q = 0; q < d; ++q)
        {
            copy(*ref_plan.cores[q], *ref_cores[q]);
        }
        for (StepPlan &step : ref_plan.steps)
        {
            step.kernel->run(step.left_ptr, step.right_ptr, step.out_ptr);
        }
        const Buffer &ref_out = *ref_plan.intermediates.back();

        for (const Backend &backend : backends())
        {
            const int th = threads_for(backend, threads);

            for (const std::string &ord_text : tc.orders)
            {
                const ChainOrder ord = parse_order(ord_text, dims);
                ChainPlan plan = build_chain_plan(backend, dims, ord, th);
                if (plan.steps.empty())
                {
                    std::printf("%-14s %-12s %-18s %4d  %-10s  SKIP\n", backend.name,
                                ("chain-" + ord_text).c_str(), tc.dims_text.c_str(), th, "-");
                    continue;
                }

                for (std::size_t q = 0; q < d; ++q)
                {
                    copy(*plan.cores[q], *ref_cores[q]);
                }

                // Fill output with NaN and run twice to catch untouched elements or accumulation.
                Buffer host_out(Space::host, ref_out.size());
                const double nan_val = std::numeric_limits<double>::quiet_NaN();
                touch_host_value(host_out.data(), host_out.size(), nan_val, 1);
                copy(*plan.intermediates.back(), host_out);

                for (int pass = 0; pass < 2; ++pass)
                {
                    for (StepPlan &step : plan.steps)
                    {
                        step.kernel->run(step.left_ptr, step.right_ptr, step.out_ptr);
                    }
                    synchronise(backend.space);
                }

                copy(host_out, *plan.intermediates.back());
                synchronise(backend.space);

                const double err =
                    relative_frobenius_error(host_out.data(), ref_out.data(), ref_out.size());
                const bool ok = (err < kTol);
                if (!ok)
                {
                    ++failures;
                }
                std::printf("%-14s %-12s %-18s %4d  %10.2e  %s\n", backend.name,
                            ("chain-" + ord_text).c_str(), tc.dims_text.c_str(), th, err,
                            ok ? "PASS" : "FAIL");
            }
        }
    }

    return failures;
}
