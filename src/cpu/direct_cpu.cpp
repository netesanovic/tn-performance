// Direct: compute the contraction straight from the original layout, with no transposes, no packing into buffers and
// no BLAS. For every slice i the contraction is a small matrix product, computed by a register-blocked micro-kernel:
//
//   ilj: A_i (nk x nj) = C^T (nk x nl) * B_i (nl x nj)    rows k, columns j (contiguous), sum over l
//   ijl: A_i (nj x nk) = B_i (nj x nl) * C   (nl x nk)    rows j, columns k (contiguous), sum over l
//
// Both are "rows of A = X * Y" with Y read along its rows (contiguous) and X read with strides: X = C read down its
// columns for ilj (C[l][k], stride nk in l, 1 in k), X = B_i read along its rows for ijl (B[j][l], stride nl in j).
//
// Micro-kernel: an mr x (2 vectors) block of A (mr = 6) is kept in 12 vector accumulators while l runs: per l, two
// vector loads of a row of Y, mr broadcasts of X and 2 mr fused multiply-adds. Vectors are GCC vector types of
// 8 doubles with AVX-512, 4 with AVX, 2 otherwise, so the vector width does not depend on GCC's preference for 256-bit
// loops. Rows left over (fewer than mr) use the same kernel with fewer rows. Columns left over use a one-vector tile,
// then, for the last fewer-than-a-vector columns, a masked vector tile with AVX-512, or a short loop with independent
// sums per column without it.
//
// Cache blocking, outermost first: columns in blocks of col_block, rows in blocks of mc, l in blocks of kc.
// - ilj (Y = B_i is the large operand): col_block = nc. Between two row blocks the whole column panel of Y
//   (nl x nc, 1 MiB at nl = 1024) is swept, so it must stay in L2 (or the thread's share of L3) for B_i to be read
//   from memory about once instead of once per row block. It nearly fills a 2 MiB L2 at nl = 1024, and when nj is a
//   multiple of 512 its rows use only a few L2 sets, so it is re-read from L3. The block of A (mc x nc, 96 KiB)
//   stays in L2 while the l blocks add to it.
// - ijl (X = B_i is the large operand, Y = C is shared): one column block with all columns, so each block of B_i is
//   read once and C is re-read from L3 per row block. Blocking the columns here would re-read B_i per column block.
// - The first l block stores into A, later ones add their partial sums.
// - The block of X (mc x kc, 96 KiB) stays in L2 while all strips of the column block use it.
// - Each strip of Y (kc x 2 vectors, 16 KiB with AVX-512) is reused by all micro-tiles of the row block. It is not
//   packed: its kc rows lie ld_y doubles apart, so it stays in L1 only if those rows spread over the L1 sets. If
//   ld_y * 8 bytes is a multiple of 512 bytes (ld_y a multiple of 64), the rows share too few sets and the strip is
//   re-read from L2 for every micro-tile; at multiples of 4 KiB all rows fall into one set.
//
// Parallelisation: like every CPU kernel (kernel.hpp), the rows of A of all slices are split with static_range, so a
// thread computes the rows it first-touched; its range is cut at slice ends. C is read by all threads.

#include "kernel.hpp"

#include <algorithm>
#include <cstring>

#include <omp.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace
{
#if defined(__AVX512F__)
constexpr std::size_t width = 8; // doubles per vector
constexpr const char *kernel_name = "avx512 6x16";
using Mask = __mmask8; // which lanes of a vector a masked load or store touches
#elif defined(__AVX__)
constexpr std::size_t width = 4;
constexpr const char *kernel_name = "avx 6x8";
using Mask = unsigned; // unused
#else
constexpr std::size_t width = 2;
constexpr const char *kernel_name = "sse2 6x4";
using Mask = unsigned; // unused
#endif
typedef double vec __attribute__((vector_size(width * sizeof(double))));

constexpr std::size_t mr = 6;       // rows per micro-tile
constexpr std::size_t kc = 128;     // l per block: a strip of Y is kc * 2 * width * 8 bytes (16 KiB with AVX-512)
constexpr std::size_t mc = 16 * mr; // rows per block: the block of X is mc * kc * 8 bytes (96 KiB)
constexpr std::size_t nc = 128;     // columns per block, a multiple of 2 * width: a panel of Y is kc * nc * 8 bytes

[[gnu::always_inline]] inline vec load(const double *p)
{
    vec v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

[[gnu::always_inline]] inline void store(double *p, vec v) { std::memcpy(p, &v, sizeof v); }

// Load or store one vector; with Masked, only the lanes in `mask` (AVX-512 only; the other lanes load as 0).
template <bool Masked> [[gnu::always_inline]] inline vec load_lanes(const double *p, [[maybe_unused]] Mask mask)
{
#if defined(__AVX512F__)
    if constexpr (Masked)
    {
        return _mm512_maskz_loadu_pd(mask, p);
    }
#endif
    return load(p);
}

template <bool Masked> [[gnu::always_inline]] inline void store_lanes(double *p, vec v, [[maybe_unused]] Mask mask)
{
#if defined(__AVX512F__)
    if constexpr (Masked)
    {
        _mm512_mask_storeu_pd(p, mask, v);
        return;
    }
#endif
    store(p, v);
}

// One matrix product per slice, in the form a[r][c] = sum_l x[r, l] y[l][c].
struct Operands
{
    const double *x; // element (r, l) at x[r * x_row + l * x_l]
    std::size_t x_row, x_l;
    const double *y; // element (l, c) at y[l * ld_y + c]
    std::size_t ld_y;
    double *a; // element (r, c) at a[r * ld_a + c]
    std::size_t ld_a;
    std::size_t n_cols, n_l;
    std::size_t col_block; // columns per outer block: nc, or n_cols for a single block
};

// a[r][c] (= or +=) sum over l < n_l of x[r, l] y[l][c], for r < R (at most mr) and the columns of V vectors. With
// Masked, the last vector covers only the columns in `mask`.
template <std::size_t R, std::size_t V, bool Masked>
[[gnu::always_inline]] inline void micro_tile(const double *__restrict x, std::size_t x_row, std::size_t x_l,
                                              const double *__restrict y, std::size_t ld_y, double *__restrict a,
                                              std::size_t ld_a, std::size_t n_l, bool accumulate, Mask mask)
{
    vec acc[R][V] = {};
    for (std::size_t l = 0; l < n_l; ++l)
    {
        vec yv[V];
#pragma GCC unroll 8
        for (std::size_t v = 0; v + 1 < V; ++v)
        {
            yv[v] = load(y + l * ld_y + v * width);
        }
        yv[V - 1] = load_lanes<Masked>(y + l * ld_y + (V - 1) * width, mask); // only the last vector can be masked
#pragma GCC unroll 8
        for (std::size_t r = 0; r < R; ++r)
        {
            const double xv = x[r * x_row + l * x_l]; // broadcast
#pragma GCC unroll 8
            for (std::size_t v = 0; v < V; ++v)
            {
                acc[r][v] += xv * yv[v];
            }
        }
    }
#pragma GCC unroll 8
    for (std::size_t r = 0; r < R; ++r)
    {
        double *row = a + r * ld_a;
#pragma GCC unroll 8
        for (std::size_t v = 0; v + 1 < V; ++v)
        {
            if (accumulate)
            {
                acc[r][v] += load(row + v * width);
            }
            store(row + v * width, acc[r][v]);
        }
        double *last = row + (V - 1) * width;
        if (accumulate)
        {
            acc[r][V - 1] += load_lanes<Masked>(last, mask);
        }
        store_lanes<Masked>(last, acc[r][V - 1], mask);
    }
}

// Micro-tiles down rows [ic, ic_end) for the columns starting at jc.
template <std::size_t V, bool Masked>
void tile_column(const Operands &o, const double *x, const double *y, std::size_t ic, std::size_t ic_end,
                 std::size_t jc, std::size_t n_l, bool accumulate, Mask mask)
{
    for (std::size_t ir = ic; ir < ic_end; ir += mr)
    {
        const double *xt = x + ir * o.x_row;
        const double *yt = y + jc;
        double *at = o.a + ir * o.ld_a + jc;
        switch (std::min(mr, ic_end - ir))
        {
        case 6:
            micro_tile<6, V, Masked>(xt, o.x_row, o.x_l, yt, o.ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        case 5:
            micro_tile<5, V, Masked>(xt, o.x_row, o.x_l, yt, o.ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        case 4:
            micro_tile<4, V, Masked>(xt, o.x_row, o.x_l, yt, o.ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        case 3:
            micro_tile<3, V, Masked>(xt, o.x_row, o.x_l, yt, o.ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        case 2:
            micro_tile<2, V, Masked>(xt, o.x_row, o.x_l, yt, o.ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        default:
            micro_tile<1, V, Masked>(xt, o.x_row, o.x_l, yt, o.ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        }
    }
}

#if !defined(__AVX512F__)
// The last cols < width columns without masked vectors: per row, one independent sum per column, so the additions of
// different columns overlap instead of forming one long dependency chain.
void edge_columns(const double *__restrict x, std::size_t x_row, std::size_t x_l, const double *__restrict y,
                  std::size_t ld_y, double *__restrict a, std::size_t ld_a, std::size_t rows, std::size_t cols,
                  std::size_t n_l, bool accumulate)
{
    for (std::size_t r = 0; r < rows; ++r)
    {
        double sum[width] = {};
        for (std::size_t l = 0; l < n_l; ++l)
        {
            const double xv = x[r * x_row + l * x_l];
            for (std::size_t c = 0; c < cols; ++c)
            {
                sum[c] += xv * y[l * ld_y + c];
            }
        }
        for (std::size_t c = 0; c < cols; ++c)
        {
            a[r * ld_a + c] = accumulate ? a[r * ld_a + c] + sum[c] : sum[c];
        }
    }
}
#endif

// Rows [r0, r1) of one slice's product, all columns.
void compute_rows(const Operands &o, std::size_t r0, std::size_t r1)
{
    for (std::size_t jb = 0; jb < o.n_cols; jb += o.col_block)
    {
        const std::size_t jb_end = std::min(jb + o.col_block, o.n_cols); // only the last block can be partial
        for (std::size_t ic = r0; ic < r1; ic += mc)
        {
            const std::size_t ic_end = std::min(ic + mc, r1);
            for (std::size_t lc = 0; lc < o.n_l; lc += kc)
            {
                const std::size_t n_l = std::min(kc, o.n_l - lc);
                const bool accumulate = lc > 0;
                const double *x = o.x + lc * o.x_l;
                const double *y = o.y + lc * o.ld_y;
                std::size_t jc = jb;
                for (; jc + 2 * width <= jb_end; jc += 2 * width)
                {
                    tile_column<2, false>(o, x, y, ic, ic_end, jc, n_l, accumulate, Mask{});
                }
                if (jc + width <= jb_end)
                {
                    tile_column<1, false>(o, x, y, ic, ic_end, jc, n_l, accumulate, Mask{});
                    jc += width;
                }
                if (jc < jb_end)
                {
#if defined(__AVX512F__)
                    const auto mask = static_cast<Mask>((1u << (jb_end - jc)) - 1u);
                    tile_column<1, true>(o, x, y, ic, ic_end, jc, n_l, accumulate, mask);
#else
                    edge_columns(x + ic * o.x_row, o.x_row, o.x_l, y + jc, o.ld_y, o.a + ic * o.ld_a + jc, o.ld_a,
                                 ic_end - ic, jb_end - jc, n_l, accumulate);
#endif
                }
            }
        }
    }
}

class DirectCpu final : public Kernel
{
  public:
    DirectCpu(Spec spec, const Extents &n, int threads)
        : spec_(spec), ni_(n.ni), nj_(n.nj), nk_(n.nk), nl_(n.nl), m_(spec == Spec::ijl ? n.nj : n.nk),
          threads_(threads)
    {
        timings_.busy.assign(static_cast<std::size_t>(threads), 0.0);
    }

    const char *variant() const override { return kernel_name; }

    void run(const double *B, const double *C, double *A) override
    {
        std::fill(timings_.busy.begin(), timings_.busy.end(), 0.0);
        const double start = wall_time();
#pragma omp parallel num_threads(threads_)
        {
            const double t0 = wall_time();
            const Range rows = static_range(ni_ * m_, omp_get_num_threads(), omp_get_thread_num());
            for (std::size_t row = rows.begin; row < rows.end;)
            {
                const std::size_t i = row / m_, first = row % m_;
                const std::size_t last = std::min(m_, first + (rows.end - row));
                compute_rows(operands(i, B, C, A), first, last);
                row += last - first;
            }
            timings_.busy[static_cast<std::size_t>(omp_get_thread_num())] = wall_time() - t0;
        }
        timings_.gemm = wall_time() - start; // one phase: the whole contraction
    }

  private:
    // Slice i as a = x * y (see the top of the file).
    Operands operands(std::size_t i, const double *B, const double *C, double *A) const
    {
        if (spec_ == Spec::ilj)
        {
            // A_i[k][j] = sum_l C[l][k] B_i[l][j]
            return {C, 1, nk_, B + i * nl_ * nj_, nj_, A + i * nk_ * nj_, nj_, nj_, nl_, nc};
        }
        // A_i[j][k] = sum_l B_i[j][l] C[l][k]
        return {B + i * nj_ * nl_, nl_, 1, C, nk_, A + i * nj_ * nk_, nk_, nk_, nl_, nk_};
    }

    Spec spec_;
    std::size_t ni_, nj_, nk_, nl_;
    std::size_t m_; // rows of A_i: nj for ijl, nk for ilj
    int threads_;
};
} // namespace

KernelPtr make_direct_cpu(Spec spec, const Extents &n, int threads)
{
    return std::make_unique<DirectCpu>(spec, n, threads);
}
