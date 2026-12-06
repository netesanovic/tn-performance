// Direct: compute the contraction from the original layout of the 3-tensors A and B, which are never rearranged in
// memory (unlike TTGT), and without BLAS. Only the matrix C is transposed (ilj) or packed (ijl) once per run, and
// cache-sized panels of B are copied into a per-thread buffer (see "Packing"). For every slice i the contraction is a
// small matrix product, computed by a register-blocked micro-kernel:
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
//   from memory about once instead of once per row block. Read in place, its rows use only a few L2 sets when nj is
//   a multiple of 512, so it is re-read from L3 (packing removes this). The block of A (mc x nc, 96 KiB) stays in L2
//   while the l blocks add to it.
// - ijl (X = B_i is the large operand, Y = C is shared): one column block with all columns, so each block of B_i is
//   read once and C is re-read from L3 per row block. Blocking the columns here would re-read B_i per column block.
// - The first l block stores into A, later ones add their partial sums.
// - The block of X (mc x kc, 96 KiB) stays in L2 while all strips of the column block use it.
// - Each strip of Y (kc x 2 vectors, 16 KiB with AVX-512) is reused by all micro-tiles of the row block.
//
// Packing (TN_PACK_DIRECT=ON, the default): Y is copied into a contiguous buffer, in strips of 2 vectors' width,
// strip after strip (element (l, c) of a strip at l * strip + c). Read in place, the rows of a strip lie ld_y doubles
// apart; when ld_y * 8 bytes is a multiple of 512 bytes they share a few L1 sets, so the strip is re-read from L2 for
// every micro-tile (and for ilj with nj a multiple of 512 the panel shares a few L2 sets and is re-read from L3 once
// per row block). Packed, a strip is 16 contiguous KiB.
// ilj packs the column panel of B_i (nl x nc, nl KiB) once per thread, slice segment and column block, into a buffer
// per thread. The copy stays in cache and adds no memory traffic while the panel and, between two row blocks, the
// 96 rows of C_t fit: in L2 up to about nl = 1100, in L2 plus the thread's share of L3 up to about nl = 1250 (on
// compute-p2 with all cores busy). Beyond that the packed panel is written back to memory and fetched again by the
// next pack, which costs up to about 1.5 times the traffic of B more than reading in place (mathematician's cache
// model); use TN_PACK_DIRECT=OFF or a smaller nc for such nl. A thread's segment of at most mr rows uses each element
// of the panel once, so it reads B_i in place instead.
// ijl packs C once per run, all threads together, into one shared buffer (C is the same for every slice). For ilj,
// X = C is read down its columns: consecutive l lie nk doubles apart, which conflicts in L1 the same way; so ilj also
// stores C transposed (nk x nl) once per run, in a shared buffer, and reads each row of it sequentially. Packing and
// transposing C cost O(nl nk) per run, against
// O(ni nj nk nl) for the contraction; unlike TTGT, the 3-tensors A and B are never rearranged in memory. With
// TN_PACK_DIRECT=OFF, B and C are read in place (variant "... unpacked").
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
#if defined(TN_UNPACKED_DIRECT)
#define TN_DIRECT_PACKING " unpacked"
constexpr bool packed = false;
#else
#define TN_DIRECT_PACKING " packed"
constexpr bool packed = true;
#endif

#if defined(__AVX512F__)
constexpr std::size_t width = 8; // doubles per vector
constexpr const char *kernel_name = "avx512 6x16" TN_DIRECT_PACKING;
using Mask = __mmask8; // which lanes of a vector a masked load or store touches
#elif defined(__AVX__)
constexpr std::size_t width = 4;
constexpr const char *kernel_name = "avx 6x8" TN_DIRECT_PACKING;
using Mask = unsigned; // unused
#else
constexpr std::size_t width = 2;
constexpr const char *kernel_name = "sse2 6x4" TN_DIRECT_PACKING;
using Mask = unsigned; // unused
#endif
typedef double vec __attribute__((vector_size(width * sizeof(double))));

constexpr std::size_t mr = 6;            // rows per micro-tile
constexpr std::size_t kc = 128;          // l per block: a strip of Y is kc * 2 * width * 8 bytes (16 KiB with AVX-512)
constexpr std::size_t mc = 16 * mr;      // rows per block: the block of X is mc * kc * 8 bytes (96 KiB)
constexpr std::size_t nc = 128;          // columns per block for ilj, a multiple of 2 * width
constexpr std::size_t strip = 2 * width; // columns per strip of a packed panel
static_assert(nc % strip == 0, "a panel of nc columns must consist of whole strips");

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
    std::size_t col_block;  // columns per outer block: nc, or n_cols for a single block
    const double *y_packed; // y already packed over all columns (ijl: C), or nullptr
};

// Where the tiles of one column block (columns from c0) read y: element (l, c) at
// base[(c - c0) / strip * strip_step + l * ld + (c - c0) % strip]. In place: base = y + c0, ld = ld_y,
// strip_step = strip, which is y[l * ld_y + c]. Packed: ld = strip, strip_step = n_l * strip.
struct YView
{
    const double *base;
    std::size_t ld, strip_step, c0;

    const double *at(std::size_t l, std::size_t c) const
    {
        const std::size_t d = c - c0;
        return base + d / strip * strip_step + l * ld + d % strip;
    }
};

// Copies columns [c0, c1) of y (n_l rows) into `panel`, strip by strip: element (l, c) of the strip starting at column
// cs goes to panel[(cs - c0) / strip * n_l * strip + l * strip + c - cs]. A last, narrower strip is not padded.
void pack_panel(const double *__restrict y, std::size_t ld_y, std::size_t n_l, std::size_t c0, std::size_t c1,
                double *__restrict panel)
{
    for (std::size_t cs = c0; cs < c1; cs += strip)
    {
        const std::size_t w = std::min(strip, c1 - cs);
        double *dst = panel + (cs - c0) / strip * n_l * strip;
        const double *src = y + cs;
        if (w == strip)
        {
            for (std::size_t l = 0; l < n_l; ++l)
            {
                store(dst + l * strip, load(src + l * ld_y));
                store(dst + l * strip + width, load(src + l * ld_y + width));
            }
        }
        else
        {
            for (std::size_t l = 0; l < n_l; ++l)
            {
                for (std::size_t c = 0; c < w; ++c)
                {
                    dst[l * strip + c] = src[l * ld_y + c];
                }
            }
        }
    }
}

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

// Micro-tiles down rows [ic, ic_end) for the columns starting at jc; yt points at row 0, column jc of y.
template <std::size_t V, bool Masked>
void tile_column(const Operands &o, const double *x, const double *yt, std::size_t ld_y, std::size_t ic,
                 std::size_t ic_end, std::size_t jc, std::size_t n_l, bool accumulate, Mask mask)
{
    for (std::size_t ir = ic; ir < ic_end; ir += mr)
    {
        const double *xt = x + ir * o.x_row;
        double *at = o.a + ir * o.ld_a + jc;
        switch (std::min(mr, ic_end - ir))
        {
        case 6:
            micro_tile<6, V, Masked>(xt, o.x_row, o.x_l, yt, ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        case 5:
            micro_tile<5, V, Masked>(xt, o.x_row, o.x_l, yt, ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        case 4:
            micro_tile<4, V, Masked>(xt, o.x_row, o.x_l, yt, ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        case 3:
            micro_tile<3, V, Masked>(xt, o.x_row, o.x_l, yt, ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        case 2:
            micro_tile<2, V, Masked>(xt, o.x_row, o.x_l, yt, ld_y, at, o.ld_a, n_l, accumulate, mask);
            break;
        default:
            micro_tile<1, V, Masked>(xt, o.x_row, o.x_l, yt, ld_y, at, o.ld_a, n_l, accumulate, mask);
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

// Rows [r0, r1) of one slice's product, all columns. `panel` is this thread's buffer for packing y per column block
// (ilj); unused if y is read in place or already packed.
void compute_rows(const Operands &o, std::size_t r0, std::size_t r1, double *panel)
{
    for (std::size_t jb = 0; jb < o.n_cols; jb += o.col_block)
    {
        const std::size_t jb_end = std::min(jb + o.col_block, o.n_cols); // only the last block can be partial
        YView yv{o.y + jb, o.ld_y, strip, jb};
        if (packed && o.y_packed != nullptr)
        {
            yv = {o.y_packed + jb / strip * o.n_l * strip, strip, o.n_l * strip, jb};
        }
        else if (packed && r1 - r0 > mr) // with at most mr rows, every element would be used only once
        {
            pack_panel(o.y, o.ld_y, o.n_l, jb, jb_end, panel);
            yv = {panel, strip, o.n_l * strip, jb};
        }
        for (std::size_t ic = r0; ic < r1; ic += mc)
        {
            const std::size_t ic_end = std::min(ic + mc, r1);
            for (std::size_t lc = 0; lc < o.n_l; lc += kc)
            {
                const std::size_t n_l = std::min(kc, o.n_l - lc);
                const bool accumulate = lc > 0;
                const double *x = o.x + lc * o.x_l;
                std::size_t jc = jb;
                for (; jc + 2 * width <= jb_end; jc += 2 * width)
                {
                    tile_column<2, false>(o, x, yv.at(lc, jc), yv.ld, ic, ic_end, jc, n_l, accumulate, Mask{});
                }
                if (jc + width <= jb_end)
                {
                    tile_column<1, false>(o, x, yv.at(lc, jc), yv.ld, ic, ic_end, jc, n_l, accumulate, Mask{});
                    jc += width;
                }
                if (jc < jb_end)
                {
#if defined(__AVX512F__)
                    const auto mask = static_cast<Mask>((1u << (jb_end - jc)) - 1u);
                    tile_column<1, true>(o, x, yv.at(lc, jc), yv.ld, ic, ic_end, jc, n_l, accumulate, mask);
#else
                    edge_columns(x + ic * o.x_row, o.x_row, o.x_l, yv.at(lc, jc), yv.ld, o.a + ic * o.ld_a + jc, o.ld_a,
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
          strips_C_((n.nk + strip - 1) / strip), threads_(threads)
    {
        timings_.busy.assign(static_cast<std::size_t>(threads), 0.0);
        if (!packed)
        {
            return;
        }
        // Packing buffers, allocated and first-touched here (untimed) by the threads that use them.
        if (spec_ == Spec::ilj)
        {
            panels_ = std::make_unique<Buffer>(Space::host, static_cast<std::size_t>(threads) * nl_ * nc);
            fill_value(panels_->data(), static_cast<std::size_t>(threads), nl_ * nc, 0.0, threads);
            C_t_ = std::make_unique<Buffer>(Space::host, nk_ * nl_);
            fill_value(C_t_->data(), nk_, nl_, 0.0, threads);
        }
        else
        {
            packed_C_ = std::make_unique<Buffer>(Space::host, strips_C_ * nl_ * strip);
            fill_value(packed_C_->data(), strips_C_, nl_ * strip, 0.0, threads);
        }
    }

    const char *variant() const override { return kernel_name; }

    void run(const double *B, const double *C, double *A) override
    {
        std::fill(timings_.busy.begin(), timings_.busy.end(), 0.0);
        const double start = wall_time();
#pragma omp parallel num_threads(threads_)
        {
            double t0 = wall_time();
            double busy = 0.0; // work time without the wait at the barrier
            const int t = omp_get_thread_num(), p = omp_get_num_threads();
            if constexpr (packed)
            {
                // Rearrange C once for all slices (ijl: in strips; ilj: transposed), each thread its share, then all
                // wait.
                if (spec_ == Spec::ijl)
                {
                    const Range s = static_range(strips_C_, p, t);
                    if (s.begin < s.end)
                    {
                        pack_panel(C, nk_, nl_, s.begin * strip, std::min(s.end * strip, nk_),
                                   packed_C_->data() + s.begin * nl_ * strip);
                    }
                }
                else
                {
                    transpose_C(C, C_t_->data(), static_range(nk_, p, t));
                }
                busy = wall_time() - t0;
#pragma omp barrier
                t0 = wall_time();
            }
            double *panel =
                (packed && spec_ == Spec::ilj) ? panels_->data() + static_cast<std::size_t>(t) * nl_ * nc : nullptr;
            const Range rows = static_range(ni_ * m_, p, t);
            for (std::size_t row = rows.begin; row < rows.end;)
            {
                const std::size_t i = row / m_, first = row % m_;
                const std::size_t last = std::min(m_, first + (rows.end - row));
                compute_rows(operands(i, B, C, A), first, last, panel);
                row += last - first;
            }
            timings_.busy[static_cast<std::size_t>(t)] = busy + (wall_time() - t0);
        }
        timings_.gemm = wall_time() - start; // one phase: the whole contraction
    }

  private:
    // C_t[k][l] = C[l][k] for the rows k in `rows`: each thread writes the rows it first-touched.
    void transpose_C(const double *C, double *C_t, Range rows) const
    {
        for (std::size_t k = rows.begin; k < rows.end; ++k)
        {
            for (std::size_t l = 0; l < nl_; ++l)
            {
                C_t[k * nl_ + l] = C[l * nk_ + k];
            }
        }
    }

    // Slice i as a = x * y (see the top of the file).
    Operands operands(std::size_t i, const double *B, const double *C, double *A) const
    {
        if (spec_ == Spec::ilj)
        {
            // A_i[k][j] = sum_l C[l][k] B_i[l][j]
            if (packed)
            {
                // x(k, l) = C_t[k][l]: each row read sequentially
                return {C_t_->data(), nl_, 1, B + i * nl_ * nj_, nj_, A + i * nk_ * nj_, nj_, nj_, nl_, nc, nullptr};
            }
            return {C, 1, nk_, B + i * nl_ * nj_, nj_, A + i * nk_ * nj_, nj_, nj_, nl_, nc, nullptr};
        }
        // A_i[j][k] = sum_l B_i[j][l] C[l][k]
        const double *packed_y = packed ? packed_C_->data() : nullptr;
        return {B + i * nj_ * nl_, nl_, 1, C, nk_, A + i * nj_ * nk_, nk_, nk_, nl_, nk_, packed_y};
    }

    Spec spec_;
    std::size_t ni_, nj_, nk_, nl_;
    std::size_t m_;        // rows of A_i: nj for ijl, nk for ilj
    std::size_t strips_C_; // strips of a packed C (ijl)
    int threads_;
    std::unique_ptr<Buffer> panels_;   // ilj, packed: one panel of nl x nc per thread
    std::unique_ptr<Buffer> packed_C_; // ijl, packed: C in strips, shared by all threads
    std::unique_ptr<Buffer> C_t_;      // ilj, packed: C transposed, shared by all threads
};
} // namespace

KernelPtr make_direct_cpu(Spec spec, const Extents &n, int threads)
{
    return std::make_unique<DirectCpu>(spec, n, threads);
}
