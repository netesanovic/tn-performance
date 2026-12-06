// TTGT (transpose, transpose, GEMM, transpose): permute the tensors so that the contraction becomes one large matrix
// product, then permute the result back.
//
//   ilj: B_ilj -> B'_ijl           transpose_B: per slice i, B_i (nl x nj) -> B'_i (nj x nl)
//        A'_(ij)k = B'_(ij)l C_lk  gemm: one dgemm, M = ni*nj, N = nk, K = nl, on all OpenBLAS threads
//        A'_ijk -> A_ikj           transpose_A: per slice i, A'_i (nj x nk) -> A_i (nk x nj)
//   ijl: the layout is already A_(ij)k = B_(ij)l C_lk, so both transposes are skipped and only the dgemm runs.
//
// The transposes are cache-blocked in tiles of `tile` x `tile` doubles. Inside a tile, full 8 x 8 blocks are
// transposed in AVX-512 registers (transpose_8x8: 8 row loads, 24 shuffles, 8 row stores, each store one 64-byte row
// of the destination) when the compiler targets AVX-512 (-march=native on compute-p1, compute-p2 and gpu-a100 hosts)
// and TN_SIMD_TRANSPOSE is on. The rest of the tile, and everything on other CPUs or with -DTN_SIMD_TRANSPOSE=OFF,
// uses the scalar loop: it reads along rows and writes along columns, so each of the tile's 32 destination cache
// lines is reused for 8 rows; when the destination row length is a multiple of 256 doubles (128 on an 8-way L1) those
// lines share a few L1 sets and thrash (L2 still catches them). GCC does not vectorise the scalar loop's strided
// stores. variant() reports which path was compiled.
// The transposes are split over the threads like every CPU kernel (kernel.hpp):
// transpose_A by the rows of A (static_range), transpose_B by the rows of B that the driver first-touched for the
// same threads (touch_range). The workspaces B' and A' are first-touched in the constructor with the matching split,
// so when the thread count divides ni, every thread transposes only its own slices, on its own NUMA node.
// The dgemm splits its work internally. From the OpenBLAS 0.3.30 source (not measured): it uses
// min(threads, flops / 524288) threads and, for M >> nk, contiguous blocks of rows (i, j), which match the first touch
// of B' and A'. That split is not under our control.

#include "cpu/blas.hpp"
#include "kernel.hpp"

#include <algorithm>
#include <memory>

#include <omp.h>

// The register transpose needs AVX-512F; CMake's TN_SIMD_TRANSPOSE=OFF defines TN_SCALAR_TRANSPOSE to compare both.
#if defined(__AVX512F__) && !defined(TN_SCALAR_TRANSPOSE)
#define TN_TRANSPOSE_AVX512 1
#include <immintrin.h>
#endif

namespace
{
// 32 x 32 doubles = 8 KiB per tile for the source and 8 KiB for the destination: both fit in a 32 or 48 KiB L1 cache
// (unless the destination stride maps them to too few sets, see above).
constexpr std::size_t tile = 32;

// dst[c * ld_dst + r] = src[r * ld_src + c] for rows r in [r0, r1) and columns c in [c0, c1) of src, one element at
// a time.
void transpose_scalar(const double *__restrict src, std::size_t ld_src, double *__restrict dst, std::size_t ld_dst,
                      std::size_t r0, std::size_t r1, std::size_t c0, std::size_t c1)
{
    for (std::size_t r = r0; r < r1; ++r)
    {
        for (std::size_t c = c0; c < c1; ++c)
        {
            dst[c * ld_dst + r] = src[r * ld_src + c];
        }
    }
}

#if defined(TN_TRANSPOSE_AVX512)
// dst (8 x 8, row length ld_dst) = transpose of src (8 x 8, row length ld_src), in registers. Element (r, c) of src
// is written as element (c, r) of dst. Write x_rc for element c of row r.
[[gnu::always_inline]] inline void transpose_8x8(const double *__restrict src, std::size_t ld_src,
                                                 double *__restrict dst, std::size_t ld_dst)
{
    __m512d x[8], t[8], u[8];
    for (int r = 0; r < 8; ++r)
    {
        x[r] = _mm512_loadu_pd(src + r * ld_src);
    }
    // 1. Interleave pairs of rows inside each 128-bit lane:
    //    t[2q] = x_a0 x_b0 | x_a2 x_b2 | x_a4 x_b4 | x_a6 x_b6 and t[2q+1] = the same with odd columns,
    //    where (a, b) = (2q, 2q+1).
    for (int q = 0; q < 4; ++q)
    {
        t[2 * q] = _mm512_unpacklo_pd(x[2 * q], x[2 * q + 1]);
        t[2 * q + 1] = _mm512_unpackhi_pd(x[2 * q], x[2 * q + 1]);
    }
    // 2. Combine 128-bit lanes of two row pairs (indices 0-7 pick from the first operand, 8-15 from the second):
    //    u[0] = x_00 x_10 x_20 x_30 | x_04 x_14 x_24 x_34 (columns 0 and 4 of rows 0-3), u[2] = columns 2 and 6,
    //    u[1] = columns 1 and 5, u[3] = columns 3 and 7; u[4..7] the same for rows 4-7.
    const __m512i even = _mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0);
    const __m512i odd = _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2);
    for (int h = 0; h < 2; ++h) // h = 0: rows 0-3, h = 1: rows 4-7
    {
        u[4 * h + 0] = _mm512_permutex2var_pd(t[4 * h + 0], even, t[4 * h + 2]);
        u[4 * h + 2] = _mm512_permutex2var_pd(t[4 * h + 0], odd, t[4 * h + 2]);
        u[4 * h + 1] = _mm512_permutex2var_pd(t[4 * h + 1], even, t[4 * h + 3]);
        u[4 * h + 3] = _mm512_permutex2var_pd(t[4 * h + 1], odd, t[4 * h + 3]);
    }
    // 3. Join the 256-bit halves of rows 0-3 and rows 4-7: column c (c < 4) is the low halves of u[c] and u[c + 4],
    //    column c + 4 the high halves. Each result is one row of dst.
    for (int c = 0; c < 4; ++c)
    {
        _mm512_storeu_pd(dst + c * ld_dst, _mm512_shuffle_f64x2(u[c], u[c + 4], 0x44));
        _mm512_storeu_pd(dst + (c + 4) * ld_dst, _mm512_shuffle_f64x2(u[c], u[c + 4], 0xEE));
    }
}
#endif

// dst[c * ld_dst + r] = src[r * ld_src + c] for rows r in [r0, r1) and columns c in [c0, c1) of src, in tiles.
void transpose_block(const double *__restrict src, std::size_t ld_src, double *__restrict dst, std::size_t ld_dst,
                     std::size_t r0, std::size_t r1, std::size_t c0, std::size_t c1)
{
    for (std::size_t rt = r0; rt < r1; rt += tile)
    {
        const std::size_t r_end = std::min(rt + tile, r1);
        for (std::size_t ct = c0; ct < c1; ct += tile)
        {
            const std::size_t c_end = std::min(ct + tile, c1);
            // Rows [rt, r_vec) x columns [ct, c_vec) of the tile go in 8 x 8 register blocks, the rest element-wise.
            std::size_t r_vec = rt, c_vec = ct;
#if defined(TN_TRANSPOSE_AVX512)
            r_vec = rt + (r_end - rt) / 8 * 8;
            c_vec = ct + (c_end - ct) / 8 * 8;
            for (std::size_t r = rt; r < r_vec; r += 8)
            {
                for (std::size_t c = ct; c < c_vec; c += 8)
                {
                    transpose_8x8(src + r * ld_src + c, ld_src, dst + c * ld_dst + r, ld_dst);
                }
            }
#endif
            transpose_scalar(src, ld_src, dst, ld_dst, rt, r_vec, c_vec, c_end); // right edge of the 8 x 8 part
            transpose_scalar(src, ld_src, dst, ld_dst, r_vec, r_end, ct, c_end); // bottom rows, full width
        }
    }
}

class TtgtCpu final : public Kernel
{
  public:
    TtgtCpu(Spec spec, const Extents &n, int threads)
        : spec_(spec), ni_(n.ni), nj_(n.nj), nk_(n.nk), nl_(n.nl), blas_m_(to_blas_int(n.ni * n.nj)),
          blas_nk_(to_blas_int(n.nk)), blas_nl_(to_blas_int(n.nl)), threads_(threads)
    {
        blas_set_threads(threads); // one dgemm on all threads
        if (spec_ == Spec::ilj)
        {
            timings_.busy.assign(static_cast<std::size_t>(threads), 0.0);
            // Workspaces, first-touched by rows (i, j), mapped from the split of the rows of A: B' is written by
            // transpose_B, A' by the dgemm (OpenBLAS splits its M = ni*nj rows into nearly equal contiguous blocks).
            // Always touched in parallel, also with --serial-init.
            Bt_ = std::make_unique<Buffer>(Space::host, n.size_B());
            At_ = std::make_unique<Buffer>(Space::host, n.size_A());
            fill_value(Bt_->data(), ni_ * nj_, nl_, 0.0, threads_, RowMap{nk_, nj_});
            fill_value(At_->data(), ni_ * nj_, nk_, 0.0, threads_, RowMap{nk_, nj_});
        }
    }

    const char *variant() const override
    {
        if (spec_ == Spec::ijl)
        {
            return ""; // no transposes
        }
#if defined(TN_TRANSPOSE_AVX512)
        return "transpose avx512-8x8";
#else
        return "transpose scalar";
#endif
    }

    void run(const double *B, const double *C, double *A) override
    {
        if (spec_ == Spec::ijl)
        {
            // A = B C as row-major (ni*nj x nl) times (nl x nk); no transposes, so their phases stay 0.
            const double t0 = wall_time();
            gemm(B, C, A);
            timings_.gemm = wall_time() - t0;
            return;
        }
        std::fill(timings_.busy.begin(), timings_.busy.end(), 0.0);
        const double t0 = wall_time();
        transpose_B(B, Bt_->data());
        const double t1 = wall_time();
        gemm(Bt_->data(), C, At_->data()); // A' = B' C
        const double t2 = wall_time();
        transpose_A(At_->data(), A);
        const double t3 = wall_time();
        timings_.transpose_B = t1 - t0;
        timings_.gemm = t2 - t1;
        timings_.transpose_A = t3 - t2;
    }

  private:
    // Row-major (ni*nj x nl) times (nl x nk), on all BLAS threads.
    void gemm(const double *X, const double *C, double *Y) const
    {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, blas_m_, blas_nk_, blas_nl_, 1.0, X, blas_nl_, C,
                    blas_nk_, 0.0, Y, blas_nk_);
    }

    // B'_i[j][l] = B_i[l][j]. Each thread handles the rows (i, l) of B it first-touched.
    // busy: per-thread time of the two transposes only (OpenBLAS owns the dgemm threads).
    void transpose_B(const double *B, double *Bt)
    {
#pragma omp parallel num_threads(threads_)
        {
            const double start = wall_time();
            const Range rows = touch_range(ni_ * nl_, RowMap{nk_, nl_}, omp_get_num_threads(), omp_get_thread_num());
            for (std::size_t row = rows.begin; row < rows.end;)
            {
                const std::size_t i = row / nl_, l0 = row % nl_;
                const std::size_t l1 = std::min(nl_, l0 + (rows.end - row));
                transpose_block(B + i * nl_ * nj_, nj_, Bt + i * nj_ * nl_, nl_, l0, l1, 0, nj_);
                row += l1 - l0;
            }
            timings_.busy[static_cast<std::size_t>(omp_get_thread_num())] += wall_time() - start;
        }
    }

    // A_i[k][j] = A'_i[j][k]. Each thread writes its rows (i, k) of A, the rows it first-touched.
    void transpose_A(const double *At, double *A)
    {
#pragma omp parallel num_threads(threads_)
        {
            const double start = wall_time();
            const Range rows = static_range(ni_ * nk_, omp_get_num_threads(), omp_get_thread_num());
            for (std::size_t row = rows.begin; row < rows.end;)
            {
                const std::size_t i = row / nk_, k0 = row % nk_;
                const std::size_t k1 = std::min(nk_, k0 + (rows.end - row));
                transpose_block(At + i * nj_ * nk_, nk_, A + i * nk_ * nj_, nj_, 0, nj_, k0, k1);
                row += k1 - k0;
            }
            timings_.busy[static_cast<std::size_t>(omp_get_thread_num())] += wall_time() - start;
        }
    }

    Spec spec_;
    std::size_t ni_, nj_, nk_, nl_;
    blas_int blas_m_, blas_nk_, blas_nl_;
    int threads_;
    std::unique_ptr<Buffer> Bt_, At_; // B' and A', ilj only
};
} // namespace

KernelPtr make_ttgt_cpu(Spec spec, const Extents &n, int threads)
{
    return std::make_unique<TtgtCpu>(spec, n, threads);
}
