// Sequential reference implementation. Written to be obviously correct, not fast:
// every other backend is verified against it.

#include "kernel.hpp"

namespace
{
class Baseline final : public Kernel
{
  public:
    Baseline(Spec spec, const Extents &n) : spec_(spec), n_(n) {}

    void run(const double *B, const double *C, double *A) override
    {
        const std::size_t ni = n_.ni, nj = n_.nj, nk = n_.nk, nl = n_.nl;

        if (spec_ == Spec::ijl)
        {
            // A_ijk = sum_l B_ijl C_lk
            for (std::size_t i = 0; i < ni; ++i)
                for (std::size_t j = 0; j < nj; ++j)
                    for (std::size_t k = 0; k < nk; ++k)
                    {
                        double sum = 0.0;
                        for (std::size_t l = 0; l < nl; ++l)
                        {
                            sum += B[(i * nj + j) * nl + l] * C[l * nk + k];
                        }
                        A[(i * nj + j) * nk + k] = sum;
                    }
        }
        else
        {
            // A_ikj = sum_l B_ilj C_lk
            for (std::size_t i = 0; i < ni; ++i)
                for (std::size_t k = 0; k < nk; ++k)
                    for (std::size_t j = 0; j < nj; ++j)
                    {
                        double sum = 0.0;
                        for (std::size_t l = 0; l < nl; ++l)
                        {
                            sum += B[(i * nl + l) * nj + j] * C[l * nk + k];
                        }
                        A[(i * nk + k) * nj + j] = sum;
                    }
        }
    }

  private:
    Spec spec_;
    Extents n_;
};
} // namespace

KernelPtr make_baseline(Spec spec, const Extents &n, int /*threads*/)
{
    return std::make_unique<Baseline>(spec, n);
}
