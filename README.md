# Tensor contraction benchmarks

C++20 code for the WI4049TU final project: implementations of tensor contractions on CPU and GPU, compared through one
benchmark program, `tn_bench`. This folder is self-contained and is the source-code archive to submit.

Contractions (all tensors row-major, double precision):

| Spec | Contraction | Note |
|---|---|---|
| `ilj` | `A_ikj = sum_l B_ilj C_lk` | main case: the contracted mode lies in the middle of B |
| `ijl` | `A_ijk = sum_l B_ijl C_lk` | control case: a single matrix product |

## Layout

```text
CMakeLists.txt        build; options below
src/
  main.cpp            command line
  kernel.hpp          interface every implementation ("backend") follows
  backends.cpp        the list of backends in this build
  memory.hpp/.cpp     host and GPU buffers, copies, parallel first-touch initialisation
  driver.hpp          run modes shared by main, bench and verify
  bench.cpp           timed runs and CSV output
  verify.cpp          --verify
  build_info.hpp.in   template for build information (filled in by CMake)
  cpu/baseline.cpp    sequential reference implementation
  cpu/direct_cpu.cpp  direct-cpu: register-blocked SIMD kernel on the original layout of A and B, no BLAS
  cpu/blas.hpp/.cpp   the only place that knows the BLAS library (OpenBLAS)
  cpu/ttgt_cpu.cpp    ttgt-cpu: blocked OpenMP transposes around one threaded dgemm (needs BLAS)
  cpu/batched_cpu.cpp batched-cpu: rows of A split over threads, single-threaded dgemm per slice block (needs BLAS)
slurm/                DelftBlue job scripts and module environment
results/              raw CSV files and SLURM logs (never edited by hand)
```

## Build and run

From this folder:

```bash
cmake -S . -B build
cmake --build build
./build/tn_bench --verify
OMP_NUM_THREADS=8 ./build/tn_bench --backend baseline --spec ilj --dims 64x64x32x32
```

| CMake option | Default | Meaning |
|---|---|---|
| `TN_BLAS` | `OFF` | `OpenBLAS` adds the BLAS-based CPU backends (`ttgt-cpu`, `batched-cpu`); configuring stops if it is missing |
| `TN_ENABLE_CUDA` | `OFF` | Build the GPU track; also set `-DCMAKE_CUDA_ARCHITECTURES=80` (A100) or `70` (V100S) |
| `TN_CUDA_STANDARD` | `20` | C++ standard of `.cu` files; 20 needs nvcc 12 or newer |
| `TN_NATIVE` | `ON` | `-march=native`: build on the node type you measure on |
| `TN_SANITIZE` | `OFF` | AddressSanitizer and UBSan (Linux) |
| `TN_PACK_DIRECT` | `ON` | `direct-cpu` copies the panels it reads into contiguous strips (C once per run, O(N^2); panels of B of `nl` KiB per thread, which stay in cache up to about `nl` = 1250; beyond that `OFF` moves less data), which avoids cache-set conflicts at power-of-two sizes; `OFF` reads B and C in place |
| `TN_SIMD_TRANSPOSE` | `ON` | `ttgt-cpu` transposes 8x8 blocks in AVX-512 registers where the CPU has AVX-512; `OFF` forces the scalar loop, to compare both on the same node |

## Command line

```text
tn_bench --info | --list | --verify
tn_bench --backend NAME --dims NIxNJxNKxNL [--spec ilj|ijl] [--reps 10] [--warmup 2] [--seed 1]
         [--csv FILE] [--serial-init]
```

- The number of threads comes from `OMP_NUM_THREADS`. The baseline always uses one thread.
- `--verify` checks the baseline against two cases computed by hand (one with four different extents, with NaN
  padding to catch index errors), then every other backend against the baseline on odd and non-cubic sizes, with one
  thread and with all threads. A backend must overwrite A (filled with NaN beforehand) and give the same result
  twice. The relative error in the Frobenius norm must be below 1e-12. For random input this holds for any correct
  summation order up to `nl` of about 330 (an expected-value bound; for the built-in cases the exact bound is at most
  8.8e-13). The exit code is 1 if anything fails.
- A benchmark run writes one CSV row per repetition: build, machine and thread settings, then the time of the kernel
  alone (`total_s`), transfer times for GPU backends and per-phase times. The column `variant` names the code path a
  backend compiled to when it has several (`ttgt-cpu`: `transpose avx512-8x8` or `transpose scalar`; `direct-cpu`:
  e.g. `avx512 6x16 packed`), since `-march=native` alone does not say which one ran. A summary line goes to
  stderr.
  The CSV file is opened before the measurement, and an existing file must have the same columns.
- `flops` counts a multiply-add as 2 operations (`2*ni*nj*nk*nl`). This overstates the minimal count by a factor
  `2nl/(2nl-1)` (+14% at `nl = 4`), which matters only for very small `nl`.
- CPU tensors are first-touched by as many threads as the kernel uses (one for the baseline). A and B are split in
  rows (all modes but the last) with the same static split as the kernels; C is read by every thread, so it is
  spread in row blocks.
- `batched-cpu` splits the rows of A evenly over the threads, so the threads get equal work for any `ni`, also when
  `ni` is smaller than the thread count (as long as A has at least as many rows as there are threads).
- `ttgt-cpu` reports its three phases in `transpose_B_s`, `gemm_s` and `transpose_A_s`; for `ijl` both transposes are
  skipped and report 0. For `ilj` it allocates copies B' and A' of B and A, so it needs twice the memory; they are
  always first-touched in parallel, also with `--serial-init`. Its `thread_busy_s` holds each thread's time in the two
  transposes only (empty for `ijl`), because OpenBLAS runs the `dgemm` threads.

## DelftBlue

Submit jobs from this folder. Each partition gets its own build folder (`build-<partition>`), which the job
reconfigures from scratch (`cmake --fresh`) so a module change always takes effect. The job log goes to `results/`.

```bash
sbatch slurm/build_verify_cpu.slurm
```

`slurm/env-cpu.sh` holds the module list and the CMake options for DelftBlue. It uses the `cpu-avx512` module tree,
whose OpenBLAS uses AVX-512 (the one in the plain `cpu` tree is built for AVX2 only); do not use it on `gpu-v100`.
`slurm/check_blas.slurm` lists the OpenBLAS modules in both trees and reports each one's threading model and CPU
code path on the node it runs on; its report (job 1597418) is the evidence for this choice.
Tested on `compute-p2` (job 1597593, commit `4b35eb8`): builds with GCC 13.4 and CMake 3.31, and `--verify` passes
with 1 and 8 threads.
