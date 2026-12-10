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
scripts/              result checks, analysis and figures (Python; reads results/, writes figures/)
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
| `TN_ENABLE_CUDA` | `OFF` | Build the GPU track; also set `-DCMAKE_CUDA_ARCHITECTURES=90` (H100), `80` (A100) or `70` (V100S) |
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

### Benchmarks

Run from a git clone, with no local changes to tracked files (`git pull` first): every job checks that its builds were
made from the clone's code, so that each CSV row records a real commit, and runs `--verify` of every build before it
measures anything.

```bash
sbatch slurm/probe.slurm                                         # machine facts: caches, NUMA numbering, likwid
sbatch --export=ALL,TN_VARIANTS=all slurm/build_verify_cpu.slurm # build-compute-p2, -unpacked, -scalartr
sbatch --partition=gpu-a100 slurm/build_verify_gpu.slurm         # build-gpu-a100
bash slurm/submit.sh e0                                          # one experiment
bash slurm/submit.sh e2 e3 e4                                    # several in one job, on one node, in this order
bash slurm/submit.sh cpu-all                                     # e0 e1 e3 e2 e4 e5 e7 e6 (priority order), 7.5 h
bash slurm/submit.sh gpu-all --dependency=afterok:<build job id> # g0 g1 g2; options after the names go to sbatch
```

A job runs the checks and `--verify` once, then its experiments in the given order. CPU (`e*`) and GPU (`g*`)
experiments need separate jobs; an experiment may appear only once per job. The time limit is the sum of the
experiments' limits.

| Experiment | Script | What |
|---|---|---|
| `e0` | `slurm/sweep_cpu.slurm` | CPU ceilings: `dgemm` rate with `tn_bench`; memory, cache and FMA rates with `likwid-bench` |
| `e1` | `slurm/sweep_cpu.slurm` | Rank sweep, `r = nk = nl` from 1 to 256 at 4 GB (memory-bound regime) |
| `e2` | `slurm/sweep_cpu.slurm` | Cubic sweep, N = 56 to 1032, 1 and 64 threads |
| `e3` | `slurm/sweep_cpu.slurm` | Strong scaling, 1 to 64 threads, compute- and memory-bound case |
| `e4` | `slurm/sweep_cpu.slurm` | NUMA: serial vs parallel first touch; `close` vs `spread` |
| `e5` | `slurm/sweep_cpu.slurm` | Weak scaling (`ni` grows with the thread count) |
| `e6` | `slurm/sweep_cpu.slurm` | `ttgt-cpu`: scalar vs AVX-512 transpose |
| `e7` | `slurm/sweep_cpu.slurm` | TT chain of three cores, both contraction orders, as two `ijl` calls each |
| `e8` | `slurm/sweep_cpu.slurm` | DRAM bytes of the memory-bound case, counted with `likwid-perfctr` (not in `cpu-all`) |
| `g0` | `slurm/sweep_gpu.slurm` | GPU ceilings: HBM bandwidth and FP64 FMA peak (`tn_gpu_stream`), cuBLAS `dgemm` rate |
| `g1` | `slurm/sweep_gpu.slurm` | GPU rank sweep (as `e1`, plus `r = 20`) |
| `g2` | `slurm/sweep_gpu.slurm` | GPU cubic sweep, with transfer times |

Each experiment writes `results/<experiment>-<partition>-<job id>.csv` (one row per repetition); `e0` also writes the
likwid results to `results/ceil-cpu-<partition>-<job id>.csv`, `e8` one `likwid-perfctr` output per call to
`results/e8-perfctr-<partition>-<job id>/`, and GPU jobs log clock, power and temperature to
`results/clocks-<partition>-<job id>.csv`. The job log is `results/tn-<experiments>-<job id>.out`, e.g.
`tn-e2-e3-e4-1600123.out`. A failed `tn_bench` call is logged and the job goes on; it then ends with exit code 1.
`DRYRUN=1 bash slurm/sweep_cpu.slurm e0 e1` prints the calls without running them.
The shared shell functions are in `slurm/sweep_lib.sh`.

## Analysis and figures

On the laptop (tested with Python 3.12, numpy 2.0, pandas 2.2 and matplotlib 3.10); copy the files of new jobs into
`results/` first:

```bash
python scripts/check_results.py          # validity checks of every experiment (benchmark plan, rule 8)
python scripts/plot_all.py               # checks, then every figure to figures/ (PDF and PNG) and the e8 analysis
python scripts/plot_rank.py --job e1=1637339 --job ceil=1637339   # one figure, from chosen jobs
```

Each script uses the newest job of an experiment unless `--job EXP=JOBID` names another (`ceil` for the likwid
ceilings, by default the same job as `e0`), and prints the jobs and commits it used. `figures/` is generated and not under version control.

| Script | Content | Data |
|---|---|---|
| `check_results.py` | One clean commit, partition, CPU model, OpenBLAS build, binding, threads, build variant, repetitions, every planned point; flags spread above 10% | all |
| `plot_roofline_cpu.py` | CPU roofline on 1 and 64 threads with the rank-sweep and DRAM-resident cubic points | e0, e1, e2 |
| `plot_rank.py` | GFlop/s against rank r, with the model curves | e0, e1 |
| `plot_cubic.py` | GFlop/s against N, cache sizes marked, warm-cache points open | e0, e2 |
| `plot_ttgt_phases.py` | Shares of the three TTGT phases, with the model's transpose share | e0, e1, e2 |
| `plot_transpose_simd.py` | Scalar / AVX-512 transpose time | e6 |
| `plot_strong.py` | Speedup against the fastest 1-thread version, efficiency, per-thread busy-time spread | e0, e3 |
| `plot_weak.py` | Weak-scaling efficiency | e0, e5 |
| `plot_numa.py` | Serial vs parallel first touch; close vs spread binding | e0, e4 |
| `plot_packing.py` | Unpacked / packed `direct-cpu` time | e1, e2 |
| `plot_tt_chain.py` | Time of the two TT-chain contraction orders | e7 |
| `table_ceilings.py` | LaTeX table of the measured ceilings against the lecturer's slide-6 values | e0 |
| `e8_counters.py` | FLOPs, DRAM bytes, instructions and clock per run from the `likwid-perfctr` files | e8 |

`models.py` holds the performance models (work, traffic with and without write-allocate, intensity, roofline, TTGT
phase times, cache sizes); `tnplot.py` loads and summarises the CSV files and holds the ceilings and the plot style.
