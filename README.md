# TTGT vs. Direct tensor contraction on CPU and GPU

Source-code archive of the WI4049TU (Introduction to HPC, TU Delft) final project, topic "Performance analysis of
linear algebra operations in tensor computations". We compare ways of computing a tensor contraction:

- **TTGT** (transpose-transpose-GEMM-transpose): permute the tensors so the contraction is one large matrix product.
- **Direct**: compute the contraction on the original layout, without moving data.
- A **loop or batch of small GEMMs**.

Each runs on a CPU (OpenMP, AVX-512, OpenBLAS) and a GPU (CUDA, cuBLAS). The results are explained with roofline and
scaling models.

All implementations run inside one benchmark program, `tn_bench`, which also verifies them against a sequential
baseline. SLURM scripts reproduce every experiment on DelftBlue, and Python scripts turn the raw CSV files into the
report's figures.

Authors: Nemo (CPU track, driver and verification harness, benchmark jobs, analysis scripts) and Andrea (GPU track,
`src/gpu/`, `src/tools/gpu_stream.cu`, Helma job settings). The report states each member's contributions in detail.

## Contents

1. [The problem](#1-the-problem)
2. [Repository layout](#2-repository-layout)
3. [Dependencies and modules](#3-dependencies-and-modules)
4. [Build](#4-build)
5. [Run](#5-run)
6. [Correctness and verification](#6-correctness-and-verification)
7. [Implementations](#7-implementations)
8. [Reproducing the experiments](#8-reproducing-the-experiments)
9. [Analysis and figures](#9-analysis-and-figures)
10. [Status and known limitations](#10-status-and-known-limitations)

## 1. The problem

All tensors are dense, double precision, row-major, with independent extents `ni, nj, nk, nl`:

| Spec | Contraction | Role |
|---|---|---|
| `ilj` | `A_ikj = sum_l B_ilj C_lk` | main case: the contracted mode `l` lies in the middle of B, so TTGT must transpose |
| `ijl` | `A_ijk = sum_l B_ijl C_lk` | control case: already one matrix product `(ni nj x nl) * (nl x nk)`, no transpose |

Work: `flops = 2 ni nj nk nl` (a multiply-add counts as 2). Minimum DRAM traffic: read B and C and write A once,
`8 (ni nl nj + nl nk + ni nk nj)` bytes. The cases of interest are:

- the **rank sweep**: `nk = nl = r` small and `ni, nj` large. Operational intensity about `r/8` FLOP/B, memory-bound
  below the ridge;
- **cubic sizes** `N^4`: intensity about `N/8`, compute-bound once the tensors no longer fit in cache.

## 2. Repository layout

```text
CMakeLists.txt          build (options in section 4)
.clang-format           formatting rules (Allman braces, 4 spaces, 120 columns)
src/
  main.cpp              command line: --info, --list, --verify, or one benchmark run
  kernel.hpp            the interface every implementation ("backend") follows: Spec, Extents, Timings, Kernel
  backends.cpp          the table of backends compiled into this build
  memory.hpp/.cpp       aligned host, pinned and GPU buffers; parallel first-touch initialisation; copies
  driver.hpp            run modes and types shared by main, bench and verify
  bench.cpp             timed runs, per-phase and per-thread times, CSV output with build and machine information
  verify.cpp            --verify: every backend against the sequential baseline
  build_info.hpp.in     template for build information (commit, compiler, flags), filled in by CMake
  cpu/baseline.cpp      sequential reference implementation
  cpu/batched_cpu.cpp   batched-cpu: rows of A split over threads, one single-threaded dgemm per slice block
  cpu/ttgt_cpu.cpp      ttgt-cpu: OpenMP transposes (AVX-512 8x8 register blocks) around one threaded dgemm
  cpu/direct_cpu.cpp    direct-cpu: register-blocked AVX-512 kernel on the original layout, cache blocking, packing
  cpu/blas.hpp/.cpp     the only files that know the BLAS library (OpenBLAS)
  gpu/batched_gpu.cu    batched-gpu: one cublasDgemmStridedBatched call
  gpu/ttgt_gpu.cu       ttgt-gpu: shared-memory tiled transposes around one cublasDgemm
  gpu/direct_gpu.cu     direct-gpu: shared-memory tiled CUDA kernel on the original layout
  gpu/gpu_util.hpp      CUDA/cuBLAS error checks, RAII wrappers for handles and events
  tools/gpu_stream.cu   tn_gpu_stream: GPU ceilings (HBM bandwidth, FP64 FMA peak), separate executable
slurm/
  env-cpu.sh, env-gpu.sh          module environments (the only files with module names)
  build_verify_cpu.slurm          build on the compute node, --verify, smoke test (CPU)
  build_verify_gpu.slurm          build, --verify, Compute Sanitizer, smoke test (GPU)
  sweep_cpu.slurm, sweep_gpu.slurm   the experiments e0-e8 and g0-g2
  sweep_lib.sh                    shared functions: pre-flight checks, one tn_bench call per point, summaries
  submit.sh                       submits experiments with the right job name and time limit
  probe.slurm, check_blas.slurm   machine facts (caches, NUMA, likwid) and the OpenBLAS module choice
scripts/                Python: result checks, performance models, figures (reads results/, writes figures/)
results/                raw CSV files and SLURM logs of the runs (never edited by hand)
```

All paths in scripts are relative to this folder. Build folders (`build*/`) and `figures/` are generated and not
under version control.

## 3. Dependencies and modules

| What | Needed for | Version used |
|---|---|---|
| C++20 compiler with OpenMP | everything | GCC 13.4 on DelftBlue (GCC 10 or newer required) |
| CMake | build | 3.31 (3.20 or newer required) |
| OpenBLAS with CBLAS | `ttgt-cpu`, `batched-cpu` (`-DTN_BLAS=OpenBLAS`) | 0.3.30, OpenMP-threaded |
| CUDA toolkit with cuBLAS | GPU track (`-DTN_ENABLE_CUDA=ON`) | CUDA 12.9 |
| likwid | CPU ceilings (`e0`) and counters (`e8`) only | DelftBlue's unsupported module tree |
| Python 3 with numpy, pandas, matplotlib | analysis and figures only | 3.12, numpy 2.0, pandas 2.2, matplotlib 3.10 |

**DelftBlue CPU** (`compute-p2`, 2x Xeon Gold 6448Y, 64 cores). `slurm/env-cpu.sh` loads:

```bash
module load 2026 cpu-avx512 compilers gcc/13.4.0 openblas/0.3.30_threads_openmp cmake/3.31.11
```

The `cpu-avx512` tree is essential. The same OpenBLAS module in the plain `cpu` tree is built for AVX2 only; it
reports core `Haswell` on these nodes (`slurm/check_blas.slurm`, job 1597418). GCC 13.4 matches the OpenMP runtime
that OpenBLAS links, so only one `libgomp` is loaded.

**DelftBlue GPU** (`gpu-a100`, `gpu-a100-small`). `slurm/env-gpu.sh` loads:

```bash
module load 2026 gpu compilers cuda/12.9 gcc/13.4.0 cmake/3.31.11
```

**Helma H100** (NHR@FAU, partition `h100`). `env-gpu.sh` loads no modules there. Load CUDA, GCC and CMake in the
submitting shell before `sbatch`: Slurm passes that environment to the job. `env-gpu.sh` stops with a message if
`nvcc` is missing.

**Laptop or any Linux machine**: GCC 10 or newer, CMake and OpenMP. Optionally OpenBLAS (e.g. `libopenblas-dev`)
and a CUDA toolkit. Local timings are smoke tests only.

## 4. Build

On DelftBlue, build inside a job on the node type that will run the benchmark (`-march=native`), never on the login
node. The build jobs do this; see section 8. By hand, from this folder:

```bash
cmake -S . -B build                                   # CPU: baseline and direct-cpu only
cmake -S . -B build -DTN_BLAS=OpenBLAS                # + ttgt-cpu and batched-cpu
cmake -S . -B build -DTN_BLAS=OpenBLAS -DTN_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90   # + GPU (H100)
cmake --build build -j
./build/tn_bench --info                               # commit, compiler, flags, backends of this build
```

| CMake option | Default | Meaning |
|---|---|---|
| `TN_BLAS` | `OFF` | `OpenBLAS` adds the BLAS-based CPU backends (`ttgt-cpu`, `batched-cpu`). Configuring stops if OpenBLAS is missing (no silent fallback) |
| `TN_ENABLE_CUDA` | `OFF` | Build the GPU track and `tn_gpu_stream`. Also set `-DCMAKE_CUDA_ARCHITECTURES=90` (H100), `80` (A100) or `70` (V100S) |
| `TN_CUDA_STANDARD` | `20` | C++ standard of `.cu` files; the job scripts use 17 |
| `TN_NATIVE` | `ON` | `-march=native`: build on the node type you measure on |
| `TN_SANITIZE` | `OFF` | AddressSanitizer and UBSan (Linux) |
| `TN_PACK_DIRECT` | `ON` | `direct-cpu` packs the panels it reads into contiguous strips. This avoids cache-set conflicts at power-of-two sizes. `OFF` reads B and C in place (the `-unpacked` build of the packing experiment) |
| `TN_SIMD_TRANSPOSE` | `ON` | `ttgt-cpu` transposes 8x8 blocks in AVX-512 registers. `OFF` forces the scalar loop (the `-scalartr` build of experiment `e6`) |

The build is warning-free with `-Wall -Wextra -Wpedantic`. Every CSV row records the commit the binary was built from
(`git describe --dirty`).

## 5. Run

```text
tn_bench --info | --list | --verify
tn_bench --backend NAME --dims NIxNJxNKxNL [--spec ilj|ijl] [--reps 10] [--warmup 2] [--seed 1]
         [--csv FILE] [--serial-init]
```

Example:

```bash
OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores \
    ./build/tn_bench --backend direct-cpu --spec ilj --dims 15625x2000x8x8 --csv out.csv
```

- **Backends:** `baseline`, `direct-cpu`, `ttgt-cpu`, `batched-cpu`, `direct-gpu`, `ttgt-gpu`, `batched-gpu`
  (`--list` shows those in the build).
- **Threads:** the number comes from `OMP_NUM_THREADS`; the baseline always uses one.
- **Run sequence:**
  1. Allocate and initialise outside the timed region, first-touching each tensor with the same static split as the
     kernel. `--serial-init` touches serially instead (the NUMA experiment).
  2. Run `--warmup` untimed repetitions.
  3. Time `--reps` repetitions.
- **Output:** one CSV row per repetition, with:
  - host, partition, job id, commit, compiler, flags, modules, BLAS build and device;
  - backend, `variant` (the SIMD path that actually compiled, e.g. `avx512 6x16 packed`), spec, extents, threads and
    binding;
  - `total_s` (the kernel alone), the TTGT phases `transpose_B_s`, `gemm_s`, `transpose_A_s`, the GPU transfer times
    `upload_s` and `download_s` (not in `total_s`), and each thread's busy time `thread_busy_s` (load imbalance).

  An existing CSV file must have the same columns. A summary line goes to stderr.
- **FLOP count:** `flops = 2 ni nj nk nl`. This overstates the minimal count by `2nl/(2nl-1)` (+14% at `nl = 4`),
  which matters only for very small `nl`.

`tn_gpu_stream` (GPU builds only) measures the GPU ceilings:

- read, write, copy and triad bandwidth over arrays of 512 MiB to 4 GiB;
- the FP64 FMA peak without Tensor Cores.

Every kernel's result is checked before its rows are written. Usage: `tn_gpu_stream --help`.

## 6. Correctness and verification

`tn_bench --verify` checks the implementations in three steps:

1. **The baseline** is checked against two cases computed by hand. One has four different extents and NaN padding
   around the tensors, which catches index errors.
2. **Every other backend** is checked against the baseline on odd, non-cubic, size-1 and tile- or SIMD-unaligned
   extents, with one thread and with all threads. One case, `70001x15x3x5`, exercises the GPU grid-stride loops above
   65535 blocks.
3. **Each backend must overwrite A** (filled with NaN beforehand) and give the same result when run twice.

The criterion is a relative error `||A - A_ref||_F / ||A_ref||_F < 1e-12` with seeded random input. The cases keep
`nl <= 330`, where 1e-12 holds for any correct summation order (for the built-in cases the bound is at most 8.8e-13).
The exit code is 1 if any check fails.

The verification runs in many places:

- every build job runs `--verify`;
- every benchmark job runs `--verify` of each build it uses before it measures anything, and refuses to run if a build
  was not made from the clone's current commit;
- no number counts unless its build passed `--verify`.

Last results:

| Build | Job | Result |
|---|---|---|
| CPU, `compute-p2`, commit `504f87a` | 1654419 | 208 passed, 0 failed |
| GPU, `gpu-a100-small` (14-SM MIG slice), commit `a7d4eda` | 1599884 | 164 passed, 0 failed |

The logs are in `results/tn-build-*.out`.

Memory errors, leaks and races:

- **CPU (WSL):** every CPU backend was clean under `-DTN_SANITIZE=ON` (ASan/UBSan, 1-16 threads) and under Valgrind
  (3 threads). The only Valgrind report is libgomp's own thread pool, shown as "possibly lost".
- **GPU:** `build_verify_gpu.slurm` runs `--verify` and `tn_gpu_stream` under `compute-sanitizer --tool memcheck`;
  0 errors for `tn_bench` in job 1599884.
- **Races:** every thread writes a disjoint, contiguous range of A (or of the transposed copies). Threads share only
  read-only data and `direct-cpu`'s rearranged copy of C, which is complete before a barrier.

## 7. Implementations

| Backend | Idea | Parallelisation |
|---|---|---|
| `baseline` | Plain loops, one running sum per element of A, summed over `l` in order. The correctness reference, not the speed reference | sequential |
| `batched-cpu` | Slice `i` of A is one matrix product on contiguous memory (`ijl`: `A_i = B_i C`; `ilj`: `A_i = C^T B_i`); no transposes | One OpenMP region; all rows of A are split evenly over the threads; each thread calls a single-threaded `dgemm` on its block (no nested BLAS threading) |
| `ttgt-cpu` | `ilj`: transpose B to `ijl`, one `dgemm` `(ni nj x nl)(nl x nk)`, transpose A back; `ijl`: the `dgemm` only | Transposes in OpenMP over 32x32 tiles, each thread on the rows it first-touched, 8x8 blocks transposed in AVX-512 registers; the `dgemm` threaded by OpenBLAS |
| `direct-cpu` | Register-blocked micro-kernel on the original layout: up to 6 rows x 2 AVX-512 vectors of A in 12 accumulators; broadcasts and FMAs; masked edges; cache blocks 96 (rows) x 128 (`l`) x 128 (columns, `ilj`); packing of B panels (`ilj`) or C (`ijl`) | Same even row split as `batched-cpu`, matching the first touch; with packing (the default) C is rearranged once per run (transposed for `ilj`, in strips for `ijl`) into a shared buffer, each thread its share, then one barrier |
| `batched-gpu` | One `cublasDgemmStridedBatched` call, one product per slice | cuBLAS |
| `ttgt-gpu` | Transpose kernel (32x32 shared-memory tile, padded against bank conflicts), one `cublasDgemm`, transpose back | one thread per element in the transposes; cuBLAS |
| `direct-gpu` | 16x16 shared-memory tiled kernel on the original layout, one element of A per thread. Deliberately simple: a reference point, not tuned | 2D grid over tiles of A, grid-stride over slices |

The CPU kernels keep their hot loops free of branches and virtual calls. Tensors live in 64-byte aligned buffers that
are initialised in parallel, never in `std::vector`, so that NUMA first touch works. GPU backends run on the default
stream without synchronising inside `run()`. Their phases are timed with CUDA events, and transfers are timed
separately. cuBLAS is column-major, so each call computes the transposed product; every call states its mapping in a
comment.

## 8. Reproducing the experiments

All measurements come from DelftBlue via SLURM. Each script checks that it is started from this folder and uses
relative paths only.

**1. Get the code.** Use a git clone, so every CSV row records a real commit. The jobs refuse to run with local
changes to tracked files.

```bash
git clone <code repository URL> tn-code && cd tn-code
```

**2. Probe the machine and build** (the build job includes `--verify`):

```bash
sbatch slurm/probe.slurm                                           # caches, NUMA numbering, likwid access
sbatch --export=ALL,TN_VARIANTS=all slurm/build_verify_cpu.slurm   # build-compute-p2, -unpacked, -scalartr
sbatch --partition=gpu-a100 slurm/build_verify_gpu.slurm           # build-gpu-a100 (DelftBlue A100)
```

For the H100 on Helma, load cuda, gcc and cmake first, then submit:

```bash
sbatch --partition=h100 --account=<account> --gres=gpu:h100:1 slurm/build_verify_gpu.slurm
```

**3. Run the experiments.** `slurm/submit.sh` sets the job name and a time limit (the sum of the experiments'
limits). Options after the experiment names go to `sbatch`.

```bash
bash slurm/submit.sh e0                        # one experiment
bash slurm/submit.sh e2 e3 e4                  # several, in one job on one node, in this order
bash slurm/submit.sh cpu-all                   # e0 e1 e3 e2 e4 e5 e7 e6 (priority order), 7.5 h
bash slurm/submit.sh e8                        # hardware counters (not in cpu-all)
bash slurm/submit.sh gpu-all --dependency=afterok:<build job id>                         # g0 g1 g2, DelftBlue
bash slurm/submit.sh gpu-all --partition=h100 --account=<account> --gres=gpu:h100:1     # g0 g1 g2, Helma
DRYRUN=1 bash slurm/sweep_cpu.slurm e0 e1      # print the calls without running them (works on a laptop)
```

Each job:

1. checks the clone and the builds;
2. logs the machine (`lscpu`, `numactl -H`, `nvidia-smi`, modules);
3. runs `--verify` once;
4. runs its experiments.

A failed call is logged and counted; the job goes on and ends with exit code 1. CPU and GPU experiments need separate
jobs.

| Experiment | Script | What | Threads |
|---|---|---|---|
| `e0` | `sweep_cpu.slurm` | CPU ceilings: `dgemm` rate via `tn_bench`; memory, cache and FMA rates via `likwid-bench` | 1-64 |
| `e1` | `sweep_cpu.slurm` | Rank sweep, `r = nk = nl` from 1 to 256, 4 GB of A + B (memory-bound regime) | 1, 16, 32, 64 |
| `e2` | `sweep_cpu.slurm` | Cubic sweep, N = 56 to 1032 | 1, 64 |
| `e3` | `sweep_cpu.slurm` | Strong scaling: compute-bound case 800^4, memory-bound case `ilj` r = 8 | 1-64 |
| `e4` | `sweep_cpu.slurm` | NUMA: serial vs parallel first touch; `close` vs `spread` binding | 8-64 |
| `e5` | `sweep_cpu.slurm` | Weak scaling (`ni` grows with the thread count), both cases | 1-64 |
| `e6` | `sweep_cpu.slurm` | `ttgt-cpu`: scalar vs AVX-512 transpose | 1, 64 |
| `e7` | `sweep_cpu.slurm` | Tensor-train chain of three cores, both contraction orders, as two `ijl` calls each | 1, 64 |
| `e8` | `sweep_cpu.slurm` | Memory-bound case under `likwid-perfctr` (FLOPs, instructions, clock) | 1, 64 |
| `g0` | `sweep_gpu.slurm` | GPU ceilings: `tn_gpu_stream` (HBM bandwidth, FP64 FMA peak), cuBLAS `dgemm` rate | GPU |
| `g1` | `sweep_gpu.slurm` | GPU rank sweep (as `e1`, plus `r = 20`) | GPU |
| `g2` | `sweep_gpu.slurm` | GPU cubic sweep, with host-device transfer times | GPU |

Output files:

- `results/<experiment>-<partition>-<job id>.csv`: one row per repetition.
- `results/ceil-cpu-<partition>-<job id>.csv`: the likwid ceilings of `e0`.
- `results/ceil-gpu-<partition>-<job id>.csv`: the `tn_gpu_stream` ceilings of `g0`.
- `results/e8-perfctr-<partition>-<job id>/`: one `likwid-perfctr` output per call.
- `results/clocks-<partition>-<job id>.csv`: GPU clock, power and temperature every 200 ms.
- `results/tn-<experiments>-<job id>.out`: the job log.

**Data used in the report** (all on `compute-p2`, all in `results/`):

| Experiments | Job | Code commit |
|---|---|---|
| `e0`, `e1` | 1637339 | `62201ce` |
| `e2`-`e7` | 1641983 | `62201ce` |
| `e8` | 1654468 | `504f87a` |
| `e0`, `e1`, first run (its likwid part failed; superseded) | 1635708 | `5076857` |

To rerun exactly that code, check out the commit before building. Since `62201ce` no CPU source file has changed:
later commits touched only the job and analysis scripts, the documentation, `src/tools/gpu_stream.cu` and its lines
in `CMakeLists.txt`.

## 9. Analysis and figures

The analysis needs no cluster. Copy the result files of new jobs into `results/` first, then run from this folder:

```bash
python scripts/check_results.py          # validity checks of every experiment
python scripts/plot_all.py               # checks, then every figure to figures/ (PDF and PNG) and the e8 analysis
python scripts/plot_rank.py --job e1=1637339 --job ceil=1637339   # one figure, from chosen jobs
for s in roofline_gpu rank_gpu cubic_gpu ttgt_phases_gpu clocks_gpu; do python scripts/plot_$s.py; done   # GPU
python scripts/plot_slides.py            # one-panel, large-font versions for the slides (figures/slide_*.pdf)
```

Each script uses the newest job of an experiment unless `--job EXP=JOBID` names another. `ceil` names the likwid
ceilings and defaults to the job of `e0`. Every script prints the jobs and commits it used.

The analysis is in Python because it runs once, on finished CSV files, outside every timed region. It has no effect on
the measured performance.

| Script | Content | Data |
|---|---|---|
| `check_results.py` | Checks one clean commit, partition, CPU model, OpenBLAS build, binding, threads, build variant, repetitions and every planned point; flags spread above 10% | all |
| `plot_roofline_cpu.py` | CPU roofline on 1 and 64 threads, with the rank-sweep and DRAM-resident cubic points | e0, e1, e2 |
| `plot_rank.py` | GFlop/s against rank r, with the model curves | e0, e1 |
| `plot_cubic.py` | GFlop/s against N, cache sizes marked, warm-cache points open | e0, e2 |
| `plot_ttgt_phases.py` | Shares of the three TTGT phases, with the model's transpose share | e0, e1, e2 |
| `plot_transpose_simd.py` | Scalar / AVX-512 transpose time | e6 |
| `plot_strong.py` | Speedup against the fastest one-thread version, efficiency, per-thread busy-time spread | e0, e3 |
| `plot_weak.py` | Weak-scaling efficiency | e0, e5 |
| `plot_numa.py` | Serial vs parallel first touch; close vs spread binding | e0, e4 |
| `plot_packing.py` | Unpacked / packed `direct-cpu` time | e1, e2 |
| `plot_tt_chain.py` | Time of the two TT-chain contraction orders | e7 |
| `table_ceilings.py` | LaTeX table of the measured ceilings against the lecturer's slide-6 values | e0 |
| `e8_counters.py` | FLOPs, instructions and clock per run, from the `likwid-perfctr` files | e8 |
| `gpu_analysis.py` | GPU loader, ceilings (triad bandwidth, FMA peak, best cuBLAS `dgemm`) and a printed summary | g0, g1, g2 |
| `plot_roofline_gpu.py`, `plot_rank_gpu.py`, `plot_cubic_gpu.py` | H100 roofline, rank sweep and cubic sweep | g0, g1, g2 |
| `plot_ttgt_phases_gpu.py`, `plot_clocks_gpu.py` | `ttgt-gpu` phase shares and transfer times; clock, power and temperature log | g1, clocks |
| `plot_slides.py` | Slide versions (one panel, 64 threads or `ilj` only, large fonts) of the roofline, TTGT-ratio, strong-scaling, TT-chain and GPU figures | e0-e3, e7, g0-g2 |

`models.py` holds the performance models: work, traffic with and without write-allocate, intensity, TTGT phase
times, cache sizes and the DRAM-residency rule. `tnplot.py` loads and summarises the CSV files and holds the measured
ceilings and the plot style.

## 10. Status and known limitations

- **CPU:** complete. All experiments `e0`-`e8` ran on `compute-p2` with 0 failed calls, and `check_results.py`
  reports 0 errors.
- **GPU:** the three backends pass `--verify` and Compute Sanitizer on a DelftBlue A100 slice (job 1599884). The GPU
  experiments `g0`-`g2` and `tn_gpu_stream` have not run yet. The H100 (Helma) settings are untested: check the first
  submission with `sbatch --test-only`. The GPU figures are not written yet.
- **E8 DRAM traffic:** `e8` could not count DRAM bytes, because the uncore counters are not readable on DelftBlue
  (`perf_event_paranoid` = 2). Its FLOP and instruction counts are valid.
- **Valgrind:** it probably cannot decode AVX-512 instructions. Use ASan/UBSan for the AVX-512 paths, and Valgrind only
  on builds with `-DTN_NATIVE=OFF -DTN_SIMD_TRANSPOSE=OFF`.
- **TT chain:** it is not a backend of its own. `e7` times both contraction orders as sequences of `ijl` calls.
- **Formatting:** `src/tools/gpu_stream.cu` does not yet follow `.clang-format`.
