# Environment for the CPU track on DelftBlue (Intel nodes: compute-p1, compute-p2). Use from code/:
#   source slurm/env-cpu.sh
# This is the only file with CPU module names.

module purge
# The cpu-avx512 tree: its OpenBLAS uses AVX-512 on these nodes. The same module in the plain `cpu` tree is built
# for AVX2 only (checked on compute-p2, 6 December 2026). Do not use this tree on gpu-v100 (AMD, no AVX-512).
module load 2026 cpu-avx512
# GCC 13.4, the compiler whose OpenMP runtime OpenBLAS uses (checked on compute-p2, job 1597593).
module load compilers gcc/13.4.0
# OpenMP-threaded OpenBLAS (checked: core SapphireRapids, threading OpenMP on compute-p2).
module load openblas/0.3.30_threads_openmp

# CMake is not on PATH without a module (checked on compute-p2, job 1597593).
module load cmake/3.31.11

# Options for configuring tn_bench in this environment.
export TN_CMAKE_OPTIONS="-DTN_BLAS=OpenBLAS"

# Thread placement for all CPU runs.
export OMP_PROC_BIND=close
export OMP_PLACES=cores
