# Environment for the CPU track on DelftBlue (Intel nodes: compute-p1, compute-p2). Use from code/:
#   source slurm/env-cpu.sh
# This is the only file with CPU module names.

module purge
# The cpu-avx512 tree: its OpenBLAS uses AVX-512 on these nodes. The same module in the plain `cpu` tree is built
# for AVX2 only (checked on compute-p2, 6 December 2026). Do not use this tree on gpu-v100 (AMD, no AVX-512).
module load 2026 cpu-avx512
# GCC 13.4, the compiler whose OpenMP runtime OpenBLAS uses. Taken from the course's scripts; NOT YET CHECKED here.
module load compilers gcc/13.4.0
# OpenMP-threaded OpenBLAS (checked: core SapphireRapids, threading OpenMP on compute-p2).
module load openblas/0.3.30_threads_openmp

if ! command -v cmake > /dev/null; then
    # NOT YET CHECKED: whether cmake is on PATH without a module. Try the usual module name.
    module load cmake 2> /dev/null || true
fi
if ! command -v cmake > /dev/null; then
    echo "env-cpu.sh: cmake not found; add its module here (see: module spider cmake)" >&2
    return 1
fi

# Options for configuring tn_bench in this environment.
export TN_CMAKE_OPTIONS="-DTN_BLAS=OpenBLAS"

# Thread placement for all CPU runs.
export OMP_PROC_BIND=close
export OMP_PLACES=cores
