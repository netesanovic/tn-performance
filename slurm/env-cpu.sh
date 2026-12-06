# Environment for the CPU track on DelftBlue. Use from code/:  source slurm/env-cpu.sh
# This is the only file with CPU module names.

module purge
module load 2026 cpu
# NOT YET CHECKED ON DELFTBLUE: which modules provide a recent GCC and CMake.
# Find them with `module spider cmake` and `module spider gcc`, then add the module load lines here.
# The course's Likwid example uses: module load compilers gcc/13.4.0

if ! command -v cmake > /dev/null; then
    echo "env-cpu.sh: cmake not found; add its module here (see: module spider cmake)" >&2
    return 1
fi

# Thread placement for all CPU runs.
export OMP_PROC_BIND=close
export OMP_PLACES=cores
