#!/bin/bash
# Reports which OpenBLAS modules exist on DelftBlue and how each one is built: its threading model (we want OpenMP)
# and the CPU code path it uses on this node (we want AVX-512, e.g. SapphireRapids or SkylakeX).
# Run it on the partition you will measure on. Submit from the code/ folder; the report goes to results/.
#   sbatch slurm/check_blas.slurm                         every openblas module in the 2026 cpu and cpu-avx512 trees
#   sbatch slurm/check_blas.slurm openblas/<version>      only the named module(s), from the cpu tree
#   sbatch --export=ALL,TREE=cpu-avx512 slurm/check_blas.slurm openblas/<version>     ... from another tree
#   sbatch --partition=compute-p1 slurm/check_blas.slurm  on another partition
#SBATCH --job-name=tn-check-blas
#SBATCH --partition=compute-p2
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=1G
#SBATCH --output=results/%x-%j.out

[ -f CMakeLists.txt ] || { echo "Submit this job from the code/ folder." >&2; exit 1; }

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

# OpenBLAS reports its own build configuration through these functions.
cat > "$WORK/check_blas.c" << 'EOF'
#include <stdio.h>
char *openblas_get_config(void);
char *openblas_get_corename(void);
int openblas_get_parallel(void);
int openblas_get_num_threads(void);
int main(void)
{
    printf("config:   %s\n", openblas_get_config());
    printf("core:     %s\n", openblas_get_corename());
    printf("parallel: %d (0 = sequential, 1 = pthreads, 2 = OpenMP)\n", openblas_get_parallel());
    printf("threads:  %d\n", openblas_get_num_threads());
    return 0;
}
EOF

# Prints the folder with libopenblas.so from the paths the loaded module sets.
find_lib_dir()
{
    local dirs d sub
    IFS=: read -ra dirs <<< "${LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}"
    for d in "${dirs[@]}"; do
        [ -n "$d" ] && [ -e "$d/libopenblas.so" ] && { echo "$d"; return 0; }
    done
    IFS=: read -ra dirs <<< "${CMAKE_PREFIX_PATH:-}"
    for d in "${dirs[@]}"; do
        for sub in lib lib64; do
            [ -n "$d" ] && [ -e "$d/$sub/libopenblas.so" ] && { echo "$d/$sub"; return 0; }
        done
    done
    return 1
}

# Loads one module, builds the test program against it and runs it.
check()
{
    local tree="$1" name="$2" dir
    echo
    echo "=== module tree '${tree}', module '${name}'"
    module purge
    if ! module load 2026 "${tree}" "${name}"; then
        echo "RESULT: could not load (see 'module spider ${name}' for modules to load first)"
        return
    fi
    if ! dir=$(find_lib_dir); then
        echo "RESULT: libopenblas.so not found in the module's paths; see 'module show ${name}'"
        return
    fi
    echo "library:  ${dir}/libopenblas.so"
    echo "gcc:      $(gcc --version | head -n 1)"
    if ! gcc "$WORK/check_blas.c" -o "$WORK/check_blas" -L"${dir}" -lopenblas; then
        echo "RESULT: compiling the test program failed"
        return
    fi
    LD_LIBRARY_PATH="${dir}:${LD_LIBRARY_PATH:-}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" "$WORK/check_blas"
    echo "linked:"
    LD_LIBRARY_PATH="${dir}:${LD_LIBRARY_PATH:-}" ldd "$WORK/check_blas" | grep -E 'openblas|gomp|pthread'
}

echo "node $(hostname), partition ${SLURM_JOB_PARTITION:-?}, job ${SLURM_JOB_ID:-?}"
lscpu | grep -E '^Model name' || true
if grep -q avx512f /proc/cpuinfo; then echo "CPU supports AVX-512: yes"; else echo "CPU supports AVX-512: no"; fi

if [ $# -gt 0 ]; then
    for name in "$@"; do
        check "${TREE:-cpu}" "${name}"
    done
else
    for tree in cpu cpu-avx512; do
        module purge
        if ! module load 2026 "${tree}" 2> /dev/null; then
            echo
            echo "=== module tree '${tree}' does not exist"
            continue
        fi
        echo
        echo "=== module spider openblas, in tree '${tree}'"
        module spider openblas 2>&1
        # Lmod prints the terse list on stderr, one module per line; drop folder headers and markers like (D).
        names=$(module -t avail openblas 2>&1 | grep -E '^openblas/' | sed 's/(.*)//' | sort -u)
        if [ -z "${names}" ]; then
            echo "RESULT: no openblas module directly loadable in tree '${tree}'"
            continue
        fi
        for name in ${names}; do
            check "${tree}" "${name}"
        done
    done
fi

cat << 'EOF'

How to read this:
  parallel = 2 (OpenMP)      wanted; a pthreads build (1) combined with OMP_PROC_BIND/OMP_PLACES can halve dgemm speed
  core = SapphireRapids, SkylakeX or CooperLake on Intel nodes: AVX-512 is used
  core = Haswell or Zen      AVX2 only: dgemm does not use the full vector width of an AVX-512 node
  config contains DYNAMIC_ARCH: the code path is chosen for the CPU at run time
  linked: libgomp should appear for an OpenMP build
EOF
