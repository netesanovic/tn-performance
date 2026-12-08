#!/bin/bash
# Builds tn_bench on the partition it runs on, then runs --verify and a short smoke test.
# Submit from the code/ folder. The log, with the --verify result, goes to results/.
#   sbatch slurm/build_verify_cpu.slurm                         (compute-p2)
#   sbatch --partition=compute-p1 slurm/build_verify_cpu.slurm  (other partition, own build folder)
#   sbatch --export=ALL,TN_VARIANTS=all slurm/build_verify_cpu.slurm   (also the variants the sweeps compare)
# Variants (TN_VARIANTS, default "default"; "all" builds the three):
#   default   build-<partition>             packed direct-cpu, AVX-512 transpose
#   unpacked  build-<partition>-unpacked    -DTN_PACK_DIRECT=OFF
#   scalartr  build-<partition>-scalartr    -DTN_SIMD_TRANSPOSE=OFF
#SBATCH --job-name=tn-build-cpu
#SBATCH --partition=compute-p2
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=results/%x-%j.out

set -eo pipefail
[ -f CMakeLists.txt ] || { echo "Submit this job from the code/ folder." >&2; exit 1; }
# A build from changed files records git_commit "...-dirty", which the benchmark jobs refuse; stop here instead.
# TN_ALLOW_DIRTY=1 allows it for a test build.
if [ "${TN_ALLOW_DIRTY:-0}" != 1 ] && [ -n "$(git status --porcelain --untracked-files=no -- . ':(exclude)results' 2>&1)" ]; then
    echo "Tracked files differ from the commit (or this is not a git clone); commit and git pull first:" >&2
    git status --short --untracked-files=no >&2 || true
    exit 1
fi
source slurm/env-cpu.sh
module list 2>&1
echo "gcc: $(gcc --version | head -n 1)"
echo "cmake: $(cmake --version | head -n 1)"

echo "node $(hostname), partition ${SLURM_JOB_PARTITION}"
lscpu | grep -E '^(Model name|CPU\(s\)|Socket\(s\)|NUMA node\(s\))' || true
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

VARIANTS="${TN_VARIANTS:-default}"
SMOKE_BUILD=""
[ "${VARIANTS}" = all ] && VARIANTS="default unpacked scalartr"
for variant in ${VARIANTS}; do
    # -march=native: a build is only valid for the node type it was made on.
    case "${variant}" in
        default)  BUILD="build-${SLURM_JOB_PARTITION}";          EXTRA="" ;;
        unpacked) BUILD="build-${SLURM_JOB_PARTITION}-unpacked"; EXTRA="-DTN_PACK_DIRECT=OFF" ;;
        scalartr) BUILD="build-${SLURM_JOB_PARTITION}-scalartr"; EXTRA="-DTN_SIMD_TRANSPOSE=OFF" ;;
        *) echo "unknown variant '${variant}'; use default, unpacked, scalartr or all" >&2; exit 1 ;;
    esac
    echo "=== variant ${variant}: build folder ${BUILD}, extra CMake options '${EXTRA}'"

    # --fresh: forget cached compiler and library paths, so a change in env-cpu.sh always takes effect.
    cmake --fresh -S . -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release ${TN_CMAKE_OPTIONS} ${EXTRA}
    cmake --build "${BUILD}" -j "${SLURM_CPUS_PER_TASK}"
    # The runtime libraries actually loaded: libgomp and libstdc++ should come from GCC 13.4, like OpenBLAS's.
    ldd "${BUILD}/tn_bench" | grep -E 'gomp|stdc\+\+|openblas' || true
    # ttgt-cpu's AVX-512 transpose is compiled in if the binary contains vshuff64x2 (0 means the scalar transpose).
    echo "AVX-512 transpose instructions (vshuff64x2): $(objdump -d "${BUILD}/tn_bench" | grep -c vshuff64x2 || true)"

    "${BUILD}/tn_bench" --info
    "${BUILD}/tn_bench" --verify
    SMOKE_BUILD="${SMOKE_BUILD:-${BUILD}}"
done
BUILD="${SMOKE_BUILD}" # the first variant built

# Smoke test of the benchmark path. Not a measurement.
"${BUILD}/tn_bench" --backend baseline --spec ilj --dims 32x32x32x32 --reps 3
"${BUILD}/tn_bench" --backend batched-cpu --spec ilj --dims 64x64x64x64 --reps 3
"${BUILD}/tn_bench" --backend ttgt-cpu --spec ilj --dims 64x64x64x64 --reps 3
"${BUILD}/tn_bench" --backend direct-cpu --spec ilj --dims 64x64x64x64 --reps 3
