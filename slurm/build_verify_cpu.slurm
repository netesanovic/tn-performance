#!/bin/bash
# Builds tn_bench on the partition it runs on, then runs --verify and a short smoke test.
# Submit from the code/ folder. The log, with the --verify result, goes to results/.
#   sbatch slurm/build_verify_cpu.slurm                         (compute-p2)
#   sbatch --partition=compute-p1 slurm/build_verify_cpu.slurm  (other partition, own build folder)
#SBATCH --job-name=tn-build-cpu
#SBATCH --partition=compute-p2
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=results/%x-%j.out

set -eo pipefail
[ -f CMakeLists.txt ] || { echo "Submit this job from the code/ folder." >&2; exit 1; }
source slurm/env-cpu.sh

# -march=native: a build is only valid for the node type it was made on.
BUILD="build-${SLURM_JOB_PARTITION}"
echo "node $(hostname), partition ${SLURM_JOB_PARTITION}, build folder ${BUILD}"
lscpu | grep -E '^(Model name|CPU\(s\)|Socket\(s\)|NUMA node\(s\))' || true

cmake -S . -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD}" -j "${SLURM_CPUS_PER_TASK}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
"${BUILD}/tn_bench" --info
"${BUILD}/tn_bench" --verify

# Smoke test of the benchmark path. Not a measurement.
"${BUILD}/tn_bench" --backend baseline --spec ilj --dims 32x32x32x32 --reps 3
