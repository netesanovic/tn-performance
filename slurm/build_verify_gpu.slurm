#!/bin/bash
# Builds tn_bench (and tn_gpu_stream) with CUDA on the partition it runs on, then runs --verify and Compute Sanitizer.
# Submit from the code/ folder. The log, with the --verify result, goes to results/.
#   sbatch slurm/build_verify_gpu.slurm                         (gpu-a100-small, dev/verify)
#   sbatch --partition=gpu-a100 slurm/build_verify_gpu.slurm    (full A100, own build folder)
#   sbatch --partition=gpu-v100 slurm/build_verify_gpu.slurm    (V100S, own build folder)
#   sbatch --partition=h100 --account=ihpc --gres=gpu:h100:1 slurm/build_verify_gpu.slurm   (Helma H100; load the
#       cuda, gcc and cmake modules first)
#SBATCH --job-name=tn-build-gpu
#SBATCH --partition=gpu-a100-small
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=4000M
#SBATCH --output=results/%x-%j.out

set -eo pipefail
[ -f CMakeLists.txt ] || { echo "Submit this job from the folder containing CMakeLists.txt." >&2; exit 1; }

source slurm/env-gpu.sh
module list 2>&1 || true
for tool in g++ nvcc cmake; do
    command -v "${tool}" >/dev/null 2>&1 || {
        echo "ERROR: '${tool}' not found in PATH. On helma, load cuda, gcc, and cmake modules before sbatch." >&2
        exit 1
    }
done
echo "gcc: $(g++ --version | head -n 1)"
echo "nvcc: $(nvcc --version | tail -n 1)"
echo "cmake: $(cmake --version | head -n 1)"

case "${SLURM_JOB_PARTITION}" in
    h100|h200)               CUDA_ARCH=90 ;;
    gpu-a100|gpu-a100-small) CUDA_ARCH=80 ;;
    gpu-v100)                CUDA_ARCH=70 ;;
    *) echo "Unsupported GPU partition: ${SLURM_JOB_PARTITION}" >&2; exit 1 ;;
esac

# -march=native and CUDA_ARCH: a build is only valid for the partition it was made on.
BUILD="build-${SLURM_JOB_PARTITION}"
echo "node $(hostname), partition ${SLURM_JOB_PARTITION}, build folder ${BUILD}, sm_${CUDA_ARCH}"
nvidia-smi

# --fresh: forget cached compiler and library paths, so a change in env-gpu.sh takes effect.
cmake --fresh -S . -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release ${TN_CMAKE_OPTIONS} \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
cmake --build "${BUILD}" -j "${SLURM_CPUS_PER_TASK}"

# Verify runtime libraries: libstdc++, libgomp, and CUDA libs match the loaded modules.
ldd "${BUILD}/tn_bench" | grep -E 'cudart|cublas|stdc\+\+|gomp' || true

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
"${BUILD}/tn_bench" --info
"${BUILD}/tn_bench" --list
"${BUILD}/tn_bench" --verify

# Check for illegal GPU memory accesses or leaks.
compute-sanitizer --tool memcheck --error-exitcode=1 "${BUILD}/tn_bench" --verify

# Smoke test of the benchmark path. Not a measurement.
"${BUILD}/tn_bench" --backend baseline --spec ilj --dims 32x32x32x32 --reps 3
for backend in batched-gpu ttgt-gpu direct-gpu; do
    "${BUILD}/tn_bench" --backend "${backend}" --spec ilj --dims 64x64x64x64 --reps 3
done
# tn_gpu_stream: its result checks on a small size (cache-resident: not a measurement), under Compute Sanitizer.
if [ -x "${BUILD}/tn_gpu_stream" ]; then
    compute-sanitizer --tool memcheck --error-exitcode=1 \
        "${BUILD}/tn_gpu_stream" --sizes-mb 1 --warmup 1 --reps 2 --fma-iters 1024
fi
