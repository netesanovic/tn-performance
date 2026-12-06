#!/bin/bash
# Builds tn_bench with CUDA on the partition it runs on, then runs --verify and Compute Sanitizer.
# Submit from the repository root (the folder containing CMakeLists.txt).
#   sbatch slurm/build_verify_gpu.slurm                         (gpu-a100-small, dev/verify)
#   sbatch --partition=gpu-a100 slurm/build_verify_gpu.slurm    (full A100, own build folder)
#   sbatch --partition=gpu-v100 slurm/build_verify_gpu.slurm    (V100S, own build folder)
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
module list 2>&1
echo "gcc: $(g++ --version | head -n 1)"
echo "nvcc: $(nvcc --version | tail -n 1)"
echo "cmake: $(cmake --version | head -n 1)"

case "${SLURM_JOB_PARTITION}" in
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

# Verify runtime libraries: libstdc++ and libgomp should come from GCC 13.4, plus CUDA 12.9 libs.
ldd "${BUILD}/tn_bench" | grep -E 'cudart|cublas|stdc\+\+|gomp' || true

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
"${BUILD}/tn_bench" --info
"${BUILD}/tn_bench" --list
"${BUILD}/tn_bench" --verify

# Check for illegal GPU memory accesses or leaks.
compute-sanitizer --tool memcheck --error-exitcode=1 "${BUILD}/tn_bench" --verify

# Smoke test of the benchmark path. Not a measurement.
"${BUILD}/tn_bench" --backend baseline --spec ilj --dims 32x32x32x32 --reps 3
# Uncomment once batched-gpu is implemented in Step 2:
 "${BUILD}/tn_bench" --backend batched-gpu --spec ilj --dims 64x64x64x64 --reps 3
#!/bin/bash
#SBATCH --job-name=tn-build-gpu
#SBATCH --partition=gpu-a100-small
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=4000M
#SBATCH --output=results/%x-%j.out

set -euo pipefail

[ -f CMakeLists.txt ] || { echo "Submit this job from code/"; exit 1; }

source slurm/env-gpu.sh

case "$SLURM_JOB_PARTITION" in
    gpu-a100|gpu-a100-small) CUDA_ARCH=80 ;;
    gpu-v100)                CUDA_ARCH=70 ;;
    *)
        echo "Unsupported GPU partition: $SLURM_JOB_PARTITION"
        exit 1
        ;;
esac

CXX_BIN="${TN_CXX_COMPILER:-$(which g++)}"
CUDA_STD="${TN_CUDA_STANDARD:-17}"
BUILD_DIR="build-${SLURM_JOB_PARTITION}"
GIT_COMMIT="$(git describe --always --dirty 2>/dev/null || echo unknown)"

echo "=== Node & Toolchain ==="
hostname
nvidia-smi
module list 2>&1 || true
nvcc --version
"$CXX_BIN" --version
cmake --version

echo "=== Configure & Build (${BUILD_DIR}, sm_${CUDA_ARCH}, C++${CUDA_STD}) ==="
cmake -S . -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$CXX_BIN" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX_BIN" \
    -DTN_ENABLE_CUDA=ON \
    -DTN_CUDA_STANDARD="$CUDA_STD" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DTN_GIT_COMMIT="$GIT_COMMIT"

cmake --build "$BUILD_DIR" -j "${SLURM_CPUS_PER_TASK:-4}"

BENCH="./${BUILD_DIR}/tn_bench"

echo "=== Info & Backends ==="
"$BENCH" --info
"$BENCH" --list

echo "=== Verify ==="
"$BENCH" --verify

echo "=== Compute Sanitizer ==="
compute-sanitizer --tool memcheck --error-exitcode=1 "$BENCH" --verify
