# Source this file inside GPU SLURM scripts (do not execute directly).
if [ "${TN_SKIP_ENV:-0}" != 1 ]; then
    case "${SLURM_JOB_PARTITION:-}" in
        h100|h200)
            # Helma (NHR@FAU): no module names are fixed here. Load cuda, gcc and cmake before sbatch; Slurm passes the
            # submitting shell's environment, including loaded modules, to the job unless it is submitted with
            # --export=NONE (https://doc.nhr.fau.de/batch-processing/batch_system_slurm/). The job logs `module list`.
            if ! command -v nvcc > /dev/null 2>&1; then
                echo "ERROR: nvcc not found: load the cuda, gcc and cmake modules before sbatch on Helma" \
                    "(and do not submit with --export=NONE)" >&2
                return 1
            fi
            ;;
        *)
            module purge
            module load 2026
            module load gpu compilers
            module load cuda/12.9 gcc/13.4.0 cmake/3.31.11
            ;;
    esac
fi

CXX_BIN="$(command -v g++ || true)"
# Switch TN_CUDA_STANDARD to 20 if your C++20 nvcc test passed.
export TN_CMAKE_OPTIONS="-DCMAKE_CXX_COMPILER=${CXX_BIN} -DCMAKE_CUDA_HOST_COMPILER=${CXX_BIN} -DTN_ENABLE_CUDA=ON -DTN_CUDA_STANDARD=17"
