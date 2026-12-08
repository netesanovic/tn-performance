#!/bin/bash
# GPU benchmark sweeps on one full A100 (gpu-a100; docs: experiments G0-G2 of the benchmark plan).
# Submit from the code/ folder, after `sbatch --partition=gpu-a100 slurm/build_verify_gpu.slurm` has built
# build-gpu-a100 from the same commit. slurm/submit.sh sets the job name and time limit per experiment:
#   slurm/submit.sh g1                    or by hand:  sbatch --job-name=tn-g1 --time=00:40:00 slurm/sweep_gpu.slurm g1
#   DRYRUN=1 bash slurm/sweep_gpu.slurm g1    (laptop: print the calls, run nothing)
# Results: results/<exp>-gpu-a100-<job>.csv, the log results/tn-<exp>-<job>.out, and the GPU clocks, power and
# temperature every 200 ms in results/clocks-<exp>-gpu-a100-<job>.csv.
#   g0  cuBLAS dgemm ceiling: ttgt-gpu ijl 1xNxNxN is one cublasDgemm (a rate above 9.7 TFLOP/s needs Tensor Cores)
#   g1  rank sweep, the shapes of e1 plus r = 20
#   g2  cubic sweep N = 56..1032 (as e2) plus 1, 8, 16, 32 for the latency end of the transfer fit
# The bandwidth and FMA ceilings of G0 need tn_gpu_stream, which does not exist yet.
# Grid-stride loops: g1 at r = 1 (ni > 65535 slices) and the ijl shapes of g1 up to r = 192 and of g2 at N = 1024 and
# 1032 (more than 65535 row tiles of direct-gpu) run the grid-stride paths of ttgt-gpu and direct-gpu and a cuBLAS batch
# above 65535, which --verify does not cover until it has the case 70000x16x3x5 (benchmark plan N7). Until then g1
# refuses to start and g2 leaves out those two sizes for ijl.
#SBATCH --job-name=tn-sweep-gpu
#SBATCH --partition=gpu-a100
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=1
#SBATCH --mem=64G
#SBATCH --output=results/%x-%j.out

set -eo pipefail
[ -f CMakeLists.txt ] || { echo "Submit this job from the code/ folder." >&2; exit 1; }
EXP="${1:?usage: sweep_gpu.slurm g0|g1|g2}"

if [ "${DRYRUN:-0}" != 1 ]; then
    source slurm/env-gpu.sh
fi
source slurm/sweep_lib.sh
tn_same_script slurm/sweep_gpu.slurm
# Host threads only initialise the tensors; the GPU kernels do not use them.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_PROC_BIND=close OMP_PLACES=cores
P="${OMP_NUM_THREADS}"

B="build-${SLURM_JOB_PARTITION:-gpu-a100}"
GPU_BACKENDS="batched-gpu ttgt-gpu direct-gpu"
RANKS="1 2 4 8 12 16 20 24 32 48 64 96 128 192 256"
CUBIC="1 8 16 32 56 64 72 96 120 128 136 192 248 256 264 384 504 512 520 768 1016 1024 1032"

run_three()
{
    local spec="$1" dims="$2" backend
    for backend in ${GPU_BACKENDS}; do
        tn_run "${B}" "${backend}" "${spec}" "${dims}" "${P}"
    done
}

g0()
{
    local n
    for n in 2048 4096 8000 8192; do
        tn_run "${B}" ttgt-gpu ijl "1x${n}x${n}x${n}" "${P}"
    done
}

g1()
{
    if ! tn_verified 70000x16x3x5; then
        echo "ERROR: --verify has no grid-stride case (70000x16x3x5); add it first (benchmark plan N7)" >&2
        exit 1
    fi
    local r spec
    for r in ${RANKS}; do
        for spec in ilj ijl; do
            run_three "${spec}" "$(rank_ni "${r}")x2000x${r}x${r}"
        done
    done
}

g2()
{
    local n spec
    for n in ${CUBIC}; do
        for spec in ilj ijl; do
            if [ "${spec}" = ijl ] && [ "${n}" -ge 1024 ] && ! tn_verified 70000x16x3x5; then
                echo "SKIPPED: ijl ${n}^4 (grid-stride path of direct-gpu not covered by --verify)" >&2
                continue
            fi
            run_three "${spec}" "${n}x${n}x${n}x${n}"
        done
    done
}

case "${EXP}" in
    g0 | g1 | g2) ;;
    *) echo "unknown experiment '${EXP}'; use g0, g1 or g2" >&2; exit 1 ;;
esac
tn_init "${EXP}"
tn_preflight "${B}"

# Clock, power and temperature under load, in the background until the job script ends.
if [ "${DRYRUN:-0}" != 1 ]; then
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    nvidia-smi ${CUDA_VISIBLE_DEVICES:+-i "${CUDA_VISIBLE_DEVICES}"} \
        --query-gpu=timestamp,index,uuid,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu \
        --format=csv -lms 200 -f "results/clocks-${EXP}-${SLURM_JOB_PARTITION}-${SLURM_JOB_ID}.csv" &
    CLOCK_LOGGER=$!
    trap 'kill "${CLOCK_LOGGER}" 2> /dev/null || true' EXIT
fi

"${EXP}"
tn_finish
