#!/usr/bin/env bash
#SBATCH --job-name=tn-ceil-gpu
#SBATCH --partition=gpu-a100
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=1
#SBATCH --mem=64G
#SBATCH --output=results/tn-ceil-gpu-%j.out

set -euo pipefail

source slurm/sweep_lib.sh
tn_same_script slurm/ceilings_gpu.slurm

partition="${SLURM_JOB_PARTITION:-gpu-a100}"
job="${SLURM_JOB_ID:-dryrun}"
build="build-${partition}"

if [ "${DRYRUN:-0}" != 1 ]; then
    source slurm/env-gpu.sh
fi

tn_preflight "${build}"

# Background clock/power/temperature logger during G0 (skipped in DRYRUN=1)
CLOCK_PID=""
cleanup() {
    if [ -n "${CLOCK_PID}" ]; then
        kill "${CLOCK_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if [ "${DRYRUN:-0}" != 1 ] && command -v nvidia-smi >/dev/null 2>&1; then
    mkdir -p results
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu \
        --format=csv -lms 200 > "results/clocks-${partition}-${job}.csv" &
    CLOCK_PID=$!
fi

# Part 1: HBM bandwidth (copy/read/write/triad, 1 MB..2 GB) + FP64 FMA peak
exp_name="g0"
[ "${partition}" = "gpu-a100-small" ] && exp_name="g4"
tn_init "${exp_name}"
ceil_csv="results/ceil-gpu-${partition}-${job}.csv"

stream_cmd=("${build}/tn_gpu_stream" --warmup 2 --reps 20 --csv "${ceil_csv}")
if [ "${DRYRUN:-0}" = 1 ]; then
    echo "${stream_cmd[*]}"
else
    if [ ! -x "${build}/tn_gpu_stream" ]; then
        echo "ERROR: ${build}/tn_gpu_stream missing; rebuild ${build}" >&2
        TN_SKIPPED=$((TN_SKIPPED + 1))
    elif ! "${stream_cmd[@]}"; then
        echo "FAILED: ${stream_cmd[*]}" >&2
        TN_SKIPPED=$((TN_SKIPPED + 1))
    fi
fi

# Part 2: cuBLAS dgemm ceiling (full A100 only; skipped on MIG slice G4)
if [ "${partition}" != "gpu-a100-small" ]; then
    for N in 2048 4096 8000 8192; do
        tn_run "${build}" ttgt-gpu ijl "1x${N}x${N}x${N}" 1
    done
fi

tn_finish
tn_exit_status
