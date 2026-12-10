#!/bin/bash
# GPU benchmark sweeps on one full GPU (docs: experiments G0-G2 of the benchmark plan): an H100 on Helma (NHR@FAU,
# partition h100) or an A100 on DelftBlue (gpu-a100). Submit from the code/ folder, after slurm/build_verify_gpu.slurm
# has built build-<partition> from the same commit on the same partition. One job runs one or more experiments, in the
# order given. slurm/submit.sh sets the job name and the time limit (the sum of the experiments' limits); options after
# the experiments go to sbatch:
#   slurm/submit.sh g1                                          DelftBlue A100 (the #SBATCH lines below)
#   slurm/submit.sh gpu-all --partition=h100 --account=ihpc --gres=gpu:h100:1     Helma H100: g0 g1 g2 in one job
#   by hand:  sbatch --job-name=tn-g1 --time=00:40:00 slurm/sweep_gpu.slurm g1
#   DRYRUN=1 bash slurm/sweep_gpu.slurm g1    (laptop: print the calls, run nothing)
# On Helma, load the CUDA, GCC and CMake modules before sbatch: the job inherits them (slurm/env-gpu.sh). Helma asks
# for --gres=gpu:h100:N (https://doc.nhr.fau.de/clusters/helma/); whether it also accepts the #SBATCH lines below
# (--gpus-per-task, --cpus-per-task, --mem) is not tested: check the first submission with sbatch --test-only.
# Results: results/<exp>-<partition>-<job>.csv per experiment (g0 also results/ceil-gpu-<partition>-<job>.csv), the log
# results/<job name>-<job>.out, and the GPU clocks, power and temperature every 200 ms in
# results/clocks-<partition>-<job>.csv (the log gives each experiment's end time).
#   g0  ceilings: tn_gpu_stream (HBM bandwidth of read, write, copy and triad over arrays of 512 MB to 4 GB, and the
#       FP64 FMA peak without Tensor Cores), then cuBLAS dgemm: ttgt-gpu ijl 1xNxNxN is one cublasDgemm. A dgemm
#       rate above the measured FMA peak needs the FP64 Tensor Cores.
#   g1  rank sweep, the shapes of e1 plus r = 20
#   g2  cubic sweep N = 56..1032 (as e2) plus 1, 8, 16, 32 for the latency end of the transfer fit
# Grid-stride loops: g1 at r = 1 (ni > 65535 slices) and the ijl shapes of g1 up to r = 192 and of g2 at N = 1024 and
# 1032 (more than 65535 row tiles of direct-gpu) run the grid-stride paths of ttgt-gpu and direct-gpu and a cuBLAS batch
# above 65535. --verify covers them with the case 70001x15x3x5 (benchmark plan N7, since 97d08c8); a build
# without it (older code) gets g1 skipped (and counted as failed) and those two g2 sizes left out for ijl.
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
[ $# -gt 0 ] || { echo "usage: sweep_gpu.slurm EXP... (g0, g1, g2)" >&2; exit 1; }
seen=" "
for exp in "$@"; do
    case "${exp}" in
        g0 | g1 | g2) ;;
        *) echo "unknown experiment '${exp}'; use g0, g1 or g2" >&2; exit 1 ;;
    esac
    # A repeated experiment would append to the same CSV file.
    case "${seen}" in *" ${exp} "*) echo "experiment '${exp}' given twice" >&2; exit 1 ;; esac
    seen="${seen}${exp} "
done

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
    local ceil_csv="results/ceil-gpu-${SLURM_JOB_PARTITION:-gpu-a100}-${SLURM_JOB_ID:-dryrun}.csv"
    local stream_cmd=("${B}/tn_gpu_stream" --warmup 2 --reps 20 --csv "${ceil_csv}")
    if [ "${DRYRUN:-0}" = 1 ]; then
        echo "${stream_cmd[*]}"
    elif [ ! -x "${B}/tn_gpu_stream" ]; then
        echo "ERROR: ${B}/tn_gpu_stream missing; rebuild ${B}" >&2
        TN_SKIPPED=$((TN_SKIPPED + 1))
    elif ! "${stream_cmd[@]}"; then
        # A failed result check leaves the rows written before it; renamed so no script reads them as ceilings.
        [ -f "${ceil_csv}" ] && mv "${ceil_csv}" "${ceil_csv}.failed"
        echo "FAILED: ${stream_cmd[*]}" >&2
        TN_SKIPPED=$((TN_SKIPPED + 1))
    fi

    if [ "${SLURM_JOB_PARTITION:-gpu-a100}" != "gpu-a100-small" ]; then
        local n
        for n in 2048 4096 8000 8192; do
            tn_run "${B}" ttgt-gpu ijl "1x${n}x${n}x${n}" "${P}"
        done
    fi
}

g1()
{
    if ! tn_verified 70001x15x3x5; then
        echo "ERROR: g1 skipped: --verify has no grid-stride case (70001x15x3x5); build newer code (plan N7)" >&2
        TN_SKIPPED=$((TN_SKIPPED + 1))
        return 0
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
            if [ "${spec}" = ijl ] && [ "${n}" -ge 1024 ] && ! tn_verified 70001x15x3x5; then
                echo "SKIPPED: ijl ${n}^4 (grid-stride path of direct-gpu not covered by --verify)" >&2
                continue
            fi
            run_three "${spec}" "${n}x${n}x${n}x${n}"
        done
    done
}

tn_preflight "${B}"

# Clock, power and temperature under load, in the background until the job script ends.
if [ "${DRYRUN:-0}" != 1 ]; then
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    nvidia-smi ${CUDA_VISIBLE_DEVICES:+-i "${CUDA_VISIBLE_DEVICES}"} \
        --query-gpu=timestamp,index,uuid,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu \
        --format=csv -lms 200 -f "results/clocks-${SLURM_JOB_PARTITION}-${SLURM_JOB_ID}.csv" &
    CLOCK_LOGGER=$!
    trap 'kill "${CLOCK_LOGGER}" 2> /dev/null || true' EXIT
fi

for exp in "$@"; do
    tn_init "${exp}"
    "${exp}"
    tn_finish
done
tn_exit_status
