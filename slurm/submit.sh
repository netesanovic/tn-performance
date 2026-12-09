#!/bin/bash
# Submits one or more benchmark experiments as one job, with its job name and time limit. Run from code/ on DelftBlue:
#   slurm/submit.sh e1                                    E1 on compute-p2
#   slurm/submit.sh e2 e3 e4                              E2, E3, E4 in one job on one node, in this order
#   slurm/submit.sh cpu-all                               e0 e1 e3 e2 e4 e5 e7 e6 (priority order)
#   slurm/submit.sh gpu-all                               g0 g1 g2
#   slurm/submit.sh g1 --dependency=afterok:1600000      options after the experiments go to sbatch
# Experiments (benchmark plan, section 3): e0 ceilings, e1-e7 sweeps and e8 counters (slurm/sweep_cpu.slurm);
# g0-g2 (slurm/sweep_gpu.slurm). An experiment may appear only once per job.
# CPU and GPU experiments cannot share a job. The time limit is the sum of the plan's requests (about twice its
# estimates); the job name is tn-<experiments>, e.g. tn-e2-e3-e4, so the log is results/tn-e2-e3-e4-<job>.out.
set -eo pipefail
[ -f CMakeLists.txt ] || { echo "Run this from the code/ folder." >&2; exit 1; }

# Time limit per experiment, in minutes.
minutes()
{
    case "$1" in
        e0) echo 60 ;; e1) echo 75 ;; e2) echo 90 ;; e3) echo 75 ;; e4) echo 45 ;; e5) echo 30 ;; e6) echo 30 ;;
        e7) echo 45 ;; e8) echo 20 ;;
        g0) echo 20 ;; g1) echo 40 ;; g2) echo 60 ;;
        *) return 1 ;;
    esac
}

exps=()
while [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; do
    case "$1" in
        cpu-all) exps+=(e0 e1 e3 e2 e4 e5 e7 e6) ;;
        gpu-all) exps+=(g0 g1 g2) ;;
        *) exps+=("$1") ;;
    esac
    shift
done
if [ ${#exps[@]} = 0 ]; then
    echo "usage: slurm/submit.sh EXP... [sbatch options]  (e0..e8, g0..g2, cpu-all, gpu-all)" >&2
    exit 1
fi

total=0
script=""
seen=" "
for exp in "${exps[@]}"; do
    m=$(minutes "${exp}") || { echo "unknown experiment '${exp}'" >&2; exit 1; }
    case "${seen}" in *" ${exp} "*) echo "experiment '${exp}' given twice" >&2; exit 1 ;; esac
    seen="${seen}${exp} "
    total=$((total + m))
    case "${exp}" in e*) s=slurm/sweep_cpu.slurm ;; g*) s=slurm/sweep_gpu.slurm ;; esac
    if [ -n "${script}" ] && [ "${script}" != "${s}" ]; then
        echo "CPU (e*) and GPU (g*) experiments need separate jobs" >&2
        exit 1
    fi
    script="${s}"
done
name="tn-$(IFS=-; echo "${exps[*]}")"
time=$(printf '%02d:%02d:00' $((total / 60)) $((total % 60)))

echo "sbatch --job-name=${name} --time=${time} $* ${script} ${exps[*]}"
exec sbatch --job-name="${name}" --time="${time}" "$@" "${script}" "${exps[@]}"
