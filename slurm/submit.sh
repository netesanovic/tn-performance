#!/bin/bash
# Submits one benchmark experiment with its job name and time limit. Run from the code/ folder on DelftBlue:
#   slurm/submit.sh e1                                    E1 on compute-p2
#   slurm/submit.sh g1 --dependency=afterok:1600000      extra options go to sbatch
# Experiments (benchmark plan, section 3): e0 ceilings; e1-e7 CPU sweeps; g0-g2 GPU sweeps. The time limits are the
# plan's requests, about twice its estimates.
set -eo pipefail
[ -f CMakeLists.txt ] || { echo "Run this from the code/ folder." >&2; exit 1; }
EXP="${1:?usage: slurm/submit.sh e0|e1|...|e7|g0|g1|g2 [sbatch options]}"
shift

case "${EXP}" in
    e0) exec sbatch --job-name=tn-e0 --time=01:00:00 "$@" slurm/ceilings_cpu.slurm ;;
    e1) TIME=01:15:00 ;;
    e2) TIME=01:30:00 ;;
    e3) TIME=01:15:00 ;;
    e4) TIME=00:45:00 ;;
    e5) TIME=00:30:00 ;;
    e6) TIME=00:30:00 ;;
    e7) TIME=00:45:00 ;;
    g0) exec sbatch --job-name=tn-g0 --time=00:20:00 "$@" slurm/sweep_gpu.slurm g0 ;;
    g1) exec sbatch --job-name=tn-g1 --time=00:40:00 "$@" slurm/sweep_gpu.slurm g1 ;;
    g2) exec sbatch --job-name=tn-g2 --time=01:00:00 "$@" slurm/sweep_gpu.slurm g2 ;;
    *) echo "unknown experiment '${EXP}'" >&2; exit 1 ;;
esac
exec sbatch --job-name="tn-${EXP}" --time="${TIME}" "$@" slurm/sweep_cpu.slurm "${EXP}"
