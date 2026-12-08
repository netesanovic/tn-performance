#!/bin/bash
# CPU benchmark sweeps on an exclusive compute-p2 node (docs: experiments E1-E7 of the benchmark plan).
# Submit from the code/ folder, after the build job (slurm/build_verify_cpu.slurm with TN_VARIANTS=all) has built
# build-compute-p2, build-compute-p2-unpacked and build-compute-p2-scalartr from the same commit. slurm/submit.sh sets
# the job name and time limit per experiment:
#   slurm/submit.sh e1                    or by hand:  sbatch --job-name=tn-e1 --time=01:15:00 slurm/sweep_cpu.slurm e1
#   DRYRUN=1 bash slurm/sweep_cpu.slurm e1    (laptop: print the calls, run nothing)
# Results: results/<exp>-compute-p2-<job>.csv (one row per repetition) and the log results/tn-<exp>-<job>.out.
#   e1  rank sweep, A + B = 4 GB:  r = nk = nl from 1 to 256, nj = 2000, ni = 125000/r     (memory-bound regime)
#   e2  cubic sweep N = 56..1032, every power of two with N -+ 8; p = 64 and p = 1; baseline for scale
#   e3  strong scaling, ilj 800^4 (compute-bound) and 15625x2000x8x8 (memory-bound), p = 1..64
#   e4  NUMA: parallel vs serial first touch; OMP_PROC_BIND close vs spread
#   e5  weak scaling, ni grows with p
#   e6  ttgt-cpu with the scalar transpose vs the AVX-512 one
#   e7  TT chain, both contraction orders as two ijl calls each (no new kernel; benchmark plan D8)
#SBATCH --job-name=tn-sweep-cpu
#SBATCH --partition=compute-p2
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --time=01:30:00
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=100G
#SBATCH --output=results/%x-%j.out

set -eo pipefail
[ -f CMakeLists.txt ] || { echo "Submit this job from the code/ folder." >&2; exit 1; }
EXP="${1:?usage: sweep_cpu.slurm e1|e2|e3|e4|e5|e6|e7}"

if [ "${DRYRUN:-0}" != 1 ]; then
    source slurm/env-cpu.sh # OMP_PROC_BIND=close, OMP_PLACES=cores
fi
source slurm/sweep_lib.sh
tn_same_script slurm/sweep_cpu.slurm
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}" # for --verify; tn_run sets it per call

# Built inside a job on this partition (-march=native); the suffixes are the CMake variants of build_verify_cpu.slurm.
B="build-${SLURM_JOB_PARTITION:-compute-p2}"
B_UNPACKED="${B}-unpacked"  # -DTN_PACK_DIRECT=OFF
B_SCALARTR="${B}-scalartr"  # -DTN_SIMD_TRANSPOSE=OFF

CPU_BACKENDS="batched-cpu ttgt-cpu direct-cpu"
P_ALL="1 2 4 8 16 24 32 40 48 56 64"
RANKS="1 2 4 8 12 16 24 32 48 64 96 128 192 256"
CUBIC="56 64 72 96 120 128 136 192 248 256 264 384 504 512 520 768 1016 1024 1032"
S_COMPUTE=800x800x800x800 # I_min = 100 FLOP/B; 800 avoids multiples of 256
S_MEMORY=15625x2000x8x8   # E1's r = 8, I_min = 1 FLOP/B

# The three CPU backends of the default build, plus direct-cpu unpacked: sizes outer, backends inner (rule 5).
run_all_four()
{
    local spec="$1" dims="$2" p="$3" backend
    for backend in ${CPU_BACKENDS}; do
        tn_run "${B}" "${backend}" "${spec}" "${dims}" "${p}"
    done
    tn_run "${B_UNPACKED}" direct-cpu "${spec}" "${dims}" "${p}"
}

run_three()
{
    local spec="$1" dims="$2" p="$3" backend
    shift 3
    for backend in ${CPU_BACKENDS}; do
        tn_run "${B}" "${backend}" "${spec}" "${dims}" "${p}" "$@"
    done
}

e1()
{
    tn_preflight "${B}" "${B_UNPACKED}"
    local r spec p
    for r in ${RANKS}; do
        for spec in ilj ijl; do
            for p in 1 16 32 64; do
                run_all_four "${spec}" "$(rank_ni "${r}")x2000x${r}x${r}" "${p}"
            done
        done
    done
}

e2()
{
    tn_preflight "${B}" "${B_UNPACKED}"
    local n spec
    for n in ${CUBIC}; do
        for spec in ilj ijl; do
            run_all_four "${spec}" "${n}x${n}x${n}x${n}" 64
            # One core only up to N = 520 (2.25 GB); above that a point takes minutes and adds nothing to T_seq,best.
            if [ "${n}" -le 520 ]; then
                run_all_four "${spec}" "${n}x${n}x${n}x${n}" 1
            fi
        done
    done
    # The baseline, to show its distance to the fast kernels (correctness reference, not the speedup reference).
    TN_WARMUP=1
    TN_REPS=5
    for n in 56 64 72 96 120 128 136; do
        for spec in ilj ijl; do
            tn_run "${B}" baseline "${spec}" "${n}x${n}x${n}x${n}" 1
        done
    done
    TN_REPS=3
    for spec in ilj ijl; do
        tn_run "${B}" baseline "${spec}" 256x256x256x256 1
    done
}

e3()
{
    tn_preflight "${B}"
    local p
    for p in ${P_ALL}; do
        # One or two cores take about 10-20 s per repetition at 800^4 (budget rate of the plan): fewer repetitions.
        if [ "${p}" -le 2 ]; then TN_WARMUP=1 TN_REPS=5; else TN_WARMUP=2 TN_REPS=10; fi
        run_three ilj "${S_COMPUTE}" "${p}"
        TN_WARMUP=2
        TN_REPS=10
        run_three ilj "${S_MEMORY}" "${p}"
    done
}

e4()
{
    tn_preflight "${B}"
    local dims spec p
    # First touch: every page in NUMA domain 0 (--serial-init) against the parallel first touch.
    for dims in "${S_MEMORY}" 520x520x520x520; do
        for spec in ilj ijl; do
            [ "${dims}" = 520x520x520x520 ] && [ "${spec}" = ijl ] && continue # 520^4: ilj only
            for p in 64 32; do
                run_three "${spec}" "${dims}" "${p}"
                run_three "${spec}" "${dims}" "${p}" --serial-init
            done
        done
    done
    # Placement: close fills one NUMA domain after the other, spread uses all four from the start.
    for p in 8 16 32; do
        TN_BIND=close
        run_three ilj "${S_MEMORY}" "${p}"
        TN_BIND=spread
        run_three ilj "${S_MEMORY}" "${p}"
    done
    TN_BIND=close
}

e5()
{
    tn_preflight "${B}"
    local p
    TN_REPS=20
    for p in ${P_ALL}; do
        run_three ilj "$((244 * p))x2000x8x8" "${p}"    # 62.5 MB per thread, memory-bound
        run_three ilj "$((16 * p))x400x400x400" "${p}"  # 2.0e9 FLOP per thread, compute-bound
    done
}

e6()
{
    tn_preflight "${B}" "${B_SCALARTR}"
    local r n p build
    # Both builds in the same job and on the same node, alternating.
    for r in ${RANKS}; do
        for p in 1 64; do
            for build in "${B}" "${B_SCALARTR}"; do
                tn_run "${build}" ttgt-cpu ilj "$(rank_ni "${r}")x2000x${r}x${r}" "${p}"
            done
        done
    done
    for n in 248 256 264 504 512 520 1016 1024 1032; do
        for build in "${B}" "${B_SCALARTR}"; do
            tn_run "${build}" ttgt-cpu ilj "${n}x${n}x${n}x${n}" 64
        done
    done
}

e7()
{
    tn_preflight "${B}"
    # Chain G1 (r0 x n x r1), G2 (r1 x n x r2), G3 (r2 x n x r3) with n = 512, r0 = r3 = 1, r1 = 16, r2 = 512.
    # Each step is an ijl contraction ni x nj x nk x nl on reshaped cores (benchmark plan E7):
    #   (G1 G2) G3:  1x512x262144x16, then 1x262144x512x512      1.42e11 FLOP
    #   G1 (G2 G3):  16x512x512x512,  then 1x512x262144x16       8.6e9 FLOP
    # The intermediate is not passed from step 1 to step 2 (random input of the right shape), so reuse between the
    # steps is not measured. 1x512x262144x16 occurs in both orders and runs once; the analysis adds the medians.
    local p dims
    for p in 1 64; do
        for dims in 1x512x262144x16 1x262144x512x512 16x512x512x512; do
            run_three ijl "${dims}" "${p}"
        done
    done
}

tn_init "${EXP}"
case "${EXP}" in
    e1 | e2 | e3 | e4 | e5 | e6 | e7) "${EXP}" ;;
    *) echo "unknown experiment '${EXP}'; use e1..e7" >&2; exit 1 ;;
esac
tn_finish
