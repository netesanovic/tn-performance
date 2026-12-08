#!/bin/bash
# CPU benchmarks on an exclusive compute-p2 node (benchmark plan, experiments E0-E7). One job runs one or more
# experiments, in the order given, on the same node; the checks and --verify run once at the start.
# Submit from the code/ folder, after the build job (slurm/build_verify_cpu.slurm with TN_VARIANTS=all) has built
# build-compute-p2, build-compute-p2-unpacked and build-compute-p2-scalartr from the same commit. slurm/submit.sh sets
# the job name and the time limit (the sum of the experiments' limits):
#   slurm/submit.sh e1                     one experiment
#   slurm/submit.sh e2 e3 e4 e5 e6 e7      several in one job, in this order
#   slurm/submit.sh cpu-all                e0 e1 e3 e2 e4 e5 e7 e6 (priority order: a time-out cuts the least important)
#   by hand:  sbatch --job-name=tn-e1 --time=01:15:00 slurm/sweep_cpu.slurm e1
#   DRYRUN=1 bash slurm/sweep_cpu.slurm e0 e1    (laptop: print the calls, run nothing)
# --exclusive needs --mem=0 (all of the node's memory) on DelftBlue; sbatch refuses a smaller request.
# Results: results/<exp>-compute-p2-<job>.csv per experiment (one row per repetition), for e0 also
# results/ceil-cpu-compute-p2-<job>.csv (likwid), and the log results/<job name>-<job>.out.
#   e0  roofline ceilings: dgemm rate with tn_bench; bandwidth, cache bandwidth and FMA peak with likwid-bench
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
#SBATCH --mem=0
#SBATCH --output=results/%x-%j.out

set -eo pipefail
[ -f CMakeLists.txt ] || { echo "Submit this job from the code/ folder." >&2; exit 1; }
[ $# -gt 0 ] || { echo "usage: sweep_cpu.slurm EXP... (e0..e7)" >&2; exit 1; }
seen=" "
for exp in "$@"; do
    case "${exp}" in
        e0 | e1 | e2 | e3 | e4 | e5 | e6 | e7) ;;
        *) echo "unknown experiment '${exp}'; use e0..e7" >&2; exit 1 ;;
    esac
    # A repeated experiment would append to (for e0's likwid CSV: overwrite) the same file.
    case "${seen}" in *" ${exp} "*) echo "experiment '${exp}' given twice" >&2; exit 1 ;; esac
    seen="${seen}${exp} "
done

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

# ---- e0: roofline ceilings ----

e0()
{
    local p n
    # dgemm: ttgt-cpu ijl 1xNxNxN is one threaded OpenBLAS dgemm (M = N = K); batched-cpu calls it single-threaded.
    for p in ${P_ALL}; do
        tn_run "${B}" ttgt-cpu ijl 1x4000x4000x4000 "${p}"
    done
    for n in 2000 6000; do
        for p in 1 64; do
            tn_run "${B}" ttgt-cpu ijl "1x${n}x${n}x${n}" "${p}"
        done
    done
    tn_run "${B}" batched-cpu ijl 1x4000x4000x4000 1
    # likwid runs in a subshell, so its modules do not replace those of the tn_bench runs that follow.
    if ! likwid_ceilings; then
        echo "ERROR: likwid-bench runs failed or were skipped (see above); the dgemm results stand" >&2
        TN_SKIPPED=$((TN_SKIPPED + 1))
    fi
}

# Bandwidth, cache bandwidth and FMA peak with likwid-bench, with the same thread placement as the kernels. Output:
# results/ceil-cpu-<partition>-<job>.csv, one row per repetition, value in MByte/s or MFlops/s as likwid-bench prints
# it (copy counts 16 B per element, no write-allocate read); the working set is in the column workgroups, e.g.
# "-w M0:2GB:16 -w M1:2GB:4" = 2 GB in each of two NUMA domains. Exit code 1 if a run failed or was skipped.
likwid_ceilings()
(
    local csv="results/ceil-cpu-${SLURM_JOB_PARTITION:-local}-${SLURM_JOB_ID:-dryrun}.csv" reps=5 failed=0
    local commit kernels per_domain=16 p kernel
    # likwid is not in the normal software stack; loaded as in the course script MPI_PDE_solver/node_speed.slurm, plus
    # the lua module: likwid-bench needs its liblua.so.5.3, and the likwid scripts (likwid-topology, likwid-perfctr)
    # name a Lua interpreter that does not exist on DelftBlue, so they are started with the module's lua
    # (probe job 1635176 and a login-node test, 8 December).
    # Called in an if, so errexit is off in here: every step is checked.
    if [ "${DRYRUN:-0}" != 1 ]; then
        module purge && module load 2026 cpu && module load compilers gcc/13.4.0 &&
            module use /projects/unsupported/spack2026-cpu/share/spack/lmod/linux-almalinux9-x86_64/gcc/13.4.0/ &&
            module load lua/5.3.6 && module load likwid ||
            { echo "ERROR: likwid not loadable (plan N8)" >&2; return 1; }
        module list 2>&1
        lua "$(command -v likwid-topology)" || { echo "ERROR: likwid-topology failed" >&2; return 1; }
        kernels=$(likwid-bench -a | awk '{ print $1 }')
        [ -n "${kernels}" ] || { echo "ERROR: likwid-bench -a lists no kernels" >&2; return 1; }
        echo "host,partition,job_id,git_commit,tool,kernel,threads,workgroups,rep,value,unit" > "${csv}"
    fi
    commit=$(tn_git_commit)
    # Physical cores in NUMA domain 0 (16 on compute-p2: 64 cores in 4 domains).
    if command -v lscpu > /dev/null; then
        per_domain=$(lscpu -p=CORE,NODE | awk -F, '!/^#/ && $2 == 0 { print $1 }' | sort -u | wc -l)
    fi
    echo "${per_domain} cores per NUMA domain"

    # Workgroups for p threads in the order of OMP_PROC_BIND=close: NUMA domain M0 first, then M1, ...
    # wg_domain SIZE P: SIZE per domain in use.  wg_thread KB P: KB kibibytes per thread.
    wg_domain()
    {
        local size="$1" p="$2" d=0 n out=""
        while [ "${p}" -gt 0 ]; do
            n=$((p < per_domain ? p : per_domain))
            out="${out} -w M${d}:${size}:${n}"
            p=$((p - n))
            d=$((d + 1))
        done
        echo "${out}"
    }
    wg_thread()
    {
        local kb="$1" p="$2" d=0 n out=""
        while [ "${p}" -gt 0 ]; do
            n=$((p < per_domain ? p : per_domain))
            out="${out} -w M${d}:$((kb * n))kB:${n}"
            p=$((p - n))
            d=$((d + 1))
        done
        echo "${out}"
    }

    # bench KERNEL THREADS WORKGROUPS...: reps runs; the log gets the full output, the CSV each MByte/s and MFlops/s.
    bench()
    {
        local kernel="$1" threads="$2" rep out
        shift 2
        if [ "${DRYRUN:-0}" = 1 ]; then
            echo "likwid-bench -t ${kernel} $*   (x ${reps})"
            return 0
        fi
        if ! grep -qx "${kernel}" <<< "${kernels}"; then
            echo "SKIPPED: likwid-bench has no kernel ${kernel} (see likwid-bench -a above)" >&2
            failed=$((failed + 1))
            return 0
        fi
        for rep in $(seq 1 "${reps}"); do
            echo "=== likwid-bench -t ${kernel} $*   (repetition ${rep})"
            if ! out=$(likwid-bench -t "${kernel}" "$@" 2>&1); then
                echo "${out}"
                echo "FAILED: likwid-bench -t ${kernel} $*" >&2
                failed=$((failed + 1))
                return 0
            fi
            echo "${out}"
            awk -v pre="$(hostname),${SLURM_JOB_PARTITION},${SLURM_JOB_ID},${commit},likwid-bench" \
                -v kt="${kernel},${threads}" -v wg="$*" -v rep="${rep}" \
                '/^(MByte|MFlops)\/s:/ { u = $1; sub(/:$/, "", u); print pre "," kt ",\"" wg "\"," rep "," $2 "," u }' \
                <<< "${out}" >> "${csv}"
        done
    }

    # Memory bandwidth: 2 GB per NUMA domain in use, far beyond the caches.
    for p in ${P_ALL}; do
        bench load_avx512 "${p}" $(wg_domain 2GB "${p}")
        bench copy_avx512 "${p}" $(wg_domain 2GB "${p}")
    done
    for p in 1 16 32 64; do
        bench copy_mem_avx512 "${p}" $(wg_domain 2GB "${p}") # non-temporal stores: copy_avx512 / this = WA test
        bench stream_avx512 "${p}" $(wg_domain 2GB "${p}")
        bench peakflops_avx512_fma "${p}" $(wg_thread 16 "${p}") # in L1: FMA peak; 1 vs 64 threads: clock drop
    done
    # The lecturer's slide-6 measurement, same kernel and workgroups as the course script.
    bench daxpy_avx_fma 1 -w S0:10kiB:1
    bench daxpy_avx_fma 1 -w S0:2GiB:1
    # Cache bandwidths, for the warm-cache points: L2 with 1 MB per thread on 1 and 64 threads; L3 (16 and 30 MB) on
    # one thread only. With all 16 cores of a domain, 16 or 30 MB is 1-1.9 MB per thread and stays in each core's
    # 2 MB L2, so an all-core L3 bandwidth cannot be separated this way.
    for kernel in copy_avx512 load_avx512; do
        for p in 1 64; do
            bench "${kernel}" "${p}" $(wg_thread 1024 "${p}")
        done
        bench "${kernel}" 1 $(wg_domain 16MB 1)
        bench "${kernel}" 1 $(wg_domain 30MB 1)
    done

    echo "=== likwid-bench: ${failed} runs failed or skipped; results in ${csv}"
    [ "${failed}" = 0 ]
)

# ---- e1-e7: sweeps ----

e1()
{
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
    local p
    TN_REPS=20
    for p in ${P_ALL}; do
        run_three ilj "$((244 * p))x2000x8x8" "${p}"    # 62.5 MB per thread, memory-bound
        run_three ilj "$((16 * p))x400x400x400" "${p}"  # 2.0e9 FLOP per thread, compute-bound
    done
}

e6()
{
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

# The builds the chosen experiments need, checked and verified once.
builds="${B}"
case " $* " in *" e1 "* | *" e2 "*) builds="${builds} ${B_UNPACKED}" ;; esac
case " $* " in *" e6 "*) builds="${builds} ${B_SCALARTR}" ;; esac
tn_preflight ${builds}

for exp in "$@"; do
    tn_init "${exp}"
    "${exp}"
    tn_finish
done
tn_exit_status
