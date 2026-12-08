#!/bin/bash
# Roofline ceilings of a compute-p2 node, measured with the same thread placement as the kernels (benchmark plan E0):
# memory bandwidth b(p), L2/L3 bandwidth, in-core FMA peak (and so the clock under load) with likwid-bench, and the
# dgemm rate P_dgemm(p) with tn_bench (ttgt-cpu ijl 1xNxNxN is one threaded OpenBLAS dgemm, M = N = K).
# Submit from the code/ folder, after the build job has built build-compute-p2 from the same commit:
#   slurm/submit.sh e0                    or by hand:  sbatch --job-name=tn-e0 slurm/ceilings_cpu.slurm
#   DRYRUN=1 bash slurm/ceilings_cpu.slurm    (laptop: print the commands, run nothing)
# Results: results/e0-compute-p2-<job>.csv (dgemm, tn_bench columns), results/ceil-cpu-compute-p2-<job>.csv (likwid:
# one row per repetition, value in MByte/s or MFlops/s as likwid-bench prints it; the working set is in the column
# workgroups, e.g. "-w M0:2GB:16 -w M1:2GB:4" = 2 GB in each of two NUMA domains) and the raw likwid output in the log.
# likwid-bench counts the bytes its kernel names (copy: 16 B per element, no write-allocate read).
#SBATCH --job-name=tn-e0
#SBATCH --partition=compute-p2
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=100G
#SBATCH --output=results/%x-%j.out

set -eo pipefail
[ -f CMakeLists.txt ] || { echo "Submit this job from the code/ folder." >&2; exit 1; }

if [ "${DRYRUN:-0}" != 1 ]; then
    source slurm/env-cpu.sh # OMP_PROC_BIND=close, OMP_PLACES=cores
fi
source slurm/sweep_lib.sh
tn_same_script slurm/ceilings_cpu.slurm
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}"
B="build-${SLURM_JOB_PARTITION:-compute-p2}"
P_ALL="1 2 4 8 16 24 32 40 48 56 64"

# ---- dgemm ceiling with tn_bench ----
tn_init e0
tn_preflight "${B}"
for p in ${P_ALL}; do
    tn_run "${B}" ttgt-cpu ijl 1x4000x4000x4000 "${p}"
done
for n in 2000 6000; do
    for p in 1 64; do
        tn_run "${B}" ttgt-cpu ijl "1x${n}x${n}x${n}" "${p}"
    done
done
# The single-threaded dgemm that batched-cpu calls.
tn_run "${B}" batched-cpu ijl 1x4000x4000x4000 1
DGEMM_FAILED="${TN_FAILED}"
tn_finish || true

# ---- likwid-bench ----
# likwid is not in the normal software stack; it is loaded as in the course script MPI_PDE_solver/node_speed.slurm.
LIKWID_CSV="results/ceil-cpu-${SLURM_JOB_PARTITION:-local}-${SLURM_JOB_ID:-dryrun}.csv"
REPS=5
if [ "${DRYRUN:-0}" != 1 ]; then
    module purge
    module load 2026 cpu
    module load compilers gcc/13.4.0
    module use /projects/unsupported/spack2026-cpu/share/spack/lmod/linux-almalinux9-x86_64/gcc/13.4.0/
    module load likwid || { echo "ERROR: likwid not loadable; the dgemm results above stand (plan N8)" >&2; exit 1; }
    module list 2>&1
    likwid-topology
    KERNELS=$(likwid-bench -a | awk '{ print $1 }')
    [ -n "${KERNELS}" ] || { echo "ERROR: likwid-bench -a lists no kernels" >&2; exit 1; }
    echo "host,partition,job_id,git_commit,tool,kernel,threads,workgroups,rep,value,unit" > "${LIKWID_CSV}"
fi
COMMIT=$(tn_git_commit)

# Physical cores in NUMA domain 0 (16 on compute-p2: 64 cores in 4 domains). 16 in a dry run without lscpu.
PER_DOMAIN=16
if command -v lscpu > /dev/null; then
    PER_DOMAIN=$(lscpu -p=CORE,NODE | awk -F, '!/^#/ && $2 == 0 { print $1 }' | sort -u | wc -l)
fi
echo "${PER_DOMAIN} cores per NUMA domain"

# Workgroups for p threads in the order of OMP_PROC_BIND=close: NUMA domain M0 first, then M1, ...
# wg_domain SIZE P: SIZE per domain in use.  wg_thread KB P: KB kibibytes per thread.
wg_domain()
{
    local size="$1" p="$2" d=0 n out=""
    while [ "${p}" -gt 0 ]; do
        n=$((p < PER_DOMAIN ? p : PER_DOMAIN))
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
        n=$((p < PER_DOMAIN ? p : PER_DOMAIN))
        out="${out} -w M${d}:$((kb * n))kB:${n}"
        p=$((p - n))
        d=$((d + 1))
    done
    echo "${out}"
}

# bench KERNEL THREADS WORKGROUPS...: REPS runs; the log gets the full output, the CSV each MByte/s and MFlops/s value.
LIKWID_FAILED=0
bench()
{
    local kernel="$1" threads="$2" rep out
    shift 2
    if [ "${DRYRUN:-0}" = 1 ]; then
        echo "likwid-bench -t ${kernel} $*   (x ${REPS})"
        return 0
    fi
    if ! grep -qx "${kernel}" <<< "${KERNELS}"; then
        echo "SKIPPED: likwid-bench has no kernel ${kernel} (see likwid-bench -a above)" >&2
        LIKWID_FAILED=$((LIKWID_FAILED + 1))
        return 0
    fi
    for rep in $(seq 1 "${REPS}"); do
        echo "=== likwid-bench -t ${kernel} $*   (repetition ${rep})"
        if ! out=$(likwid-bench -t "${kernel}" "$@" 2>&1); then
            echo "${out}"
            echo "FAILED: likwid-bench -t ${kernel} $*" >&2
            LIKWID_FAILED=$((LIKWID_FAILED + 1))
            return 0
        fi
        echo "${out}"
        awk -v pre="$(hostname),${SLURM_JOB_PARTITION},${SLURM_JOB_ID},${COMMIT},likwid-bench,${kernel},${threads}" \
            -v wg="$*" -v rep="${rep}" \
            '/^(MByte|MFlops)\/s:/ { unit = $1; sub(/:$/, "", unit); print pre ",\"" wg "\"," rep "," $2 "," unit }' \
            <<< "${out}" >> "${LIKWID_CSV}"
    done
}

# Memory bandwidth: 2 GB per NUMA domain in use, far beyond the caches.
for p in ${P_ALL}; do
    bench load_avx512 "${p}" $(wg_domain 2GB "${p}")
    bench copy_avx512 "${p}" $(wg_domain 2GB "${p}")
done
for p in 1 16 32 64; do
    bench copy_mem_avx512 "${p}" $(wg_domain 2GB "${p}") # non-temporal stores: copy_avx512 / this = write-allocate test
    bench stream_avx512 "${p}" $(wg_domain 2GB "${p}")
    bench peakflops_avx512_fma "${p}" $(wg_thread 16 "${p}") # in L1: FMA peak; 1 vs 64 threads gives the clock drop
done
# The lecturer's slide-6 measurement, same kernel and workgroups as the course script.
bench daxpy_avx_fma 1 -w S0:10kiB:1
bench daxpy_avx_fma 1 -w S0:2GiB:1
# Cache bandwidths, for the warm-cache points: L2 with 1 MB per thread on 1 and 64 threads; L3 (16 and 30 MB) on one
# thread only. With all 16 cores of a domain, 16 or 30 MB is 1-1.9 MB per thread and stays in each core's 2 MB L2,
# so an all-core L3 bandwidth cannot be separated this way.
for kernel in copy_avx512 load_avx512; do
    for p in 1 64; do
        bench "${kernel}" "${p}" $(wg_thread 1024 "${p}")
    done
    bench "${kernel}" 1 $(wg_domain 16MB 1)
    bench "${kernel}" 1 $(wg_domain 30MB 1)
done

echo "=== dgemm: ${DGEMM_FAILED} failed calls; likwid-bench: ${LIKWID_FAILED} failed or skipped; results in" \
    "${TN_CSV} and ${LIKWID_CSV}"
[ "${DGEMM_FAILED}" = 0 ] && [ "${LIKWID_FAILED}" = 0 ]
