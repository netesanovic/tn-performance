#!/bin/bash
# Machine facts the benchmark design depends on (benchmark plan J0). Changes nothing, measures nothing.
# Submit from the code/ folder, once per partition:
#   sbatch slurm/probe.slurm                                                  (compute-p2)
#   sbatch --partition=gpu-a100 --gpus-per-task=1 slurm/probe.slurm           (DelftBlue A100)
#   sbatch --partition=h100 --account=ihpc --gres=gpu:h100:1 slurm/probe.slurm     (Helma H100)
# Reports: cache sizes (lscpu -C); how the OS numbers cores over NUMA domains (does OMP_PROC_BIND=close fill domain 0
# first?); whether likwid loads, its kernel names and counter access; on GPU nodes the GPU, nsys and ncu, and counter
# access for ncu.
#SBATCH --job-name=tn-probe
#SBATCH --partition=compute-p2
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=2G
#SBATCH --output=results/%x-%j.out

[ -f CMakeLists.txt ] || { echo "Submit this job from the code/ folder." >&2; exit 1; }
section() { echo; echo "=== $*"; }

section "node $(hostname), partition ${SLURM_JOB_PARTITION}, job ${SLURM_JOB_ID}"
lscpu
section "caches (lscpu -C)"
lscpu -C
section "NUMA (numactl -H)"
numactl -H
section "core numbering: CPU,CORE,SOCKET,NODE (close binding fills domain 0 first if cores 0-15 are in node 0)"
lscpu -p=CPU,CORE,SOCKET,NODE | grep -v '^#' | awk -F, '{ cores[$4] = cores[$4] " " $2 } END { for (n in cores) print "node " n ":" cores[n] }'

section "likwid, loaded as in the course script MPI_PDE_solver/node_speed.slurm"
if [ "${TN_SKIP_ENV:-0}" = 1 ] || [ "${SLURM_JOB_PARTITION:-}" = "h100" ] || [ "${SLURM_JOB_PARTITION:-}" = "h200" ]; then
    echo "Skipping DelftBlue likwid module setup on partition ${SLURM_JOB_PARTITION:-unknown}"
else
    (
        module purge
        module load 2026 cpu
        module load compilers gcc/13.4.0
        module use /projects/unsupported/spack2026-cpu/share/spack/lmod/linux-almalinux9-x86_64/gcc/13.4.0/
        # The lua module: likwid-bench needs its liblua.so.5.3, and the likwid scripts name a Lua interpreter that does not
        # exist on DelftBlue, so they are started with the module's lua (job 1635176 and a login-node test, 8 December).
        if module load lua/5.3.6 && module load likwid; then
            # The script's path from PATH only (type -P): `command -v likwid-perfctr` names the shell function below once it
            # exists, and lua then gets the bare name (job 1649959).
            perfctr_script=$(type -P likwid-perfctr) || perfctr_script=""
            likwid-perfctr() { lua "${perfctr_script}" "$@"; }
            lua "$(command -v likwid-topology)"
            section "likwid-bench kernels (likwid-bench -a)"
            likwid-bench -a
            section "hardware counter access (likwid-perfctr)"
            if [ -z "${perfctr_script}" ]; then
                echo "RESULT: likwid-perfctr not on PATH after module load likwid; counter access not tested"
            else
                likwid-perfctr -a
                # A core of this job's own (core 0 may belong to another job on a shared node).
                cpu=$(awk '/^Cpus_allowed_list/ { split($2, a, /[-,]/); print a[1] }' /proc/self/status)
                # Any failure (no access, group missing, counters in use by another job) ends in the last line; the
                # messages above it tell which.
                if likwid-perfctr -C "${cpu}" -g MEM_DP sleep 1; then
                    echo "RESULT: counters readable on core ${cpu} (group MEM_DP)"
                elif likwid-perfctr -C "${cpu}" -g MEM sleep 1; then
                    echo "RESULT: counters readable on core ${cpu} (group MEM)"
                else
                    echo "RESULT: likwid-perfctr failed on core ${cpu}; E8 is probably not possible (check the message above)"
                fi
            fi
        else
            echo "RESULT: likwid not loadable; E0 needs the fallback stream_cpu (benchmark plan N8)"
        fi
    )
fi

if command -v nvidia-smi > /dev/null || [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    section "GPU"
    source slurm/env-gpu.sh
    module list 2>&1 || true
    nvidia-smi
    nvidia-smi -q | grep -E 'Product Name|MIG Mode|Current  *:|Max Clocks|SM  *:|Memory  *:' || true
    section "profilers"
    nsys --version || echo "nsys not found"
    ncu --version || echo "ncu not found"
    BUILD="build-${SLURM_JOB_PARTITION}"
    if [ -x "${BUILD}/tn_bench" ] && command -v ncu > /dev/null; then
        # ERR_NVGPUCTRPERM in this output means no counter access for ncu (G3 not possible).
        ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum "${BUILD}/tn_bench" --backend batched-gpu \
            --spec ilj --dims 64x64x64x64 --warmup 1 --reps 1 2>&1 | tail -n 30
    else
        echo "no ${BUILD}/tn_bench yet: ncu counter access not tested"
    fi
fi