# Shell functions shared by the benchmark jobs (sweep_cpu.slurm, sweep_gpu.slurm). Source it from code/, after the
# module environment:
#   source slurm/sweep_lib.sh
#   tn_preflight build-compute-p2 build-compute-p2-unpacked      checks, machine log, --verify of every build (once)
#   tn_init e1                                                    start an experiment: its CSV, default settings
#   tn_run build-compute-p2 direct-cpu ilj 15625x2000x8x8 64      one tn_bench call, appended to ${TN_CSV}
#   tn_finish                                                     summary of the experiment
#   tn_exit_status                                                last command of a job: 1 if any call failed
#
# DRYRUN=1 prints the tn_bench commands instead of running them, and tn_finish prints the number of calls and the
# floating-point work, so a grid can be checked on the laptop:  DRYRUN=1 bash slurm/sweep_cpu.slurm e1
#
# Settings read by tn_run (set them before the calls; the defaults are the plan's):
#   TN_CSV      output file (set by tn_init)
#   TN_WARMUP   untimed repetitions (2)       TN_REPS   timed repetitions (10)
#   TN_BIND     OMP_PROC_BIND for the call (close)
#   TN_WRAP     array: a command that runs tn_bench, e.g. likwid-perfctr and its options (e8); empty by default

TN_FAILED_TOTAL=0 # failed calls over all experiments of the job

# tn_init EXP: names the experiment's CSV results/<exp>-<partition>-<jobid>.csv, resets the settings and counters.
tn_init()
{
    local partition="${SLURM_JOB_PARTITION:-local}" job="${SLURM_JOB_ID:-dryrun}"
    TN_EXP="$1"
    TN_CALLS=0
    TN_FAILED=0  # failed tn_bench calls
    TN_SKIPPED=0 # other parts that failed or were skipped (likwid in e0, g1 without its verify case)
    TN_WORK=0    # sum of flops x (warmup + reps), in GFLOP
    TN_CSV="results/${TN_EXP}-${partition}-${job}.csv"
    TN_WARMUP=2
    TN_REPS=10
    TN_BIND=close
    TN_WRAP=()
    mkdir -p results
    echo "=== experiment ${TN_EXP}: results in ${TN_CSV} ($(date '+%F %T'))"
}

# The commit as CMake records it in tn_bench (CMakeLists.txt: git describe --always --dirty --abbrev=10).
tn_git_commit()
{
    git describe --always --dirty --abbrev=10 2> /dev/null || echo unknown
}

# tn_preflight BUILD...: refuses to measure unless the clone is clean and every build was made from this commit,
# logs the machine, and runs --verify of every build (no number counts unless its build passes --verify).
tn_preflight()
{
    local build commit built
    [ -f CMakeLists.txt ] || { echo "Submit this job from the code/ folder." >&2; exit 1; }
    if [ "${DRYRUN:-0}" = 1 ]; then
        echo "DRYRUN: no checks, no --verify"
        return 0
    fi

    # Rule 1 of the plan: a clean git clone, so that every CSV row carries a real commit.
    if ! git rev-parse --git-dir > /dev/null 2>&1; then
        echo "ERROR: not a git clone; clone the code repository on DelftBlue (git_commit would be 'unknown')" >&2
        exit 1
    fi
    # results/ is left out: committing a log or CSV moves HEAD but changes no code.
    if [ -n "$(git status --porcelain --untracked-files=no -- . ':(exclude)results')" ]; then
        echo "ERROR: tracked files differ from the commit; commit, push and git pull first:" >&2
        git status --short --untracked-files=no -- . ':(exclude)results' >&2
        exit 1
    fi
    commit=$(tn_git_commit)
    echo "clone at ${commit}"

    for build in "$@"; do
        if [ ! -x "${build}/tn_bench" ]; then
            echo "ERROR: ${build}/tn_bench missing; run the build job first (slurm/build_verify_*.slurm)" >&2
            exit 1
        fi
        # The CSV records the commit of the binary. It must be a clean commit whose code (all but results/) equals
        # the clone's, so the scripts that run are those the binary was built with.
        built=$("${build}/tn_bench" --info | sed -n 's/^git commit: *//p')
        if [ "${built}" = unknown ] || [ "${built%-dirty}" != "${built}" ] ||
            ! git diff --quiet "${built}" HEAD -- . ':(exclude)results' 2> /dev/null; then
            echo "ERROR: ${build} was built from '${built}', which is not the code of the clone (${commit});" \
                "rebuild it" >&2
            exit 1
        fi
        echo "${build}: built from ${built}"
    done

    echo "node $(hostname), partition ${SLURM_JOB_PARTITION:-?}, job ${SLURM_JOB_ID:-?}"
    module list 2>&1
    lscpu
    lscpu -C 2> /dev/null || true
    numactl -H 2> /dev/null || true
    if command -v nvidia-smi > /dev/null; then
        nvidia-smi
        nvidia-smi -L
    fi

    TN_VERIFY_LOG=$(mktemp)
    for build in "$@"; do
        echo "=== ${build}: --info and --verify (OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset})"
        "${build}/tn_bench" --info
        if ! "${build}/tn_bench" --verify | tee -a "${TN_VERIFY_LOG}"; then
            echo "ERROR: --verify failed for ${build}; no measurement" >&2
            exit 1
        fi
    done
}

# tn_verified DIMS: true if a --verify of tn_preflight checked a case with these extents (always true in a dry run).
tn_verified()
{
    [ "${DRYRUN:-0}" = 1 ] || grep -q " $1 " "${TN_VERIFY_LOG}"
}

# tn_same_script SCRIPT: SLURM runs a copy of the job script made at submission, but sweep_lib.sh and the build come
# from the clone. Refuse to run if the clone's script has changed since, so the log shows the grid that ran.
tn_same_script()
{
    if [ "${DRYRUN:-0}" != 1 ] && ! cmp -s "$0" "$1"; then
        echo "ERROR: $1 changed after this job was submitted; submit it again" >&2
        exit 1
    fi
}

# tn_run BUILD BACKEND SPEC DIMS THREADS [more tn_bench options]: one call, appended to ${TN_CSV}. A failed call is
# logged and counted, and the sweep goes on; check_results.py lists the missing points.
tn_run()
{
    local build="$1" backend="$2" spec="$3" dims="$4" threads="$5"
    shift 5
    local cmd=("${build}/tn_bench" --backend "${backend}" --spec "${spec}" --dims "${dims}"
        --warmup "${TN_WARMUP}" --reps "${TN_REPS}" --csv "${TN_CSV}" "$@")
    TN_CALLS=$((TN_CALLS + 1))
    # flops = 2 ni nj nk nl, in GFLOP, times the number of repetitions (awk: the product overflows no integer).
    TN_WORK=$(echo "${dims}" | awk -F x -v w="${TN_WORK}" -v n=$((TN_WARMUP + TN_REPS)) \
        '{ printf "%.6f", w + 2e-9 * $1 * $2 * $3 * $4 * n }')
    if [ "${DRYRUN:-0}" = 1 ]; then
        echo "OMP_NUM_THREADS=${threads} OMP_PROC_BIND=${TN_BIND} ${TN_WRAP[*]}${TN_WRAP[*]:+ }${cmd[*]}"
        return 0
    fi
    local status=0
    OMP_NUM_THREADS="${threads}" OMP_PROC_BIND="${TN_BIND}" "${TN_WRAP[@]}" "${cmd[@]}" || status=$?
    if [ "${status}" != 0 ]; then
        TN_FAILED=$((TN_FAILED + 1))
        echo "FAILED (exit code ${status}): OMP_NUM_THREADS=${threads} OMP_PROC_BIND=${TN_BIND}" \
            "${TN_WRAP[*]}${TN_WRAP[*]:+ }${cmd[*]}" >&2
    fi
}

# rank_ni R: ni = round(125000 / R), so that A + B = 16 ni nj R bytes is 4.0 GB at nj = 2000 for every rank
# (benchmark plan, E1 and decision D3).
rank_ni()
{
    echo $(((125000 + $1 / 2) / $1))
}

tn_finish()
{
    echo "=== ${TN_EXP}: ${TN_CALLS} tn_bench calls, ${TN_FAILED} failed, ${TN_SKIPPED} other parts failed or" \
        "skipped; $(printf '%.0f' "${TN_WORK}") GFLOP (warm-up included); ${TN_CSV} ($(date '+%F %T'))"
    TN_FAILED_TOTAL=$((TN_FAILED_TOTAL + TN_FAILED + TN_SKIPPED))
}

# Last command of a job: exit code 1 if any call or part of any experiment failed.
tn_exit_status()
{
    echo "=== job done: ${TN_FAILED_TOTAL} failed calls or parts in total"
    [ "${TN_FAILED_TOTAL}" = 0 ]
}
