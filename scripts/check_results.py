"""Validity checks of the CPU results before any plot (benchmark plan, rule 8).

    python scripts/check_results.py                 newest job of every experiment e0-e8 found in results/
    python scripts/check_results.py e1 e3           only these
    python scripts/check_results.py --job e1=1635708

Per experiment: one known, clean commit; partition and CPU model; OpenBLAS core SapphireRapids with OpenMP threading;
places=cores and the planned binding; one busy time per thread (except baseline and ttgt-cpu ijl); the exact variant
string of each build; flops = 2 ni nj nk nl; the planned warm-up; at least the planned repetitions; every planned
point present (and none unplanned). Flagged, not errors: spread (max - min) / median above 10%, more repetitions than
planned (pooled into the median), several hosts. The expected grids mirror slurm/sweep_cpu.slurm; change both together.
Exit code 1 if any check fails (flags alone do not fail).
"""

from collections import Counter

import pandas as pd

import tnplot

CPU_MODEL = "Xeon(R) Gold 6448Y"
LIBRARY = "core SapphireRapids; threading OpenMP"
SPREAD_FLAG = 0.10

# Grids of slurm/sweep_cpu.slurm.
BACKENDS = ["batched-cpu", "ttgt-cpu", "direct-cpu"]
ALL_FOUR = BACKENDS + ["direct-cpu unpacked"]
P_ALL = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
RANKS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
CUBIC = [56, 64, 72, 96, 120, 128, 136, 192, 248, 256, 264, 384, 504, 512, 520, 768, 1016, 1024, 1032]
S_COMPUTE = "800x800x800x800"
S_MEMORY = "15625x2000x8x8"
SUBMIT = "bash slurm/submit.sh {exp}   (after the build job; see README)"


def rank_dims(r):
    return f"{(125000 + r // 2) // r}x2000x{r}x{r}"


def cube(n):
    return f"{n}x{n}x{n}x{n}"


def expected(exp):
    """(series, spec, dims, threads, bind, serial_init) -> [planned repetitions, warm-up runs per call].

    A point planned twice (e4: S_MEMORY ilj p = 32 close appears in both loops) gets the sum of the repetitions.
    """
    plan = {}

    def add(series_list, spec, dims, p, reps=10, bind="close", serial=0, warmup=2):
        for s in series_list:
            entry = plan.setdefault((s, spec, dims, p, bind, serial), [0, warmup])
            entry[0] += reps

    if exp == "e0":
        for p in P_ALL:
            add(["ttgt-cpu"], "ijl", "1x4000x4000x4000", p)
        for n in (2000, 6000):
            for p in (1, 64):
                add(["ttgt-cpu"], "ijl", f"1x{n}x{n}x{n}", p)
        add(["batched-cpu"], "ijl", "1x4000x4000x4000", 1)
    elif exp == "e1":
        for r in RANKS:
            for spec in ("ilj", "ijl"):
                for p in (1, 16, 32, 64):
                    add(ALL_FOUR, spec, rank_dims(r), p)
    elif exp == "e2":
        for n in CUBIC:
            for spec in ("ilj", "ijl"):
                add(ALL_FOUR, spec, cube(n), 64)
                if n <= 520:
                    add(ALL_FOUR, spec, cube(n), 1)
        for n in (56, 64, 72, 96, 120, 128, 136):
            for spec in ("ilj", "ijl"):
                add(["baseline"], spec, cube(n), 1, reps=5, warmup=1)
        for spec in ("ilj", "ijl"):
            add(["baseline"], spec, cube(256), 1, reps=3, warmup=1)
    elif exp == "e3":
        for p in P_ALL:
            add(BACKENDS, "ilj", S_COMPUTE, p, reps=5 if p <= 2 else 10, warmup=1 if p <= 2 else 2)
            add(BACKENDS, "ilj", S_MEMORY, p)
    elif exp == "e4":
        for dims in (S_MEMORY, cube(520)):
            for spec in ("ilj", "ijl"):
                if dims == cube(520) and spec == "ijl":
                    continue
                for p in (64, 32):
                    add(BACKENDS, spec, dims, p)
                    add(BACKENDS, spec, dims, p, serial=1)
        for p in (8, 16, 32):
            add(BACKENDS, "ilj", S_MEMORY, p, bind="close")
            add(BACKENDS, "ilj", S_MEMORY, p, bind="spread")
    elif exp == "e5":
        for p in P_ALL:
            add(BACKENDS, "ilj", f"{244 * p}x2000x8x8", p, reps=20)
            add(BACKENDS, "ilj", f"{16 * p}x400x400x400", p, reps=20)
    elif exp == "e6":
        for r in RANKS:
            for p in (1, 64):
                add(["ttgt-cpu", "ttgt-cpu scalar"], "ilj", rank_dims(r), p)
        for n in (248, 256, 264, 504, 512, 520, 1016, 1024, 1032):
            add(["ttgt-cpu", "ttgt-cpu scalar"], "ilj", cube(n), 64)
    elif exp == "e7":
        for p in (1, 64):
            for dims in ("1x512x262144x16", "1x262144x512x512", "16x512x512x512"):
                add(BACKENDS, "ijl", dims, p)
    elif exp == "e8":
        for p in (1, 64):
            for reps in (2, 6, 10):
                add(BACKENDS, "ilj", S_MEMORY, p, reps=reps, warmup=1)
    return plan


EXPERIMENTS = ["e0", "e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8"]


def expected_variant(series, spec):
    """The CSV variant string each build must report (rule 2); '' for backends with a single code path."""
    if series == "direct-cpu":
        return "avx512 6x16 packed"
    if series == "direct-cpu unpacked":
        return "avx512 6x16 unpacked"
    if series == "ttgt-cpu scalar":
        return "transpose scalar"
    if series == "ttgt-cpu" and spec == "ilj":
        return "transpose avx512-8x8"
    return ""  # batched-cpu, baseline, ttgt-cpu ijl (one dgemm, no transpose)


def busy_expected(backend, spec):
    """thread_busy_s is empty only for the baseline and for ttgt-cpu ijl (OpenBLAS times no threads of its own)."""
    return not (backend == "baseline" or (backend == "ttgt-cpu" and spec == "ijl"))


def check(exp, jobs):
    """Prints the checks of one experiment; returns (errors, flags)."""
    df = tnplot.load(exp, jobs)
    errors, flags = [], []
    print(f"=== {exp}: {df.attrs['source']}, {len(df)} rows, hosts {', '.join(df['host'].unique())}")

    c = df["git_commit"].astype(str).unique()
    if len(c) != 1:
        errors.append(f"several commits: {', '.join(c)}")
    if any(x == "unknown" or x.endswith("-dirty") for x in c):
        errors.append(f"commit unknown or dirty: {', '.join(c)}")
    if set(df["partition"]) != {tnplot.PARTITION}:
        errors.append(f"partition {set(df['partition'])}")
    if not df["device"].astype(str).str.contains(CPU_MODEL, regex=False).all():
        errors.append(f"CPU model other than {CPU_MODEL}: {set(df['device'])}")
    if df["host"].nunique() > 1:
        flags.append(f"{df['host'].nunique()} hosts in one experiment")
    bad = ~df["library"].astype(str).str.contains(LIBRARY, regex=False)
    if bad.any():
        errors.append(f"{bad.sum()} rows without '{LIBRARY}' in library")
    if set(df["places"]) != {"cores"}:
        errors.append(f"places {set(df['places'])}")

    n_busy = df["thread_busy_s"].map(lambda s: 0 if pd.isna(s) or s == "" else len(str(s).split(";")))
    want_busy = pd.Series([busy_expected(b, sp) for b, sp in zip(df["backend"], df["spec"])], index=df.index)
    bad = (n_busy != df["threads"]) & want_busy
    if bad.any():
        errors.append(f"{bad.sum()} rows whose thread_busy_s has not 'threads' entries (fewer threads than asked?)")

    variant = df["variant"].fillna("").astype(str)
    want_var = [expected_variant(sr, sp) for sr, sp in zip(df["series"], df["spec"])]
    bad = variant != want_var
    if bad.any():
        errors.append(f"{bad.sum()} rows with an unexpected variant: "
                      f"{sorted(set(zip(df.loc[bad, 'backend'], variant[bad])))}")
    flops = [2 * a * b * c * d for a, b, c, d in zip(df["ni"], df["nj"], df["nk"], df["nl"])]
    bad = df["flops"] != flops
    if bad.any():
        errors.append(f"{bad.sum()} rows whose flops is not 2 ni nj nk nl")

    plan = expected(exp)
    keys = ["series", "spec", "dims", "threads", "bind", "serial_init"]
    got = Counter(map(tuple, df[keys].itertuples(index=False, name=None)))
    warm = df.groupby(keys)["warmup"].agg(lambda w: set(w)).to_dict()
    missing = [k for k in plan if k not in got]
    short = [(k, got[k], plan[k][0]) for k in plan if k in got and got[k] < plan[k][0]]
    extra = [k for k in got if k not in plan]
    for k in missing:
        errors.append(f"missing point {fmt(k)}")
    for k, n, want in short:
        errors.append(f"{fmt(k)}: {n} repetitions, planned {want}")
    for k in extra:
        errors.append(f"unplanned point or wrong build variant: {fmt(k)}")
    for k in plan:
        if k in got and got[k] > plan[k][0]:
            flags.append(f"{fmt(k)}: {got[k]} repetitions, planned {plan[k][0]} (a call ran twice? all are pooled)")
        if k in warm and warm[k] != {plan[k][1]}:
            errors.append(f"{fmt(k)}: warm-up {sorted(warm[k])}, planned {plan[k][1]}")
    if missing or short:
        errors.append(f"rerun with: {SUBMIT.format(exp=exp)}")

    s = tnplot.summarise(df, keys)
    for _, row in s[s["spread"] > SPREAD_FLAG].iterrows():
        flags.append(f"spread {row['spread']:.0%} at {fmt(tuple(row[k] for k in keys))}")

    for e in errors:
        print("  ERROR", e)
    for f in flags:
        print("  flag ", f)
    print(f"  {len(plan)} planned points, {len(got)} found; {len(errors)} errors, {len(flags)} flags")
    return errors, flags


def fmt(k):
    series, spec, dims, p, bind, serial = k
    extra = (f" bind={bind}" if bind != "close" else "") + (" serial-init" if serial else "")
    return f"{series} {spec} {dims} p={p}{extra}"


def check_ceilings(jobs):
    """The likwid-bench part of e0: one clean commit, every planned configuration with 5 repetitions per unit."""
    all_units = pd.read_csv(tnplot.csv_path("ceil-cpu", tnplot.ceil_job(jobs)))
    print(f"=== ceil-cpu: job {','.join(map(str, all_units['job_id'].unique()))}")
    errors = []
    c = all_units["git_commit"].astype(str).unique()
    if len(c) != 1 or any(x == "unknown" or x.endswith("-dirty") for x in c):
        errors.append(f"commit(s) {', '.join(c)}: want one clean commit")
    if set(all_units["partition"]) != {tnplot.PARTITION}:
        errors.append(f"partition {set(all_units['partition'])}")
    counts = all_units.groupby(["kernel", "threads", "workgroups", "unit"]).size()
    errors += [f"{k}: {n} repetitions, planned 5" for k, n in counts.items() if n != 5]
    d = all_units[all_units["unit"] == "MByte/s"]
    if len(d) * 2 != len(all_units):
        errors.append("MByte/s and MFlops/s rows do not pair up (likwid output parsed incompletely?)")
    want = {"load_avx512": 11 + 4, "copy_avx512": 11 + 4, "copy_mem_avx512": 4, "stream_avx512": 4,
            "peakflops_avx512_fma": 4, "daxpy_avx_fma": 2}
    have = d.groupby("kernel")["workgroups"].nunique().to_dict()
    for k, n in want.items():
        if have.get(k, 0) != n:
            errors.append(f"{k}: {have.get(k, 0)} configurations, planned {n}")
    for e in errors:
        print("  ERROR", e)
    print(f"  {d.groupby(['kernel', 'threads', 'workgroups']).ngroups} configurations; {len(errors)} errors")
    return errors


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0],
                             lambda ap: ap.add_argument("experiments", nargs="*", help="e0..e8 (default: all found)"))
    exps = args.experiments or [e for e in EXPERIMENTS if list(tnplot.RESULTS.glob(f"{e}-{tnplot.PARTITION}-*.csv"))]
    if not exps:
        raise SystemExit(f"no results/e*-{tnplot.PARTITION}-<job>.csv found: nothing to check")
    n_err = 0
    for exp in exps:
        if exp not in EXPERIMENTS:
            raise SystemExit(f"unknown experiment {exp}")
        n_err += len(check(exp, args.jobs)[0])
        if exp == "e0":
            n_err += len(check_ceilings(args.jobs))
    print(f"=== {n_err} errors in total")
    raise SystemExit(1 if n_err else 0)


if __name__ == "__main__":
    main()
