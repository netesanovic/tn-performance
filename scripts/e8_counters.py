"""Experiment e8: per-run counts from the likwid-perfctr output (group MEM_DP), by the difference method.

    python scripts/e8_counters.py                  newest results/e8-perfctr-compute-p2-<job>/
    python scripts/e8_counters.py --job e8=1654468

likwid-perfctr counts the whole tn_bench process (allocation, initialisation, warm-up, the timed runs), so each point
ran with --reps 2, 6 and 10. The least-squares slope of a count against reps is the count per timed run; the third
point checks that the counts are linear in reps. Prints, per backend and thread count: FLOPs per run (likwid's
MEM_DP weights: 2, 1, 4, 8 per 128-bit, scalar, 256-bit, 512-bit FP_ARITH count), compared with the CSV's
2 ni nj nk nl; the 512-bit share; DRAM bytes per run (CAS_COUNT x 64 B; 0 if the memory-controller counters are not
readable, as in job 1654468: printed n/a); instructions; clock while unhalted in the timed runs (slopes of the CORE
and REF cycle counts against reps, x the nominal 2.1 GHz at which REF counts, an assumption); and the number of
threads with 512-bit FP work.
"""

import re

import numpy as np
import pandas as pd

import tnplot

NOMINAL_GHZ = 2.1  # Xeon Gold 6448Y base clock; CPU_CLK_UNHALTED_REF counts at this rate
FP_WEIGHTS = {"PMC0": 2, "PMC1": 1, "PMC2": 4, "PMC3": 8}  # 128-bit, scalar, 256-bit, 512-bit packed double
NAME = re.compile(r"\d+-(?P<backend>.+)-(?P<spec>ilj|ijl)-p(?P<p>\d+)-reps(?P<reps>\d+)\.txt$")


def read_perfctr(path):
    """Sum over threads of every counter (the 'Raw STAT' table), and the per-thread 512-bit counts."""
    sums, per_thread = {}, None
    table = None
    for line in path.read_text().splitlines():
        cells = line.split(",")
        if cells[0] == "TABLE":
            table = cells[1]
            continue
        if table == "Group 1 Raw STAT" and cells[0].endswith(" STAT"):
            event = cells[0][:-5]
            value = 0.0 if cells[2] in ("", "-") else float(cells[2])
            # CAS_COUNT_RD appears once per memory channel (MBOX0..): sum them.
            key = event if event.startswith("CAS_COUNT") else cells[1]
            sums[key] = sums.get(key, 0.0) + value
        elif table == "Group 1 Raw" and cells[0] == "FP_ARITH_INST_RETIRED_512B_PACKED_DOUBLE":
            per_thread = [float(x) for x in cells[2:] if x not in ("", "-")]
    if not sums:
        raise SystemExit(f"{path}: no 'Group 1 Raw STAT' table (not a likwid-perfctr -O file?)")
    return sums, per_thread


def slope(reps, values):
    """Least-squares slope and intercept of values against reps, and the largest residual."""
    a, b = np.polyfit(np.asarray(reps, float), np.asarray(values, float), 1)
    resid = np.max(np.abs(np.asarray(values) - (a * np.asarray(reps) + b)))
    return a, b, resid


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    csv = tnplot.csv_path("e8", args.jobs.get("e8"))
    job = csv.stem.rsplit("-", 1)[1]
    folder = tnplot.RESULTS / f"e8-perfctr-{tnplot.PARTITION}-{job}"
    if not folder.is_dir():
        raise SystemExit(f"no folder {folder.relative_to(tnplot.CODE)} (copy it from DelftBlue)")
    e8 = tnplot.load("e8", {"e8": job})
    flops_csv = e8.groupby(["backend", "threads"])["flops"].first()

    rows = []
    for path in sorted(folder.glob("*.txt")):
        m = NAME.match(path.name)
        if not m:
            continue
        sums, per_thread = read_perfctr(path)
        rows.append({
            "backend": m["backend"], "p": int(m["p"]), "reps": int(m["reps"]),
            "flops": sum(w * sums[c] for c, w in FP_WEIGHTS.items()),
            "flops512": FP_WEIGHTS["PMC3"] * sums["PMC3"],
            "bytes": 64 * (sums.get("CAS_COUNT_RD", 0) + sums.get("CAS_COUNT_WR", 0)),
            "instr": sums["FIXC0"], "core": sums["FIXC1"], "ref": sums["FIXC2"],
            "threads512": sum(x > 0 for x in per_thread or []),
        })
    d = pd.DataFrame(rows)
    print(f"{e8.attrs['source']}: {len(d)} likwid-perfctr files in {folder.relative_to(tnplot.CODE)}")
    readable = d["bytes"].sum() > 0
    print(f"{'backend':12s} {'p':>3s} {'FLOP/run':>10s} {'/ CSV':>6s} {'512-bit':>7s} {'icpt/run':>9s} "
          f"{'resid':>7s} {'DRAM B/run':>10s} {'instr/run':>10s} {'GHz':>5s} {'thr512':>6s}")
    for (backend, p), g in d.groupby(["backend", "p"], sort=False):
        g = g.sort_values("reps")
        f, f0, res = slope(g["reps"], g["flops"])
        f512 = slope(g["reps"], g["flops512"])[0]
        q = slope(g["reps"], g["bytes"])[0]
        ins = slope(g["reps"], g["instr"])[0]
        ghz = NOMINAL_GHZ * slope(g["reps"], g["core"])[0] / slope(g["reps"], g["ref"])[0]
        ref = flops_csv.get((backend, p), np.nan)
        dram = f"{q:10.4g}" if readable else f"{'n/a':>10s}"
        print(f"{backend:12s} {p:3d} {f:10.4g} {f / ref:6.3f} {f512 / f:7.1%} {f0 / f:9.2f} "
              f"{res:7.1g} {dram} {ins:10.4g} {ghz:5.2f} {min(g['threads512'])}/{p}")
    print("icpt/run: intercept in units of one run (the warm-up run plus initialisation); "
          "resid: largest residual, FLOPs")


if __name__ == "__main__":
    main()
