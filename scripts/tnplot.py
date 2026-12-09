"""Shared helpers for the analysis and plot scripts: load the result CSVs, summarise repetitions, ceilings, style.

Only reads results/*.csv (never edits them). By default each experiment uses its newest job on the partition, and
the likwid ceilings (ceil-cpu) the same job as e0; scripts accept --job EXP=JOBID to pick another one, e.g.
--job e1=1635708 or --job ceil=1637339. Figures go to figures/ (PDF and PNG).
Needs numpy, pandas and matplotlib.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import models  # noqa: E402

CODE = Path(__file__).resolve().parent.parent
RESULTS = CODE / "results"
FIGURES = CODE / "figures"
PARTITION = "compute-p2"
PHASES = ["transpose_B_s", "gemm_s", "transpose_A_s"]

# ---- style (benchmark plan section 4: Okabe-Ito; marker and line style also tell the series apart) ----

BLUE, VERMILLION, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#7F7F7F"

# series name -> (label, colour, marker, line style, filled marker). Open markers are reserved for warm-cache points
# (rule 6), so the non-default build variants get their own marker shape instead of the plan's open one.
STYLE = {
    "baseline": ("baseline", GREY, "X", ":", True),  # filled X: can also be drawn open (warm cache)
    "batched-cpu": ("batched (OpenBLAS per slice)", BLUE, "o", "-", True),
    "ttgt-cpu": ("TTGT", VERMILLION, "s", "--", True),
    "ttgt-cpu scalar": ("TTGT, scalar transpose", VERMILLION, "D", ":", True),
    "direct-cpu": ("Direct (packed)", GREEN, "^", "-.", True),
    "direct-cpu unpacked": ("Direct (unpacked)", GREEN, "v", ":", True),
}
# Drawing order: the non-default variants first, so the default builds stay visible on top.
ORDER = ["batched-cpu", "ttgt-cpu scalar", "ttgt-cpu", "direct-cpu unpacked", "direct-cpu", "baseline"]


def style_rc():
    """Matplotlib settings for report figures: small fonts, thin lines, recessive grid."""
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2, "lines.markersize": 4.5,
        "axes.grid": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42,
    })


def plot_series(ax, x, y, series, lo=None, hi=None, filled=None, label=True, **kw):
    """Median line with min-max error bars (decision D9) in the series' style. filled: bool array (open = warm)."""
    name, colour, marker, ls, fill = STYLE[series]
    x, y = np.asarray(x, float), np.asarray(y, float)
    lw = kw.pop("lw", 1.2)
    ax.plot(x, y, color=colour, ls=ls, lw=lw, zorder=2)
    if label:  # legend entry with line style and marker, so identity is not colour alone
        ax.plot([], [], color=colour, ls=ls, lw=lw, marker=marker, label=name)
    if lo is not None and hi is not None:
        ax.errorbar(x, y, yerr=[y - np.asarray(lo, float), np.asarray(hi, float) - y], fmt="none",
                    ecolor=colour, elinewidth=0.8, capsize=1.5, zorder=2)
    filled = np.full(len(x), fill) if filled is None else np.asarray(filled, bool) & fill
    for f in (True, False):
        m = filled == f
        if m.any():
            ax.plot(x[m], y[m], ls="none", marker=marker, color=colour,
                    markerfacecolor=colour if f else "white", markeredgewidth=0.9, zorder=3)


def save(fig, name, sources):
    """Write figures/<name>.pdf and .png and print the data sources (experiment, job, commit)."""
    FIGURES.mkdir(exist_ok=True)
    note = "; ".join(sources)
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"Subject": note})
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print(f"{name}: figures/{name}.pdf, .png  <- {note}")


# ---- data ----

def parse_args(description, extra=None):
    """Common command line: --job EXP=JOBID (repeatable). extra(parser) may add options."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--job", action="append", default=[], metavar="EXP=JOBID",
                    help="use this job for an experiment instead of the newest (e.g. e1=1635708, ceil=1637339)")
    if extra:
        extra(ap)
    args = ap.parse_args()
    args.jobs = {}
    for item in args.job:
        exp, _, job = item.partition("=")
        if not job.isdigit():
            ap.error(f"--job {item}: expected EXP=JOBID")
        args.jobs[exp] = job
    return args


def csv_path(exp, job=None, partition=PARTITION):
    """results/<exp>-<partition>-<job>.csv; the newest job (largest id) if job is None."""
    if job is not None:
        path = RESULTS / f"{exp}-{partition}-{job}.csv"
        if not path.exists():
            raise SystemExit(f"no file {path.relative_to(CODE)}")
        return path
    pattern = re.compile(rf"{re.escape(exp)}-{re.escape(partition)}-(\d+)\.csv$")
    found = [(int(m.group(1)), p) for p in RESULTS.glob(f"{exp}-{partition}-*.csv") if (m := pattern.match(p.name))]
    if not found:
        raise SystemExit(f"no results/{exp}-{partition}-<job>.csv; run experiment {exp} first")
    return max(found)[1]


def job_of(path):
    """Job id of a results/<exp>-<partition>-<job>.csv path."""
    return path.stem.rsplit("-", 1)[1]


def ceil_job(jobs, partition=PARTITION):
    """The likwid ceilings come from the same e0 job as the dgemm rows, unless --job ceil=JOBID says otherwise."""
    jobs = jobs or {}
    return jobs.get("ceil") or job_of(csv_path("e0", jobs.get("e0"), partition))


def series_name(backend, variant):
    """Series of a row: the backend, plus 'unpacked' or 'scalar' for the non-default build variants."""
    v = "" if pd.isna(variant) else str(variant)
    if "unpacked" in v:
        return f"{backend} unpacked"
    if "scalar" in v:
        return f"{backend} scalar"
    return backend


def load(exp, jobs=None, partition=PARTITION):
    """One experiment's rows (one per repetition) with extents and series added. jobs: dict from parse_args."""
    path = csv_path(exp, (jobs or {}).get(exp), partition)
    df = pd.read_csv(path)
    ext = df["dims"].map(models.parse_dims)
    df["ni"], df["nj"], df["nk"], df["nl"] = zip(*ext)
    df["spec"] = df["case"]  # the CSV calls the contraction 'case' (ilj or ijl); the scripts call it spec
    df["series"] = [series_name(b, v) for b, v in zip(df["backend"], df["variant"])]
    df.attrs["source"] = f"{exp}: job {','.join(map(str, df['job_id'].unique()))}, " \
                         f"commit {','.join(map(str, df['git_commit'].unique()))}"
    return df


def summarise(df, by=("series", "spec", "dims", "threads")):
    """Median, min, max of total_s per point; GFlop/s from the median (and from max/min time for the bars)."""
    by = list(by)
    g = df.groupby(by, dropna=False)
    out = g["total_s"].agg(t_med="median", t_min="min", t_max="max", n="size").reset_index()
    for ph in PHASES:
        out[ph] = g[ph].median().values
    first = g[["flops", "ni", "nj", "nk", "nl"]].first().reset_index(drop=True)
    out = pd.concat([out, first], axis=1)
    out["gflops"] = out["flops"] / out["t_med"] / 1e9
    out["gflops_lo"] = out["flops"] / out["t_max"] / 1e9
    out["gflops_hi"] = out["flops"] / out["t_min"] / 1e9
    out["spread"] = (out["t_max"] - out["t_min"]) / out["t_med"]
    return out


def busy_spread(df, by=("series", "spec", "dims", "threads")):
    """Per point: median over repetitions of (max - min) / median of the per-thread busy times."""
    def one(s):
        if pd.isna(s) or s == "":
            return np.nan
        t = np.array([float(x) for x in str(s).split(";")])
        return (t.max() - t.min()) / np.median(t) if np.median(t) > 0 else np.nan
    d = df.assign(busy_spread=df["thread_busy_s"].map(one))
    return d.groupby(list(by), dropna=False)["busy_spread"].median().reset_index()


# ---- ceilings (experiment e0: likwid-bench CSV and the dgemm rows of tn_bench) ----

class Ceilings:
    """Measured ceilings of one e0 job: bandwidth b(p) in GB/s, dgemm and FMA peak in GFlop/s (medians)."""

    def __init__(self, jobs=None, partition=PARTITION):
        self.likwid = pd.read_csv(csv_path("ceil-cpu", ceil_job(jobs, partition), partition))
        self.dgemm_rows = load("e0", jobs, partition)
        self.source = [f"ceil-cpu: job {','.join(map(str, self.likwid['job_id'].unique()))}",
                       self.dgemm_rows.attrs["source"]]

    def _median(self, kernel, threads, unit, workgroups):
        d = self.likwid[(self.likwid["kernel"] == kernel) & (self.likwid["threads"] == threads)
                        & (self.likwid["unit"] == unit) & self.likwid["workgroups"].str.contains(workgroups)]
        if d.empty:
            raise KeyError(f"no likwid result for {kernel}, {threads} threads, {workgroups}")
        return d["value"].median()

    def bandwidth(self, p, kernel="copy_avx512"):
        """DRAM bandwidth in GB/s (likwid MByte/s / 1000) with 2 GB per NUMA domain; copy counts 16 B/element."""
        return self._median(kernel, p, "MByte/s", ":2GB:") / 1e3

    def bandwidth_threads(self, kernel="copy_avx512"):
        """Thread counts with a DRAM bandwidth result for this kernel."""
        d = self.likwid[(self.likwid["kernel"] == kernel) & self.likwid["workgroups"].str.contains(":2GB:")]
        return sorted(d["threads"].unique())

    def fma_peak(self, p):
        """In-core peak in GFlop/s from peakflops_avx512_fma (16 KiB per thread, in L1)."""
        return self._median("peakflops_avx512_fma", p, "MFlops/s", ":") / 1e3

    def fma_threads(self):
        return sorted(self.likwid.loc[self.likwid["kernel"] == "peakflops_avx512_fma", "threads"].unique())

    def dgemm(self, p, n=4000):
        """One threaded OpenBLAS dgemm (ttgt-cpu ijl 1xNxNxN) in GFlop/s: median over repetitions."""
        d = self.dgemm_rows[(self.dgemm_rows["backend"] == "ttgt-cpu")
                            & (self.dgemm_rows["dims"] == f"1x{n}x{n}x{n}") & (self.dgemm_rows["threads"] == p)]
        if d.empty:
            raise KeyError(f"no dgemm result for N = {n}, {p} threads")
        return d["flops"].iloc[0] / d["total_s"].median() / 1e9

    def dgemm_best(self, p):
        """(GFlop/s, N): the fastest median over the dgemm sizes measured at p threads (N = 6000 on 1 and 64).

        A measured OpenBLAS rate, not a hard ceiling: direct-cpu exceeds the N = 4000 rate at p >= 16. The hard
        in-core ceiling is fma_peak(p).
        """
        d = self.dgemm_rows[(self.dgemm_rows["backend"] == "ttgt-cpu") & (self.dgemm_rows["threads"] == p)]
        if d.empty:
            raise KeyError(f"no dgemm result for {p} threads")
        rates = {dims: g["flops"].iloc[0] / g["total_s"].median() / 1e9 for dims, g in d.groupby("dims")}
        dims = max(rates, key=rates.get)
        return rates[dims], models.parse_dims(dims)[1]

    def dgemm_threads(self, n=4000):
        d = self.dgemm_rows[(self.dgemm_rows["backend"] == "ttgt-cpu")
                            & (self.dgemm_rows["dims"] == f"1x{n}x{n}x{n}")]
        return sorted(d["threads"].unique())


def commits(*frames):
    """The set of code commits in these data frames (the plan wants one commit per figure)."""
    return sorted({c for f in frames for c in f["git_commit"].astype(str).unique()})


def warn_commits(*frames):
    c = commits(*frames)
    if len(c) > 1:
        print(f"WARNING: data from several commits in one figure: {', '.join(c)}")
