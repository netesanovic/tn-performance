"""Slide versions of the main figures: one panel each, large fonts, the full-node (64 threads) or ilj case only.

Same data and ceilings as the report figures (f1, f5, f6, e7 and the GPU figures); only the selection and the size
differ, so the slides stay readable at 12 minutes' viewing distance. Writes figures/slide_*.pdf and .png.

    python scripts/plot_slides.py        (from code/)

Model curves (black): the per-phase time model of math-ttgt-cpu 4.2 with the measured ceilings, divided by the
single-pass model of the transpose-free kernel. Below the ridge it is about 3 (every phase moves about Q_min).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

import gpu_analysis
import models
import tnplot

GPU_STYLE = {"batched-gpu": ("batched (cuBLAS strided batched)", tnplot.BLUE, "o", "-"),
             "ttgt-gpu": ("TTGT", tnplot.VERMILLION, "s", "--"),
             "direct-gpu": ("Direct (16x16 shared-memory tiles)", tnplot.GREEN, "^", "-.")}
PHASES = [("transpose B", tnplot.VERMILLION, None), ("GEMM", "#BBBBBB", None), ("transpose A", "#E69F00", "////")]


def gpu_source(c, exps):
    """Data source note of a GPU figure: ceiling and result files by name (job id in the name)."""
    job = Path(c["ceil_path"]).stem.rsplit("-", 1)[1]
    return f"{Path(c['ceil_path']).name}; {exps}: job {job}"


def slide_rc():
    """Fonts and lines for a figure shown at roughly its own size on a 16:9 slide."""
    tnplot.style_rc()
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 8.5,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "lines.linewidth": 1.8, "lines.markersize": 6,
    })


def phase_bars(ax, ranks, phases, reference, model):
    """Stacked bars of the TTGT phase times divided by the reference kernel's time, and the model ratio."""
    pos = np.arange(len(ranks))
    bottom = np.zeros(len(ranks))
    for (name, colour, hatch), t in zip(PHASES, phases):
        share = np.asarray(t) / np.asarray(reference)
        ax.bar(pos, share, bottom=bottom, color=to_rgba(colour), edgecolor="white", hatch=hatch, label=name)
        bottom += share
    ax.plot(pos, model, color="black", marker="o", lw=1.5, label="model (traffic)")
    ax.set_xticks(pos, [str(r) for r in ranks], rotation=45)
    ax.set_xlabel(r"rank $r = n_k = n_l$")
    ax.grid(axis="x", visible=False)
    return bottom


def cpu_roofline(ceil, e1, e2):
    s1, s2 = tnplot.summarise(e1), tnplot.summarise(e2)
    p = 64
    b, (pd_, n_dgemm), pf = ceil.bandwidth(p), ceil.dgemm_best(p), ceil.fma_peak(p)
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    x = np.logspace(np.log10(0.05), np.log10(300), 200)
    ax.plot(x, np.minimum(x * b, pf), color="black", lw=1.2)
    ax.plot(x, np.minimum(x * b, pd_), color="black", lw=1.0, ls="--")
    ax.text(0.07, 0.07 * b * 2.2, f"copy {b:.0f} GB/s", rotation=33)
    ax.text(0.07, 2.2e4, rf"solid: $P_\mathrm{{FMA}}$ = {pf:.0f} GFlop/s", fontsize=10)
    ax.text(0.07, 1.2e4, f"dashed: OpenBLAS dgemm = {pd_:.0f} GFlop/s", fontsize=10)
    pts = [s1[(s1["threads"] == p) & (s1["spec"] == "ilj")]]
    d2 = s2[(s2["threads"] == p) & (s2["spec"] == "ilj") & (s2["series"] != "baseline")]
    pts.append(d2[[models.dram_resident(r.ni, r.nj, r.nk, r.nl, p) for r in d2.itertuples()]])
    for k, s in enumerate(pts):
        for series in ("batched-cpu", "ttgt-cpu", "direct-cpu"):
            d = s[s["series"] == series]
            name, colour, marker, _, _ = tnplot.STYLE[series]
            i = [models.intensity(series, r.ni, r.nj, r.nk, r.nl, "ilj") for r in d.itertuples()]
            ax.plot(i, d["gflops"], ls="none", marker=marker, color=colour, label=name if k == 0 else None)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5, 4e4)
    ax.set_xlabel("intensity (FLOP/B, no write-allocate)")
    ax.set_ylabel("GFlop/s")
    ax.set_title("CPU, 64 cores, ilj: rank sweep and cubic points")
    ax.legend(loc="lower right")
    tnplot.save(fig, "slide_cpu_roofline", [e1.attrs["source"], e2.attrs["source"]] + ceil.source)


def cpu_ttgt_ratio(ceil, e1):
    s = tnplot.summarise(e1[(e1["spec"] == "ilj") & (e1["threads"] == 64)])
    tt = s[s["series"] == "ttgt-cpu"].sort_values("nk")
    dr = s[s["series"] == "direct-cpu"].set_index("nk").loc[tt["nk"]]
    (pd_, _), bw = ceil.dgemm_best(64), ceil.bandwidth(64)
    model = [models.time_model("ttgt-cpu", r.ni, r.nj, r.nk, r.nl, pd_, bw)
             / models.time_single_pass(r.ni, r.nj, r.nk, r.nl, pd_, bw) for r in tt.itertuples()]
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    phase_bars(ax, tt["nk"].to_numpy(), [tt[k].to_numpy() for k in tnplot.PHASES], dr["t_med"].to_numpy(), model)
    ax.set_ylabel(r"TTGT time / Direct time")
    ax.set_ylim(0, 13.5)
    ax.set_title("CPU, 64 cores, ilj: TTGT phases vs model")
    ax.legend(loc="upper right")
    tnplot.save(fig, "slide_cpu_ttgt_ratio", [e1.attrs["source"]] + ceil.source)


def cpu_strong(ceil, e3):
    s = tnplot.summarise(e3)
    cases = [("800x800x800x800", "compute-bound, $800^4$"), ("15625x2000x8x8", r"memory-bound, $r = 8$")]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    for ax, (dims, title) in zip(axes, cases):
        d = s[s["dims"] == dims]
        t_best = d[d["threads"] == 1]["t_med"].min()
        for series in ("batched-cpu", "ttgt-cpu", "direct-cpu"):
            dd = d[d["series"] == series].sort_values("threads")
            tnplot.plot_series(ax, dd["threads"], t_best / dd["t_med"], series, label=(ax is axes[0]))
        ext = models.parse_dims(dims)
        if "800" in dims:
            ps = np.array(ceil.fma_threads())
            bound = t_best * np.array([ceil.fma_peak(p) for p in ps]) * 1e9 / models.flops(*ext)
            ax.plot(ps, bound, color="#999999", ls="none", marker="*", markersize=9, label=r"bound $P_\mathrm{FMA}$")
        else:
            ps = np.array(ceil.bandwidth_threads())
            bound = t_best * np.array([ceil.bandwidth(p) for p in ps]) * 1e9 / models.q_min(*ext)
            ax.plot(ps, bound, color="black", lw=1.2, ls=(0, (5, 1)), label="copy roof $b(p)$ (model)")
        ax.plot([1, 64], [1, 64], color="#BBBBBB", lw=0.8, ls="--")
        ax.set_xticks([1, 16, 32, 48, 64])
        ax.set_title(title)
        ax.set_xlabel("threads")
        ax.legend(loc="upper left")
    axes[0].set_ylabel(r"speedup vs $T_\mathrm{seq,best}(1)$")
    fig.tight_layout()
    tnplot.save(fig, "slide_cpu_strong", [e3.attrs["source"]] + ceil.source)


def gpu_roofline(c, g1, g2):
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    x = np.logspace(-1.6, 2.5, 300)
    ax.loglog(x, gpu_analysis.roofline_bound(x, c["b_hbm_gbs"], c["p_dgemm_gflops"]) / 1e3, "k--", lw=1.0)
    ax.loglog(x, gpu_analysis.roofline_bound(x, c["b_hbm_gbs"], c["p_fma_gflops"]) / 1e3, "k-", lw=1.2)
    ax.text(0.035, 0.2, f"HBM {c['b_hbm_gbs']:.0f} GB/s", rotation=33)
    ax.text(0.025, 900, f"dashed: cuBLAS dgemm {c['p_dgemm_gflops'] / 1e3:.1f} (measured)", fontsize=10)
    ax.text(0.025, 380, f"solid: FMA peak {c['p_fma_gflops'] / 1e3:.1f}", fontsize=10)
    hbm = g2[16.0 * g2["ni"] ** 3 > 100e6]
    for k, d0 in enumerate((g1, hbm)):
        d0 = d0[d0["spec"] == "ilj"]
        for backend, (name, colour, marker, _) in GPU_STYLE.items():
            d = d0[d0["backend"] == backend]
            i = gpu_analysis.gpu_intensity(backend, d["ni"], d["nj"], d["nk"], d["nl"], "ilj")
            ax.loglog(i, d["gflops"] / 1e3, ls="none", marker=marker, color=colour, label=name if k == 0 else None)
    ax.set_ylim(0.005, 3000)
    ax.set_xlabel("intensity (FLOP/B, no write-allocate)")
    ax.set_ylabel("TFLOP/s")
    ax.set_title("H100, ilj: rank sweep and cubic points")
    ax.legend(loc="lower right", fontsize=8.5)
    tnplot.save(fig, "slide_gpu_roofline", [gpu_source(c, "g0, g1, g2")])


def gpu_ttgt_ratio(c, g1):
    d = g1[g1["spec"] == "ilj"]
    tt = d[d["backend"] == "ttgt-gpu"].sort_values("nk")
    ba = d[d["backend"] == "batched-gpu"].set_index("nk").loc[tt["nk"]]
    p, b = c["p_dgemm_gflops"], c["b_hbm_gbs"]
    model = [models.time_model("ttgt-gpu", r.ni, r.nj, r.nk, r.nl, p, b)
             / models.time_single_pass(r.ni, r.nj, r.nk, r.nl, p, b) for r in tt.itertuples()]
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    phase_bars(ax, tt["nk"].to_numpy(), [tt["t_trans_B"], tt["t_gemm"], tt["t_trans_A"]], ba["t_med"].to_numpy(),
               model)
    ax.set_ylabel("TTGT time / batched time")
    ax.set_ylim(0, 5.2)
    ax.set_title("H100, ilj: TTGT phases vs model")
    ax.legend(loc="upper right")
    tnplot.save(fig, "slide_gpu_ttgt_ratio", [gpu_source(c, "g1")])


def gpu_rank(c, g1):
    d0 = g1[g1["spec"] == "ilj"]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for backend, (name, colour, marker, ls) in GPU_STYLE.items():
        d = d0[d0["backend"] == backend].sort_values("nk")
        ax.plot(d["nk"], d["gflops"] / 1e3, color=colour, marker=marker, ls=ls, label=name)
    ref = d0.drop_duplicates("nk").sort_values("nk")
    i = gpu_analysis.gpu_intensity("batched-gpu", ref["ni"], ref["nj"], ref["nk"], ref["nl"], "ilj")
    ax.plot(ref["nk"], gpu_analysis.roofline_bound(i, c["b_hbm_gbs"], c["p_dgemm_gflops"]) / 1e3, color="black",
            lw=1.2, label="roofline (HBM, cuBLAS dgemm)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"rank $r = n_k = n_l$")
    ax.set_ylabel("TFLOP/s")
    ax.set_title("H100, ilj: rank sweep (4 GB)")
    ax.legend(loc="upper left", fontsize=8.5)
    tnplot.save(fig, "slide_gpu_rank", [gpu_source(c, "g1")])


def tt_chain(e7):
    import plot_tt_chain as tc
    med = tnplot.summarise(e7).set_index(["series", "dims", "threads"])["t_med"]
    names = list(tc.ORDERS)
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    pos = np.arange(len(tc.SERIES))
    for k, order in enumerate(names):
        t = [1e3 * sum(med[(s, dd, 64)] for dd in tc.ORDERS[order]) for s in tc.SERIES]
        ax.bar(pos + (k - 0.5) * 0.38, t, 0.38, color=[tnplot.STYLE[s][1] for s in tc.SERIES], edgecolor="white",
               hatch=None if k == 0 else "///", alpha=1.0 if k == 0 else 0.55, label=order)
    ax.set_xticks(pos, [tnplot.STYLE[s][0].split(" (")[0] for s in tc.SERIES])
    ax.set_ylabel("time of both steps (ms)")
    ax.set_title("TT chain, 64 cores")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    tnplot.save(fig, "slide_tt_chain", [e7.attrs["source"]])


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    slide_rc()
    ceil = tnplot.Ceilings(args.jobs)
    e1, e2, e3, e7 = (tnplot.load(e, args.jobs) for e in ("e1", "e2", "e3", "e7"))
    cpu_roofline(ceil, e1, e2)
    cpu_ttgt_ratio(ceil, e1)
    cpu_strong(ceil, e3)
    tt_chain(e7)
    results = str(tnplot.RESULTS)
    c = gpu_analysis.load_gpu_ceilings(results)
    g1 = gpu_analysis.load_bench_csv(gpu_analysis.find_csv(results, "g1"))
    g2 = gpu_analysis.load_bench_csv(gpu_analysis.find_csv(results, "g2"))
    gpu_roofline(c, g1, g2)
    gpu_rank(c, g1)
    gpu_ttgt_ratio(c, g1)


if __name__ == "__main__":
    main()
