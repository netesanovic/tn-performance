"""F3: rank sweep (e1). GFlop/s against r = nk = nl on 1 and 64 threads, both specs, with the model curves.

Model (measured e0 rates, no write-allocate, paired with the copy bandwidth b(p)):
  single pass (Direct, batched):  F / max(F / P_dgemm(p), Q_min / b(p))      -> I_min b = (r/8) b below the ridge
  TTGT (ilj):                     F / (sum of the phase times, math-ttgt-cpu 4.2) -> about 1/3 of it below the ridge
P_dgemm(p) is the best measured OpenBLAS dgemm rate (N = 6000), a comparison rate rather than a bound: above the
ridge the curves are not predictions (OpenBLAS with small K = r stays well below its square-matrix rate). The hard
in-core ceiling P_FMA(p) is drawn dotted.
Every e1 point is DRAM-resident (A + B = 4 GB), so all markers are filled.
"""

import matplotlib.pyplot as plt

import models
import tnplot


def model_rates(d, backend, spec, peak, bandwidth):
    """Model rate per point; peak in GFlop/s and bandwidth in GB/s give GFlop/s."""
    rates = []
    for _, row in d.iterrows():
        dims = (row["ni"], row["nj"], row["nk"], row["nl"])
        rates.append(models.flops(*dims) / models.time_model(backend, *dims, peak, bandwidth, spec))
    return rates


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    tnplot.style_rc()
    e1 = tnplot.load("e1", args.jobs)
    ceil = tnplot.Ceilings(args.jobs)
    tnplot.warn_commits(e1, ceil.dgemm_rows)
    s = tnplot.summarise(e1)
    s["r"] = s["nk"]

    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.8), sharex=True, sharey="row")
    for row, p in enumerate((1, 64)):
        (peak, n_dgemm), bw, fma = ceil.dgemm_best(p), ceil.bandwidth(p), ceil.fma_peak(p)
        for col, spec in enumerate(("ilj", "ijl")):
            ax = axes[row, col]
            d = s[(s["threads"] == p) & (s["spec"] == spec)]
            for series in tnplot.ORDER:
                dd = d[d["series"] == series].sort_values("r")
                if not dd.empty:
                    tnplot.plot_series(ax, dd["r"], dd["gflops"], series, dd["gflops_lo"], dd["gflops_hi"],
                                       label=(row == 0 and col == 0))
            ref = d[d["series"] == "direct-cpu"].sort_values("r")
            ax.plot(ref["r"], model_rates(ref, "direct-cpu", spec, peak, bw), color="black", lw=0.8,
                    label=r"roofline: $\min(P_\mathrm{dgemm}, I_\mathrm{min}\, b)$" if row == col == 0 else None)
            if spec == "ilj":
                ax.plot(ref["r"], model_rates(ref, "ttgt-cpu", spec, peak, bw), color="black", lw=0.8, ls="--",
                        label="model: TTGT phases" if row == col == 0 else None)
            ax.axhline(fma, color="#999999", lw=0.6, ls=":")
            ax.text(1, fma * 1.05, rf"$P_\mathrm{{FMA}}({p})$ = {fma:.0f}; dgemm (N = {n_dgemm}) {peak:.0f}",
                    fontsize=6, color="#666666")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(f"{spec}, p = {p}  (b = {bw:.0f} GB/s)")
            if row == 1:
                ax.set_xlabel(r"rank $r = n_k = n_l$  ($n_j$ = 2000, A + B = 4 GB)")
            if col == 0:
                ax.set_ylabel("GFlop/s (median, min-max)")
    axes[1, 0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    fig.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    tnplot.save(fig, "f3_rank", [e1.attrs["source"]] + ceil.source)


if __name__ == "__main__":
    main()
