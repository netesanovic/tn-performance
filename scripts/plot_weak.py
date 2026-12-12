"""F7: weak scaling (e5), ilj; ni grows with p, so work and memory per thread stay constant.

Efficiency E(p) = T(1) / T(p) per backend (for weak scaling each backend against its own 1-thread run of the same
per-thread size). Cases: memory-bound ni = 244 p, nj = 2000, nk = nl = 8 (62.5 MB per thread); compute-bound
ni = 16 p, nj = nk = nl = 400 (2.0e9 FLOP per thread). References from e0: b(p) / (p b(1)) (copy bandwidth, memory
case) and P_FMA(p) / (p P_FMA(1)) (compute case: the clock drop under load; no OpenBLAS dgemm curve, which is a
fixed-size, i.e. strong-scaling, measurement). Each backend is relative to its own T(1), the usual weak-scaling
convention; it hides that TTGT's T(1) is several times slower (see F6 for rates against T_seq,best(1)).
Open markers: warm-cache points (rule 6: working set below 8x the reachable cache): the memory case up to p = 8 and
the compute case up to about p = 48, so T(1) itself is a warm-cache time in both (memory case: about 17 GFlop/s,
above the DRAM roof I_min b(1) = 15.8), and the references, measured with 2 GB per domain, compare like with like
only for the DRAM-resident points.
"""

import matplotlib.pyplot as plt
import numpy as np

import models
import tnplot


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    tnplot.style_rc()
    e5 = tnplot.load("e5", args.jobs)
    ceil = tnplot.Ceilings(args.jobs)
    tnplot.warn_commits(e5, ceil.dgemm_rows)
    s = tnplot.summarise(e5)
    s["case"] = np.where(s["nj"] == 2000, "memory", "compute")

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.8), sharey=True)
    titles = {"compute": "compute-bound: 16p x 400 x 400 x 400", "memory": "memory-bound: 244p x 2000 x 8 x 8"}
    for ax, case in zip(axes, ("compute", "memory")):
        d = s[s["case"] == case]
        for series in tnplot.ORDER:
            dd = d[d["series"] == series].sort_values("threads")
            if dd.empty:
                continue
            t1 = dd.loc[dd["threads"] == 1, "t_med"].iloc[0]
            filled = [models.dram_resident(r.ni, r.nj, r.nk, r.nl, r.threads) for r in dd.itertuples()]
            tnplot.plot_series(ax, dd["threads"], t1 / dd["t_med"], series, t1 / dd["t_max"], t1 / dd["t_min"],
                               filled=filled, label=(case == "compute"))
        if case == "compute":
            pf = np.array(ceil.fma_threads())
            ax.plot(pf, [ceil.fma_peak(p) / (p * ceil.fma_peak(1)) for p in pf], color="#999999", ls="none",
                    marker="*", markersize=6, label="e0: FMA peak P(p) / (p P(1))")
        else:
            ps = np.array(ceil.bandwidth_threads())
            ax.plot(ps, [ceil.bandwidth(p) / (p * ceil.bandwidth(1)) for p in ps], color="black", lw=0.8,
                    ls=(0, (5, 1)), label="e0: copy b(p) / (p b(1))")
        ax.set_title(titles[case])
        ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
        ax.set_ylim(0, 1.15)
    axes[0].set_ylabel("weak-scaling efficiency T(1) / T(p)")
    fig.supxlabel("threads p (close binding); open markers: warm-cache points (rule 6),\n"
                  "including the T(1) every efficiency is relative to", fontsize=7)
    entries = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(lab, h)
    fig.legend(entries.values(), entries.keys(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    tnplot.save(fig, "f7_weak", [e5.attrs["source"]] + ceil.source)


if __name__ == "__main__":
    main()
