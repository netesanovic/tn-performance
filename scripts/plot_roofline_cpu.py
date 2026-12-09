"""F1: CPU roofline on 1 and 64 threads, with the e1 (rank sweep) and DRAM-resident e2 (cubic) points.

Ceilings from e0: copy bandwidth b(p) (likwid copy_avx512, 16 B per element), the FMA peak P_FMA(p) (likwid
peakflops_avx512_fma, the hard in-core ceiling) and the best measured OpenBLAS dgemm rate (N = 6000; a comparison,
not a bound: Direct exceeds it). On the 1-thread panel the lecturer's slide-6 values (R_max, b_S) are grey; b_S is a
daxpy bandwidth (24 B per element, real traffic), so it is not on the same counting as the copy roof. Each point sits
at its kernel's model intensity without write-allocate (Q_min, or Q_TTGT for TTGT with ilj), the counting that pairs
with the copy bandwidth. No write-allocate bar: when the reads equal the writes (S_B + S_C = S_A, true for every
plotted shape up to S_C) the no-WA model with the copy bandwidth gives the same time as the WA model with the real
bandwidth (math check, 9 December). Only DRAM-resident points are shown (rule 6); spec ilj by default.
"""

import matplotlib.pyplot as plt
import numpy as np

import models
import tnplot


def add_points(ax, s, label):
    for series in tnplot.ORDER:
        d = s[s["series"] == series]
        if d.empty:
            continue
        name, colour, marker, _, fill = tnplot.STYLE[series]
        backend = series.split()[0]
        i_nowa = [models.intensity(backend, row["ni"], row["nj"], row["nk"], row["nl"], row["spec"])
                  for _, row in d.iterrows()]
        y = d["gflops"].to_numpy()
        ax.plot(i_nowa, y, ls="none", marker=marker, color=colour, markerfacecolor=colour if fill else "white",
                markeredgewidth=0.9, label=name if label else None, zorder=3)


def main():
    def extra(ap):
        ap.add_argument("--spec", default="ilj", choices=["ilj", "ijl"])
    args = tnplot.parse_args(__doc__.splitlines()[0], extra)
    tnplot.style_rc()
    ceil = tnplot.Ceilings(args.jobs)
    e1, e2 = tnplot.load("e1", args.jobs), tnplot.load("e2", args.jobs)
    tnplot.warn_commits(e1, e2, ceil.dgemm_rows)
    s1, s2 = tnplot.summarise(e1), tnplot.summarise(e2)

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=False)
    x = np.logspace(np.log10(0.02), np.log10(300), 200)
    for k, (ax, p) in enumerate(zip(axes, (1, 64))):
        b, (pd_, n_dgemm), pf = ceil.bandwidth(p), ceil.dgemm_best(p), ceil.fma_peak(p)
        ax.plot(x, np.minimum(x * b, pf), color="black", lw=1.0)
        ax.plot(x, np.minimum(x * b, pd_), color="black", lw=0.8, ls="--")
        ax.text(x[0], x[0] * b * 3, f"copy\n{b:.0f} GB/s", fontsize=6)
        # Peak labels left of the dgemm ridge (I = P/b), where no point lies.
        ax.text(pd_ / b / 1.3, pf, rf"$P_\mathrm{{FMA}}$ {pf:.0f}", ha="right", va="center", fontsize=6)
        ax.text(pd_ / b / 1.3, pd_ / 1.15, f"dgemm N={n_dgemm}: {pd_:.0f}", ha="right", va="top", fontsize=6)
        if p == 1:
            ax.plot(x, np.minimum(x * models.SLIDE6_BS_GBS, models.SLIDE6_RMAX_GFLOPS), color="#AAAAAA",
                    lw=0.8, ls=":", label="slide 6 (lecturer)")
        pts1 = s1[(s1["threads"] == p) & (s1["spec"] == args.spec)]
        pts2 = s2[(s2["threads"] == p) & (s2["spec"] == args.spec) & (s2["series"] != "baseline")]
        pts2 = pts2[[models.dram_resident(r.ni, r.nj, r.nk, r.nl, p) for r in pts2.itertuples()]]
        add_points(ax, pts1, label=(k == 0))
        add_points(ax, pts2, label=False)
        if not pts2.empty:
            ns = sorted(pts2["ni"].unique())
            ax.text(models.intensity("direct-cpu", *(ns[0],) * 4, args.spec), pts2["gflops"].min() * 0.6,
                    f"e2 cubic\nN = {ns[0]}-{ns[-1]}", fontsize=6, ha="center", va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"p = {p} ({'one core' if p == 1 else 'full node'}), spec {args.spec}")
    axes[0].set_ylabel("GFlop/s (median)")
    axes[0].set_ylim(0.1, 200)
    axes[1].set_ylim(1, 1e4)
    fig.supxlabel("operational intensity (FLOP/B), model without write-allocate", fontsize=8)
    fig.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    tnplot.save(fig, f"f1_roofline_cpu_{args.spec}", [e1.attrs["source"], e2.attrs["source"]] + ceil.source)


if __name__ == "__main__":
    main()
