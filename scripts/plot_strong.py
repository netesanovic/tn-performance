"""F6: strong scaling (e3), ilj, compute-bound 800^4 and memory-bound 15625x2000x8x8.

Speedup S(p) = T_seq,best(1) / T(p), where T_seq,best(1) is the fastest 1-thread median of the three backends for the
same case (slide 4; never a backend's own T(1)); efficiency S(p) / p. Bounds from e0 in the same normalisation:
S(p) <= T_seq,best(1) P_FMA(p) / F (compute case, stars; the in-core peak) and S(p) <= T_seq,best(1) b(p) / Q_min
(memory case, dashed; copy bandwidth, no write-allocate; T_seq,best(1) is about 95% of Q_min / b(1), so this is
not b(p) / b(1)). Comparison curve, not a bound: OpenBLAS dgemm scaling P_dgemm(p) / P_dgemm(1) at N = 4000, a
problem 6.4 times smaller than 800^4. Bottom row: load imbalance, (max - min) / median of the per-thread busy times
(thread_busy_s; for TTGT only the transposes are timed per thread), median over the repetitions.
"""

import matplotlib.pyplot as plt
import numpy as np

import models
import tnplot

CASES = [("800x800x800x800", "compute-bound, 800^4"), ("15625x2000x8x8", "memory-bound, 15625x2000x8x8")]


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    tnplot.style_rc()
    e3 = tnplot.load("e3", args.jobs)
    ceil = tnplot.Ceilings(args.jobs)
    tnplot.warn_commits(e3, ceil.dgemm_rows)
    s = tnplot.summarise(e3)
    busy = tnplot.busy_spread(e3)

    fig, axes = plt.subplots(3, 2, figsize=(6.3, 6.4), sharex=True)
    for col, (dims, title) in enumerate(CASES):
        d = s[s["dims"] == dims]
        one = d[d["threads"] == 1].set_index("series")["t_med"]
        t_best, best = one.min(), one.idxmin()
        print(f"{title}: T_seq,best(1) = {t_best:.4g} s ({best}); 1-thread medians: "
              + ", ".join(f"{k} {v:.4g} s" for k, v in one.items()))
        for series in tnplot.ORDER:
            dd = d[d["series"] == series].sort_values("threads")
            if dd.empty:
                continue
            p = dd["threads"].to_numpy()
            tnplot.plot_series(axes[0, col], p, t_best / dd["t_med"], series, t_best / dd["t_max"],
                               t_best / dd["t_min"], label=(col == 0))
            tnplot.plot_series(axes[1, col], p, t_best / dd["t_med"] / p, series, label=False)
            bb = busy[(busy["dims"] == dims) & (busy["series"] == series)].sort_values("threads")
            tnplot.plot_series(axes[2, col], bb["threads"], bb["busy_spread"], series, label=False)
        ext = models.parse_dims(dims)
        if col == 0:
            ps = np.array(ceil.dgemm_threads())
            ref = np.array([ceil.dgemm(p) for p in ps]) / ceil.dgemm(1)
            lab, ls = "comparison: OpenBLAS dgemm N=4000, P(p) / P(1)", "-"
            pf = np.array(ceil.fma_threads())
            bound = t_best * np.array([ceil.fma_peak(p) for p in pf]) * 1e9 / models.flops(*ext)
            axes[0, col].plot(pf, bound, color="#999999", ls="none", marker="*", markersize=6,
                              label=r"bound: $T_\mathrm{best}(1)\, P_\mathrm{FMA}(p) / F$")
            axes[1, col].plot(pf, bound / pf, color="#999999", ls="none", marker="*", markersize=6)
        else:
            ps = np.array(ceil.bandwidth_threads())
            ref = t_best * np.array([ceil.bandwidth(p) for p in ps]) * 1e9 / models.q_min(*ext)
            lab, ls = r"bound: $T_\mathrm{best}(1)\, b(p) / Q_\mathrm{min}$", (0, (5, 1))
        axes[0, col].plot(ps, ref, color="black", lw=0.8, ls=ls, label=lab)
        axes[1, col].plot(ps, ref / ps, color="black", lw=0.8, ls=ls)
        axes[0, col].plot([1, 64], [1, 64], color="#BBBBBB", lw=0.6, ls="--", label="ideal, S = p" if col else None)
        axes[0, col].set_title(f"{title}\n" + rf"$T_\mathrm{{seq,best}}(1)$ = {t_best:.3g} s ({best})")
    axes[0, 0].set_ylabel(r"speedup vs $T_\mathrm{seq,best}(1)$")
    axes[1, 0].set_ylabel("parallel efficiency S / p")
    axes[2, 0].set_ylabel("busy-time spread\n(max - min) / median")
    for ax in axes[2]:
        ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    fig.supxlabel("threads p (close binding: a NUMA domain is full at 16, 32, 48, 64)", fontsize=8)
    for ax in axes.flat:
        for edge in (16, 32, 48):
            ax.axvline(edge, color="#EEEEEE", lw=0.6, zorder=0)
    entries = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(lab, h)
    fig.legend(entries.values(), entries.keys(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    tnplot.save(fig, "f6_strong", [e3.attrs["source"]] + ceil.source)


if __name__ == "__main__":
    main()
