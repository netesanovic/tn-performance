"""F4: cubic sweep (e2). GFlop/s against N on 1 and 64 threads, both specs.

Open markers are warm-cache points (rule 6: working set below 8 times the caches the threads can reach). Dotted
vertical lines mark where A + B (16 N^3 B) reaches a cache size: one core's L2 and its socket's L3 on 1 thread, the
node's L2 + L3 and 8 times that on 64 threads. Powers of two (unpacked Direct and the transposes are sensitive to
them) are labelled on the x axis. Grey lines: the hard in-core ceiling P_FMA(p) and the best measured OpenBLAS dgemm
rate (N = 6000) from e0, which Direct exceeds at 64 threads.
"""

import matplotlib.pyplot as plt

import models
import tnplot


def cache_lines(ax, p):
    if p == 1:
        marks = [(models.L2_PER_CORE, "L2"), (models.L3_PER_SOCKET, "L3 socket"),
                 (8 * models.reachable_cache(1), "8x caches")]
    else:
        marks = [(models.reachable_cache(64), "L2+L3 node"), (8 * models.reachable_cache(64), "8x caches")]
    for size, label in marks:
        n = models.cubic_crossing(size)
        ax.axvline(n, color="#999999", lw=0.6, ls=":")
        ax.text(n * 1.02, 0.02, label, transform=ax.get_xaxis_transform(), fontsize=6, color="#666666",
                rotation=90, va="bottom")


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    tnplot.style_rc()
    e2 = tnplot.load("e2", args.jobs)
    ceil = tnplot.Ceilings(args.jobs)
    tnplot.warn_commits(e2, ceil.dgemm_rows)
    s = tnplot.summarise(e2)
    s["N"] = s["ni"]

    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.8), sharex=True, sharey="row")
    for row, p in enumerate((1, 64)):
        for col, spec in enumerate(("ilj", "ijl")):
            ax = axes[row, col]
            d = s[(s["threads"] == p) & (s["spec"] == spec)]
            for series in tnplot.ORDER:
                dd = d[d["series"] == series].sort_values("N")
                if dd.empty:
                    continue
                warm = [not models.dram_resident(r.ni, r.nj, r.nk, r.nl, p) for r in dd.itertuples()]
                tnplot.plot_series(ax, dd["N"], dd["gflops"], series, dd["gflops_lo"], dd["gflops_hi"],
                                   filled=[not w for w in warm], label=(row == 0 and col == 0))
            (dg, n_dgemm), fma = ceil.dgemm_best(p), ceil.fma_peak(p)
            for value, name, va in ((dg, f"dgemm N={n_dgemm}", "top"), (fma, "FMA peak", "bottom")):
                ax.axhline(value, color="#999999", lw=0.6, ls="--")
                if col == 1:  # labels right of the plot area, clear of the data
                    ax.text(1.01, value, f"{name}\n{value:.0f}", fontsize=6, color="#666666",
                            ha="left", va=va, transform=ax.get_yaxis_transform(), clip_on=False)
            cache_lines(ax, p)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(f"{spec}, p = {p}")
            if row == 1:
                ax.set_xlabel(r"$N = n_i = n_j = n_k = n_l$")
            if col == 0:
                ax.set_ylabel("GFlop/s (median, min-max)")
    ticks = [64, 128, 256, 512, 1024]
    axes[1, 0].set_xticks(ticks, [str(t) for t in ticks])
    axes[1, 0].set_xlim(48, 1200)
    axes[1, 0].set_ylim(30, 9000)
    fig.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.05))
    fig.text(0.5, -0.01, "powers of two are measured with their neighbours N - 8 and N + 8; open markers: warm-cache "
             "points (working set < 8x reachable cache)", ha="center", fontsize=6)
    fig.tight_layout()
    tnplot.save(fig, "f4_cubic", [e2.attrs["source"]] + ceil.source)


if __name__ == "__main__":
    main()
