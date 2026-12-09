"""F8: NUMA (e4). Left: slowdown from serial first touch, T(--serial-init) / T(parallel first touch), at 32 and 64
threads; right: OMP_PROC_BIND close vs spread, T(close) / T(spread), memory-bound case on 8, 16 and 32 threads.

Black ticks: e0 references. Serial init puts every page in NUMA domain 0; if domain 0's memory delivered its
one-domain copy bandwidth b(16) to all p threads, the slowdown would be b(p) / b(16). The measured slowdown is larger
(domain 0 delivers less than b(16) when remote threads ask too), so the tick is a lower estimate, for batched and
Direct only (TTGT keeps B' and A', about 2/3 of its traffic, in parallel first touch). Spread puts p/4 threads in
each of the four domains; the reference 4 b(p/4) / b(p) assumes the domains add up independently (a model built from
the close-binding measurements, not a measured spread bandwidth).
"""

import matplotlib.pyplot as plt
import numpy as np

import tnplot

SERIES = ["batched-cpu", "ttgt-cpu", "direct-cpu"]
WIDTH = 0.26


def bars(ax, groups, values, label):
    """Grouped bars: groups x SERIES; values[g][series]."""
    pos = np.arange(len(groups))
    for k, series in enumerate(SERIES):
        name, colour, *_ = tnplot.STYLE[series]
        ax.bar(pos + (k - 1) * WIDTH, [values[g].get(series, np.nan) for g in groups], WIDTH, color=colour,
               edgecolor="white", linewidth=1.0, label=name if label else None, hatch="///" if k == 1 else None)
    ax.set_xticks(pos, groups)
    ax.axhline(1, color="black", lw=0.6)
    ax.grid(axis="x", visible=False)
    return pos


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    tnplot.style_rc()
    e4 = tnplot.load("e4", args.jobs)
    ceil = tnplot.Ceilings(args.jobs)
    tnplot.warn_commits(e4, ceil.dgemm_rows)
    s = tnplot.summarise(e4, ("series", "spec", "dims", "threads", "bind", "serial_init"))
    med = s.set_index(["series", "spec", "dims", "threads", "bind", "serial_init"])["t_med"]

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw={"width_ratios": [5, 3]})
    groups, values, refs = [], {}, []
    for dims, spec, short in (("15625x2000x8x8", "ilj", "mem ilj"), ("15625x2000x8x8", "ijl", "mem ijl"),
                              ("520x520x520x520", "ilj", "520^4 ilj")):
        for p in (32, 64):
            g = f"{short}\np = {p}"
            groups.append(g)
            values[g] = {sr: med.get((sr, spec, dims, p, "close", 1), np.nan)
                         / med.get((sr, spec, dims, p, "close", 0), np.nan) for sr in SERIES}
            refs.append(ceil.bandwidth(p) / ceil.bandwidth(16) if dims.startswith("15625") else np.nan)
    pos = bars(axes[0], groups, values, label=True)
    axes[0].plot(pos, refs, ls="none", marker="_", markersize=18, color="black", markeredgewidth=1.5,
                 label="lower estimate: b(p) / b(16)")
    axes[0].set_ylabel("T(serial init) / T(parallel init)")
    axes[0].set_title("first touch: all pages in NUMA domain 0")

    groups, values, refs = [], {}, []
    for p in (8, 16, 32):
        g = f"p = {p}"
        groups.append(g)
        values[g] = {sr: med.get((sr, "ilj", "15625x2000x8x8", p, "close", 0), np.nan)
                     / med.get((sr, "ilj", "15625x2000x8x8", p, "spread", 0), np.nan) for sr in SERIES}
        refs.append(4 * ceil.bandwidth(p // 4) / ceil.bandwidth(p))
    pos = bars(axes[1], groups, values, label=False)
    axes[1].plot(pos, refs, ls="none", marker="_", markersize=18, color="#777777", markeredgewidth=1.5,
                 label="model: 4 b(p/4) / b(p)")
    axes[1].set_ylabel("T(close) / T(spread)")
    axes[1].set_title("placement, memory-bound ilj")
    entries = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(lab, h)
    fig.legend(entries.values(), entries.keys(), loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    tnplot.save(fig, "f8_numa", [e4.attrs["source"]] + ceil.source)


if __name__ == "__main__":
    main()
