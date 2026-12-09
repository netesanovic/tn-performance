"""F9: what packing buys in direct-cpu. Time ratio unpacked / packed (above 1: packing is faster).

Left two panels: rank sweep (e1), both specs, on 1, 16, 32 and 64 threads; right: cubic sweep (e2), ilj and ijl, on
1 and 64 threads, with N as categories so that N - 8, N, N + 8 stay apart (powers of two shaded and in bold).
Packed and unpacked move the same DRAM bytes (math-direct-cpu 5.4), so a difference is in-core or cache traffic.
"""

import matplotlib.pyplot as plt

import tnplot

# Thread counts: one hue (Direct's green family is taken by the series, so greys), light to dark, plus markers.
P_STYLE = {1: ("#BBBBBB", "o"), 16: ("#888888", "s"), 32: ("#555555", "D"), 64: ("#000000", "^")}


def ratio(df):
    s = tnplot.summarise(df[df["backend"] == "direct-cpu"])
    piv = s.pivot_table(index=["spec", "dims", "threads", "nk", "ni"], columns="series", values="t_med").reset_index()
    piv["ratio"] = piv["direct-cpu unpacked"] / piv["direct-cpu"]
    return piv


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    tnplot.style_rc()
    e1, e2 = tnplot.load("e1", args.jobs), tnplot.load("e2", args.jobs)
    tnplot.warn_commits(e1, e2)
    r1, r2 = ratio(e1), ratio(e2)

    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.8), sharey=True, gridspec_kw={"width_ratios": [2, 2, 3, 3]})
    for k, spec in enumerate(("ilj", "ijl")):
        ax = axes[k]
        for p, (colour, marker) in P_STYLE.items():
            d = r1[(r1["spec"] == spec) & (r1["threads"] == p)].sort_values("nk")
            if not d.empty:
                ax.plot(d["nk"], d["ratio"], color=colour, marker=marker, markersize=3.5, lw=1.0,
                        label=f"p = {p}" if k == 0 else None)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xlabel(r"rank $r$ (e1)")
        ax.set_title(f"rank sweep, {spec}")
        ax2 = axes[2 + k]
        ns = sorted(r2["ni"].unique())
        where = {n: i for i, n in enumerate(ns)}
        for p in (1, 64):
            colour, marker = P_STYLE[p]
            d = r2[(r2["spec"] == spec) & (r2["threads"] == p)].sort_values("ni")
            ax2.plot([where[n] for n in d["ni"]], d["ratio"], color=colour, marker=marker, markersize=3.5, lw=1.0)
        for n in ns:
            if n & (n - 1) == 0:
                ax2.axvspan(where[n] - 0.4, where[n] + 0.4, color="#E4E4E4", zorder=0)
        ax2.set_xticks(range(len(ns)), [str(n) for n in ns], rotation=90, fontsize=5.5)
        for tick, n in zip(ax2.get_xticklabels(), ns):
            tick.set_fontweight("bold" if n & (n - 1) == 0 else "normal")
        ax2.grid(axis="x", visible=False)
        ax2.set_xlabel("cubic N (e2)")
        ax2.set_title(f"cubic sweep, {spec}")
    for ax in axes:
        ax.axhline(1, color="black", lw=0.6)
    axes[0].set_ylabel("time unpacked / packed")
    fig.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    tnplot.save(fig, "f9_packing", [e1.attrs["source"], e2.attrs["source"]])


if __name__ == "__main__":
    main()
