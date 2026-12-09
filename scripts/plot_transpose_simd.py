"""E6 (inset of F5): what the AVX-512 register transpose buys. Time of both transposes, scalar / AVX-512, ttgt-cpu ilj.

Left: rank-sweep shapes on 1 and 64 threads; right: cubic N around 256, 512 and 1024 on 64 threads (powers of two are
where the scalar transpose's strided writes conflict in L1, math-ttgt-cpu 4.3). Both builds ran alternately in the
same job on the same node. Above 1: the AVX-512 transpose is faster.
"""

import matplotlib.pyplot as plt
import numpy as np

import tnplot


def ratios(s, xkey):
    s = s.assign(transposes=s["transpose_B_s"] + s["transpose_A_s"])
    piv = s.pivot_table(index=[xkey, "threads"], columns="series", values="transposes").reset_index()
    piv["ratio"] = piv["ttgt-cpu scalar"] / piv["ttgt-cpu"]
    return piv


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    tnplot.style_rc()
    e6 = tnplot.load("e6", args.jobs)
    s = tnplot.summarise(e6)
    s["r"], s["N"] = s["nk"], s["ni"]
    rank = ratios(s[s["dims"].str.contains("x2000x")], "r")
    cubic = ratios(s[~s["dims"].str.contains("x2000x")], "N")

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=True)
    for p, colour, marker in ((1, "#999999", "o"), (64, "black", "s")):
        d = rank[rank["threads"] == p].sort_values("r")
        axes[0].plot(d["r"], d["ratio"], color=colour, marker=marker, label=f"p = {p}")
    axes[0].set_xscale("log", base=2)
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    axes[0].set_xlabel(r"$r = n_k = n_l$ (e1 shapes)")
    axes[0].set_ylabel("transpose time, scalar / AVX-512")
    axes[0].legend()
    d = cubic.sort_values("N")
    pos = np.arange(len(d))
    pow2 = [n & (n - 1) == 0 for n in d["N"]]
    axes[1].bar(pos, d["ratio"], color=[tnplot.VERMILLION if p2 else "#E8A27A" for p2 in pow2], edgecolor="white")
    axes[1].set_xticks(pos, [str(n) for n in d["N"]])
    axes[1].set_xlabel("cubic N, p = 64 (dark: power of two)")
    axes[1].grid(axis="x", visible=False)
    for ax in axes:
        ax.axhline(1, color="black", lw=0.6)
    fig.tight_layout()
    tnplot.save(fig, "f5b_transpose_simd", [e6.attrs["source"]])


if __name__ == "__main__":
    main()
