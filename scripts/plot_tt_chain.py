"""E7: TT-chain contraction order. Time of (G1 G2) G3 against G1 (G2 G3), each the sum of two ijl calls.

Chain G1 (1 x 512 x 16), G2 (16 x 512 x 512), G3 (512 x 512 x 1) (slurm/sweep_cpu.slurm, e7):
  (G1 G2) G3:  1x512x262144x16 then 1x262144x512x512
  G1 (G2 G3):  16x512x512x512  then 1x512x262144x16
The intermediate is not passed from step 1 to step 2 (random input of the right shape), so reuse between the steps is
not measured. Printed: medians per step, the two sums, their ratio and the FLOP ratio. Bars are sums of medians
(no spread shown; check_results.py flags steps with a spread above 10%).
"""

import matplotlib.pyplot as plt
import numpy as np

import models
import tnplot

ORDERS = {"(G1 G2) G3": ["1x512x262144x16", "1x262144x512x512"],
          "G1 (G2 G3)": ["16x512x512x512", "1x512x262144x16"]}
SERIES = ["batched-cpu", "ttgt-cpu", "direct-cpu"]


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    tnplot.style_rc()
    e7 = tnplot.load("e7", args.jobs)
    med = tnplot.summarise(e7).set_index(["series", "dims", "threads"])["t_med"]
    work = {o: sum(models.flops(*models.parse_dims(d)) for d in dims) for o, dims in ORDERS.items()}
    names = list(ORDERS)
    flop_ratio = work[names[0]] / work[names[1]]
    print(f"FLOPs: {names[0]} {work[names[0]]:.3g}, {names[1]} {work[names[1]]:.3g}, ratio {flop_ratio:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=False)
    for ax, p in zip(axes, (1, 64)):
        pos = np.arange(len(SERIES))
        for k, order in enumerate(names):
            t = [sum(med[(s, d, p)] for d in ORDERS[order]) for s in SERIES]
            colours = [tnplot.STYLE[s][1] for s in SERIES]
            ax.bar(pos + (k - 0.5) * 0.38, t, 0.38, color=colours, edgecolor="white", linewidth=1.0,
                   hatch=None if k == 0 else "///", alpha=1.0 if k == 0 else 0.55)
            for s, tt in zip(SERIES, t):
                print(f"p = {p:2d} {s:12s} {order}: " + " + ".join(f"{med[(s, d, p)]:.4g}" for d in ORDERS[order])
                      + f" = {tt:.4g} s")
        highest = 0.0
        for i, s in enumerate(SERIES):
            ratio = sum(med[(s, d, p)] for d in ORDERS[names[0]]) / sum(med[(s, d, p)] for d in ORDERS[names[1]])
            top = max(sum(med[(s, d, p)] for d in ORDERS[o]) for o in names)
            highest = max(highest, top)
            ax.text(i, top * 1.04, f"ratio {ratio:.1f}", ha="center", fontsize=6)
        ax.set_ylim(0, highest * 1.25)
        ax.set_xticks(pos, [tnplot.STYLE[s][0].split(" (")[0] for s in SERIES])
        ax.set_title(f"p = {p}; FLOP ratio x{flop_ratio:.1f}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("time of both steps (s, median)")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#777777"),
               plt.Rectangle((0, 0), 1, 1, color="#777777", alpha=0.55, hatch="///")]
    fig.legend(handles, names, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    tnplot.save(fig, "e7_tt_chain", [e7.attrs["source"]])


if __name__ == "__main__":
    main()
