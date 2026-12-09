"""F5: TTGT phase shares (ilj): transpose_B, GEMM, transpose_A as fractions of the phase sum, against r (e1) and N (e2).

Black line: the model's transpose share (T_TB + T_TA) / (T_TB + T_G + T_TA) with the phase times of math-ttgt-cpu
4.2 and the measured b(p), P_dgemm(p) of e0 (no write-allocate), drawn only for DRAM-resident points
(rule 6; warm-cache bars are pale). In the memory-bound regime every phase moves about the same bytes, so the
transposes take 2/3 (dotted line); where the GEMM is compute-bound the ratio of transpose to GEMM time is
16 beta / r (16 beta / N), beta = P_dgemm / b (models.transpose_gemm_ratio; printed per panel).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

import models
import tnplot

PHASE_STYLE = [("transpose_B_s", "transpose B", tnplot.VERMILLION, None),
               ("gemm_s", "GEMM (OpenBLAS)", "#BBBBBB", None),
               ("transpose_A_s", "transpose A", "#E69F00", "////")]


def panel(ax, d, xkey, p, ceil, label):
    d = d.sort_values(xkey)
    pos = np.arange(len(d))
    total = d[[k for k, *_ in PHASE_STYLE]].sum(axis=1).to_numpy()
    # Rule 6: the DRAM model does not apply to warm-cache points; their bars are pale and get no model value.
    resident = np.array([models.dram_resident(r.ni, r.nj, r.nk, r.nl, p) for r in d.itertuples()])
    bottom = np.zeros(len(d))
    for key, name, colour, hatch in PHASE_STYLE:
        share = d[key].to_numpy() / total
        colours = [to_rgba(colour, 1.0 if res else 0.35) for res in resident]
        ax.bar(pos, share, bottom=bottom, color=colours, edgecolor="white", linewidth=1.0, hatch=hatch,
               label=name if label else None)
        bottom += share
    peak, bw = ceil.dgemm(p), ceil.bandwidth(p)
    beta = peak / bw
    print(f"p = {p}, beta = P_dgemm / b = {beta:.2f} FLOP/B; (T_TB + T_TA) / T_GEMM if the GEMM is compute-bound: "
          + ", ".join(f"{xkey} {getattr(r, xkey)}: {models.transpose_gemm_ratio(beta, r.nk, r.nl):.2f}"
                      for r in d.itertuples()))
    model = []
    for r, res in zip(d.itertuples(), resident):
        t = models.time_ttgt_phases(r.ni, r.nj, r.nk, r.nl, peak, bw, "ilj")
        model.append((t["transpose_B"] + t["transpose_A"]) / sum(t.values()) if res else np.nan)
    ax.plot(pos, model, color="black", marker="o", markersize=3, lw=1.0,
            label="model: transpose share (DRAM-resident points)" if label else None)
    ax.axhline(2 / 3, color="black", lw=0.6, ls=":")
    ax.set_xticks(pos, [str(v) for v in d[xkey]], rotation=90)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)


def main():
    args = tnplot.parse_args(__doc__.splitlines()[0])
    tnplot.style_rc()
    ceil = tnplot.Ceilings(args.jobs)
    e1, e2 = tnplot.load("e1", args.jobs), tnplot.load("e2", args.jobs)
    tnplot.warn_commits(e1, e2, ceil.dgemm_rows)
    s1 = tnplot.summarise(e1[(e1["series"] == "ttgt-cpu") & (e1["spec"] == "ilj")])
    s2 = tnplot.summarise(e2[(e2["series"] == "ttgt-cpu") & (e2["spec"] == "ilj")])
    s1["r"], s2["N"] = s1["nk"], s2["ni"]

    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.6), sharey=True)
    for col, p in enumerate((1, 64)):
        panel(axes[0, col], s1[s1["threads"] == p], "r", p, ceil, label=(col == 0))
        axes[0, col].set_title(f"rank sweep (e1), p = {p}")
        axes[0, col].set_xlabel(r"$r = n_k = n_l$")
        panel(axes[1, col], s2[s2["threads"] == p], "N", p, ceil, label=False)
        axes[1, col].set_title(f"cubic sweep (e2), p = {p}")
        axes[1, col].set_xlabel("N")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of TTGT phase time")
    fig.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05))
    fig.text(0.5, -0.01, "dotted: 2/3, the transpose share when all three phases are bandwidth-bound; "
             "pale bars: warm-cache points (rule 6), no model", ha="center", fontsize=6)
    fig.tight_layout()
    tnplot.save(fig, "f5_ttgt_phases", [e1.attrs["source"], e2.attrs["source"]] + ceil.source)


if __name__ == "__main__":
    main()
