#!/usr/bin/env python3
"""Plot G1 constant-footprint rank sweep (TFLOP/s vs rank r) for ilj and ijl."""

import argparse
import os
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts (sharp text in the PDF), as in tnplot.style_rc
from gpu_analysis import find_csv, load_bench_csv, load_gpu_ceilings, gpu_intensity, roofline_bound

STYLE = {
    "batched-gpu": dict(color="#0072B2", marker="o", label="batched-gpu"),
    "ttgt-gpu":    dict(color="#D55E00", marker="s", label="ttgt-gpu"),
    "direct-gpu":  dict(color="#009E73", marker="^", label="direct-gpu"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    c = load_gpu_ceilings(args.results_dir, args.job_id)
    g1 = load_bench_csv(find_csv(args.results_dir, "g1", args.job_id))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)

    for ax, spec in zip(axes, ["ilj", "ijl"]):
        sub = g1[g1["spec"] == spec]
        for backend, st in STYLE.items():
            d = sub[sub["backend"] == backend].sort_values("nk")
            r = d["nk"].to_numpy()
            ax.plot(r, d["gflops"] / 1e3, lw=1.5, ms=4.5, **st)
            ax.fill_between(r, d["gflops_lo"] / 1e3, d["gflops_hi"] / 1e3, color=st["color"], alpha=0.18)

        ref = sub.drop_duplicates("nk").sort_values("nk")
        i_min = gpu_intensity("batched-gpu", ref["ni"], ref["nj"], ref["nk"], ref["nl"], spec)
        ax.plot(ref["nk"], roofline_bound(i_min, c["b_hbm_gbs"], c["p_dgemm_gflops"]) / 1e3,
                "k-", lw=1.2, label=r"$\min(P_\mathrm{DGEMM},\, I_\mathrm{min} b)$")
        ax.plot(ref["nk"], roofline_bound(i_min, c["b_hbm_gbs"], c["p_fma_gflops"]) / 1e3,
                "k--", lw=1.0, label=r"$\min(P_\mathrm{FMA},\, I_\mathrm{min} b)$")

        ax.set_xscale("log", base=2)
        ax.set_title(f"G1 Rank Sweep — {spec}")
        ax.set_xlabel("Contraction rank $r = n_k = n_l$")
        ax.grid(True, which="both", alpha=0.25)

    axes[0].set_ylabel("Achieved performance (TFLOP/s)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()

    out = os.path.join(args.out_dir, "rank_sweep_gpu.pdf")
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()