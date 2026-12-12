#!/usr/bin/env python3
"""Plot the dual-ceiling GPU Roofline (FMA + Tensor Core DGEMM) for G1 and HBM-resident G2."""

import argparse
import os
import numpy as np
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
    g2 = load_bench_csv(find_csv(args.results_dir, "g2", args.job_id))
    # HBM-resident cubic sizes (B + A > 100 MB, i.e., N >= 192)
    g2_hbm = g2[16.0 * (g2["ni"] ** 3) > 100e6]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    x_grid = np.logspace(-1.6, 2.5, 400)

    for ax, spec in zip(axes, ["ilj", "ijl"]):
        ax.loglog(
            x_grid, roofline_bound(x_grid, c["b_hbm_gbs"], c["p_dgemm_gflops"]) / 1e3,
            "k--", lw=1.2, label=f"cuBLAS DGEMM roof ({c['p_dgemm_gflops']/1e3:.1f} TF/s, measured)"
        )
        ax.loglog(
            x_grid, roofline_bound(x_grid, c["b_hbm_gbs"], c["p_fma_gflops"]) / 1e3,
            "k-", lw=1.6, label=f"FMA roof ({c['p_fma_gflops']/1e3:.1f} TF/s)"
        )
        ax.axvline(c["ridge_fma"], color="gray", ls=":", lw=0.9)
        ax.axvline(c["ridge_dgemm"], color="gray", ls=":", lw=0.9)

        # G1 rank sweep (filled markers)
        sub1 = g1[g1["spec"] == spec]
        for backend, st in STYLE.items():
            d = sub1[sub1["backend"] == backend].sort_values("nk")
            intens = gpu_intensity(backend, d["ni"], d["nj"], d["nk"], d["nl"], spec)
            ax.loglog(intens, d["gflops"] / 1e3, lw=1.3, ms=4.5, **st)

        # HBM-resident G2 cubic points (open markers)
        sub2 = g2_hbm[g2_hbm["spec"] == spec]
        for backend, st in STYLE.items():
            d = sub2[sub2["backend"] == backend].sort_values("ni")
            intens = gpu_intensity(backend, d["ni"], d["nj"], d["nk"], d["nl"], spec)
            ax.loglog(
                intens, d["gflops"] / 1e3, ls="none", ms=6.0,
                marker=st["marker"], color=st["color"], mfc="none", mew=1.2,
                label=f"{backend} (G2 cubic)" if spec == "ilj" else None,
            )

        ax.set_title(f"Layout: {spec}")
        ax.set_xlabel("Modeled operational intensity $I$ (FLOP/B)")
        ax.grid(True, which="both", alpha=0.25)

    axes[0].set_ylabel("Achieved performance (TFLOP/s)")
    axes[0].legend(fontsize=7.5, loc="lower right", ncol=2)
    fig.suptitle(f"NVIDIA H100 Roofline (HBM triad = {c['b_hbm_gbs']:.0f} GB/s)", fontsize=11)
    fig.tight_layout()

    out = os.path.join(args.out_dir, "roofline_gpu.pdf")
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()