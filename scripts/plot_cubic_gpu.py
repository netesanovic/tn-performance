#!/usr/bin/env python3
"""Plot G2 cubic problem-size sweep (TFLOP/s vs N) with H100 50 MB L2 cache boundary."""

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
    ap.add_argument("--l2-mb", type=float, default=50.0, help="GPU L2 cache size in MB (H100=50)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    c = load_gpu_ceilings(args.results_dir, args.job_id)
    g2 = load_bench_csv(find_csv(args.results_dir, "g2", args.job_id))
    n_l2 = (args.l2_mb * 1e6 / 16.0) ** (1.0 / 3.0)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)

    for ax, spec in zip(axes, ["ilj", "ijl"]):
        sub = g2[g2["spec"] == spec]
        for backend, st in STYLE.items():
            d = sub[sub["backend"] == backend].sort_values("ni")
            n = d["ni"].to_numpy()
            ax.plot(n, d["gflops"] / 1e3, lw=1.5, ms=4.5, **st)
            ax.fill_between(n, d["gflops_lo"] / 1e3, d["gflops_hi"] / 1e3, color=st["color"], alpha=0.18)

        ref = sub.drop_duplicates("ni").sort_values("ni")
        i_min = gpu_intensity("batched-gpu", ref["ni"], ref["nj"], ref["nk"], ref["nl"], spec)
        ax.plot(ref["ni"], roofline_bound(i_min, c["b_hbm_gbs"], c["p_dgemm_gflops"]) / 1e3,
                "k-", lw=1.2, label="HBM Roofline (DGEMM)")
        ax.axvline(n_l2, color="purple", ls="--", lw=1.0, label=f"L2 ({args.l2_mb:.0f} MB, N≈{n_l2:.0f})")

        ax.set_xscale("log", base=2)
        ax.set_title(f"G2 Cubic Sweep — {spec}")
        ax.set_xlabel("Cubic dimension $N$")
        ax.grid(True, which="both", alpha=0.25)

    axes[0].set_ylabel("Achieved performance (TFLOP/s)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()

    out = os.path.join(args.out_dir, "cubic_sweep_gpu.pdf")
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()