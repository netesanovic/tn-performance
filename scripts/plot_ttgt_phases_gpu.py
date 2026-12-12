#!/usr/bin/env python3
"""Plot TTGT-GPU phase breakdown (transpose_B, gemm, transpose_A) and PCIe transfer overhead on G1."""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts (sharp text in the PDF), as in tnplot.style_rc
from gpu_analysis import find_csv, load_bench_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    g1 = load_bench_csv(find_csv(args.results_dir, "g1", args.job_id))
    ttgt_ilj = g1[(g1["backend"] == "ttgt-gpu") & (g1["spec"] == "ilj")].sort_values("nk")
    batched_ilj = g1[(g1["backend"] == "batched-gpu") & (g1["spec"] == "ilj")].sort_values("nk")

    ranks = ttgt_ilj["nk"].to_numpy()
    x = np.arange(len(ranks))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel 1: Stacked TTGT phase share on ilj
    tb = ttgt_ilj["t_trans_B"].to_numpy() * 1e3
    gm = ttgt_ilj["t_gemm"].to_numpy() * 1e3
    ta = ttgt_ilj["t_trans_A"].to_numpy() * 1e3
    tot = tb + gm + ta
    axes[0].bar(x, 100.0 * tb / tot, label="Transpose B", color="#D55E00")
    axes[0].bar(x, 100.0 * gm / tot, bottom=100.0 * tb / tot, label="cuBLAS GEMM", color="#BBBBBB")
    axes[0].bar(x, 100.0 * ta / tot, bottom=100.0 * (tb + gm) / tot, label="Transpose A", color="#E69F00", hatch="////", edgecolor="white")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ranks, rotation=45, fontsize=8)
    axes[0].set_xlabel("Contraction rank $r$")
    axes[0].set_ylabel("Share of kernel time (%)")
    axes[0].set_title("TTGT-GPU Phase Breakdown (G1, ilj)")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel 2: Compute time vs PCIe upload + download time (batched-gpu ilj)
    comp_ms = batched_ilj["t_med"].to_numpy() * 1e3
    pcie_ms = (batched_ilj["upload_med"].to_numpy() + batched_ilj["download_med"].to_numpy()) * 1e3
    axes[1].plot(ranks, comp_ms, "o-", label="Kernel compute (batched-gpu ilj)")
    axes[1].plot(ranks, pcie_ms, "s--", label="PCIe upload + download (4 GB)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Contraction rank $r$")
    axes[1].set_ylabel("Median time (ms)")
    axes[1].set_title("Compute vs. Host-Device Transfer (G1)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    out = os.path.join(args.out_dir, "ttgt_phases_gpu.pdf")
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()