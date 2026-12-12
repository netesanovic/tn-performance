#!/usr/bin/env python3
"""Plot GPU SM/memory clocks, power draw, and temperature over the benchmark run."""

import argparse
import os
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts (sharp text in the PDF), as in tnplot.style_rc
from gpu_analysis import find_csv, load_clocks_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    clk = load_clocks_csv(find_csv(args.results_dir, "clocks", args.job_id))
    t = clk["elapsed_s"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)

    axes[0].plot(t, clk["sm_mhz"], lw=0.8, label="SM clock (MHz)", color="#0072B2")
    axes[0].plot(t, clk["mem_mhz"], lw=0.8, label="Memory clock (MHz)", color="#E69F00")
    axes[0].set_ylabel("Clock (MHz)")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(t, clk["power_w"], lw=0.8, color="#D55E00", label="Power draw (W)")
    axes[1].axhline(500.0, color="gray", ls="--", lw=0.9, label="500 W cap")
    axes[1].set_ylabel("Power (W)")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(t, clk["temp_c"], lw=0.8, color="#009E73", label="GPU temperature (°C)")
    axes[2].set_ylabel("Temp (°C)")
    axes[2].set_xlabel("Elapsed job time (s)")
    axes[2].legend(fontsize=8, loc="upper left")
    axes[2].grid(True, alpha=0.25)

    fig.suptitle("NVIDIA H100 Clocks, Power, and Thermals During G0–G2", fontsize=11)
    fig.tight_layout()

    out = os.path.join(args.out_dir, "clocks_gpu.pdf")
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()